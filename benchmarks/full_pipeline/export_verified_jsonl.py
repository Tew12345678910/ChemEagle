"""Export every verified staged PDF family into an atomic local JSONL archive."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .run_verified_batch import (audit_staged_batch, digest, read_json, receipt_attempt,
                                 supporting_sources, verified_papers)
from .export_library_review import structure_review_status


def _line(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def export(manifest, source_root, staging, output, *, layout_root=None, reject_flagged_structures=False):
    """Publish only a complete export; retain source and pipeline provenance for each family."""
    manifest, source_root = manifest.resolve(), source_root.resolve()
    staging, output = staging.resolve(), output.resolve()
    layout_root = layout_root.resolve() if layout_root is not None else None
    if output.exists():
        raise FileExistsError(f"Export already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    source_manifest_hash = digest(manifest)
    papers = list(verified_papers(manifest, source_root))
    if not papers:
        raise ValueError("Cannot export an empty manifest")
    written, hasher = 0, hashlib.sha256()
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", prefix=".chemeagle-export-", dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            def append(value):
                payload = _line(value)
                stream.write(payload)
                hasher.update(payload)
            append({"type": "header", "version": 1, "manifest_sha256": source_manifest_hash,
                    "families": len(papers)})
            for paper, source in papers:
                folder = staging / f"{paper['number']:03d}"
                receipt_path = folder / "receipt.json"
                receipt_hash = digest(receipt_path)
                before_receipt = read_json(receipt_path)
                document_path = receipt_attempt(folder, before_receipt) / "document.json"
                document_hash = digest(document_path)
                audit = audit_staged_batch([(paper, source)], source_root, staging, layout_root)
                if audit["verified"] != 1 or audit["failed"]:
                    reason = audit["failed"][0]["error"] if audit["failed"] else "not verified"
                    raise ValueError(f"Paper {paper['number']} is not exportable: {reason}")
                raw_receipt = receipt_path.read_text(encoding="utf-8")
                raw_document = document_path.read_text(encoding="utf-8")
                document_data = json.loads(raw_document)
                flagged = sum(structure_review_status(row)["status"] == "review_required"
                              for row in document_data.get("reactions") or [])
                if reject_flagged_structures and flagged:
                    raise ValueError(f"Paper {paper['number']} has {flagged} reactions with flagged structures")
                source_hash = hashlib.sha256(raw_document.encode("utf-8")).hexdigest()
                if (hashlib.sha256(raw_receipt.encode("utf-8")).hexdigest() != receipt_hash
                        or source_hash != document_hash
                        or digest(source) != paper["sha256"]
                        or any(digest(path) != entry["sha256"] for entry, path in supporting_sources(paper, source_root))):
                    raise ValueError(f"Paper {paper['number']} changed during export")
                append({"type": "family", "number": paper["number"],
                        "article_sha256": paper["sha256"],
                        "supplement_sha256": [entry["sha256"] for entry in paper.get("supporting_information", [])],
                        "receipt_sha256": receipt_hash, "receipt_json": raw_receipt,
                        "document_sha256": source_hash, "document_json": raw_document,
                        "saved_library_ineligible": audit["saved_library_ineligible"],
                        "structure_review_required_reactions": flagged})
                written += 1
            if digest(manifest) != source_manifest_hash:
                raise ValueError("Source manifest changed during export")
            stream.write(_line({"type": "footer", "families": written, "content_sha256": hasher.hexdigest()}))
            stream.flush()
            os.fsync(stream.fileno())
        # Atomic publication without overwriting an existing export.
        os.link(temporary, output)
        return {"families": written, "sha256": digest(output), "path": str(output)}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def verify(output):
    """Check archive framing, stream checksum, family counts, and original document bytes."""
    hasher = hashlib.sha256()
    family_numbers = set()
    header = footer = None
    with output.open("rb") as stream:
        for raw in stream:
            record = json.loads(raw)
            kind = record.get("type")
            if kind == "footer":
                if footer is not None:
                    raise ValueError("Multiple archive footers")
                footer = record
                continue
            if footer is not None:
                raise ValueError("Data after archive footer")
            hasher.update(raw)
            if kind == "header" and header is None and not family_numbers:
                header = record
            elif kind == "family" and header is not None:
                number = record["number"]
                if type(number) is not int or number <= 0 or number in family_numbers:
                    raise ValueError("Duplicate or invalid family number")
                document = record["document_json"]
                if hashlib.sha256(document.encode("utf-8")).hexdigest() != record["document_sha256"]:
                    raise ValueError("Document checksum mismatch")
                document_data = json.loads(document)
                if "structure_review_required_reactions" in record:
                    expected_flags = sum(structure_review_status(row)["status"] == "review_required"
                                         for row in document_data.get("reactions") or [])
                    if type(record["structure_review_required_reactions"]) is not int or record["structure_review_required_reactions"] != expected_flags:
                        raise ValueError("Structure review count differs from archived document")
                receipt = record["receipt_json"]
                if hashlib.sha256(receipt.encode("utf-8")).hexdigest() != record["receipt_sha256"]:
                    raise ValueError("Receipt checksum mismatch")
                receipt_data = json.loads(receipt)
                if (receipt_data.get("number") != number or receipt_data.get("source_sha256") != record["article_sha256"]
                        or receipt_data.get("supporting_source_sha256", []) != record.get("supplement_sha256", [])):
                    raise ValueError("Receipt sources differ from archive")
                legacy_keys = ("original_review_json", "original_review_sha256",
                               "current_review_json", "current_review_sha256")
                if any(key in record for key in legacy_keys):
                    if not all(key in record for key in legacy_keys):
                        raise ValueError("Incomplete migrated review pair")
                    for prefix in ("original_review", "current_review"):
                        value = record[prefix + "_json"]
                        if hashlib.sha256(value.encode("utf-8")).hexdigest() != record[prefix + "_sha256"]:
                            raise ValueError("Migrated review checksum mismatch")
                        json.loads(value)
                    if receipt_data.get("review_sha256") != record["original_review_sha256"]:
                        raise ValueError("Original review differs from receipt")
                family_numbers.add(number)
            else:
                raise ValueError("Invalid archive record order")
    if (header is None or footer is None or header.get("version") != 1
            or header.get("families") != len(family_numbers) or footer.get("families") != len(family_numbers)
            or footer.get("content_sha256") != hasher.hexdigest()):
        raise ValueError("Incomplete or corrupted archive")
    return {"families": len(family_numbers), "sha256": digest(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="verify a completed export instead of creating one")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--staging", type=Path)
    parser.add_argument("--layout-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reject-flagged-structures", action="store_true",
                        help="reject families with known structure review flags; unflagged structures remain unassessed")
    args = parser.parse_args()
    if args.verify:
        if any((args.manifest, args.source_root, args.staging, args.layout_root, args.output, args.reject_flagged_structures)):
            parser.error("--verify cannot be combined with export arguments")
        print(json.dumps(verify(args.verify)))
    else:
        if not all((args.manifest, args.source_root, args.staging, args.output)):
            parser.error("export requires --manifest, --source-root, --staging and --output")
        print(json.dumps(export(args.manifest, args.source_root, args.staging, args.output,
                                layout_root=args.layout_root, reject_flagged_structures=args.reject_flagged_structures)))


if __name__ == "__main__":
    main()
