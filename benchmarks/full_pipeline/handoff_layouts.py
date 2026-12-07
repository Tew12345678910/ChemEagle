"""Move each verified PDF layout in a single, atomic per-paper archive."""

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfileobj
from tarfile import TarError, USTAR_FORMAT, open as open_tar
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic, sleep

from pdf_layout_bundle import BUNDLE_NAME, BUNDLE_VERSION, LayoutCropIntegrityError, audit_layout_crops

from .transport_layout_crops import INDEX_NAME, file_hash, pack, read_json, unpack


def manifest_papers(path):
    rows = read_json(path)
    papers = {}
    for row in rows:
        number = row["number"]
        inputs = [row, *row.get("supporting_information", [])]
        if (type(number) is not int or number < 1 or number in papers
                or any(not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
                       or type(item["pages"]) is not int or item["pages"] < 1 for item in inputs)):
            raise ValueError("Invalid paper identity in the handoff manifest")
        papers[number] = inputs
    if not papers:
        raise ValueError("Handoff manifest is empty")
    return papers


def verified_bundle(layout, inputs):
    path = layout / BUNDLE_NAME
    bundle = read_json(path)
    sources = bundle["sources"]
    pages = bundle["document"]["files"]
    tags = [source["doc"] for source in sources]
    if (bundle.get("version") != BUNDLE_VERSION
            or [source["sha256"] for source in sources] != [item["sha256"] for item in inputs]
            or [entry["pages"] for entry in pages] != [item["pages"] for item in inputs]
            or tags != [entry["doc"] for entry in pages] or tags[0] != "main"
            or any(not isinstance(tag, str) or not tag.startswith("si") for tag in tags[1:])
            or len(set(tags)) != len(tags)):
        raise ValueError(f"Layout does not match the handoff manifest: {layout.name}")
    return file_hash(path)


def _archive_members(archive):
    members = {}
    for member in archive:
        if (not member.isfile() or member.name in members
                or (member.name not in {BUNDLE_NAME, INDEX_NAME}
                    and not re.fullmatch(r"blobs/[0-9]{6,}\.(?:png|webp)", member.name))):
            raise ValueError("Invalid file in layout handoff archive")
        members[member.name] = member
    if not {BUNDLE_NAME, INDEX_NAME} <= members.keys():
        raise ValueError("Layout handoff archive has no bundle or transport index")
    return members


def _extract_packed(archive_path, packed):
    with open_tar(archive_path, "r:") as archive:
        members = _archive_members(archive)
        for name, member in members.items():
            destination = packed / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, destination.open("xb") as target:
                copyfileobj(source, target)
    index = read_json(packed / INDEX_NAME)
    blobs = {item["blob"] for item in index["files"]}
    if blobs != members.keys() - {BUNDLE_NAME, INDEX_NAME}:
        raise ValueError("Layout handoff archive does not contain exactly its indexed blobs")


def _stream_hash(source):
    actual = sha256()
    for block in iter(lambda: source.read(1024 * 1024), b""):
        actual.update(block)
    return actual.hexdigest()


def _verify_archived_digest(archive_path, expected, *, check_blobs=False):
    with open_tar(archive_path, "r:") as archive:
        members = _archive_members(archive)
        with archive.extractfile(members[BUNDLE_NAME]) as source:
            if _stream_hash(source) != expected:
                raise ValueError(f"Handoff archive identifies a different layout: {archive_path.name}")
        if check_blobs:
            with archive.extractfile(members[INDEX_NAME]) as source:
                index = json.load(source)
            blobs = {entry["blob"]: entry["blob_sha256"] for entry in index["files"]}
            if (index["bundle_sha256"] != expected or len(blobs) != len(index["files"])
                    or blobs.keys() != members.keys() - {BUNDLE_NAME, INDEX_NAME}):
                raise ValueError(f"Handoff archive blobs differ from its index: {archive_path.name}")
            for name, checksum in blobs.items():
                with archive.extractfile(members[name]) as source:
                    if _stream_hash(source) != checksum:
                        raise ValueError(f"Handoff archive blob checksum failed: {archive_path.name}/{name}")


def publish_layout(layout, archive_path, inputs, *, workers, webp_method):
    expected = verified_bundle(layout, inputs)
    if archive_path.exists():
        _verify_archived_digest(archive_path, expected, check_blobs=True)
        return "reused"
    audit_layout_crops(layout)
    with TemporaryDirectory(dir=archive_path.parent) as work:
        temporary = Path(work)
        staged_archive = temporary / archive_path.name
        packed = temporary / "packed"
        index = pack(layout, packed, workers=workers, webp_method=webp_method)
        if index["bundle_sha256"] != expected:
            raise ValueError("Layout changed during handoff packing")
        with open_tar(staged_archive, "w", format=USTAR_FORMAT) as archive:
            for name in (BUNDLE_NAME, INDEX_NAME, *(entry["blob"] for entry in index["files"])):
                archive.add(packed / name, arcname=name, recursive=False)
        staged_archive.rename(archive_path)
    return "published"


def restore_layout(archive_path, layout, inputs, *, workers, repair_damaged_crops=False):
    damaged_digest = None
    if layout.exists():
        expected = verified_bundle(layout, inputs)
        try:
            audit_layout_crops(layout)
        except LayoutCropIntegrityError:
            if not repair_damaged_crops or layout.is_symlink() or not archive_path.is_file():
                raise
            damaged_digest = expected
        else:
            if archive_path.is_file():
                _verify_archived_digest(archive_path, expected)
            return "reused"
    with TemporaryDirectory(dir=layout.parent) as work:
        packed = Path(work) / "packed"
        _extract_packed(archive_path, packed)
        archive_digest = verified_bundle(packed, inputs)
        if damaged_digest is not None and archive_digest != damaged_digest:
            raise ValueError(f"Handoff archive identifies a different layout: {archive_path.name}")
        staged_layout = Path(work) / "layout"
        unpack(packed, staged_layout, workers=workers)
        audit_layout_crops(staged_layout)
        if damaged_digest is None:
            staged_layout.rename(layout)
            return "restored"
        if layout.is_symlink() or verified_bundle(layout, inputs) != damaged_digest:
            raise ValueError(f"Existing layout changed during recovery: {layout.name}")
        preserved = Path(mkdtemp(prefix=f".{layout.name}-damaged-", dir=layout.parent)) / "bundle"
        layout.rename(preserved)
        try:
            staged_layout.rename(layout)
        except OSError:
            preserved.rename(layout)
            raise
        return "repaired"


def handoff(mode, papers, source, output, *, workers=1, webp_method=4, wait_seconds=0, repair_damaged_crops=False):
    output.mkdir(parents=True, exist_ok=True)
    finished = {}
    deadline = monotonic() + wait_seconds
    while len(finished) < len(papers):
        for number, inputs in papers.items():
            if number in finished:
                continue
            label = f"{number:03d}"
            if mode == "publish":
                layout, archive = source / label, output / f"{label}.tar"
                if not (layout / BUNDLE_NAME).is_file():
                    continue
            else:
                archive, layout = source / f"{label}.tar", output / label
                if not archive.is_file() and not layout.exists():
                    continue
            with (output / f".handoff-{label}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    if mode == "publish":
                        status = publish_layout(layout, archive, inputs, workers=workers, webp_method=webp_method)
                    else:
                        status = restore_layout(archive, layout, inputs, workers=workers,
                                                repair_damaged_crops=repair_damaged_crops)
                except (ValueError, OSError, TarError, KeyError, TypeError) as error:
                    status = "failed"
                    print(f"Paper {label} handoff failed: {error}", flush=True)
                finished[number] = status
                if status != "failed":
                    print(f"Paper {label} {status}", flush=True)
        delay = deadline - monotonic()
        if delay <= 0 or len(finished) == len(papers):
            break
        sleep(min(1, delay))
    return finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("publish", "restore"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="crop codec threads per paper")
    parser.add_argument("--wait-seconds", type=int, default=0, help="wait for remaining papers after processing ready ones")
    parser.add_argument("--require-complete", action="store_true", help="exit unsuccessfully if any paper is still pending")
    encoding = parser.add_mutually_exclusive_group()
    encoding.add_argument("--webp-method", type=int, choices=range(7), help="lossless WebP effort for publish (default: 4)")
    encoding.add_argument("--copy-only", action="store_true", help="publish the existing crop bytes without re-encoding")
    parser.add_argument("--repair-damaged-crops", action="store_true",
                        help="restore from an identical verified archive and preserve the damaged layout")
    args = parser.parse_args()
    if args.workers < 1 or args.wait_seconds < 0:
        parser.error("workers must be positive and wait time must be nonnegative")
    if args.copy_only and args.mode != "publish":
        parser.error("--copy-only applies to publish mode")
    if args.webp_method is not None and args.mode != "publish":
        parser.error("--webp-method applies to publish mode")
    if args.repair_damaged_crops and args.mode != "restore":
        parser.error("--repair-damaged-crops applies to restore mode")
    papers = manifest_papers(args.manifest)
    webp_method = args.webp_method if args.webp_method is not None else 4
    finished = handoff(args.mode, papers, args.input.resolve(), args.output.resolve(),
                       workers=args.workers, webp_method=None if args.copy_only else webp_method,
                       wait_seconds=args.wait_seconds,
                       repair_damaged_crops=args.repair_damaged_crops)
    failures = sum(status == "failed" for status in finished.values())
    pending = len(papers) - len(finished)
    print(f"Processed {len(finished) - failures} papers. Pending {pending}. Failed {failures}.",
          flush=True)
    if failures:
        raise SystemExit(1)
    if pending and args.require_complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
