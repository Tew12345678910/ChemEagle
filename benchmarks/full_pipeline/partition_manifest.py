"""Create source-verified, page-balanced family manifests for independent workers."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .prepare_batch_layouts import shard_assignments
from .run_verified_batch import verified_papers


def partition(manifest, source_root, output, shard_count):
    if shard_count < 1:
        raise ValueError("shard_count must be positive")
    manifest, source_root, output = Path(manifest).resolve(), Path(source_root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    raw = manifest.read_bytes()
    rows = [row for row, _ in verified_papers(manifest, source_root)]
    if not rows or shard_count > len(rows):
        raise ValueError("Require at least one family in every shard")
    if manifest.read_bytes() != raw:
        raise ValueError("Manifest changed during source verification")
    assignments = shard_assignments(rows, shard_count)
    by_number = {row["number"]: row for row in rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".manifest-partition-", dir=output.parent) as tmp:
        temporary = Path(tmp) / "shards"
        temporary.mkdir()
        metadata = []
        for index, numbers in enumerate(assignments):
            subset = [by_number[number] for number in numbers]
            content = (json.dumps(subset, indent=2, ensure_ascii=False) + "\n").encode()
            name = f"manifest-{index:04d}.json"
            (temporary / name).write_bytes(content)
            pages = sum(row["pages"] + sum(si["pages"] for si in row.get("supporting_information", []))
                        for row in subset)
            metadata.append({"index": index, "file": name, "sha256": hashlib.sha256(content).hexdigest(),
                             "families": len(subset), "pages": pages})
        index_data = {"source_manifest_sha256": hashlib.sha256(raw).hexdigest(), "families": len(rows),
                      "shards": metadata}
        (temporary / "index.json").write_text(json.dumps(index_data, indent=2) + "\n")
        temporary.rename(output)
    return index_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shards", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(partition(args.manifest, args.source_root, args.output, args.shards), indent=2))


if __name__ == "__main__":
    main()
