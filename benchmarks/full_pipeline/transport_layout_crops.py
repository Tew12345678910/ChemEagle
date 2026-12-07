"""Pack and verify portable PDF crops without changing their decoded pixels."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from PIL import Image, features


BUNDLE_NAME = "layout-bundle.json"
INDEX_NAME = "transport-index.json"


def within(root, relative, prefix):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != prefix:
        raise ValueError(f"Unexpected {prefix} path in the transport bundle")
    root = root.resolve()
    base = (root / prefix).resolve()
    result = (root / path).resolve()
    if not base.is_relative_to(root) or not result.is_relative_to(base):
        raise ValueError(f"A {prefix} path escapes the transport directory")
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def pixel_hash(image):
    checksum = hashlib.sha256()
    checksum.update(f"{image.mode}:{image.width}:{image.height}:".encode())
    checksum.update(image.tobytes())
    return checksum.hexdigest()


def crop_paths(bundle):
    return {
        fig[field]
        for fig in bundle["document"]["figures"]
        for field in ("image", "previous_page_image")
        if field in fig
    }


def _pack_crop(layout, stage, number, relative, webp_method):
    source = within(layout, relative, "crops")
    packed = stage / "blobs" / f"{number:06d}.png"
    record = {"crop": relative, "encoding": "copy", "source_bytes": source.stat().st_size}
    if webp_method is not None and source.suffix.lower() == ".png":
        with Image.open(source) as image:
            if image.mode == "RGB":
                encoded = packed.with_suffix(".webp")
                image.save(encoded, format="WEBP", lossless=True, method=webp_method)
                if encoded.stat().st_size < record["source_bytes"]:
                    packed = encoded
                    record.update(encoding="webp-rgb", pixels_sha256=pixel_hash(image))
                else:
                    encoded.unlink()
    if record["encoding"] == "copy":
        copyfile(source, packed)
    record.update(blob=str(packed.relative_to(stage)), blob_sha256=file_hash(packed), blob_bytes=packed.stat().st_size)
    return record


def _spectrum_screen(layout, bundle, workers):
    from main_pdf import _recover_cropped_si_procedures, _role_by_rule, skip_extraction
    from pdf_layout_bundle import audit_layout_crops
    from pdf_scan_ocr import spectrum_axis_observation, spectrum_checkpoint_scope

    if audit_layout_crops(layout) != len(bundle["crop_integrity"]):
        raise ValueError("Spectrum screening requires a complete checksum-verified layout")
    scope = spectrum_checkpoint_scope()
    if scope is None:
        raise ValueError("Spectrum screening requires a fingerprinted Tesseract installation")
    document = deepcopy(bundle["document"])
    _recover_cropped_si_procedures(document)
    procedures = {paragraph.get("source_figure_id") for paragraph in document["paragraphs"]}
    references = Counter(figure[field] for figure in document["figures"]
                         for field in ("image", "previous_page_image") if field in figure)
    candidates = [figure for figure in document["figures"]
                  if figure["figure_id"] not in procedures and references[figure["image"]] == 1]

    def screen(figure):
        if figure.get("nmr_spectrum_heading") or figure.get("nmr_plot_axis"):
            return None
        if skip_extraction({**figure, "role": _role_by_rule(figure)}):
            return None
        path = figure["image"]
        evidence = spectrum_axis_observation({**figure, "image": str(within(layout, path, "crops"))})
        role = {"role": "spectra_or_data", "by": "SI spectrum OCR", "evidence": evidence}
        if evidence and skip_extraction({**figure, "role": role}):
            return {"crop": path, "pixel_sha256": bundle["crop_integrity"][path]["pixel_sha256"], "evidence": evidence}
        return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = {figure["figure_id"]: result for figure, result in zip(candidates, pool.map(screen, candidates),
                                                                        strict=True) if result}
    if records:
        bundle["spectrum_screen"] = {"scope": scope, "figures": records,
                                     "source_layout_sha256": file_hash(layout / BUNDLE_NAME)}


def pack(layout, output, *, workers=1, webp_method=4, screen_spectra=False):
    if type(workers) is not int or workers < 1:
        raise ValueError("Pack worker count must be positive")
    if webp_method is not None and (type(webp_method) is not int or not 0 <= webp_method <= 6):
        raise ValueError("WebP method must be between 0 and 6")
    bundle = layout / BUNDLE_NAME
    metadata = read_json(bundle)
    if metadata.get("spectrum_screen"):
        raise ValueError("Packing requires the full original layout")
    omitted = set()
    if screen_spectra:
        from pdf_layout_bundle import screened_spectrum_crops

        _spectrum_screen(layout, metadata, workers)
        omitted = {record["crop"] for record in screened_spectrum_crops(metadata, allow_screened=True).values()}
    paths = sorted(crop_paths(metadata) - omitted)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / "packed"
        (stage / "blobs").mkdir(parents=True)
        if omitted:
            (stage / BUNDLE_NAME).write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
        else:
            copyfile(bundle, stage / BUNDLE_NAME)
        method = webp_method if webp_method is not None and features.check("webp") else None

        def encode(item):
            return _pack_crop(layout, stage, *item, method)

        if workers == 1:
            records = [encode(item) for item in enumerate(paths)]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                records = list(pool.map(encode, enumerate(paths)))
        index = {"version": 1, "bundle_sha256": file_hash(stage / BUNDLE_NAME), "files": records}
        (stage / INDEX_NAME).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return index


def _unpack_crop(packed, item, target):
    blob = within(packed, item["blob"], "blobs")
    if file_hash(blob) != item["blob_sha256"]:
        raise ValueError(f"Transport blob checksum failed for {item['crop']}")
    if item["encoding"] == "copy":
        copyfile(blob, target)
    elif item["encoding"] == "webp-rgb":
        with Image.open(blob) as image:
            if image.mode != "RGB" or pixel_hash(image) != item["pixels_sha256"]:
                raise ValueError(f"Transport pixel verification failed for {item['crop']}")
            image.save(target, format="PNG")
    else:
        raise ValueError("Unknown transport crop encoding")


def unpack(packed, output, *, workers=1):
    if type(workers) is not int or workers < 1:
        raise ValueError("Unpack worker count must be positive")
    bundle = packed / BUNDLE_NAME
    index = read_json(packed / INDEX_NAME)
    if index["version"] != 1 or index["bundle_sha256"] != file_hash(bundle):
        raise ValueError("Transport index does not match the layout bundle")
    paths = {item["crop"] for item in index["files"]}
    metadata = read_json(bundle)
    omitted = set()
    if metadata.get("spectrum_screen"):
        from pdf_layout_bundle import screened_spectrum_crops

        omitted = {entry["crop"] for entry in screened_spectrum_crops(metadata, allow_screened=True).values()}
    if len(paths) != len(index["files"]) or paths != crop_paths(metadata) - omitted:
        raise ValueError("Transport index does not cover the exact layout crop set")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / "layout"
        stage.mkdir()
        copyfile(bundle, stage / BUNDLE_NAME)
        destinations = [(item, within(stage, item["crop"], "crops")) for item in index["files"]]
        if len({target for _, target in destinations}) != len(destinations):
            raise ValueError("Transport index contains duplicate destination paths")
        for _, target in destinations:
            target.parent.mkdir(parents=True, exist_ok=True)
        if workers == 1:
            for item, target in destinations:
                _unpack_crop(packed, item, target)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for _ in pool.map(lambda pair: _unpack_crop(packed, *pair), destinations):
                    pass
        stage.rename(output)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pack", "unpack"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="number of packing or unpacking threads")
    parser.add_argument("--screen-spectra", action="store_true", help="archive OCR-confirmed SI spectra at the sender")
    encoding = parser.add_mutually_exclusive_group()
    encoding.add_argument("--webp-method", type=int, choices=range(7), default=4,
                          help="lossless WebP encoding effort")
    encoding.add_argument("--copy-only", dest="webp_method", action="store_const", const=None,
                          help="transfer original crop bytes without re-encoding")
    args = parser.parse_args()
    output = args.output.absolute()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.mode == "pack":
        index = pack(args.input.resolve(), output, workers=args.workers, webp_method=args.webp_method,
                     screen_spectra=args.screen_spectra)
    else:
        if args.webp_method != 4 or args.screen_spectra:
            parser.error("packing flags require pack mode")
        index = unpack(args.input.resolve(), output, workers=args.workers)
    files = index["files"]
    print(f"{args.mode} verified {len(files)} crops, "
          f"{sum(row['source_bytes'] for row in files):,} source bytes, "
          f"{sum(row['blob_bytes'] for row in files):,} transport bytes.")


if __name__ == "__main__":
    main()
