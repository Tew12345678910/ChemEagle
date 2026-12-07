"""Portable output from the PDF text and layout stage."""

import hashlib
import json
from pathlib import Path


BUNDLE_NAME = "layout-bundle.json"
BUNDLE_VERSION = 8
_FIGURE_IMAGES = ("image", "previous_page_image")


class LayoutCropIntegrityError(ValueError):
    """A source-matched layout has missing or invalid crop data."""


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inputs(files):
    return [{"doc": tag, "sha256": _file_hash(source)} for tag, source in files]


def _pixel_hash(path):
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        if getattr(source, "n_frames", 1) != 1:
            raise ValueError(f"Layout crop has multiple frames: {path.name}")
        image = ImageOps.exif_transpose(source)
        if image.mode in {"P", "PA"}:
            image = image.convert("RGBA")
        digest = hashlib.sha256(f"{image.mode}:{image.width}:{image.height}:".encode())
        digest.update(image.tobytes())
    return digest.hexdigest()


def _crop_paths(root, document, omitted=()):
    paths = {}
    for figure in document["figures"]:
        for field in _FIGURE_IMAGES:
            if field not in figure or figure[field] in paths:
                continue
            relative = Path(figure[field])
            image = (root / relative).resolve()
            if (relative.is_absolute() or not image.is_relative_to(root / "crops")
                    or (figure[field] not in omitted and not image.is_file())):
                raise LayoutCropIntegrityError(f"Invalid or missing crop in PDF layout bundle: {relative}")
            paths[figure[field]] = image
    return paths


def _verify_crop_hashes(bundle, paths, omitted=()):
    if bundle.get("version") == 7:
        return False
    if bundle.get("version") != BUNDLE_VERSION:
        raise ValueError("Unsupported PDF layout bundle version")
    hashes = bundle.get("crop_integrity")
    if not isinstance(hashes, dict) or hashes.keys() != paths.keys():
        raise LayoutCropIntegrityError("Layout crop checksums do not cover the exact crop set")
    for relative, image in paths.items():
        expected = hashes[relative]
        if not isinstance(expected, dict) or not {"file_sha256", "pixel_sha256"} <= expected.keys():
            raise LayoutCropIntegrityError(f"Missing layout crop checksum for {relative}")
        if relative in omitted and not image.exists():
            continue
        if _file_hash(image) != expected["file_sha256"]:
            # Transport can re-encode a PNG while preserving the exact input pixels.
            try:
                pixels = _pixel_hash(image)
            except OSError as error:
                raise LayoutCropIntegrityError(f"Layout crop cannot be decoded: {relative}") from error
            if pixels != expected["pixel_sha256"]:
                raise LayoutCropIntegrityError(f"Layout crop pixels differ from the prepared bundle: {relative}")
    return True


def screened_spectrum_crops(bundle, *, allow_screened=False):
    screening = bundle.get("spectrum_screen")
    if screening is None:
        return {}
    if not allow_screened:
        raise LayoutCropIntegrityError("Screened layouts require explicit opt-in")
    from collections import Counter
    from pdf_scan_ocr import _spectrum_axis_eligible, _valid_spectrum_observation

    if not isinstance(screening, dict) or bundle.get("version") != BUNDLE_VERSION:
        raise LayoutCropIntegrityError("Invalid spectrum screening receipt")
    from pdf_scan_ocr import __file__ as spectrum_source

    scope = screening.get("scope")
    records = screening.get("figures")
    original = screening.get("source_layout_sha256")
    if (not isinstance(scope, dict) or scope.get("code") != _file_hash(spectrum_source)
            or not isinstance(original, str) or len(original) != 64
            or any(letter not in "0123456789abcdef" for letter in original)
            or not isinstance(records, dict) or not records):
        raise LayoutCropIntegrityError("Invalid or stale spectrum screening receipt")
    figures = bundle["document"]["figures"]
    by_id = {figure["figure_id"]: figure for figure in figures}
    paths = Counter(figure[field] for figure in figures for field in _FIGURE_IMAGES if field in figure)
    for identifier, record in records.items():
        figure = by_id.get(identifier)
        if (figure is None or not isinstance(record, dict) or not _spectrum_axis_eligible(figure)
                or not record.get("evidence") or not _valid_spectrum_observation(record["evidence"])
                or record.get("crop") != figure["image"] or paths[figure["image"]] != 1
                or not record.get("pixel_sha256")
                or record["pixel_sha256"] != bundle["crop_integrity"].get(figure["image"], {}).get("pixel_sha256")):
            raise LayoutCropIntegrityError(f"Invalid spectrum screening record for {identifier}")
    return records


def audit_layout_crops(directory, *, allow_screened=False):
    root = Path(directory).resolve()
    bundle = json.loads((root / BUNDLE_NAME).read_text(encoding="utf-8"))
    omitted = {record["crop"] for record in screened_spectrum_crops(bundle, allow_screened=allow_screened).values()}
    paths = _crop_paths(root, bundle["document"], omitted)
    return sum(path.is_file() for path in paths.values()) if _verify_crop_hashes(bundle, paths, omitted) else 0


def prepare_layout_bundle(directory, files, settings, parse_document):
    root = Path(directory).resolve()
    root.mkdir(parents=True)
    sources = _inputs(files)
    doc = parse_document(files, str(root), **settings)
    for figure in doc["figures"]:
        for field in _FIGURE_IMAGES:
            if field in figure:
                figure[field] = str(Path(figure[field]).relative_to(root))
    crops = {name: {"file_sha256": _file_hash(image), "pixel_sha256": _pixel_hash(image)}
             for name, image in _crop_paths(root, doc).items()}
    bundle = {"version": BUNDLE_VERSION, "sources": sources, "settings": settings, "document": doc,
              "crop_integrity": crops}
    temporary = root / (BUNDLE_NAME + ".tmp")
    temporary.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    temporary.replace(root / BUNDLE_NAME)


def load_layout_bundle(directory, files, settings, *, allow_screened=False):
    root = Path(directory).resolve()
    bundle = json.loads((root / BUNDLE_NAME).read_text(encoding="utf-8"))
    if bundle["sources"] != _inputs(files) or bundle["settings"] != settings:
        raise ValueError("PDF layout bundle does not match the input PDFs or extraction settings")
    if bundle.get("version") not in (7, BUNDLE_VERSION):
        raise ValueError("Unsupported PDF layout bundle version")
    doc = bundle["document"]
    screened = screened_spectrum_crops(bundle, allow_screened=allow_screened)
    omitted = {record["crop"] for record in screened.values()}
    paths = _crop_paths(root, doc, omitted)
    doc["layout_crop_files_verified"] = sum(path.is_file() for path in paths.values()) if _verify_crop_hashes(
        bundle, paths, omitted,
    ) else 0
    if screened:
        doc["layout_screened_spectra"] = screened
    for item, (_, source) in zip(doc["files"], files, strict=True):
        item["path"] = str(Path(source).resolve())
    for figure in doc["figures"]:
        for field in _FIGURE_IMAGES:
            if field in figure:
                figure[field] = str(paths[figure[field]])
    return doc
