"""Validate native scheme templates produced on a separate worker."""

import json
from pathlib import Path

from pdf_layout_bundle import _pixel_hash
from pdf_rxnim_checkpoint import _content_key, _valid_templates
from pdf_targeted import _file_sha256


def _is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def load_native_rxnim_results(path, figures, sources, image_root=None):
    """Match every supplied result to its exact PDF and figure crop."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1
            or not isinstance(data.get("producer"), dict)
            or not isinstance(data.get("figures"), list) or not data["figures"]):
        raise ValueError("Invalid native RxnIM results")
    producer = data["producer"]
    if not all(isinstance(producer.get(field), str) and producer[field] for field in ("job_id", "gpu", "checkpoint_sha256")):
        raise ValueError("Missing native RxnIM producer details")
    if not _is_digest(producer["checkpoint_sha256"]):
        raise ValueError("Invalid native RxnIM checkpoint checksum")
    if "runtime_sha256" in producer and not _is_digest(producer["runtime_sha256"]):
        raise ValueError("Invalid native RxnIM runtime checksum")
    by_id = {figure["figure_id"]: figure for figure in figures}
    hashes = {}
    results = {}
    for entry in data["figures"]:
        if (not isinstance(entry, dict) or not isinstance(entry.get("figure_id"), str)
                or not _is_digest(entry.get("image_sha256"))
                or ("image_pixel_sha256" in entry and not _is_digest(entry["image_pixel_sha256"]))):
            raise ValueError("Invalid native RxnIM figure entry")
        figure_id = entry["figure_id"]
        figure = by_id.get(figure_id)
        if figure is None or figure_id in results or figure["doc"] not in sources:
            raise ValueError(f"Unknown or duplicated native RxnIM figure {figure_id}")
        doc = figure["doc"]
        if doc not in hashes:
            hashes[doc] = _file_sha256(sources[doc])
        image = Path(figure["image"])
        if image_root is not None:
            image = image_root / image
        image_sha = _file_sha256(image)
        image_matches = entry.get("image_sha256") == image_sha
        if not image_matches and entry.get("image_pixel_sha256"):
            image_matches = _pixel_hash(image) == entry["image_pixel_sha256"]
        templates = entry.get("templates")
        if (entry.get("pdf_sha256") != hashes[doc] or not image_matches
                or not _valid_templates(templates) or entry.get("templates_sha256") != _content_key(templates)):
            raise ValueError(f"Native RxnIM result differs from its pinned source for {figure_id}")
        results[figure_id] = {
            "status": "ok",
            "native_templates": templates,
            "native_producer": {**producer, "image_sha256": entry["image_sha256"],
                                "templates_sha256": entry["templates_sha256"]},
        }
        if image_sha != entry["image_sha256"]:
            results[figure_id]["native_producer"]["received_image_sha256"] = image_sha
    if producer.get("crop_selection") == "all_detected_figures":
        expected = {figure["figure_id"] for figure in figures if figure.get("image")}
        if set(results) != expected:
            raise ValueError("Native RxnIM result does not cover every detected figure crop")
    return results


def audit_native_rxnim_results(path, document, sources, image_root):
    pinned = load_native_rxnim_results(path, document["figures"], sources, image_root)
    used = 0
    scaffold_imports = 0
    retained_unrouted = 0
    for figure in document["figures"]:
        native = pinned.get(figure["figure_id"], {})
        review = figure.get("pdf_image_review") or {}
        if "native_producer" in review:
            if review != native:
                raise ValueError("Saved native RxnIM review differs from its pinned result")
            used += 1
        if retained := figure.get("native_rxnim_source_review"):
            if retained != native or "native_producer" in review:
                raise ValueError("Saved unrouted RxnIM evidence differs from its pinned result")
            retained_unrouted += 1
        if ((native.get("native_producer") or {}).get("crop_selection") == "all_detected_figures"
                and "native_producer" not in review and not figure.get("native_rxnim_source_review")):
            raise ValueError("All-crop native RxnIM evidence was not retained")
        scaffold = figure.get("scaffold_legend_review") or {}
        if "native_producer" in scaffold:
            if scaffold["native_producer"] != native.get("native_producer"):
                raise ValueError("Saved scaffold legend review differs from its pinned native result")
            scaffold_imports += 1
    if document["summary"].get("native_rxnim_imported") != used:
        raise ValueError("Native RxnIM summary differs from its saved results")
    if document["summary"].get("native_rxnim_unrouted", 0) != retained_unrouted:
        raise ValueError("Native RxnIM unrouted summary differs from its saved results")
    if document["summary"].get("scaffold_legend_native_imports", 0) != scaffold_imports:
        raise ValueError("Scaffold legend import summary differs from its saved results")
