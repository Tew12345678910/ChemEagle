"""Apply source-reviewed shared conditions and product-specific footnotes."""

from collections import defaultdict
import json
from pathlib import Path
import re

from PIL import Image

from pdf_layout_bundle import _file_hash


def _condition_fields(fields):
    return isinstance(fields, dict) and all(
        isinstance(role, str) and re.fullmatch(r"[a-z][a-z0-9_]*", role)
        and isinstance(value, str) and value.strip() for role, value in fields.items()
    )


def _checked_box(box, size):
    if (not isinstance(box, list) or len(box) != 4 or any(type(value) is not int for value in box)
            or not (0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1])):
        raise ValueError("Reviewed condition evidence is outside the source crop")
    return box


def _reviewed_rows(path, document, out_dir):
    spec = json.loads(Path(path).read_bytes())
    article, = (item for item in document["document"]["files"] if item["doc"] == "main")
    if (not isinstance(spec, dict) or not isinstance(spec.get("figures"), dict) or not spec["figures"]
            or _file_hash(article["path"]) != spec.get("article_sha256")):
        raise ValueError("Reviewed conditions do not match the article")
    figures = {figure["figure_id"]: figure for figure in document["figures"]}
    result = {}
    for figure_id, entry in spec["figures"].items():
        figure = figures.get(figure_id)
        if not isinstance(entry, dict) or not figure or figure["doc"] != "main":
            raise ValueError(f"Invalid reviewed condition crop {figure_id!r}")
        image = Path(out_dir) / figure["image"]
        crop_hash = _file_hash(image)
        if crop_hash != entry.get("crop_sha256"):
            raise ValueError(f"Reviewed conditions crop checksum differs for {figure_id!r}")
        with Image.open(image) as crop:
            size = crop.size
        footer_box = _checked_box(entry.get("footer_bbox"), size)
        shared, footnotes, products = (entry.get(key) for key in ("shared", "footnotes", "products"))
        if (not isinstance(shared, dict) or not _condition_fields(shared.get("conditions"))
                or not shared["conditions"] or not isinstance(shared.get("quote"), str) or not shared["quote"].strip()
                or not isinstance(footnotes, dict) or not isinstance(products, dict) or not products):
            raise ValueError(f"Invalid reviewed conditions for {figure_id!r}")
        for marker, footnote in footnotes.items():
            if (not re.fullmatch(r"[a-z]", marker) or not isinstance(footnote, dict)
                    or not _condition_fields(footnote.get("overrides"))
                    or not isinstance(footnote.get("quote"), str) or not footnote["quote"].strip()):
                raise ValueError(f"Invalid reviewed condition footnote {marker!r} for {figure_id!r}")
        for label, product in products.items():
            if not label.strip() or not isinstance(product, dict):
                raise ValueError(f"Invalid reviewed condition product for {figure_id!r}")
            markers = product.get("markers")
            if (not isinstance(markers, list) or any(not isinstance(marker, str) or marker not in footnotes for marker in markers)
                    or len(markers) != len(set(markers))):
                raise ValueError(f"Invalid reviewed condition markers for {(figure_id, label)!r}")
            product_box = _checked_box(product.get("product_bbox"), size)
            overrides = {}
            for marker in markers:
                for role, value in footnotes[marker]["overrides"].items():
                    if role in overrides and overrides[role] != value:
                        raise ValueError(f"Conflicting reviewed {role} for {(figure_id, label)!r}")
                    overrides[role] = value
            conditions = {**shared["conditions"], **overrides}
            result[figure_id, label] = {
                "conditions": [{"role": role, "text": value} for role, value in conditions.items()],
                "evidence": {
                    "source": "reviewed scope conditions", "crop_sha256": crop_hash,
                    "footer_bbox": footer_box, "product_bbox": product_box, "shared_quote": shared["quote"],
                    "footnotes": [{"marker": marker, "quote": footnotes[marker]["quote"]} for marker in markers],
                },
            }
    return result


def apply_reviewed_conditions(path, document, out_dir, *, verify=False):
    """Apply or audit reviewed conditions on unique article figure products."""
    reviewed = _reviewed_rows(path, document, out_dir)
    targets = defaultdict(list)
    for row in document["reactions"]:
        products = row.get("products") or []
        label = products[0].get("label") if len(products) == 1 and isinstance(products[0], dict) else None
        key = row.get("figure_id"), label
        if key in reviewed and not row.get("proposed_step"):
            targets[key].append(row)
        elif verify and "reviewed_condition_evidence" in row:
            raise ValueError(f"Unpinned reviewed conditions for {key!r}")
    if targets.keys() != reviewed.keys() or any(len(entries) != 1 for entries in targets.values()):
        raise ValueError("Reviewed condition products did not match unique extraction rows")
    for key, record in reviewed.items():
        row, = targets[key]
        pinned_conditions = record["conditions"]
        replaced_roles = {"reaction_conditions", *(condition["role"] for condition in pinned_conditions)}
        evidence = (row.get("reviewed_condition_evidence") or {}) if verify else {}
        previous = evidence.get("previous_conditions") if verify else (row.get("conditions") or [])
        if not isinstance(previous, list) or any(not isinstance(condition, dict) for condition in previous):
            raise ValueError(f"Invalid previous conditions for {key!r}")
        conditions = pinned_conditions + [condition for condition in previous if condition.get("role") not in replaced_roles]
        if verify:
            if (row.get("conditions") != conditions
                    or {field: value for field, value in evidence.items() if field != "previous_conditions"}
                    != record["evidence"]):
                raise ValueError(f"Reviewed conditions differ from their pinned spec for {key!r}")
        else:
            row["conditions"] = conditions
            row["reviewed_condition_evidence"] = {**record["evidence"], "previous_conditions": previous}
    return len(reviewed)
