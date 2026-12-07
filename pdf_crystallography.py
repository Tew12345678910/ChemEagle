"""Recognize crystallographic tables using printed captions and native cell text."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re
import unicodedata


_CAPTION = re.compile(
    r"^Table\s+S\d+[a-z]?\s*[:.]?\s+(?:bond lengths(?: and angles)?|bond angles|torsion angles|"
    r"hydrogen bonds|(?:fractional )?atomic coordinates|atomic occupancy|"
    r"(?:anisotropic |atomic )?displacement parameters)\s+(?:for|of)\s+\S", re.I,
)
_ATOM = re.compile(r"(?<![A-Za-z0-9])[A-Z][a-z]?\d{1,3}['′]?(?![A-Za-z0-9])")
_UNCERTAINTY = re.compile(r"(?<![\w.])[+−-]?\d+(?:\.\d+)?\(\d{1,4}\)(?![\w.])")
_OUTCOME = re.compile(r"%|\b(?:yield(?:s|ed)?|reaction|conversion|selectivity|enantiomeric)\b", re.I)


def crystallography_table_evidence(figure):
    """Keep the caption locator and actual crop text without guessing a structural record."""
    caption = figure.get("caption") or ""
    native_text = figure.get("box_text") or ""
    normalized = unicodedata.normalize("NFKC", native_text)
    if (not figure["doc"].startswith("si") or str(figure.get("kind") or "").casefold() != "table"
            or not _CAPTION.search(" ".join(caption.split())) or _OUTCOME.search(normalized)
            or len(set(_ATOM.findall(normalized))) < 3 or len(_UNCERTAINTY.findall(normalized)) < 2):
        return None
    return _evidence(figure, native_text)


def crystallography_tables(figures):
    """Find captioned tables and nearby captionless tables with crystallographic cell text."""
    records = {}
    anchors_by_doc = defaultdict(list)
    for figure in figures:
        if evidence := crystallography_table_evidence(figure):
            records[figure["figure_id"]] = evidence
            anchors_by_doc[figure["doc"]].append(figure)

    for figure in figures:
        anchors = anchors_by_doc.get(figure["doc"])
        if (not anchors or figure.get("caption")
                or str(figure.get("detector_label") or "").casefold() != "table"):
            continue
        page = figure["page"]
        if not min(anchor["page"] for anchor in anchors) <= page <= max(anchor["page"] for anchor in anchors):
            continue
        anchor = min(anchors, key=lambda item: (abs(item["page"] - page), item["figure_id"]))
        if abs(anchor["page"] - page) > 1:
            continue
        native_text = figure.get("box_text") or ""
        normalized = unicodedata.normalize("NFKC", native_text)
        if (_OUTCOME.search(normalized) or len(set(_ATOM.findall(normalized))) < 5
                or len(_UNCERTAINTY.findall(normalized)) < 6):
            continue
        records[figure["figure_id"]] = {
            **_evidence(figure, native_text),
            "crystallography_context": {
                "figure_id": anchor["figure_id"], "page": anchor["page"], "caption": anchor["caption"],
            },
        }
    return records


def _evidence(figure, native_text):
    return {"figure_id": figure["figure_id"], "doc": figure["doc"], "page": figure["page"],
            "figure_bbox": figure["bbox"], "nearby_caption": figure.get("caption"), "native_text": native_text,
            "image_sha256": sha256(Path(figure["image"]).read_bytes()).hexdigest()}
