"""Preserve strictly formatted native SI chromatogram peak tables."""

from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
import re
import unicodedata


_HEADER = ("entry", "retention", "area", "height", "%area")
_NUMBER = re.compile(r"\d+(?:\.\d+)?\Z")


def parse_peak_tables(raw):
    """Parse only complete tables and retain their printed numeric strings."""
    tokens = unicodedata.normalize("NFKC", raw).split()
    lower = [token.casefold() for token in tokens]
    if tuple(lower[:5]) != _HEADER:
        return None
    groups = []
    index = 0
    while index < len(tokens):
        if tuple(lower[index:index + 5]) != _HEADER:
            return None
        index += 5
        peaks = []
        while index < len(tokens) and tuple(lower[index:index + 5]) != _HEADER:
            values = tokens[index:index + 5]
            if (len(values) != 5 or not values[0].isdigit() or int(values[0]) != len(peaks) + 1
                    or not all(_NUMBER.fullmatch(value) for value in values[1:])):
                return None
            try:
                numbers = [Decimal(value) for value in values[1:]]
            except InvalidOperation:
                return None
            if any(value < 0 for value in numbers) or numbers[-1] > 100:
                return None
            peaks.append(dict(zip(("entry", "retention", "area", "height", "area_percent"), values, strict=True)))
            index += 5
        if not 2 <= len(peaks) <= 20 or not Decimal("99.5") <= sum(
                Decimal(peak["area_percent"]) for peak in peaks) <= Decimal("100.5"):
            return None
        groups.append(peaks)
    return groups


def chromatography_table(figure):
    """Return complete printed peak tables without inferring products or ee."""
    if (not str(figure.get("doc") or "").startswith("si") or figure.get("detector_label") != "table"
            or figure.get("kind") or figure.get("caption")):
        return None
    raw = figure.get("box_text") or ""
    groups = parse_peak_tables(raw)
    if not groups:
        return None
    image = Path(figure["image"])
    return {"figure_id": figure["figure_id"], "doc": figure["doc"], "page": figure["page"],
            "figure_bbox": figure["bbox"], "native_text": raw, "image_sha256": sha256(image.read_bytes()).hexdigest(),
            "peak_tables": groups}


def chromatography_tables(figures):
    return {figure["figure_id"]: evidence for figure in figures if (evidence := chromatography_table(figure))}
