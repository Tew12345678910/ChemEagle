"""Check printed figure outcomes against local OCR and supporting information."""

from collections import defaultdict
from decimal import Decimal
from io import BytesIO
import os
import re
import subprocess
import unicodedata

PRINTED_PAIR = (r"(?P<yield>\d{1,3}(?:\.\d+)?)\s*%\s*(?:isolated\s+)?yield\s*[,;]\s*"
                r"(?P<ee>\d{1,3}(?:\.\d+)?)\s*%\s*e\.?\s*e\b\.?")
SI_PAIR = re.compile(r"(?<![\d.<>≤≥])" + PRINTED_PAIR, re.I)
OCR_PAIR = re.compile(r"^\s*(?P<label>[1-9]\d{0,2}[a-z]{0,3}):\s*" + PRINTED_PAIR, re.I | re.M)
NATIVE_PAIR = re.compile(r"(?<![a-z\d])(?P<label>[1-9]\d{0,2}[a-z]{0,3}):" + PRINTED_PAIR, re.I)
NATIVE_COMMA_PAIR = re.compile(
    r"(?<![a-z\d])(?P<label>[1-9]\d{0,2}[a-z]{0,3}),"
    r"(?:(?:\d+(?:\.\d+)?(?:min|h)|R=[a-z\d]+),)?"
    r"(?P<yield>\d{1,3}(?:\.\d+)?)%,(?P<ee>\d{1,3}(?:\.\d+)?)%e\.?e\.?",
    re.I,
)


def read_scope_native(crop):
    """Read explicit label, yield, and ee from contiguous PDF glyphs."""
    readings = defaultdict(list)
    for line in crop.extract_text_lines():
        run = []
        runs = []
        for char in line["chars"]:
            if run and char["x0"] - run[-1]["x1"] > max(4, 0.8 * char["size"]):
                runs.append(run)
                run = []
            run.append(char)
        if run:
            runs.append(run)
        for run in runs:
            glyphs = [(glyph, char) for char in run for glyph in unicodedata.normalize("NFKC", char["text"])
                      if not glyph.isspace()]
            text = "".join(glyph for glyph, _ in glyphs)
            for match in (*NATIVE_PAIR.finditer(text), *NATIVE_COMMA_PAIR.finditer(text)):
                measured, excess = match["yield"], match["ee"]
                if max(Decimal(measured), Decimal(excess)) > 100:
                    continue
                chars = [char for _, char in glyphs[match.start():match.end()]]
                bbox = [min(char["x0"] for char in chars), min(char["top"] for char in chars),
                        max(char["x1"] for char in chars), max(char["bottom"] for char in chars)]
                readings[match["label"].casefold()].append([f"{measured}%", f"{excess}%", match[0], bbox])
    return dict(readings)

def _single_percentage(text):
    match = re.fullmatch(r"\s*(\d{1,3}(?:\.\d+)?)\s*%\s*", text or "")
    return Decimal(match[1]) if match else None


def read_scope_ocr(figure, *, upscale=False):
    """Read exact product, yield, and ee triples directly from the figure."""
    source = str(figure["image"])
    input_options = {}
    try:
        if upscale:
            from PIL import Image, ImageOps

            with Image.open(source) as original:
                image = ImageOps.autocontrast(original.convert("L"))
                size = tuple(round(axis * 1.5) for axis in image.size)
                buffer = BytesIO()
                image.resize(size, Image.Resampling.BICUBIC).save(buffer, format="PNG")
            source = "stdin"
            input_options["input"] = buffer.getvalue()
        result = subprocess.run(["tesseract", source, "stdout", "--psm", "11"],
                                env={**os.environ, "OMP_THREAD_LIMIT": "1"}, capture_output=True,
                                check=True, timeout=20, **input_options)
    except (OSError, subprocess.SubprocessError):
        return {}
    text = result.stdout.decode() if isinstance(result.stdout, bytes) else result.stdout
    readings = defaultdict(list)
    for line in text.splitlines():
        if match := OCR_PAIR.match(line):
            readings[match["label"].lower()].append((f'{match["yield"]}%', f'{match["ee"]}%', line.strip()))
    return readings


def reconcile_scope_ee(figure, reactions, si_headings):
    """Use a same-label image and SI agreement to verify an existing ee field."""
    counts = {"confirmed": 0, "corrected": 0}
    si = defaultdict(list)
    for label, heading in si_headings:
        match = SI_PAIR.search(heading["quote"])
        if match and not heading["quote"][:match.start()].rstrip().endswith(("<", ">", "≤", "≥", "=")):
            si[label, Decimal(match["yield"])].append((Decimal(match["ee"]), heading))
    if not si:
        return counts
    checks = []
    for row in reactions:
        products = row.get("products") or []
        if len(products) != 1:
            continue
        label = str(products[0].get("label") or "").lower()
        fields = row.get("additional_info") or []
        outcomes = [field for field in fields if field.get("role") == "yield"]
        ees = [field for field in fields if field.get("role") == "ee"]
        if len(outcomes) != 1 or len(ees) != 1 or (current := _single_percentage(ees[0].get("text"))) is None:
            continue
        key = label, _single_percentage(outcomes[0].get("text"))
        if key in si and key[1] <= 100:
            checks.append((key, ees[0], current))
    if not checks:
        return counts

    image = _ocr_pairs_by_yield(read_scope_ocr(figure))
    missing = {key for key, _, _ in checks if key not in image}
    if missing:
        upscaled = _ocr_pairs_by_yield(read_scope_ocr(figure, upscale=True))
        for key in missing & upscaled.keys():
            image[key] = upscaled[key]
    for key, ee, current in checks:
        source, ocr = si[key], image.get(key)
        if not ocr or len({value for value, _ in source + ocr}) != 1:
            continue
        agreed, _ = source[0]
        if agreed > 100:
            continue
        ee["scope_confirmation"] = {"figure_quote": ocr[0][1], "si_sources": [quote for _, quote in source]}
        if key in missing:
            ee["scope_confirmation"]["ocr_scale"] = 1.5
        counts["confirmed"] += 1
        if current != agreed:
            ee["scope_ee_before_confirmation"] = ee["text"]
            ee["text"] = f"{agreed}%"
            counts["corrected"] += 1
    return counts


def _ocr_pairs_by_yield(readings):
    pairs = defaultdict(list)
    for label, values in readings.items():
        for measured, excess, quote in values:
            pairs[label, _single_percentage(measured)].append((_single_percentage(excess), quote))
    return pairs
