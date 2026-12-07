"""Localize printed outcome rows for a second image read."""

from collections import defaultdict
import csv
from io import BytesIO
import os
import re
import subprocess

from PIL import Image


_LABEL_TOKEN = re.compile(r"^([sS]?[1-9]\d{0,2}[a-zA-Z]{0,3})[:;]$")
_BARE_LABEL = re.compile(r"^([sS]?[1-9]\d{0,2}[a-zA-Z]{0,3})$")
_COMMA_LABEL = re.compile(r"^([sS]?[1-9]\d{0,2}[a-zA-Z]{0,3}),$")
_PERCENT = re.compile(r"\d\s*%")
_BARE_OUTCOME = re.compile(r"^(?:R\s*=\s*[A-Za-z0-9()\-]+,\s+)?\d{1,3}(?:\.\d+)?%\s+yield\b", re.I)
_COMMA_EE = re.compile(r"^\d{1,3}(?:\.\d+)?%,\s+\d{1,3}(?:\.\d+)?%\s+e\.?e\.?\b", re.I)
_CONFUSABLE = str.maketrans("lio", "110")


def _row_candidates(path, scale, *, include_bare=False):
    try:
        with Image.open(path) as image:
            original_size = image.size
            size = tuple(round(dimension * scale) for dimension in original_size)
            with BytesIO() as buffer:
                if scale != 1:
                    image.resize(size, Image.Resampling.LANCZOS).save(buffer, format="PNG")
                raw_view = buffer.getvalue() if scale != 1 else None
        result = subprocess.run(["tesseract", "stdin" if raw_view else str(path), "stdout", "--psm", "11", "tsv"],
                                input=raw_view, check=True, capture_output=True, timeout=20,
                                env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    except (OSError, subprocess.SubprocessError):
        return {}
    lines = defaultdict(list)
    for row in csv.DictReader(result.stdout.decode().splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] == "5" and row["text"].strip():
            lines[row["block_num"], row["par_num"], row["line_num"]].append(
                {"text": row["text"].strip(), **{key: int(row[key]) for key in ("left", "top", "width", "height")}})
    candidates = defaultdict(list)
    width, height = size
    for line in lines.values():
        words = sorted(line, key=lambda word: word["left"])
        labels = [(index, match[1].lower()) for index, word in enumerate(words)
                  if (match := _LABEL_TOKEN.fullmatch(word["text"]))]
        if include_bare:
            labels.extend((index, match[1].lower()) for index, word in enumerate(words[:-2])
                          if (match := _BARE_LABEL.fullmatch(word["text"]))
                          and _BARE_OUTCOME.match(" ".join(word["text"] for word in words[index + 1:index + 7])))
            labels.extend((index, match[1].lower()) for index, word in enumerate(words[:-2])
                          if (match := _COMMA_LABEL.fullmatch(word["text"]))
                          and _COMMA_EE.match(" ".join(word["text"] for word in words[index + 1:index + 5])))
            labels.sort()
        for offset, (start, label) in enumerate(labels):
            end = labels[offset + 1][0] if offset + 1 < len(labels) else len(words)
            number_words = words[start:end]
            quote = " ".join(word["text"] for word in number_words)
            if not _PERCENT.search(quote):
                continue
            left, top = min(word["left"] for word in number_words), min(word["top"] for word in number_words)
            right = max(word["left"] + word["width"] for word in number_words)
            bottom = max(word["top"] + word["height"] for word in number_words)
            margin = max(4, round((bottom - top) * .28))
            box = [max(0, left - margin), max(0, top - margin),
                   min(width, right + margin), min(height, bottom + margin)]
            source_box = [round(value * original_size[index % 2] / size[index % 2])
                          for index, value in enumerate(box)]
            candidates[label].append({"bbox": source_box, "ocr_label": label, "ocr_text": quote,
                                      "ocr_scale": scale})
    return candidates


def printed_field_regions(path, labels, *, scale=1, include_bare=False):
    """Suggest crop boxes for exact labels or unambiguous OCR lookalikes."""
    originals = defaultdict(list)
    for label in labels:
        originals[label.lower()].append(label)
    candidates = _row_candidates(path, scale, include_bare=include_bare)
    expected = {key for key, names in originals.items() if len(names) == 1}
    regions = {label: {**candidates[label][0], "label_match": "exact"}
               for label in expected if len(candidates.get(label, ())) == 1}
    unresolved = defaultdict(set)
    for label in expected - regions.keys():
        if label not in candidates:
            unresolved[label.translate(_CONFUSABLE)].add(label)
    nearby = defaultdict(list)
    for label, rows in candidates.items():
        if label in originals:
            continue
        matches = unresolved[label.translate(_CONFUSABLE)]
        if len(matches) == 1:
            target, = matches
            nearby[target].extend(rows)
    regions.update({label: {**rows[0], "label_match": "confusable"}
                    for label, rows in nearby.items() if len(rows) == 1})
    return {originals[label][0]: row for label, row in regions.items()}
