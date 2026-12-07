"""Read unambiguous yield cells from positioned PDF text."""

from copy import deepcopy
import re
from statistics import median
import unicodedata


_ROW = re.compile(r"([1-9][0-9]{0,2})([a-z](?:,[a-z])*)?", re.I)
_YIELD_HEADER = re.compile(r"yields?(?P<marker>[a-z])?")
_PRODUCT = re.compile(r"[1-9][0-9]{0,2}[a-z']{0,5}", re.I)
_PAREN_VALUE = re.compile(r"\((\d{1,3}(?:\.\d+)?%?)\)([a-z])?")
_PRINTED = re.compile(
    r"(?P<lower>[<>≤≥~≈]?\s*\d{1,3}(?:\.\d+)?)(?:\s*[-–−]\s*(?P<upper>\d{1,3}(?:\.\d+)?))?\s*%?"
)
_BLANK = {"-", "–", "—", "−", "n/a"}
_ABSTAIN = _BLANK | {"n.d.", "nd", "trace"}
_ALL_REACTIONS = re.compile(r"\b(?:All (?:the )?reactions were (?:performed|conducted|run) |"
                            r"Reaction conditions:\s*).+?\.(?!\d)", re.I)
_DURATION = re.compile(r"\b\d+(?:\.\d+)?\s*(?:h|hours?|min|minutes?|s|seconds?)\b", re.I)
_ATMOSPHERE = re.compile(r"\bunder (?:an? )?(?:air|argon|nitrogen|oxygen)(?: atmosphere)?\b", re.I)
_ADDITIVE_FORMULA = re.compile(r"\s*(?P<formula>[A-Z][A-Za-z0-9-]{1,11})(?:\s*\([^)]*\))?\s*$")
_NUMBERED_COLUMN = re.compile(r"(?P<label>[1-9]\d{0,2})(?P<note>[a-z])")
_ISOTOPE_NMR = re.compile(r"\b(?:1H|13C|19F|31P)\s+NMR\b", re.I)
_BRACKETED_YIELD = re.compile(r"yield\(\s*%\s*\)\[([a-z])\]", re.I)
_BRACKETED_ZE = re.compile(r"z/e\[([a-z])\]", re.I)
_ZE_NMR_FOOTNOTE = re.compile(r"^yields and z/e ratios were determined by (?P<method>(?:1H|19F) NMR)\b", re.I)
_RATIO = re.compile(r"[1-9]\d*(?:\.\d+)?:[1-9]\d*(?:\.\d+)?")
_ZE_ROLE = re.compile(r"\b([ez])\s*/\s*([ez])\b", re.I)
_PAIRED_HEADER = re.compile(r"(?P<role>yield|e\.?e\.?)(?:\(\s*%\s*\)(?P<marker>[a-z])?)?", re.I)
_PAIRED_UNIT = re.compile(r"\(\s*%\s*\)([a-z])?", re.I)
_PAIRED_STATUS = re.compile(r"(n\.r\.|n\.d\.|n\.a\.|trace)([a-z])?", re.I)
_PAIRED_VALUE = re.compile(r"([<>]?-?\d{1,3}(?:\.\d+)?)%?([a-z])?", re.I)
_PAIRED_ALTERNATIVES = re.compile(r"(\d{1,3}(?:\.\d+)?)%?\((-?\d{1,3}(?:\.\d+)?)%?\)([a-z])?", re.I)
_PAIRED_OPTIMIZATION = re.compile(
    r"\b(?:optimization|screening|evaluation of (?:chiral )?ligands?|palladium catalyst and base)\b", re.I
)
_HPLC_AREA_YIELD = re.compile(r"^Yield\s+(?:was|is)\s+determined\s+by\s+HPLC\s+area\s*%\.$", re.I)
_CHIRAL_HPLC_EE = re.compile(r"^e\.?e\.?\s+(?:was|is)\s+determined\s+by\s+chiral\s+HPLC\.$", re.I)
_FLOW_OPTIMIZATION_HEADING = re.compile(r"^Optimization of [\w\s-]+ in flow$", re.I)
_ISOMER_GRID_HEADER = re.compile(r"^Entry Isomer R1 R2 Conversion \(%\) Product Yield \(%\) e\.r\.$", re.I)
_ISOMER_GRID_ROW = re.compile(
    r"(?P<number>[1-9]\d?)\s*(?P<markers>[a-z](?:,[a-z])*)?\s+\([EZ]\)\s+\S+\s+\S+"
    r"\s+\d{1,3}\s+(?:[1-9]\d*[a-z]|[-–—])\s+(?:\d{1,3}|ND|[-–—])\s+(?:>?\d{1,2}(?:\.\d+)?:\d{1,2}(?:\.\d+)?|[-–—])"
)
_TEMPERATURE = r"[+−-]?\d+(?:\.\d+)?\s*°\s*[CF]"
_PAIRED_ALTERNATE = re.compile(
    rf"Conducted at\s+(?P<temperature>{_TEMPERATURE})\s*,\s*(?P<time>{_DURATION.pattern})\s*\.", re.I
)
_PAIRED_PRIMARY_TEMPERATURE = re.compile(rf"(?:{_TEMPERATURE}|r\.?\s*t\.?|room temperature)", re.I)
_LAYOUT_CELL = re.compile(r"\S+(?: \S+)*")
_LAYOUT_YIELD = re.compile(r"yields?\s*(?:\(\s*%\s*\)|\[\s*%\s*\])(?:[a-z]|\[[a-z]\])?", re.I)
_LAYOUT_CAPTION = re.compile(r"(?:Table|Scheme|Figure)\s+(?:S)?\d+[a-z]?\s*[.\u00b7:]\s*\S", re.I)
_SI_OPTIMIZATION_TITLE = re.compile(r"Table\s+S(\d+)\s*[.:]\s*Reaction Optimi[sz]ation\b", re.I)


def _mid(word):
    return (word["x0"] + word["x1"]) / 2


def _entry(word):
    return _ROW.fullmatch(unicodedata.normalize("NFKC", word["text"]).strip())


def _header(word):
    return word["text"].casefold().strip("()[]:.")


def _product_label(value):
    return unicodedata.normalize("NFKC", str(value or "")).strip().casefold().replace("′", "'").replace("’", "'")


def _yield_columns(words, outcomes):
    columns = []
    for i, outcome in enumerate(outcomes):
        limit = outcomes[i + 1]["x0"] if i + 1 < len(outcomes) else float("inf")
        following = sorted((word for word in words if outcome["x1"] <= word["x0"] < limit
                            and abs(word["bottom"] - outcome["bottom"]) <= 4), key=lambda word: word["x0"])
        if following and _header(following[0]) == "of":
            following.pop(0)
        if not following or not _PRODUCT.fullmatch(_product_label(following[0]["text"])):
            return []
        label = following[0]
        unit = next((word for word in words if "%" in word["text"] and abs(word["top"] - outcome["top"]) <= 13
                     and outcome["x0"] <= word["x0"] < min(limit, label["x1"] + 8)), None)
        if unit is None:
            return []
        same_line = abs(unit["top"] - outcome["top"]) <= 3
        center = (outcome["x0"] + unit["x1"]) / 2 if same_line else _mid(unit)
        columns.append({"center": center, "bottom": max(outcome["bottom"], unit["bottom"]),
                        "label": label["text"]})
    if len({_product_label(col["label"]) for col in columns}) != len(columns):
        return []
    return columns


def _product_series_column(words, outcome):
    following = sorted((word for word in words if outcome["x1"] <= word["x0"] < outcome["x1"] + 45
                        and abs(word["bottom"] - outcome["bottom"]) <= 3), key=lambda word: word["x0"])
    if (len(following) < 3 or _header(following[0]) != "of"
            or not re.fullmatch(r"[1-9][0-9]{0,2}", following[1]["text"]) or "%" not in following[2]["text"]):
        return None
    unit = following[2]
    family = following[1]["text"]
    body = [word for word in words if word["top"] >= unit["bottom"] and outcome["x0"] <= _mid(word) <= unit["x1"]]
    measures = [word for word in body if _PAREN_VALUE.fullmatch(word["text"])]
    if not any(_series_cell([label, value], family) for label in body for value in measures
               if abs(label["top"] - value["top"]) <= 3 and 0 <= value["x0"] - label["x1"] <= 8):
        return None
    return {"center": (outcome["x0"] + unit["x1"]) / 2, "bottom": max(outcome["bottom"], unit["bottom"]),
            "width": (unit["x1"] - outcome["x0"]) / 2, "product_series": family}


def _separate_product_column(words, entry, outcome):
    """Recognize a product heading followed by a distinct percent-yield column."""
    row = [word for word in words if abs(word["bottom"] - outcome["bottom"]) <= 3]
    products = [word for word in row if _header(word) == "product" and entry["x1"] < word["x0"] < outcome["x0"]]
    units = [word for word in row if word["text"] in {"%", "(%)", "[%]"}
             and outcome["x1"] <= word["x0"] <= outcome["x0"] + 52]
    if len(products) != 1 or len(units) != 1:
        return None
    product, = products
    unit, = units
    center = (outcome["x0"] + unit["x1"]) / 2
    width = min((unit["x1"] - outcome["x0"]) / 2, (center - _mid(product)) * .4)
    product_width = min(max(8, (product["x1"] - product["x0"]) * .55), (center - _mid(product)) * .4)
    return {"center": center, "bottom": max(outcome["bottom"], product["bottom"], unit["bottom"]),
            "width": width, "product_column": {"center": _mid(product), "width": product_width}}


def _series_cell(words, series):
    if len(words) != 2:
        return None
    label, yield_word = sorted(words, key=lambda w: w["x0"])
    printed = _product_label(label["text"])
    if not re.fullmatch(rf"{re.escape(series)}[a-z][a-z']*", printed) or not _PRODUCT.fullmatch(printed):
        return None
    match = _PAREN_VALUE.fullmatch(yield_word["text"])
    if match is None or not 0 <= yield_word["x0"] - label["x1"] <= 8:
        return None
    reading = _cell_value([{**yield_word, "text": match[1] + (match[2] or "")}])
    if reading is None:
        return None
    return (f'{label["text"]} {yield_word["text"]}', reading[1], reading[2]), label["text"]


def _printed_entry(row, words):
    label = row["text"]
    if not label.isdecimal():
        return label
    height = row["bottom"] - row["top"]
    markers = [word["text"] for word in words
               if row["x1"] - .1 <= word["x0"] <= row["x1"] + height * .45
               and abs(word["top"] - row["top"]) <= height * .45
               and word["bottom"] - word["top"] < height * .8
                   and re.fullmatch(r"[a-z](?:,[a-z])*", word["text"])]
    return label + markers[0] if len(markers) == 1 else label


def _cell_value(words):
    raw = " ".join(word["text"] for word in sorted(words, key=lambda word: word["x0"]))
    return _printed_yield(raw)


def _printed_yield(raw):
    if raw.casefold() in _ABSTAIN:
        return raw, None, None
    if raw.casefold() == "traces":
        return raw, "trace", None
    marker = re.search(r"[a-z]$", raw)
    value = raw[:marker.start()].rstrip() if marker else raw
    if marker and value.casefold() in ((_ABSTAIN - _BLANK) | {"traces"}):
        return raw, "trace" if value.casefold() == "traces" else value, marker[0]
    match = _PRINTED.fullmatch(value)
    if not match:
        return None
    lo = float(match["lower"].lstrip("<>≤≥~≈ "))
    hi = float(match["upper"]) if match["upper"] else lo
    if not 0 <= lo <= hi <= 100:
        return None
    return raw, value if value.endswith("%") else value + "%", marker[0] if marker else None


def _layout_cells(line):
    return [(match.start(), match.end(), match[0]) for match in _LAYOUT_CELL.finditer(line.rstrip())]


def _assign_layout_cells(row, bounds):
    fields = [None] * len(bounds)
    for start, end, text in row:
        choices = [index for index, (left, right) in enumerate(bounds) if left <= start and end <= right]
        if len(choices) != 1 or fields[choices[0]] is not None:
            return None
        fields[choices[0]] = text
    return fields


def _numbered_layout_rows(lines, header):
    body = []
    for line in lines:
        cells = _layout_cells(line)
        if not cells or not (entry := _ROW.fullmatch(unicodedata.normalize("NFKC", cells[0][2]))):
            break
        if int(entry[1]) != len(body) + 1 or len(cells) < 2 or len(cells) > len(header):
            return None
        body.append(cells)
    complete = [row for row in body if len(row) == len(header)]
    if len(complete) < 2:
        return None
    bounds = [(min(start for start, _, _ in column), max(end for _, end, _ in column))
              for column in zip(*complete, strict=True)]
    if any(right > next_left for (_, right), (next_left, _) in zip(bounds, bounds[1:])):
        return None
    borders = [(right + next_left) / 2 for (_, right), (next_left, _) in zip(bounds, bounds[1:])]
    bounds = list(zip([0, *borders], [*borders, float("inf")], strict=True))
    rows = []
    for row in body:
        fields = _assign_layout_cells(row, bounds)
        if not fields or not fields[0] or not fields[-1] or not (yield_cell := _printed_yield(fields[-1])):
            return None
        rows.append({"entry": unicodedata.normalize("NFKC", fields[0]), "cells": fields[1:-1],
                     "yield": yield_cell[0], "footnote_marker": yield_cell[2],
                     "quote": " ".join(text for _, _, text in row)})
    return rows


def numbered_yield_layout_regions(text):
    """Locate positioned, single-yield grids for review without interpreting their chemistry."""
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    regions = []
    for offset, line in enumerate(lines):
        header = _layout_cells(line)
        if (len(header) < 3 or header[0][2].casefold() != "entry"
                or not _LAYOUT_YIELD.fullmatch(unicodedata.normalize("NFKC", header[-1][2]))):
            continue
        end = next((index for index in range(offset + 1, len(lines)) if _LAYOUT_CAPTION.match(lines[index].lstrip())),
                   len(lines))
        table = lines[offset + 1:end]
        rows = _numbered_layout_rows(table, header)
        if not rows:
            continue
        footer = table[len(rows):]
        if any(_ROW.fullmatch(unicodedata.normalize("NFKC", cells[0][2]))
               for text in footer if (cells := _layout_cells(text))):
            continue
        regions.append({"header": line.strip(), "columns": [text for _, _, text in header[1:-1]], "rows": rows,
                        "footer": [item.strip() for item in footer],
                        "following_caption": lines[end].strip() if end < len(lines) else None})
    return regions


def _paired_measurement(words, role):
    printed = " ".join(word["text"] for word in words)
    normalized = "".join(word["text"] for word in words).replace("−", "-").casefold()
    marker = None
    if normalized in _BLANK:
        values = []
    elif status := _PAIRED_STATUS.fullmatch(normalized):
        values = [status[1]]
        marker = status[2]
    else:
        if alternative := _PAIRED_ALTERNATIVES.fullmatch(normalized):
            first, second, marker = alternative.groups()
            values = [first + "%", second + "%"]
        elif value := _PAIRED_VALUE.fullmatch(normalized):
            values = [value[1] + "%"]
            marker = value[2]
        else:
            return None
        minimum = -100 if role == "ee" else 0
        if any(not minimum <= float(value.strip("<>%")) <= 100 for value in values):
            return None
    cell = {"printed": printed, "values": values,
            "bbox": [min(w["x0"] for w in words), min(w["top"] for w in words),
                     max(w["x1"] for w in words), max(w["bottom"] for w in words)]}
    if marker:
        cell["footnote_marker"] = marker
    return cell


def read_native_yield_ee(crop):
    """Read a single pair of adjacent yield and ee columns for an optimization table."""
    words = crop.extract_words()
    entries = [word for word in words if _header(word) == "entry"]
    if len(entries) != 1:
        return None
    entry = entries[0]
    aligned = sorted((word for word in words if abs(word["bottom"] - entry["bottom"]) <= 10
                      and _mid(word) > _mid(entry)), key=_mid)
    headers = []
    for index, word in enumerate(aligned):
        if match := _PAIRED_HEADER.fullmatch(word["text"]):
            role = "yield" if match["role"].casefold() == "yield" else "ee"
            tail = index
            marker = match["marker"]
            if word["text"].casefold() == match["role"].casefold() and index + 1 < len(aligned):
                following = aligned[index + 1]
                if (0 <= following["x0"] - word["x1"] <= 6
                        and abs(following["bottom"] - word["bottom"]) <= 3
                        and (unit := _PAIRED_UNIT.fullmatch(following["text"]))):
                    tail = index + 1
                    marker = unit[1]
            headers.append((role, word, marker, index, tail))
    if [header[0] for header in headers] != ["yield", "ee"]:
        return None
    (_, yield_header, yield_note, yield_index, yield_tail), (_, ee_header, ee_note, ee_index, _) = headers
    separation = _mid(ee_header) - _mid(yield_header)
    if separation < 25 or yield_index == 0 or yield_tail + 1 != ee_index:
        return None
    boundaries = ((_mid(aligned[yield_index-1]) + _mid(yield_header)) / 2,
                  (_mid(yield_header) + _mid(ee_header)) / 2, _mid(ee_header) + separation / 2)
    rows = [word for word in words if word["top"] > entry["bottom"] and abs(_mid(word) - _mid(entry)) <= 9
            and _entry(word)]
    numbers = [int(_entry(word)[1]) for word in rows]
    if len(rows) < 3 or numbers != list(range(1, len(rows) + 1)):
        return None
    gaps = [b["bottom"] - a["bottom"] for a, b in zip(rows, rows[1:])]
    if min(gaps) < 5 or max(gaps) > 1.6 * median(gaps):
        return None
    measurements = []
    for row in rows:
        line = [word for word in words if abs(word["bottom"] - row["bottom"]) <= 3]
        record = {"entry": _printed_entry(row, words)}
        for role, left, right in zip(("yield", "ee"), boundaries[:-1], boundaries[1:], strict=True):
            tokens = sorted((word for word in line if left < _mid(word) < right), key=_mid)
            if not tokens or (cell := _paired_measurement(tokens, role)) is None:
                return None
            record[role] = cell
        measurements.append(record)
    return {"header_footnotes": {"yield": yield_note, "ee": ee_note}, "rows": measurements}


def _spanning_rules(edges, left, right):
    segments = {}
    for edge in edges:
        if edge.get("orientation") == "h":
            segments.setdefault(edge["top"], []).append((edge["x0"], edge["x1"]))
    rules = []
    for top, spans in segments.items():
        ordered = sorted(spans)
        start, end = ordered[0]
        for x0, x1 in ordered[1:]:
            if x0 > end + 1:
                if start <= left and end >= right:
                    break
                start = x0
            end = max(end, x1)
        if start <= left and end >= right:
            rules.append(top)
    return sorted(rules)


def _dual_cell(words):
    if len(words) != 2:
        return None
    first, second = sorted(words, key=lambda w: w["x0"])
    parenthetical = _PAREN_VALUE.fullmatch(second["text"])
    primary = _cell_value([first])
    if not parenthetical or not parenthetical[2] or primary is None or not (primary[1] or "").endswith("%"):
        return None
    isolated = _cell_value([{**second, "text": "".join(parenthetical.groups())}])
    if isolated is None:
        return None
    return [([first], primary, False), ([second], (second["text"], isolated[1], isolated[2]), True)]


def read_native_yield_column(words, edges, *, header_marker=None):
    """Read uniquely addressable yield columns with consecutive printed entries."""
    entries = [word for word in words if _header(word) == "entry"]
    yields = [(word, match["marker"]) for word in words if (match := _YIELD_HEADER.fullmatch(_header(word)))]
    headers = [(entry, outcome, marker) for entry in entries for outcome, marker in yields
               if abs(entry["top"] - outcome["top"]) <= 16 and _mid(outcome) - _mid(entry) >= 28]
    if not headers or any(entry is not headers[0][0] or marker and marker != header_marker
                          for entry, _, marker in headers):
        return None
    entry, outcome, _ = headers[0]
    if len(headers) == 1:
        series = _product_series_column(words, outcome)
        separate = _separate_product_column(words, entry, outcome)
        columns = [series or separate or {"center": _mid(outcome), "bottom": outcome["bottom"],
                                          "width": max(14, outcome["x1"] - outcome["x0"])}]
    else:
        columns = _yield_columns(words, sorted((outcome for _, outcome, _ in headers), key=_mid))
        if not columns or any(b["center"] - a["center"] < 22 for a, b in zip(columns, columns[1:])):
            return None
        for column in columns:
            column["width"] = min(14, min(abs(other["center"] - column["center"])
                                          for other in columns if other is not column) * .36)
    return _read_yield_grid(words, edges, entry, columns, header_marker=header_marker)


def _read_yields_before_procedure_footer(crop, words):
    """Read a table whose outer rule encloses a superscripted procedure note."""
    if not any(word["text"] in {"aReactions", "Reactions"} for word in words):
        return None
    sized = crop.extract_words(x_tolerance=1.5, extra_attrs=["size"])
    starts = []
    for marker in sized:
        if marker["text"] != "a" or marker["x0"] > crop.bbox[0] + 20:
            continue
        line = sorted(
            (word for word in sized
             if 0 < word["top"] - marker["top"] <= 4 and word["x0"] >= marker["x1"] - .5
             and marker["size"] <= .75 * word["size"]),
            key=lambda word: word["x0"],
        )
        if (len(line) >= 4 and line[0]["x0"] - marker["x1"] <= 2
                and " ".join(word["text"] for word in line[:4]) == "Reactions were carried out"):
            starts.append(marker["top"])
    if len(starts) != 1:
        return None
    footer = starts[0]
    cells = read_native_yield_column([word for word in words if word["bottom"] <= footer], crop.edges)
    if not cells or len({cell["entry"] for cell in cells}) != len(cells):
        return None
    spacing = median(second["bbox"][1] - first["bbox"][1] for first, second in zip(cells, cells[1:]))
    if footer - cells[-1]["bbox"][3] > spacing:
        return None
    return cells


def _read_yield_grid(words, edges, entry, columns, *, header_marker=None, no_reaction_marker=None):
    last_header = max(entry["bottom"], *(column["bottom"] for column in columns))
    first_center = _mid(entry) if len(columns) == 1 else columns[0]["center"]
    rules = _spanning_rules(edges, first_center, columns[-1]["center"])
    start = next((y for y in rules if last_header <= y <= last_header + 24), None)
    if start is None:
        return None
    # A decorative double rule is still the same boundary.
    end = next((y for y in rules if y > start + 7), float("inf"))
    distance = max(5, (entry["x1"] - entry["x0"]) * .55)
    rows = sorted((word for word in words if start <= word["top"] < end and (label := _entry(word))
                   and (abs(_mid(word) - _mid(entry)) <= distance
                        or (label[2] and abs(word["x0"] - entry["x0"]) <= distance))),
                  key=lambda word: word["top"])
    numbers = [int(_entry(row)[1]) for row in rows]
    minimum_rows = 2 if len(columns) > 1 and end != float("inf") else 3
    if len(rows) < minimum_rows or numbers != list(range(1, len(rows) + 1)):
        return None
    gaps = [b["top"] - a["top"] for a, b in zip(rows, rows[1:])]
    typical = median(gaps)
    if typical < 5 or max(gaps) > typical * 2.8:
        return None
    physical = []
    for index, row in enumerate(rows):
        y = row["top"]
        lower = start if not index else (rows[index - 1]["top"] + y) / 2
        upper = min(end, y + typical / 2) if index == len(rows) - 1 else (y + rows[index + 1]["top"]) / 2
        for column in columns:
            line = [word for word in words if lower <= word["top"] < upper]
            cell = [word for word in line if abs(_mid(word) - column["center"]) <= column["width"]]
            if not cell:
                return None
            product_label = column.get("label")
            label_box = None
            if separate := column.get("product_column"):
                labels = [word for word in line if abs(_mid(word) - separate["center"]) <= separate["width"]]
                if (len(labels) != 1 or not _PRODUCT.fullmatch(_product_label(labels[0]["text"]))
                        or labels[0]["text"].isdecimal()):
                    return None
                product_label = labels[0]["text"]
                label_box = [labels[0][key] for key in ("x0", "top", "x1", "bottom")]
            if family := column.get("product_series"):
                if not (parsed := _series_cell(cell, family)):
                    return None
                reading, product_label = parsed
            else:
                if len(cell) == 1 and _ROW.fullmatch(cell[0]["text"]) and any(
                        0 <= word["x0"] - cell[0]["x1"] <= 8 and _PAREN_VALUE.fullmatch(word["text"])
                        for word in line):
                    return None
                if no_reaction_marker and len(cell) == 1 and cell[0]["text"].casefold() == no_reaction_marker:
                    reading = (cell[0]["text"], None, None)
                else:
                    reading = _cell_value(cell)
            readings = [(cell, reading, False)] if reading else None
            if readings is None and header_marker and len(columns) == 1:
                readings = _dual_cell(cell)
            if readings is None:
                return None
            for measured, (printed, value, marker), parenthetical in readings:
                claim = {"entry": _printed_entry(row, words), "printed": printed, "yield": value,
                         "bbox": [min(word["x0"] for word in measured), min(word["top"] for word in measured),
                                  max(word["x1"] for word in measured), max(word["bottom"] for word in measured)]}
                if product_label:
                    claim["product_label"] = product_label
                if label_box:
                    claim["product_label_bbox"] = label_box
                if evidence := column.get("measurement_basis"):
                    claim["printed_column_evidence"] = evidence
                if marker:
                    claim["footnote_marker"] = marker
                if parenthetical:
                    claim["parenthetical"] = True
                physical.append(claim)
    return physical


def _nmr_basis(text):
    matches = {" ".join(match[0].upper().split()) for match in _ISOTOPE_NMR.finditer(
        unicodedata.normalize("NFKC", str(text or ""))
    )}
    return next(iter(matches)) if len(matches) == 1 else None


def read_numbered_nmr_yields(crop, words):
    """Read printed product numbers when distinct isotope NMR footnotes identify the columns."""
    entries = [word for word in words if _header(word) == "entry"]
    if len(entries) != 1:
        return None
    entry, = entries
    units = sorted((word for word in words if word["text"] == "(%)" and abs(word["top"] - entry["top"]) <= 2
                    and _mid(word) > _mid(entry)), key=_mid)
    if len(units) < 2 or any(_mid(right) - _mid(left) < 22 for left, right in zip(units, units[1:])):
        return None
    text = " ".join(crop.extract_text(x_tolerance=1).split())
    columns = []
    for unit in units:
        candidates = [(word, match) for word in words if 0 <= unit["top"] - word["bottom"] <= 6
                      and abs(_mid(word) - _mid(unit)) <= 5 and (match := _NUMBERED_COLUMN.fullmatch(word["text"]))]
        if len(candidates) != 1:
            return None
        (word, match), = candidates
        notes = re.findall(rf"(?<![a-z]){match['note']}\s*Yields? (?:was|were) determined"
                           rf"(?: after workup)? by {_ISOTOPE_NMR.pattern}", text, re.I)
        if len(notes) != 1:
            return None
        column = {"center": _mid(unit), "bottom": unit["bottom"], "width": 8, "label": match["label"],
                  "measurement_basis": {"method": _nmr_basis(notes[0]), "quote": notes[0],
                                        "header_bbox": [word[key] for key in ("x0", "top", "x1", "bottom")]}}
        columns.append(column)
    if (len({column["label"] for column in columns}) != len(columns)
            or len({column["measurement_basis"]["method"] for column in columns}) != len(columns)):
        return None
    return _read_yield_grid(words, crop.edges, entry, columns)


def _join_words(words):
    text = ""
    previous = None
    for word in words:
        if previous is not None and (previous["line"] != word["line"] or word["x0"] - previous["x1"] > 1.4):
            text += " "
        text += word["text"]
        previous = word
    return text.strip()


def _is_superscript_header(merged, sized_words, stems, marker):
    stem = next((w for w in sized_words if _header(w) in stems and abs(w["x0"] - merged["x0"]) < 1
                 and abs(w["bottom"] - merged["bottom"]) < 1), None)
    return stem is not None and any(w["text"] == marker and w["size"] < stem["size"] * .8
                                    and abs(w["x0"] - stem["x1"]) < 2 and abs(w["x1"] - merged["x1"]) < 1
                                    and w["top"] < stem["top"] for w in sized_words)


def _marked_yield_header(words, sized_words):
    proven = [match["marker"] for word in words
              if (match := _YIELD_HEADER.fullmatch(_header(word))) and match["marker"]
              and _is_superscript_header(word, sized_words, ("yield", "yields"), match["marker"])]
    return proven[0] if len(proven) == 1 else None


def _bind_separate_product_yield_basis(crop, words, cells):
    if not all(cell.get("product_label_bbox") for cell in cells):
        return
    first_top = min(cell["bbox"][1] for cell in cells)
    entries = [word for word in words if _header(word) == "entry" and word["top"] < first_top]
    if len(entries) != 1:
        return
    entry, = entries
    outcomes = [word for word in words if _header(word) == "yield"
                and abs(word["bottom"] - entry["bottom"]) <= 3 and word["x0"] > entry["x1"]]
    if len(outcomes) != 1:
        return
    outcome, = outcomes
    references = [
        (word, match) for word in words
        if outcome["x1"] < word["x0"] < outcome["x0"] + 52 and abs(word["bottom"] - outcome["bottom"]) <= 3
        and (match := _NUMBERED_COLUMN.fullmatch(word["text"]))
    ]
    if len(references) != 1:
        return
    ref, match = references[0]
    sized = crop.extract_words(x_tolerance=1.5, extra_attrs=["size"])
    marker = match["note"]
    if not _is_superscript_header(ref, sized, (match["label"],), marker):
        return
    notes = _marked_crop_footer(sized, max(cell["bbox"][3] for cell in cells))
    note = notes.get(marker)
    if note is None or not re.fullmatch(r"Isolated yields?\.", note["text"], re.I):
        return
    for cell in cells:
        cell.update(basis="isolated", basis_evidence=note["text"], footnote_evidence=note["text"],
                    footnote_marker=marker)


def _read_grouped_hplc_columns(crop, words):
    """Require labeled subcolumns and an explicit, physically located HPLC/NR footnote."""
    entries = [(word, _header(word)[-1]) for word in words if re.fullmatch(r"entry[a-z]", _header(word))]
    if len(entries) != 1:
        return None
    (entry, marker), = entries
    headings = [(heading, unit) for heading in words if _header(heading) == "yields"
                for unit in words if unit["text"] == "(%)"
                and 8 <= entry["bottom"] - heading["bottom"] <= 18
                and heading["x0"] > entry["x1"] and 0 <= unit["x0"] - heading["x1"] <= 6
                and abs(unit["top"] - heading["top"]) <= 2]
    if len(headings) != 1:
        return None
    (heading, unit), = headings
    labels = sorted((word for word in words if abs(word["bottom"] - entry["bottom"]) <= 2
                     and word["x0"] >= heading["x0"] - 12
                     and _PRODUCT.fullmatch(_product_label(word["text"]))), key=_mid)
    centers = [_mid(label) for label in labels]
    if (len(labels) < 2 or len({_product_label(label["text"]) for label in labels}) != len(labels)
            or any(right - left < 22 for left, right in zip(centers, centers[1:]))
            or abs((centers[0] + centers[-1]) - (heading["x0"] + unit["x1"])) > 10):
        return None
    sized = crop.extract_words(x_tolerance=1.5, extra_attrs=["size"])
    if not _is_superscript_header(entry, sized, ("entry",), marker):
        return None
    notes = [word for word in sized if word["text"] == marker and word["top"] > entry["bottom"] + 20
             and abs(word["x0"] - entry["x0"]) <= 12
             and any(_header(next_word) == "reaction" and -.5 <= next_word["x0"] - word["x1"] <= 4
                     and 0 < next_word["top"] - word["top"] <= 4 and word["size"] < next_word["size"] * .8
                     for next_word in sized)]
    if len(notes) != 1:
        return None
    end = notes[0]["top"]
    footer = crop.crop((crop.bbox[0], end, crop.bbox[2], crop.bbox[3]))
    text = " ".join(footer.extract_text(x_tolerance=1).split())
    methods = re.findall(r"\bYields were (?:determined|determinated) by HPLC\.\s+NR:\s*no reaction\.", text, re.I)
    if len(methods) != 1:
        return None
    columns = [{"center": _mid(label), "bottom": label["bottom"], "width": 9, "label": label["text"]}
               for label in labels]
    cells = _read_yield_grid([word for word in words if word["bottom"] < end], crop.edges, entry, columns,
                             no_reaction_marker="nr")
    if not cells or end - max(cell["bbox"][3] for cell in cells) > 20:
        return None
    for cell in cells:
        cell.update(basis="HPLC", basis_evidence={"source_id": f"fn_{marker}", "quote": methods[0]})
    return cells


def _marked_crop_footer(words, after):
    from pdfplumber.utils import cluster_objects

    footer = [word for word in words if word["top"] > after]
    if not footer:
        return {}
    body_size = median(word["size"] for word in footer)
    block = []
    for index, line in enumerate(cluster_objects(footer, lambda w: (w["top"] + w["bottom"]) / 2, 4)):
        block.extend({**word, "line": index} for word in sorted(line, key=lambda w: w["x0"]))
    markers = [(i, word["text"]) for i, word in enumerate(block) if re.fullmatch(r"[a-z]", word["text"])
               and word["size"] <= body_size * .75
               and (i == 0 or block[i - 1]["text"].endswith("."))]
    found = [marker for _, marker in markers]
    if not markers or markers[0][0] != 0 or found != sorted(set(found)):
        return {}
    notes = {}
    for (start, marker), (end, _) in zip(markers, [*markers[1:], (len(block), None)], strict=True):
        if not (text := _join_words(block[start + 1:end])).endswith("."):
            return {}
        notes[marker] = {"marker": marker, "id": f"fn_{marker}", "text": text, "source": "native_pdf_table_footer"}
    return notes


def _paired_flow_hplc_footer(page, crop, paired, after):
    """Verify printed parenthesized legends and the enclosing optimization heading."""
    markers = paired["header_footnotes"]
    footer = [line for line in crop.extract_text_lines(return_chars=False) if line["top"] > after]
    if len(footer) != 2:
        return None
    matches = [re.fullmatch(r"([a-z])\)\s+(.+)", line["text"].strip()) for line in footer]
    if (not all(matches) or [match[1] for match in matches] != [markers["yield"], markers["ee"]]
            or markers["yield"] == markers["ee"] or not _HPLC_AREA_YIELD.fullmatch(matches[0][2])
            or not _CHIRAL_HPLC_EE.fullmatch(matches[1][2])):
        return None
    top = crop.bbox[1]
    if top < 25:
        return None
    above = page.crop((0, max(0, top - 145), page.width, top))
    headings = [line for line in above.extract_text_lines(return_chars=False)
                if _FLOW_OPTIMIZATION_HEADING.fullmatch(line["text"].strip())]
    if len(headings) != 1:
        return None
    heading, = headings
    notes = {match[1]: {"marker": match[1], "id": f"fn_{match[1]}", "text": match[2],
                        "source": "native_pdf_table_footer"} for match in matches}
    return notes, {"quote": heading["text"], "bbox": [heading[key] for key in ("x0", "top", "x1", "bottom")]}


def _printed_isomer_grid_entries(crop):
    lines = crop.extract_text_lines(return_chars=False)
    headers = [index for index, line in enumerate(lines) if _ISOMER_GRID_HEADER.fullmatch(line["text"])]
    if len(headers) != 1:
        return []
    start = headers[0] + 1
    rows = []
    required_markers = set()
    for line in lines[start:]:
        row = _ISOMER_GRID_ROW.fullmatch(line["text"])
        if not row:
            break
        if int(row["number"]) != len(rows) + 1:
            return []
        markers = row["markers"] or ""
        required_markers.update(markers.split(",") if markers else ())
        rows.append({"entry": row["number"] + markers, "quote": line["text"],
                     "bbox": [line[key] for key in ("x0", "top", "x1", "bottom")]})
    footer = " ".join(line["text"] for line in lines[start + len(rows):])
    footer_markers = re.findall(r"(?:^|\s)([a-z])(?=\d|The\b)", footer)
    if (len(rows) < 3 or not footer.startswith(("The reactions were performed", "Conversions were determined"))
            or not required_markers or sorted(footer_markers) != sorted(required_markers)
            or "Conversions were determined by 1H NMR analysis." not in footer
            or "The yields refer to isolated material" not in footer):
        return []
    return rows


def annotate_printed_isomer_grid_entries(result, entries):
    """Restore source row markers only when the reader matched the whole table."""
    if not entries or result.get("targeted_role") != "optimization" or result.get("status") != "ok":
        return False
    source_entries = {_entry({"text": entry["entry"]})[1]: entry for entry in entries}
    matches = {}
    for row in result["output"]["reactions"]:
        label = _entry({"text": str(row.get("printed_entry") or row.get("entry") or "")})
        if not label or label[1] not in source_entries or label[1] in matches:
            return False
        source = source_entries[label[1]]
        if label[2] and label[0].lower() != source["entry"].lower():
            return False
        matches[label[1]] = row, source
    if matches.keys() != source_entries.keys():
        return False
    for row, source in matches.values():
        row["printed_entry"] = source["entry"]
        row["printed_entry_evidence"] = {key: source[key] for key in ("quote", "bbox")}
    return True


def _read_bracketed_nmr_ze(crop, words):
    """Read a geometrically aligned yield/Z:E grid with a shared printed method."""
    headers = [(word, match[1]) for word in words if (match := _BRACKETED_YIELD.fullmatch(word["text"]))]
    ratios = [(word, match[1]) for word in words if (match := _BRACKETED_ZE.fullmatch(word["text"]))]
    if len(headers) != 1 or len(ratios) != 1:
        return None
    (header, marker), = headers
    (ratio, ratio_marker), = ratios
    if marker != ratio_marker or abs(header["bottom"] - ratio["bottom"]) > 3 or ratio["x0"] - header["x1"] < 18:
        return None
    yield_words = [{**word, "text": "yield" + marker} if word is header else word for word in words]
    cells = read_native_yield_column(yield_words, crop.edges, header_marker=marker)
    if not cells:
        return None
    after = max(cell["bbox"][3] for cell in cells)
    following_caption = next(
        (line["top"] for line in crop.extract_text_lines(return_chars=False)
         if line["top"] > after and re.match(r"^(?:Supplementary\s+)?Table\s+S?\d+\b", line["text"], re.I)),
        crop.bbox[3],
    )
    sized = crop.extract_words(x_tolerance=1.5, extra_attrs=["size"])
    notes = _marked_crop_footer([word for word in sized if word["bottom"] < following_caption], after)
    note = notes.get(marker)
    if not note or not (method := _ZE_NMR_FOOTNOTE.match(note["text"])):
        return None
    basis = {"source_id": note["id"], "quote": note["text"]}
    for cell in cells:
        if not re.fullmatch(r"\d{1,3}(?:\.\d+)?%", cell["yield"] or "") or cell.get("footnote_marker"):
            return None
        ratio_words = [word for word in words if abs(word["bottom"] - cell["bbox"][3]) <= 3
                       and abs(_mid(word) - _mid(ratio)) <= 12]
        zero = float(cell["yield"].rstrip("%")) == 0
        if zero:
            if ratio_words:
                return None
            value = None
        else:
            if len(ratio_words) != 1 or not _RATIO.fullmatch(ratio_words[0]["text"]):
                return None
            word = ratio_words[0]
            value = {"text": word["text"], "bbox": [word[key] for key in ("x0", "top", "x1", "bottom")]}
        cell.update(basis=method["method"], basis_evidence=basis, z_to_e=value)
    return cells, list(notes.values())


def _read_dual_basis_column(crop, words):
    sized_words = crop.extract_words(x_tolerance=1.5, extra_attrs=["size"])
    default_marker = _marked_yield_header(words, sized_words)
    if not default_marker or not (cells := read_native_yield_column(words, crop.edges, header_marker=default_marker)):
        return None
    if not any(cell.get("parenthetical") for cell in cells):
        return None
    notes = _marked_crop_footer(sized_words, max(cell["bbox"][3] for cell in cells))
    default = notes.get(default_marker)
    if not default or not re.match(r"^yields? (?:were|was|are|is) (?:determined|measured) by (?:1H )?NMR\b", default["text"], re.I):
        return None
    for cell in cells:
        marker = cell.get("footnote_marker")
        if marker and marker not in notes:
            return None
        if marker:
            cell["footnote_evidence"] = {"source_id": notes[marker]["id"], "quote": notes[marker]["text"]}
        if cell.pop("parenthetical", False):
            if not marker or not re.match(r"^isolated yield\.", notes[marker]["text"], re.I):
                return None
            note, basis = notes[marker], "isolated"
        else:
            if marker and marker != default_marker and re.search(r"\b(?:yield|NMR|GC|HPLC)\b", notes[marker]["text"], re.I):
                return None
            note, basis = default, "NMR"
        cell["basis"] = basis
        cell["basis_evidence"] = {"source_id": note["id"], "quote": note["text"].split(". ", 1)[0]}
    return cells, list(notes.values())


def _read_marked_gc_column(crop, words):
    sized_words = crop.extract_words(x_tolerance=1.5, extra_attrs=["size"])
    marker = _marked_yield_header(words, sized_words)
    if not marker or not (cells := read_native_yield_column(words, crop.edges, header_marker=marker)):
        return None
    if any(cell.get("parenthetical") or cell.get("footnote_marker") not in (None, marker) for cell in cells):
        return None
    end = max(cell["bbox"][3] for cell in cells)
    footer = [word for word in sized_words if end < word["top"] <= end + 40]
    notes = []
    for note in footer:
        if note["text"] != marker:
            continue
        nearby = sorted((word for word in footer if 0 <= word["x0"] - note["x1"] <= 20
                         and 0 < word["top"] - note["top"] <= 5), key=lambda word: word["x0"])
        if len(nearby) < 2:
            continue
        method, outcome = nearby[:2]
        if (method["text"].casefold() == "gc" and outcome["text"].casefold() == "yields."
                and method["x0"] - note["x1"] <= 6 and 0 <= outcome["x0"] - method["x1"] <= 6
                and note["size"] <= method["size"] * .8 and abs(method["top"] - outcome["top"]) <= 1):
            notes.append({"id": f"fn_{marker}", "marker": marker, "text": f"{method['text']} {outcome['text']}",
                          "source": "native_pdf_table_footer"})
    if len(notes) != 1:
        return None
    for cell in cells:
        cell.update(basis="GC", basis_evidence={"source_id": notes[0]["id"], "quote": notes[0]["text"]})
    return cells, notes


def _split_table_footer(page, figure, cells):
    from pdfplumber.utils import cluster_objects

    x0, _, x1, bottom = figure["bbox"]
    notes = figure.get("footnotes") or []
    if (not notes or notes[-1]["marker"] != "a" or notes[-1]["text"].count("(") <= notes[-1]["text"].count(")")
            or x1 > page.width * .54 or bottom < page.height * .85 or x0 > page.width * .25):
        return []
    expected = list(dict.fromkeys(marker for cell in cells if (match := _entry({"text": cell["entry"]}))[2]
                                  for marker in match[2].casefold().split(",")))
    if not expected:
        return []
    words = page.crop((page.width * .5, page.height * .025, page.width, page.height * .16)).extract_words(
        x_tolerance=1.5, extra_attrs=["size"])
    if not words:
        return []
    body_size = median(word["size"] for word in words)
    lines = [sorted(line, key=lambda word: word["x0"])
             for line in cluster_objects(words, lambda word: (word["top"] + word["bottom"]) / 2, 4)]
    beginnings = [i for i, line in enumerate(lines) if re.match(r"^(?:mmol|mol|mL|mg|equiv)\b", line[0]["text"])]
    if len(beginnings) != 1:
        return []
    block = []
    previous = None
    for index, line in enumerate(lines[beginnings[0]:]):
        top = min(word["top"] for word in line)
        if previous is not None and top - previous > body_size * 1.8:
            break
        block.extend({**word, "line": index} for word in line)
        previous = top
    markers = [(i, word["text"]) for i, word in enumerate(block) if i and word["text"] in expected
               and word["size"] < body_size * .75 and block[i - 1]["text"].endswith(".")]
    if [label for _, label in markers] != expected:
        return []
    continuation = _join_words(block[:markers[0][0]])
    if not re.match(r"^(?:mmol|mol|mL|mg|equiv)\b", continuation):
        return []
    merged = [{**notes[-1], "text": f'{notes[-1]["text"]} {continuation}', "source": "native_pdf_table_footer"}]
    for (start, label), (end, _) in zip(markers, [*markers[1:], (len(block), None)], strict=True):
        text = _join_words(block[start + 1:end])
        if not text.endswith("."):
            return []
        merged.append({"marker": label, "id": f"fn_{label}", "text": text, "source": "native_pdf_table_footer"})
    return merged


def _continuation_rows(words, position, anchor, distance, *, below=0):
    return sorted((word for word in words if below < word["top"] and _entry(word)
                   and abs(position(word) - anchor) <= distance), key=lambda word: word["top"])


def _continuation_value(words, row, position, anchor, distance):
    tokens = [word for word in words if abs(word["top"] - row["top"]) <= 2.75
              and abs(position(word) - anchor) <= distance]
    if len(tokens) == 1 and (reading := _cell_value(tokens)) is not None:
        return tokens[0], reading
    return None, None


def read_native_yield_continuation(header_words, words, *, minimum_start_rows=2):
    """Read consecutive rows from a headerless crop using the preceding table's columns."""
    entries = [word for word in header_words if _header(word) == "entry"]
    yields = [word for word in header_words if _header(word) in ("yield", "yields")]
    if len(entries) != 1 or len(yields) != 1:
        return None
    entry, outcome = entries[0], yields[0]
    if abs(entry["top"] - outcome["top"]) > 10 or _mid(outcome) - _mid(entry) < 28:
        return None
    header_line = [word for word in header_words if abs(word["top"] - entry["top"]) <= 8]
    percent = [word for word in header_line if re.fullmatch(r"\(%\)[a-z]?", word["text"], re.I)
               and 0 <= word["x0"] - outcome["x1"] <= 12]
    if len(percent) != 1:
        return None
    header_quote = " ".join(word["text"] for word in sorted(header_line, key=_mid))
    starts = _continuation_rows(header_words, _mid, _mid(entry), 13,
                                below=max(outcome["bottom"], entry["bottom"]))
    numbers = [int(_entry(row)[1]) for row in starts]
    if len(starts) < minimum_start_rows or numbers != list(range(1, len(starts) + 1)):
        return None
    samples = [_continuation_value(header_words, row, _mid, _mid(outcome), 24)[0] for row in starts]
    if any(word is None for word in samples):
        return None
    def left(word):
        return word["x0"]

    entry_anchor = median(map(left, starts))
    yield_anchor = median(map(left, samples))
    rows = _continuation_rows(words, left, entry_anchor, 10)
    expected = range(len(starts) + 1, len(starts) + len(rows) + 1)
    if len(rows) < 3 or [int(_entry(row)[1]) for row in rows] != list(expected):
        return None
    if any(_header(word) == "entry" and word["top"] < rows[0]["top"] for word in words):
        return None
    gaps = [b["top"] - a["top"] for a, b in zip(rows, rows[1:])]
    if min(gaps) < 5 or max(gaps) > median(gaps) * 2.2:
        return None
    cells = []
    for row in rows:
        word, reading = _continuation_value(words, row, left, yield_anchor, 11)
        if reading is None:
            return None
        printed, value, marker = reading
        cell = {"entry": _printed_entry(row, words), "printed": printed, "yield": value,
                "bbox": [word["x0"], word["top"], word["x1"], word["bottom"]]}
        if marker:
            cell["footnote_marker"] = marker
        cells.append(cell)
    unit = percent[0]["text"].casefold()
    return cells, header_quote, unit[-1] if unit[-1].isalpha() else None


def read_embedded_yield_continuation(page, following, bbox):
    """Read a second table's first row and its headerless continuation on the next page."""
    if bbox[3] < page.height * .8 or abs(page.width - following.width) > 2:
        return None
    x0, _, x1, y1 = bbox
    settings = {"x_tolerance": 2, "y_tolerance": 3}
    crop = page.crop(bbox)
    embedded = [(line, match) for line in crop.extract_text_lines(**settings)
                if (match := _SI_OPTIMIZATION_TITLE.match(line["text"]))]
    if len(embedded) != 2:
        return None
    (_, earlier), (title, current) = embedded
    number = int(current[1])
    if int(earlier[1]) != number - 1 or title["top"] < page.height * .68:
        return None
    opening = following.crop((max(0, min(x0, title["x0"]) - 4), 0,
                              min(following.width, max(x1, title["x1"]) + 8), following.height * .25))
    titles = [(line, match) for line in opening.extract_text_lines(**settings)
              if (match := _SI_OPTIMIZATION_TITLE.match(line["text"]))]
    if len(titles) != 1:
        return None
    next_title, next_table = titles[0]
    if int(next_table[1]) != number + 1 or abs(next_title["x0"] - title["x0"]) > 6:
        return None
    # Keep the measurements on each side of the break within the two printed titles.
    start = page.crop((x0, title["bottom"], x1, y1))
    remainder = following.crop((x0, 0, x1, next_title["top"]))
    start_words = start.extract_words(**settings)
    remaining_words = [word for word in remainder.extract_words(**settings) if word["bottom"] < next_title["top"]]
    result = read_native_yield_continuation(start_words, remaining_words, minimum_start_rows=1)
    if result is None:
        return None
    cells, header_quote, marker = result
    if (marker or cells[0]["entry"] != "2"
            or any(all(abs(word["top"] - cell["bbox"][1]) > 2.75 for cell in cells) for word in remaining_words)):
        return None
    entry_header = next(word for word in start_words if _header(word) == "entry")
    yield_header = next(word for word in start_words if _header(word) in ("yield", "yields"))
    first_row, = _continuation_rows(start_words, _mid, _mid(entry_header), 13,
                                    below=max(entry_header["bottom"], yield_header["bottom"]))
    yield_word, reading = _continuation_value(start_words, first_row, _mid, _mid(yield_header), 24)
    printed, value, first_marker = reading
    if first_marker or any(cell.get("footnote_marker") for cell in cells):
        return None
    rows = [{"entry": "1", "printed": printed, "yield": value, "page": page.page_number,
             "bbox": [yield_word[key] for key in ("x0", "top", "x1", "bottom")]}]
    rows.extend({**cell, "page": following.page_number} for cell in cells)
    for row in rows:
        words = start_words if row["page"] == page.page_number else remaining_words
        row["quote"] = " ".join(word["text"] for word in sorted(
            (word for word in words if abs(word["top"] - row["bbox"][1]) <= 2.75), key=_mid))
    return {"table": f"Table S{number}", "caption": title["text"], "header": header_quote,
            "header_page": page.page_number, "rows": rows}


def _native_continuation(pdf, figure, crop, previous_tables):
    if figure.get("name"):
        return
    page = pdf.pages[figure["page"] - 1]
    if figure["bbox"][1] > page.height * .25:
        return
    previous = [header for header in previous_tables if re.fullmatch(r"Table\s+S?\d+[a-z]?", header.get("name") or "", re.I)
                and all(abs(header["bbox"][i] - figure["bbox"][i]) <= 15 for i in (0, 2))]
    if len(previous) != 1:
        return
    header = previous[0]
    preceding = pdf.pages[header["page"] - 1]
    if header["bbox"][3] < preceding.height * .8:
        return
    try:
        header_crop = preceding.crop(header["bbox"])
    except ValueError:
        return
    settings = {"x_tolerance": 2, "y_tolerance": 3}
    result = read_native_yield_continuation(header_crop.extract_words(**settings), crop.extract_words(**settings))
    if result is None:
        return
    cells, quote, marker = result
    anchor = {"source_id": "native_pdf_yield_header", "figure_id": header["figure_id"],
              "page": header["page"], "quote": quote}
    bottom = max(cell["bbox"][3] for cell in cells)
    footer = " ".join(word["text"] for word in crop.extract_words(**settings) if word["top"] >= bottom)
    if marker:
        basis = re.search(rf"\b{re.escape(marker)}\)?\s*(Isolated yield\.|Yields? (?:are|were) based on "
                          r"(?:1H|13C|19F|31P)[ -]NMR[^;]*)", footer, re.I)
    else:
        basis = re.search(r"\bYields? (?:are|were) based on GC analysis[^.;]*", footer, re.I)
    basis_evidence = None
    if basis:
        text = basis[0]
        method = "isolated" if "isolated" in text.casefold() else "NMR" if "nmr" in text.casefold() else "GC"
        basis_evidence = {"source_id": "native_pdf_table_footer", "page": figure["page"], "quote": text}
    if marker == "b" and (general := re.match(r"a\s*(Reaction conditions: .+?\.(?!\d))\s*b\)?\s*Isolated yield\.",
                                             footer, re.I)):
        figure["native_table_footnotes"] = [{"marker": "a", "id": "fn_a", "text": general[1],
                                             "source": "native_pdf_table_footer"}]
    for cell in cells:
        cell["header_evidence"] = anchor
        if basis_evidence and cell["printed"].casefold() not in _BLANK:
            cell.update(basis=method, basis_evidence=basis_evidence)
    figure["native_yield_cells"] = cells
    figure["native_yield_header_image"] = header["image"]


def _iter_tables_releasing_pages(pdf, figures_by_page):
    """Keep the previous page available for continuation and crossed-footer checks."""
    first_retained = 1
    for number, figures in sorted(figures_by_page.items()):
        while first_retained < number - 1:
            pdf.pages[first_retained - 1].close()
            first_retained += 1
        page = pdf.pages[number - 1]
        for figure in figures:
            yield page, figure


def native_table_cells(files, figures, *, attach_footnotes=False):
    """Read positioned text only for detected table crops."""
    import pdfplumber

    for tag, source in files:
        tables = [figure for figure in figures if figure["doc"] == tag
                  and str(figure.get("detector_label")).casefold() == "table"]
        if not tables:
            continue
        pages = {}
        for figure in tables:
            pages.setdefault(figure["page"], []).append(figure)
        with pdfplumber.open(source) as pdf:
            if tag.startswith("si"):
                from pdf_ee_time_series import attach_ee_time_series

                attach_ee_time_series(pdf, pages)
                for page in pdf.pages:
                    page.close()
            for page, figure in _iter_tables_releasing_pages(pdf, pages):
                try:
                    crop = page.crop(figure["bbox"])
                except ValueError:
                    continue
                if (tag.startswith("si") and figure["page"] < len(pdf.pages)
                        and _SI_OPTIMIZATION_TITLE.match(figure.get("caption") or "")
                        and any(_SI_OPTIMIZATION_TITLE.match(line) for line in (figure.get("box_text") or "").splitlines())):
                    following = pdf.pages[figure["page"]]
                    if split := read_embedded_yield_continuation(page, following, figure["bbox"]):
                        figure["native_cross_page_yields"] = split
                words = crop.extract_words(x_tolerance=1.5)
                if any(re.match(r"e\.?e\.?\s*(?:\(|$)", word["text"], re.I) for word in words):
                    if paired := read_native_yield_ee(crop):
                        last_measurement = max(row[role]["bbox"][3] for row in paired["rows"] for role in ("yield", "ee"))
                        paired["footnotes"] = _marked_crop_footer(
                            crop.extract_words(x_tolerance=1.5, extra_attrs=["size"]), last_measurement
                        )
                        if not paired["footnotes"] and (flow := _paired_flow_hplc_footer(page, crop, paired, last_measurement)):
                            paired["footnotes"], paired["optimization_heading"] = flow
                        figure["native_yield_ee"] = paired
                cells = read_native_yield_column(words, crop.edges) or _read_yields_before_procedure_footer(crop, words)
                if attach_footnotes and not cells and _PAIRED_OPTIMIZATION.search(figure.get("caption") or ""):
                    if entries := _printed_isomer_grid_entries(crop):
                        figure["native_isomer_grid_entries"] = entries
                if cells:
                    if attach_footnotes:
                        _bind_separate_product_yield_basis(crop, words, cells)
                    figure["native_yield_cells"] = cells
                    header_top = min(cell["bbox"][1] for cell in cells)
                    if all(cell.get("product_label_bbox") for cell in cells) and header_top - crop.bbox[1] >= 55:
                        header = " ".join(word["text"] for word in words if word["bottom"] < header_top - 15)
                        inline_diagram = any(
                            image["bottom"] <= header_top - 15 and image["bottom"] - image["top"] >= 30
                            and image["x1"] - image["x0"] >= crop.width * .6 for image in crop.images
                        )
                        if inline_diagram or re.search(r"\b(?:equiv\b|mol\s*%)", header, re.I):
                            figure["native_scope_scheme_header"] = True
                    if footer := _split_table_footer(page, figure, cells):
                        figure["native_table_footnotes"] = footer
                        if attach_footnotes:
                            figure["footnotes"] = [*figure["footnotes"][:-1], *footer]
                elif bracketed := _read_bracketed_nmr_ze(crop, words):
                    figure["native_yield_cells"], figure["native_table_footnotes"] = bracketed
                    if attach_footnotes:
                        figure["footnotes"] = bracketed[1]
                elif any(_YIELD_HEADER.fullmatch(_header(word)) and _header(word) not in ("yield", "yields")
                         for word in words):
                    if marked := _read_dual_basis_column(crop, words) or _read_marked_gc_column(crop, words):
                        figure["native_yield_cells"], figure["native_table_footnotes"] = marked
                        if attach_footnotes:
                            notes = figure["native_table_footnotes"]
                            markers = {note["marker"] for note in notes}
                            others = ([note for note in figure.get("footnotes", []) if note["marker"] not in markers]
                                      if marked[0][0].get("basis") == "GC" else [])
                            figure["footnotes"] = [*others, *notes]
                if not figure.get("native_yield_cells") and attach_footnotes and (numbered := read_numbered_nmr_yields(crop, words)):
                    figure["native_numbered_nmr_yields"] = numbered
                if not figure.get("native_yield_cells") and not figure.get("native_numbered_nmr_yields"):
                    if grouped := _read_grouped_hplc_columns(crop, words):
                        figure["native_yield_cells"] = grouped
                    elif figure["page"] - 1 in pages:
                        previous = pages[figure["page"] - 1]
                        _native_continuation(pdf, figure, crop, previous)
                        if tag.startswith("si") and attach_footnotes and not figure.get("native_yield_cells"):
                            from pdf_si_table_continuation import read_si_table_continuation

                            if continuation := read_si_table_continuation(pdf, crop, figure, previous):
                                figure["native_si_table_continuation"] = continuation


def annotate_numbered_nmr_yields(result, cells):
    """Retain the printed column number after every row agrees on yield and method."""
    if not cells or result.get("targeted_role") != "optimization":
        return False
    rows = result["output"]["reactions"]
    by_key = {(_entry({"text": cell["entry"]})[1], cell["printed_column_evidence"]["method"]): cell for cell in cells}
    if len(by_key) != len(cells) or len(rows) != len(cells) or any(cell["yield"] is None for cell in cells):
        return False
    pending = {}
    labels = {}
    for row in rows:
        entry = _entry({"text": str(row.get("entry") or "").strip()})
        products = row.get("products") or ()
        outcomes = [field for field in row.get("additional_info") or () if field.get("role") == "yield"]
        if entry is None or len(products) != 1 or len(outcomes) != 1:
            return False
        field, = outcomes
        key = entry[1], _nmr_basis(field.get("basis"))
        cell = by_key.get(key)
        if cell is None or key in pending or _normalized_outcome(field.get("text")) != _normalized_outcome(cell["yield"]):
            return False
        product = _product_label(products[0].get("label"))
        printed = cell["product_label"]
        if not product or labels.setdefault(printed, product) != product:
            return False
        pending[key] = field, cell
    if len(set(labels.values())) != len(labels):
        return False
    for field, cell in pending.values():
        field["printed_product_label"] = cell["product_label"]
        field["printed_column_evidence"] = {**cell["printed_column_evidence"], "cell_bbox": cell["bbox"],
                                            "source_id": "native_pdf_yield_column"}
    return True


def paired_optimization_cells(figure):
    paired = figure.get("native_yield_ee")
    if not paired:
        return None
    notes = paired["footnotes"]
    yield_note = notes.get(paired["header_footnotes"]["yield"], {}).get("text", "")
    ee_note = notes.get(paired["header_footnotes"]["ee"], {}).get("text", "")
    flow_heading = (paired.get("optimization_heading") or {}).get("quote", "")
    flow = (_FLOW_OPTIMIZATION_HEADING.fullmatch(flow_heading.strip()) and _HPLC_AREA_YIELD.fullmatch(yield_note)
            and _CHIRAL_HPLC_EE.fullmatch(ee_note))
    standard = (_PAIRED_OPTIMIZATION.search(figure.get("caption") or "")
                and re.search(r"\b(?:isolated|NMR)\b", yield_note, re.I) and re.search(r"\bHPLC\b", ee_note, re.I))
    if not (flow or standard):
        return None
    for row in paired["rows"]:
        marker = _entry({"text": row["entry"]})[2]
        required = set(marker.split(",") if marker else ())
        required.update(row[role]["footnote_marker"] for role in ("yield", "ee") if row[role].get("footnote_marker"))
        if not required.issubset(notes):
            return None
        if any(len(row[role]["values"]) > 1 for role in ("yield", "ee")) and not paired_alternate_conditions(row, notes):
            return None
    return paired


def paired_alternate_conditions(row, notes):
    """Recognize an alternate experiment whose only stated changes are time and temperature."""
    measurements = [row[role] for role in ("yield", "ee")]
    markers = {cell.get("footnote_marker") for cell in measurements}
    if not all(len(cell["values"]) == 2 for cell in measurements) or len(markers) != 1:
        return []
    note = notes.get(next(iter(markers)))
    if not note or not (match := _PAIRED_ALTERNATE.fullmatch(note["text"])):
        return []
    return [{"role": role, "text": match[role], "source": "native_pdf_table_footer",
             "evidence": {"source_id": note["id"], "quote": note["text"]}} for role in ("temperature", "time")]


def bind_native_yield_ee(result, paired):
    """Attach both printed measurements only after an exact, usable model row match."""
    from rdkit import Chem, rdBase

    if result.get("targeted_role") != "optimization":
        return False
    rows = result["output"]["reactions"]
    by_entry = {cell["entry"].lower(): cell for cell in paired["rows"]}
    labels = [_normalized_outcome(row.get("entry") or "") for row in rows]
    if len(labels) != len(by_entry) or set(labels) != set(by_entry):
        return False
    bindings = []
    role_names = {"yield": "yield", "ee": "ee", "e.e.": "ee", "enantiomeric excess": "ee"}
    for row, entry in zip(rows, labels, strict=True):
        cell = by_entry[entry]
        if not row["conditions"]:
            return False
        alternatives = paired_alternate_conditions(cell, paired["footnotes"])
        if alternatives:
            for field, check in (("temperature", _PAIRED_PRIMARY_TEMPERATURE), ("time", _DURATION)):
                values = [item["text"] for item in row["conditions"] if item.get("role") == field]
                if len(values) != 1 or not check.fullmatch(str(values[0]).strip()):
                    return False
        if any(re.match(r"[<>]?\d", value) and _normalized_outcome(value) != "0" for value in cell["yield"]["values"]):
            with rdBase.BlockLogs():
                if not any((smiles := product.get("smiles")) and "*" not in smiles and Chem.MolFromSmiles(smiles)
                           for product in row["products"]):
                    return False
        attached = [[], []] if alternatives else [[]]
        measurements = row["additional_info"] + row["conditions"]
        for role in ("yield", "ee"):
            measurement = cell[role]
            source_id = paired["header_footnotes"][role]
            basis_note = paired["footnotes"][source_id]
            for field in measurements:
                if role_names.get(str(field.get("role", "")).casefold()) == role and field.get("text") and not any(
                    _normalized_outcome(field["text"]) == _normalized_outcome(value) for value in measurement["values"]
                ):
                    return False
            for index, value in enumerate(measurement["values"]):
                evidence = {"source_id": f"native_pdf_{role}_cell", "quote": measurement["printed"],
                            "bbox": measurement["bbox"],
                            "basis": {"source_id": basis_note["id"], "quote": basis_note["text"]}}
                if (index or not alternatives) and (marker := measurement.get("footnote_marker")):
                    note = paired["footnotes"][marker]
                    evidence["footnote"] = {"source_id": note["id"], "quote": note["text"]}
                attached[index].append({"role": role, "text": value, "basis": basis_note["text"], "evidence": evidence})
        retained = {key: [field for field in row[key] if str(field.get("role", "")).casefold() not in role_names]
                    for key in ("additional_info", "conditions")}
        bindings.append((row, cell["entry"], retained, attached, alternatives))
    published = []
    for row, printed_entry, retained, attached, alternatives in bindings:
        primary = {**row, **retained, "printed_entry": printed_entry,
                   "additional_info": retained["additional_info"] + attached[0]}
        published.append(primary)
        if alternatives:
            primary["measurement_variant"] = "primary"
            alternate = deepcopy(primary)
            alternate.update(
                reaction_id=f"{row['reaction_id']}-parenthetical", measurement_variant="parenthetical",
                conditions=[item for item in alternate["conditions"] if item["role"] not in {"temperature", "time"}]
                + alternatives, additional_info=attached[1],
            )
            published.append(alternate)
    rows[:] = published
    return True


def bind_native_yield_column(result, cells, footnotes=()):
    """Attach the printed yield only when the primary reader returns each exact table row."""
    if not bindable_yield_cells(cells) or result.get("targeted_role") not in (
            "optimization", "substrate_scope", "control_experiment"):
        return False
    rows = result["output"]["reactions"]
    if any("product_label" in cell for cell in cells):
        return _bind_labeled_columns(rows, cells, footnotes)
    by_entry = {}
    for cell in cells:
        by_entry.setdefault(_entry({"text": cell["entry"]})[1], []).append(cell)
    if len(rows) != len(by_entry):
        return False
    matched = {}
    for row in rows:
        label = str(row.get("entry") or "").strip()
        key = _entry({"text": label})
        if key is None or key[1] not in by_entry or key[1] in matched:
            return False
        measurements = by_entry[key[1]]
        yields = [field for field in row["additional_info"] if field.get("role") == "yield"]
        originals = _match_row_measurements(measurements, yields)
        if originals is None:
            return False
        selectivity = None
        if "z_to_e" in measurements[0]:
            selectivity = _verified_ze_attachment(row, measurements[0])
            if selectivity is None:
                return False
        matched[key[1]] = row, measurements, originals, selectivity
    for row, measurements, originals, selectivity in matched.values():
        row["printed_entry"] = measurements[0]["entry"]
        row["additional_info"] = [field for field in row["additional_info"] if field.get("role") != "yield"]
        row["additional_info"].extend(_bound_measurement(cell, originals.get(i, {})) for i, cell in enumerate(measurements))
        if selectivity is not None:
            fields, replacement = selectivity
            row["additional_info"] = [field for field in row["additional_info"] if id(field) not in fields]
            if "conditions" in row:
                row["conditions"] = [field for field in row["conditions"] if id(field) not in fields]
            if replacement:
                row["additional_info"].append(replacement)
    bind_shared_table_footer(rows, footnotes)
    return True


def _verified_ze_attachment(row, cell):
    ratio = cell["z_to_e"]
    matched = set()
    for field in row["additional_info"] + row.get("conditions", []):
        role = str(field.get("role")).casefold()
        if role == "yield":
            continue
        text = str(field.get("text") or "").strip().replace(" ", "")
        direction = _ZE_ROLE.search(" ".join(str(field.get(key) or "") for key in ("role", "basis", "text")))
        if not direction and not (role in {"ratio", "selectivity"} and _RATIO.fullmatch(text)):
            continue
        if not ratio or not direction or direction[1].casefold() != "z" or direction[2].casefold() != "e":
            return None
        printed = _ZE_ROLE.sub("", text).strip("=:")
        if printed != ratio["text"]:
            return None
        matched.add(id(field))
    if not ratio:
        return matched, None
    return matched, {
        "role": "selectivity", "text": ratio["text"], "basis": f"Z/E ratio by {cell['basis']}",
        "evidence": {"source_id": "native_pdf_ze_cell", "quote": ratio["text"], "bbox": ratio["bbox"],
                     "basis": cell["basis_evidence"]},
    }


def bindable_yield_cells(cells):
    return bool(cells) and all(cell["printed"].casefold() not in _BLANK for cell in cells)


def _match_row_measurements(cells, fields):
    if len(cells) > 1 and len({cell.get("basis") for cell in cells if cell.get("basis")}) != len(cells):
        return None
    matched = {}
    for field in fields:
        basis = unicodedata.normalize("NFKC", str(field.get("basis") or "")).casefold()
        candidates = [i for i, cell in enumerate(cells) if i not in matched
                      and (not field.get("text") or _normalized_outcome(field["text"]) == _normalized_outcome(
                          cell["yield"] or cell["printed"]))
                      and (not basis or not cell.get("basis") or re.search(rf"\b{cell['basis'].casefold()}\b", basis))]
        if len(candidates) != 1:
            return None
        matched[candidates[0]] = field
    return matched


def _bound_measurement(cell, original):
    value = {**original, "role": "yield", "text": cell["yield"] or cell["printed"],
             "evidence": {"source_id": "native_pdf_yield_cell", "quote": cell["printed"], "bbox": cell["bbox"]}}
    if cell.get("product_label"):
        value["label"] = cell["product_label"]
    if cell.get("product_label_bbox"):
        value["evidence"]["product_label_bbox"] = cell["product_label_bbox"]
    if cell.get("footnote_marker"):
        value["evidence"]["footnote_marker"] = cell["footnote_marker"]
    if cell.get("footnote_evidence"):
        value["evidence"]["footnote"] = cell["footnote_evidence"]
    if cell.get("header_evidence"):
        value["evidence"]["header"] = cell["header_evidence"]
    if cell.get("basis"):
        value["basis"] = cell["basis"]
        value["evidence"]["basis"] = cell["basis_evidence"]
    return value


def check_dual_table_additives(result, figure):
    """Keep simple unsupported model claims as review evidence for fully read dual-yield tables."""
    bases = {cell.get("basis") for cell in figure.get("native_yield_cells", ()) if cell.get("basis_evidence")}
    if not {"NMR", "isolated"} <= bases:
        return
    notes = figure.get("native_table_footnotes") or []
    box = figure.get("box_text") or ""
    standard = next((note["text"] for note in notes if note["marker"] == "a"
                     and note["text"].startswith("Standard reaction conditions:")), None)
    if not standard or not box or re.search(r"\b(?:additives?|ligands?)\b", box, re.I):
        return
    evidence_text = unicodedata.normalize("NFKC", "\n".join([box, *(note["text"] for note in notes)]))
    for row in result["output"]["reactions"]:
        accepted, review = [], []
        for field in row["conditions"]:
            if (field.get("role") == "additive" and (formula := _ADDITIVE_FORMULA.fullmatch(
                    unicodedata.normalize("NFKC", str(field.get("text") or ""))))
                    and re.search(r"[A-Z0-9]", formula["formula"][1:])
                    and not re.search(rf"(?<![\w-]){re.escape(formula['formula'])}(?![\w-])", evidence_text, re.I)):
                review.append({**field, "reason": "additive absent from the table and its printed notes"})
            else:
                accepted.append(field)
        if review:
            row["conditions"] = accepted
            row["unverified_conditions"] = review


def _bind_labeled_columns(rows, cells, footnotes):
    if not all("product_label" in cell for cell in cells):
        return False
    by_key = {(_entry({"text": cell["entry"]})[1], _product_label(cell["product_label"])): cell for cell in cells}
    if len(by_key) != len(cells):
        return False
    seen = set()
    plans = []
    for row in rows:
        entry = _entry({"text": str(row.get("entry") or "").strip()})
        labels = [_product_label(product.get("label")) for product in row.get("products", [])]
        if entry is None or not labels or len(labels) != len(set(labels)):
            return False
        keys = {(entry[1], label) for label in labels}
        if keys & seen or not keys <= by_key.keys():
            return False
        originals = {}
        for field in row["additional_info"]:
            if field.get("role") != "yield":
                continue
            label = _product_label(field.get("label") or field.get("product_label"))
            if not label and len(labels) == 1:
                label = labels[0]
            if label not in labels or label in originals or re.search(
                    r"\b(?:combined|mixture)\b", str(field.get("basis") or ""), re.I):
                return False
            originals[label] = field
        matched = []
        for label in labels:
            cell = by_key[(entry[1], label)]
            original = originals.get(label, {})
            if original.get("text") and _normalized_outcome(original["text"]) != _normalized_outcome(
                    cell["yield"] or cell["printed"]):
                return False
            matched.append(_bound_measurement(cell, original))
        plans.append((row, by_key[(entry[1], labels[0])]["entry"], matched))
        seen.update(keys)
    if seen != by_key.keys():
        return False
    for row, printed_entry, measurements in plans:
        row["printed_entry"] = printed_entry
        row["additional_info"] = [field for field in row["additional_info"] if field.get("role") != "yield"]
        row["additional_info"].extend(measurements)
    bind_shared_table_footer(rows, footnotes)
    return True


def bind_shared_table_footer(rows, footnotes):
    """Carry explicit common conditions across rows except when an override mentions that role."""
    by_marker = {note["marker"]: note for note in footnotes if note.get("source") == "native_pdf_table_footer"}
    if "a" not in by_marker or not (shared := _ALL_REACTIONS.search(by_marker["a"]["text"])):
        return
    if re.search(r"\b(?:except|unless|otherwise|respectively)\b", shared[0], re.I):
        return
    for row in rows:
        if not (entry := _entry({"text": row.get("printed_entry", "")})):
            continue
        markers = entry[2].casefold().split(",") if entry[2] else []
        if any(marker not in by_marker for marker in markers):
            continue
        override = " ".join(by_marker[marker]["text"] for marker in markers)
        conditions = row.setdefault("conditions", [])
        roles = {condition["role"] for condition in conditions if condition.get("role")}
        for role, pattern in (("time", _DURATION), ("atmosphere", _ATMOSPHERE)):
            if role in roles or pattern.search(override) or not (value := pattern.search(shared[0])):
                continue
            conditions.append({"role": role, "text": value[0], "source": "native_pdf_table_footer",
                               "evidence": {"source_id": by_marker["a"]["id"], "quote": shared[0]}})


def _normalized_outcome(value):
    text = unicodedata.normalize("NFKC", str(value)).casefold().replace(" ", "")
    return text.replace("−", "-").replace("–", "-").removesuffix("%")
