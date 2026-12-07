"""Source-backed reads of supported headerless SI table continuations."""

import re
from statistics import median


_SCREENING_HEADER = re.compile(
    r"entry cat\. reductant solvent T \(°C\) t \(h\) e\.e\. of (?P<substrate>\d+[a-z]) \(%\)b"
    r" e\.e\. of (?P<product>\d+[a-z]) \(%\)b", re.I,
)
_SCREENING_ROW = re.compile(
    r"(?P<entry>[1-9]\d*) (?P<catalyst>C\d+) (?P<reductant>Rd-\d+) (?P<solvent>[A-Za-z0-9-]+)"
    r" (?P<temperature>[+–−-]?\d+) (?P<time>\d+(?:\.\d+)?)"
    r" (?P<substrate_ee>\d{1,3}|N\.A\.) (?P<product_ee>\d{1,3}|N\.A\.)",
)
_FLOW_CAPTION = re.compile(
    r"Table S\d+[.:] Effect of the flow rate/residence time over the formation of (?P<product>\d+[a-z]) in a flow microreactor",
    re.I,
)
_FLOW_HEADER = re.compile(
    r"Entry Flow rates \([µμ]L/min\) Res\. Time Yield of Productivity \(min\)"
    r" (?P<product>\d+[a-z]) \(%\)b \(mg/min\)",
)
_FLOW_FEED = re.compile(r"carboline (?P<substrate>\d+[a-z]).+and vinyl azides? (?P<partner>\d+[a-z])", re.I)
_FLOW_ROW = re.compile(
    r"(?P<entry>[1-9]\d*) (?P<residence>\d+(?:\.\d+)?) (?P<yield>\d{1,3}) (?P<productivity>\d+(?:\.\d+)?)",
)
_FLOW_RATES = re.compile(r"(\d+(?:\.\d+)?) (\d+(?:\.\d+)?)")
_BOUNDS = ("x0", "top", "x1", "bottom")


def _body_lines(crop):
    lines = crop.extract_text_lines(return_chars=False)
    return lines[1:] if lines and re.fullmatch(r"S?\d+", lines[0]["text"]) else lines


def _balanced_rows(rows):
    gaps = [next_row["top"] - row["top"] for row, next_row in zip(rows, rows[1:])]
    return bool(gaps) and min(gaps) >= 8 and max(gaps) <= median(gaps) * 1.3


def _evidence(line, quote, page, header):
    return {"source_id": "native_pdf_table_continuation", "quote": quote,
            "bbox": [line[key] for key in _BOUNDS], "page": page, "header": header}


def _screening_rows(header_lines, lines, page, previous):
    headings = [(line, match) for line in header_lines if (match := _SCREENING_HEADER.fullmatch(line["text"]))]
    if len(headings) != 1 or not re.search(r"^Table S\d+[.:] Initial studiesa?\b", previous.get("caption") or "", re.I):
        return []
    (heading, measured), = headings
    if measured["substrate"].casefold() == measured["product"].casefold():
        return []
    preceding = [match for line in header_lines if line["top"] > heading["top"]
                 and (match := re.match(r"^(\d+) C\d+ Rd-\d+ ", line["text"]))]
    if len(preceding) < 3 or [int(row[1]) for row in preceding] != list(range(1, len(preceding) + 1)):
        return []
    stop = next((index for index, line in enumerate(lines) if line["text"].startswith("[a]")), len(lines))
    body, footer = lines[:stop], " ".join(line["text"] for line in lines[stop:])
    note, marker, _ = footer.partition("bDetermined by HPLC on chiral stationary")
    matches = [_SCREENING_ROW.fullmatch(line["text"]) for line in body]
    if (len(body) < 3 or not all(matches) or not _balanced_rows(body)
            or not marker or "N.A. = not available." not in footer
            or "Yield" in heading["text"]):
        return []
    numbers = [int(row["entry"]) for row in matches]
    conditions_key = ("entry", "catalyst", "reductant", "solvent", "temperature", "time")
    if (numbers[0] != len(preceding) + 1 or any(b - a not in (0, 1) for a, b in zip(numbers, numbers[1:]))
            or len({tuple(row[key] for key in conditions_key) for row in matches}) != len(matches)):
        return []
    header = {"figure_id": previous["figure_id"], "page": previous["page"], "quote": heading["text"]}
    rows = []
    for line, match in zip(body, matches, strict=True):
        outcomes = []
        for key in ("substrate", "product"):
            value = match[f"{key}_ee"]
            if value != "N.A." and int(value) > 100:
                return []
            outcomes.append({"role": "ee", "label": measured[key], "text": value if value == "N.A." else value + "%",
                             "basis": "HPLC on chiral stationary phase"})
        conditions = [{"role": role, "text": match[role]} for role in ("catalyst", "reductant", "solvent")]
        conditions.extend([{"role": "temperature", "text": match["temperature"] + " °C"},
                           {"role": "time", "text": match["time"] + " h"},
                           {"role": "table_note", "text": note.strip()}])
        rows.append({"entry": match["entry"], "reactants": [{"label": measured["substrate"]}],
                     "products": [{"label": measured["product"]}], "conditions": conditions,
                     "additional_info": outcomes, "evidence": _evidence(line, line["text"], page, header)})
    return rows


def _flow_rows(header_lines, lines, page, previous):
    caption = _FLOW_CAPTION.match(previous.get("caption") or "")
    starts = [index for index, line in enumerate(header_lines) if line["text"].startswith("Entry Flow rates")]
    if not caption or len(starts) != 1:
        return []
    start = starts[0]
    header_quote = " ".join(line["text"] for line in header_lines[start:start + 4])
    heading = _FLOW_HEADER.fullmatch(header_quote)
    if not heading or caption["product"] != heading["product"]:
        return []
    feed = _FLOW_FEED.search(" ".join(line["text"] for line in header_lines[start + 4:]))
    if not feed or len(header_lines) < start + 8:
        return []
    opening = _FLOW_ROW.fullmatch(header_lines[-2]["text"])
    if not opening or opening["entry"] != "1" or not _FLOW_RATES.fullmatch(header_lines[-1]["text"]):
        return []
    stop = next((index for index, line in enumerate(lines) if line["text"].startswith("[a]")), len(lines))
    body, footer = lines[:stop], " ".join(line["text"] for line in lines[stop:])
    note, marker, _ = footer.partition("[b] Isolated yields.")
    if len(body) < 6 or len(body) % 2 or not marker or not _balanced_rows(body[::2]):
        return []
    header = {"figure_id": previous["figure_id"], "page": previous["page"], "quote": header_quote}
    rows = []
    for entry, (line, rates_line) in enumerate(zip(body[::2], body[1::2], strict=True), 2):
        match = _FLOW_ROW.fullmatch(line["text"])
        rates = _FLOW_RATES.fullmatch(rates_line["text"])
        if (not match or not rates or int(match["entry"]) != entry or int(match["yield"]) > 100
                or not 0 < rates_line["top"] - line["top"] <= 7):
            return []
        evidence = _evidence(line, f'{line["text"]}\n{rates_line["text"]}', page, header)
        evidence["bbox"] = [min(line["x0"], rates_line["x0"]), line["top"],
                            max(line["x1"], rates_line["x1"]), max(line["bottom"], rates_line["bottom"])]
        rows.append({"entry": match["entry"], "reactants": [{"label": feed["substrate"]}, {"label": feed["partner"]}],
                     "products": [{"label": heading["product"]}],
                     "conditions": [{"role": "flow_rate", "text": rates[1] + " µL/min", "basis": "substrate feed"},
                                    {"role": "flow_rate", "text": rates[2] + " µL/min", "basis": "catalyst feed"},
                                    {"role": "residence_time", "text": match["residence"] + " min"},
                                    {"role": "table_note", "text": note.strip()}],
                     "additional_info": [{"role": "yield", "text": match["yield"] + "%", "basis": "isolated"},
                                         {"role": "productivity", "text": match["productivity"] + " mg/min"}],
                     "evidence": evidence})
    return rows


def read_si_table_continuation(pdf, crop, figure, previous_tables):
    """Require an adjacent, horizontally aligned header and an intact footer."""
    if (figure["page"] < 2 or figure.get("name") or figure.get("caption")
            or crop.bbox[1] > crop.root_page.height * .25 or crop.images):
        return None
    preceding = pdf.pages[figure["page"] - 2]
    previous = [candidate for candidate in previous_tables
                if candidate.get("name") and candidate["bbox"][3] >= preceding.height * .8
                and all(abs(figure["bbox"][axis] - candidate["bbox"][axis]) <= 15 for axis in (0, 2))]
    if len(previous) != 1:
        return None
    [header] = previous
    try:
        header_lines = _body_lines(preceding.crop(header["bbox"]))
    except ValueError:
        return None
    lines = _body_lines(crop)
    rows = _screening_rows(header_lines, lines, figure["page"], header) or _flow_rows(
        header_lines, lines, figure["page"], header,
    )
    if rows:
        for index, row in enumerate(rows):
            row["reaction_id"] = str(index)
            row["extraction_source"] = "native_pdf_table_continuation"
        return {"status": "ok", "figure_id": figure["figure_id"], "output": {"reactions": rows},
                "targeted_role": "optimization", "native_table_binding": "printed_continuation", "seconds": 0}
    return None
