"""Conservatively recover source-linked rows from a narrow SI table format.

Results are review evidence only: no reaction graphs or registry entries are
created. Pages are physical PDF pages, with coordinates in PDF points.
"""

import re
from pathlib import Path
from hashlib import sha256

_HEADING = re.compile(r"^Table\s+S(?P<number>\d+)[.:]\s+", re.I)
_HEADER = re.compile(
    r"^entry\s+(?P<reagent>[A-Za-z][A-Za-z0-9]*)\s+\(eq\)\s+"
    r"(?P<base>[A-Za-z][A-Za-z0-9]*)\s+\(eq\)\s+"
    r"(?:(?P<first>[A-Za-z])\s+Yield\s+\(%\)\s+(?P<second>[A-Za-z])\s+Yield\s+\(%\)|Yield\s+\(%\))$",
    re.I,
)
_ROW = re.compile(r"^(\d+)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+(\d{1,3})(?:\s+(\d{1,3}))?$")


def _box(line):
    return [line[key] for key in ("x0", "top", "x1", "bottom")]


def _rows(lines, header, page_number, two_products):
    rows = []
    for line in lines:
        match = _ROW.fullmatch(line.get("text", "").strip())
        if not match:
            continue
        if not (header["x0"] - 5 <= line["x0"] <= header["x0"] + 20
                and line["x1"] <= header["x1"] + 10):
            continue
        entry, reagent, base, first, second = match.groups()
        if bool(second) != two_products or int(first) > 100 or (second and int(second) > 100):
            return []
        rows.append({"entry": int(entry), "reagent_equivalents": reagent, "base_equivalents": base,
                     "yields_percent": [int(first)] + ([int(second)] if second else []),
                     "source": {"page": page_number, "bbox": _box(line), "quote": line["text"]}})
    return rows


def recover_crosspage_tables(pages, *, doc="si"):
    """Return only sequential rows that cross into a following SI page.

    ``pages`` is an ordered list of dictionaries containing ``height`` and
    pdfplumber-compatible text ``lines``. Ambiguity causes abstention.
    """
    if not isinstance(doc, str) or not doc.startswith("si"):
        return []
    found = []
    for index, (page, following) in enumerate(zip(pages, pages[1:])):
        lines = sorted(page["lines"], key=lambda line: line["top"])
        next_lines = sorted(following["lines"], key=lambda line: line["top"])
        headings = [(i, line, m) for i, line in enumerate(lines) if (m := _HEADING.match(line.get("text", "")))]
        next_headings = [(line, m) for line in next_lines if (m := _HEADING.match(line.get("text", "")))]
        if not next_headings:
            continue
        next_heading, next_match = next_headings[0]
        for pos, heading, match in headings:
            if int(next_match["number"]) != int(match["number"]) + 1:
                continue
            later = [line["top"] for i, line, _ in headings if i > pos]
            limit = min(later, default=page["height"])
            headers = [(line, m) for line in lines if heading["top"] < line["top"] < limit
                       and (m := _HEADER.fullmatch(line.get("text", "").strip()))]
            if len(headers) != 1:
                continue
            header, parsed = headers[0]
            first_rows = _rows([line for line in lines if header["top"] < line["top"] < limit],
                               header, index + 1, bool(parsed["first"]))
            next_rows = _rows([line for line in next_lines if line["bottom"] < next_heading["top"]],
                              header, index + 2, bool(parsed["first"]))
            if not first_rows or not next_rows or first_rows[-1]["source"]["bbox"][1] < page["height"] - 140:
                continue
            if next_rows[0]["source"]["bbox"][1] > 130:
                continue
            rows = first_rows + next_rows
            if len(rows) > 30 or [row["entry"] for row in rows] != list(range(1, len(rows) + 1)):
                continue
            found.append({"status": "source_review_required", "doc": doc,
                          "table": f"S{match['number']}", "heading": heading["text"],
                          "header": header["text"], "header_page": index + 1,
                          "heading_source": {"page": index + 1, "bbox": _box(heading)},
                          "header_source": {"page": index + 1, "bbox": _box(header)},
                          "following_heading": {"page": index + 2, "bbox": _box(next_heading),
                                                "quote": next_heading["text"]},
                          "reagent": parsed["reagent"], "base": parsed["base"],
                          "product_labels": [parsed["first"], parsed["second"]] if parsed["first"] else [],
                          "rows": rows})
    return found


def review_pdf(path, *, doc="si"):
    import pdfplumber

    source = Path(path)
    before = sha256(source.read_bytes()).hexdigest()
    with pdfplumber.open(source) as pdf:
        pages = [{"height": page.height, "lines": page.extract_text_lines()} for page in pdf.pages]
    if sha256(source.read_bytes()).hexdigest() != before:
        raise ValueError("PDF changed while extracting table evidence")
    return {"source_sha256": before, "tables": recover_crosspage_tables(pages, doc=doc)}
