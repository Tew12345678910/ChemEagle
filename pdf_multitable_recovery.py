"""Locate explicitly labelled tables sharing a single native-PDF figure crop."""
import re
from pathlib import Path

TABLE = re.compile(r"\b(?:Table|Tab\.)\s*(S?\d+[A-Za-z]?)\b", re.I)


def table_ids(text):
    return {m.group(1).upper() for m in TABLE.finditer(text or "")}


def missing_table_sections(figure, reactions, pdf_path):
    """Return source-bounded candidates, not claims that a table is absent.

    Only PDF text headings actually inside the crop qualify. A heading mentioned
    in reaction evidence suppresses a reread, but does not establish coverage.
    """
    import pdfplumber

    bbox = figure.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return []
    x0, top, x1, bottom = bbox
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[figure["page"] - 1]
        headings = []
        for line in page.extract_text_lines():
            match = TABLE.match((line.get("text") or "").strip())
            if match and x0 <= line["x0"] <= x1 and top <= line["top"] < bottom:
                headings.append({"table": match.group(1).upper(), "quote": line["text"],
                                 "top": line["top"]})
    headings.sort(key=lambda h: h["top"])
    if len(headings) < 2 or len({h["table"] for h in headings}) != len(headings):
        return []
    cited = set()
    for reaction in reactions:
        evidence = reaction.get("evidence") or {}
        if isinstance(evidence, dict):
            cited.update(table_ids(evidence.get("quote")))
    sections = []
    for i, heading in enumerate(headings):
        if heading["table"] not in cited:
            end = headings[i + 1]["top"] if i + 1 < len(headings) else bottom
            sections.append({**heading, "bottom": end, "page": figure["page"], "doc": figure["doc"]})
    return sections


def crop_section(figure, section, output_path):
    """Write a section from the existing source crop, without resizing it."""
    from PIL import Image

    _, top, _, bottom = figure["bbox"]
    with Image.open(figure["image"]) as image:
        scale = image.height / (bottom - top)
        y0 = max(0, int((section["top"] - top - 3) * scale))
        y1 = min(image.height, int((section["bottom"] - top) * scale))
        if y1 <= y0:
            raise ValueError("Invalid table section bounds")
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.crop((0, y0, image.width, y1)).save(path)
    return str(path)


def adjacent_table_crop(figure, section, figures):
    """Find a nearby same-page crop when a section contains only a heading.

    The link is a review hint; it does not claim the adjacent crop contains
    the complete table. Restrict to short edge sections and nearby crops.
    """
    if section["bottom"] - section["top"] > 32:
        return None
    x0, _, x1, _ = figure["bbox"]
    candidates = []
    for other in figures:
        bbox = other.get("bbox")
        if (other.get("figure_id") == figure.get("figure_id") or other.get("doc") != figure.get("doc")
                or other.get("page") != figure.get("page") or not isinstance(bbox, (list, tuple)) or len(bbox) != 4):
            continue
        if min(x1, bbox[2]) <= max(x0, bbox[0]):
            continue
        distance = bbox[1] - section["bottom"]
        if -22 <= distance <= 12 and bbox[3] > section["bottom"] + 20:
            candidates.append((abs(distance), other["figure_id"]))
    return min(candidates)[1] if candidates else None


def recover_missing_tables(figures, records, files, out_dir, read_figure, extract_reactions):
    """Attach source-review candidates for uncited tables without changing records."""
    sources = dict(files)
    for fig in figures:
        rec = records[fig["figure_id"]]
        if rec.get("status") != "ok" or not fig.get("bbox"):
            continue
        if len(table_ids((fig.get("caption") or "") + "\n" + (fig.get("box_text") or ""))) < 2:
            continue
        try:
            sections = missing_table_sections(fig, extract_reactions(rec.get("output")), sources[fig["doc"]])
            if sections:
                fig["multi_table_reviews"] = reviews = []
            for section in sections:
                if adjacent := adjacent_table_crop(fig, section, figures):
                    reviews.append({"status": "source_review_required", "section": section,
                                    "read_status": "adjacent_crop", "adjacent_figure_id": adjacent,
                                    "reactions": []})
                    continue
                path = Path(out_dir) / "multi-table-review" / (fig["figure_id"] + "-" + section["table"] + ".png")
                crop_section(fig, section, path)
                focused = {**fig, "image": str(path), "name": "Table " + section["table"],
                           "caption": section["quote"], "box_text": ""}
                result = read_figure(fig, focused, section)
                reviews.append({"status": "source_review_required", "section": section,
                                "image": str(path.relative_to(out_dir)), "read_status": result.get("status"),
                                "reactions": extract_reactions(result.get("output"))})
        except Exception as exc:
            fig["multi_table_review_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
