"""Pin narrated reactions to verifiable PDF text before supplementing model output."""

import json
from pathlib import Path
import re

from pdf_targeted import _file_sha256


def _read_rows(path):
    rows = json.loads(Path(path).read_bytes())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Reviewed text spec must contain a list of reactions")
    for row in rows:
        if (not isinstance(row, dict)
                or any(not isinstance(row.get(key), str) or not row[key].strip()
                       for key in ("doc", "source", "evidence", "pdf_sha256"))
                or not re.fullmatch(r"[0-9a-f]{64}", row["pdf_sha256"])
                or type(row.get("page")) is not int or row["page"] < 1
                or not isinstance(row.get("yield", ""), str)):
            raise ValueError("Reviewed text spec contains an invalid evidence record")
    keys = {(row["source"], row["evidence"]) for row in rows}
    if len(keys) != len(rows):
        raise ValueError("Reviewed text spec repeats a source quote")
    return rows


def _evidence_page(paragraph, quote):
    from main_pdf import _quote_pages

    return (_quote_pages(paragraph, quote) or paragraph["pages"])[0]


def load_reviewed_text(path, paragraphs, files, normalize, contains_label):
    """Revalidate the source page, printed reaction and participant names."""
    paragraphs = {paragraph["id"]: paragraph for paragraph in paragraphs}
    reviews = _read_rows(path)
    hashes = {}
    for row in reviews:
        source = row["source"]
        tag = row["doc"]
        paragraph = paragraphs.get(source)
        if (not paragraph or paragraph.get("doc") != tag or not paragraph.get("pages")
                or _evidence_page(paragraph, row["evidence"]) != row["page"] or tag not in files):
            raise ValueError(f"Reviewed text does not match its physical source: {source}")
        if tag not in hashes:
            hashes[tag] = _file_sha256(files[tag])
        text = paragraph["text"]
        quote = row["evidence"]
        if hashes[tag] != row["pdf_sha256"] or text.count(quote) != 1 or not 5 <= len(quote.split()) <= 60:
            raise ValueError(f"Reviewed text evidence differs from its PDF or paragraph: {source}")
        normalized = normalize(text)
        for side in ("reactants", "products"):
            molecules = row.get(side)
            if not isinstance(molecules, list) or not molecules:
                raise ValueError(f"Reviewed text must name both reaction sides: {source}")
            for molecule in molecules:
                label = molecule.get("label", "") if isinstance(molecule, dict) else None
                name = molecule.get("name", "") if isinstance(molecule, dict) else None
                if (not isinstance(label, str) or not isinstance(name, str) or not (label or name)
                        or label and not contains_label(label, text)
                        or name and (not normalize(name) or normalize(name) not in normalized)):
                    raise ValueError(f"Reviewed text molecule is not printed in the paragraph: {source}")
        conditions = row.get("conditions", [])
        if not isinstance(conditions, list) or any(
            not isinstance(condition, dict) or not isinstance(condition.get("role"), str)
            or not isinstance(condition.get("text"), str) or not normalize(condition["text"])
            or normalize(condition["text"]) not in normalized for condition in conditions
        ):
            raise ValueError(f"Reviewed text condition is not printed in the paragraph: {source}")
        if value := row.get("yield"):
            if not normalize(value) or normalize(value) not in normalized:
                raise ValueError(f"Reviewed text yield is not printed in the paragraph: {source}")
    return reviews


def audit_reviewed_text(path, document, source_hashes):
    """Check every reviewed quote survives as a reaction or a linked mention."""
    rows = _read_rows(path)
    paragraphs = {paragraph["id"]: paragraph for paragraph in document["paragraphs"]}
    evidence = set()
    for reaction in document["reactions"]:
        for item in [reaction.get("evidence") or {}, *(reaction.get("text_mentions") or [])]:
            evidence.add((item.get("source_id"), item.get("quote")))
    for row in rows:
        source, tag, quote = row["source"], row["doc"], row["evidence"]
        paragraph = paragraphs.get(source) or {}
        if (source_hashes.get(tag) != row["pdf_sha256"] or paragraph.get("doc") != tag
                or not paragraph.get("pages") or _evidence_page(paragraph, quote) != row["page"]
                or paragraph.get("text", "").count(quote) != 1 or (source, quote) not in evidence):
            raise ValueError(f"Reviewed text evidence missing or changed in staged result: {source}")
    return len(rows)
