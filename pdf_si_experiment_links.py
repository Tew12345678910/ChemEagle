"""Suggest source-review links without merging supplementary experiments."""

import re
from decimal import Decimal


def _single(items, role):
    matches = [x for x in items or [] if isinstance(x, dict) and x.get("role") == role]
    return matches[0] if len(matches) == 1 else None


def _basis(value):
    value = str(value or "").lower()
    if "nmr" in value and "isolated" not in value:
        return "NMR"
    if "isolated" in value and "nmr" not in value:
        return "isolated"
    return None


def _yield(row):
    item = _single(row.get("additional_info"), "yield")
    if not item:
        return None
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*%\s*", str(item.get("text") or ""))
    basis = _basis(item.get("basis"))
    if not match or not basis or Decimal(match[1]) > 100:
        return None
    return Decimal(match[1]), basis


def _label(row):
    products = row.get("products") or []
    if len(products) != 1 or not isinstance(products[0], dict):
        return None
    label = products[0].get("label")
    return label if isinstance(label, str) and re.fullmatch(r"[A-Za-z0-9]+", label) else None


def _variant(row, role):
    item = _single(row.get("conditions"), role)
    if not item:
        return None
    pattern = r"\s*conditions\s+([A-Z])\s*" if role == "variant" else r"\s*([A-Z])\s*:.*"
    match = re.fullmatch(pattern, str(item.get("text") or ""), flags=re.I)
    return match[1].upper() if match else None


def suggest_article_experiment(observation, reactions):
    """Return one candidate only when cross-reference and measurements agree.

    The article extraction is model-produced: this is a review hint, not proof
    of identity, and it does not move any chemistry or measurements between rows.
    """
    label, measurement, variant = _label(observation), _yield(observation), _variant(observation, "variant")
    evidence = observation.get("evidence") or {}
    heading, quote = evidence.get("product_heading"), evidence.get("quote")
    if not (str(observation.get("doc", "")).startswith("si") and label and measurement and variant
            and isinstance(heading, str) and isinstance(quote, str) and quote.strip()):
        return None
    quote_values = re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%", quote)
    if (not any(Decimal(value) == measurement[0] for value in quote_values)
            or _basis(quote) != measurement[1]
            or not re.search(r"\bconditions\s+" + re.escape(variant) + r"\b", quote, re.I)):
        return None
    crossref = re.search(r"\(" + re.escape(label) + r"\s*,\s*Table\s+(\d+)\s*,\s*entry\s+(\d+)\s*\)", heading, re.I)
    if not crossref:
        return None
    table, entry = crossref.groups()
    candidates = []
    for row in reactions:
        if (row.get("doc") != "main" or _label(row) != label or _yield(row) != measurement
                or _variant(row, "grinding") != variant or str(row.get("entry")) != entry
                or not re.fullmatch(r"Table\s+" + re.escape(table), str(row.get("figure") or ""), re.I)
                or not isinstance(row.get("doc_reaction_id"), str) or not row.get("figure_id")
                or type(row.get("page")) is not int):
            continue
        candidates.append(row)
    if len(candidates) != 1:
        return None
    row = candidates[0]
    return {"status": "source_review_required", "reaction_id": row["doc_reaction_id"],
            "figure_id": row["figure_id"], "page": row["page"], "table": "Table " + table,
            "entry": entry, "variant": variant, "basis": measurement[1],
            "yield": str(measurement[0]) + "%"}


def link_article_experiments(observations, reactions):
    for observation in observations:
        observation.pop("article_experiment_candidate", None)
        candidate = suggest_article_experiment(observation, reactions)
        if candidate:
            observation["article_experiment_candidate"] = candidate
