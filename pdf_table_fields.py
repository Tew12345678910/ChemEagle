"""Normalize tabulated outcomes and compound roles."""

import json
import re
import unicodedata


_OUTCOME_HEADER = re.compile(
    r"(?:(?:isolated|product|overall|combined|relative|GC|NMR)[ \t]+)*"
    r"(?:yields?|conversion|selectivity)(?:[a-z](?:,[a-z])?)?[ \t]*"
    r"(?:of[ \t]+[^\n()%\[\]]+(?=\(|\[))?"
    r"(?:(?:\([^\n]*%[^\n]*\)|\[[^\n]*%[^\n]*\]|%)(?:[a-z](?:,[a-z])?|\[[a-z](?:,[a-z])?\])?)?",
    re.I,
)
_RECOVERY_BASIS = re.compile(
    r"^(?:recovered\s+(?:starting\s+)?material\b|recovery\s+of\b|"
    r"unreacted\s+(?:starting\s+)?material\b)", re.I,
)


def is_table(figure):
    return figure.get("kind") == "Table" or str(figure.get("detector_label") or "").casefold() == "table"


def is_outcome_header(value):
    return isinstance(value, str) and bool(_OUTCOME_HEADER.fullmatch(unicodedata.normalize("NFKC", value).strip()))


def remove_outcome_product_labels(products):
    """Keep the extracted chemistry and retain a trace of rejected column labels."""
    for product in products:
        label = product.get("label")
        if is_outcome_header(label):
            product["label"] = None
            product["label_rejected"] = {"value": label, "reason": "table outcome header"}


def _compound_label(value):
    return unicodedata.normalize("NFKC", str(value or "")).strip().casefold()


def separate_reported_remaining_substrate(record):
    """Preserve an explicitly reported starting-material measurement outside products.

    A model can emit the same starting material as a separate product row. Only
    move it when label, molecular graph and the row's image quote all agree;
    preserve the graph, measurement and quote for source review.
    """
    _separate_reported_starting_material(record, "remaining_substrate")


def separate_reported_recovery(record):
    """Keep an image-quoted recovered reactant outside the products list."""
    _separate_reported_starting_material(record, "recovery")


def _separate_reported_starting_material(record, role):
    measurements = [x for x in record.get("additional_info", []) if isinstance(x, dict)]
    remaining = [x for x in measurements if x.get("role") == role]
    products = record.get("products") or []
    evidence = record.get("evidence") or {}
    condition_items = [x for x in record.get("conditions", []) if isinstance(x, dict)]
    if (len(remaining) != 1 or len(products) != 1 or evidence.get("source_id") != "image"
            or any(x.get("role") == "yield" for x in measurements + condition_items)):
        return
    product = products[0]
    label = _compound_label(product.get("label"))
    text = remaining[0].get("text")
    quote = evidence.get("quote")
    if not label or not isinstance(text, str) or not text.strip() or not isinstance(quote, str):
        return
    explicit_label = remaining[0].get("label") or remaining[0].get("product_label")
    if explicit_label and _compound_label(explicit_label) != label:
        return
    normalized_quote = unicodedata.normalize("NFKC", quote).casefold()
    if role == "recovery" and not re.search(r"\brecover(?:ed|y)\b", normalized_quote):
        return
    compact_text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())
    spaced_text = r"\s*".join(re.escape(character) for character in compact_text)
    quoted_value = re.search(rf"(?<![\d.]){spaced_text}(?![\d.])", normalized_quote)
    if not re.search(rf"(?<!\w){re.escape(label)}(?!\w)", normalized_quote) or not quoted_value:
        return
    reactants = [x for x in record.get("reactants", []) if _compound_label(x.get("label")) == label]
    if len(reactants) != 1:
        return
    from rdkit import Chem

    def canonical(smiles):
        molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None
        return Chem.MolToSmiles(molecule, isomericSmiles=True) if molecule and molecule.GetNumAtoms() else None

    graph = canonical(product.get("smiles"))
    if not graph or graph != canonical(reactants[0].get("smiles")):
        return
    remaining[0].setdefault("label", product.get("label"))
    # This is product-specific derived review metadata, not source evidence.
    product.pop("unassigned_stereo_review", None)
    record.setdefault("reported_starting_material", []).append(product)
    review_key = "remaining_substrate_review" if role == "remaining_substrate" else "recovered_material_review"
    record.setdefault(review_key, {
        "reason": f"model_reported_{role}_requires_source_review",
        "label": product.get("label"),
    })
    record["products"] = []


def separate_recovered_material(record):
    """Keep recovery measurements with their starting material and measured basis."""
    measurements = [item for field in ("additional_info", "conditions") for item in record.get(field, [])]
    recoveries = [item for item in measurements
                  if item.get("role") in ("recovery", "recovered")
                  or (item.get("role") == "yield" and _RECOVERY_BASIS.match(str(item.get("basis") or "").strip()))]
    if not recoveries:
        return
    products = record.get("products", [])
    reactant_labels = {_compound_label(m.get("label")) for m in record.get("reactants", [])} - {""}
    shared = [m for m in products if _compound_label(m.get("label")) in reactant_labels]
    product_yields = [item for item in measurements if item.get("role") == "yield" and item not in recoveries]
    yield_labels = {_compound_label(item.get("product_label") or item.get("label")) for item in product_yields}
    for item in recoveries:
        legacy_label = item.pop("product_label", None)
        label = item.get("label") or legacy_label
        item["role"] = "recovery"
        if not label and len(shared) == 1:
            label = shared[0]["label"]
        if label:
            item["label"] = label
            key = _compound_label(label)
            # An unbound yield needs the original product candidates for review.
            if key not in yield_labels and "" not in yield_labels:
                record["products"] = [m for m in record.get("products", [])
                                      if _compound_label(m.get("label")) != key]


def deduplicate_shared_recovery(records):
    """Keep a row-level recovery once when the model emits one record per product."""
    seen = set()
    for record in records:
        evidence = record.get("evidence")
        entry = record.get("entry")
        if not entry or not isinstance(evidence, dict) or not evidence.get("quote"):
            continue
        conditions = [field for field in record.get("conditions", []) if field.get("role") != "recovery"]
        scope = json.dumps([entry, evidence, record.get("reactants"), conditions], sort_keys=True)
        for field in ("additional_info", "conditions"):
            kept = []
            for measurement in record.get(field, []):
                if measurement.get("role") == "recovery" and measurement.get("label"):
                    key = scope, json.dumps(measurement, sort_keys=True)
                    if key in seen:
                        continue
                    seen.add(key)
                kept.append(measurement)
            record[field] = kept
