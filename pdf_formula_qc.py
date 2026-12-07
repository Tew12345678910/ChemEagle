"""Check extracted neutral product formulas against source-linked HRMS claims."""

from collections import Counter, defaultdict
import re

from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula


_FORMULA = re.compile(
    r"\b(?i:HR[- ]?MS)[^.;]{0,90}?(?i:calcd?\.?|calculated)\s*(?i:for\s+)?"
    r"(?P<formula>(?:[A-Z][a-z]?\d*){2,})\s*(?P<adduct>\[M\s*[+-]\s*(?:Na|H|K)\][+\-−])"
)
_ADDUCT_FIRST_FORMULA = re.compile(
    r"\b(?i:HR[- ]?MS)\d?[^.;]{0,90}?(?i:calcd?\.?|calculated)\s+"
    r"(?P<adduct>\[M\s*[+-]\s*(?:Na|H|K)\][+\-−])\s+(?i:for)\s+"
    r"(?P<formula>(?:[A-Z][a-z]?\d*){2,})(?P<formula_charge>[+\-−])(?=\s|[,;.]|$)"
)
_PAREN_ADDUCT_FORMULA = re.compile(
    r"\b(?i:HR[- ]?MS)[^;\n]{0,90}?\(\s*M\s*\+\s*(?P<ion>H|Na|K)\s*\+\s*\)"
    r"[^;\n]{0,45}?(?i:calcd?\.?|calculated)\s*(?i:for\s+)?"
    r"(?P<formula>(?:[A-Z][a-z]?\d*){2,})\b"
)
_EI_MOLECULAR_FORMULA = re.compile(
    r"\b(?i:HR[- ]?MS)\s*\(\s*EI\s*\+\s*\)\s*:\s*(?i:m/z)\s+(?i:for)\s+"
    r"(?P<formula>(?:[A-Z][a-z]?\d*){2,})\s*\[M\]\+\s*(?i:calcd?\.?)"
)
_NEGATIVE_ADDUCT_FIRST_FORMULA = re.compile(
    r"\b(?i:HR[- ]?MS)[^;\n]{0,90}?\[M\s*-\s*H\]\s*[-−]\s*"
    r"(?i:calcd?\.?|calculated)\s+(?i:for)\s+(?P<formula>(?:[A-Z][a-z]?\d*){2,})\b"
)
_PRODUCT_SECTION = re.compile(r"^\s*Product\s+(?P<label>[1-9]\d{0,2}[a-z]{0,3})\s*$", re.I)
_SI_CHARACTERIZATION_HEADING = re.compile(
    r"^\s*(?P<label>[1-9]\d{0,2}[a-z]{0,3})\s*:\s*[^\n]{0,180}\bmg\b[^\n]{0,180}\byield\b", re.I
)
_SI_NUMBERED_HEADING = re.compile(r"^\s*[1-9]\d{0,2}[a-z]{0,3}\s*:", re.I)
_PRODUCT = re.compile(
    r"\b(?:afford(?:ed)?|give|gave|yielded)\s+(?:compound\s+)?"
    r"(?P<label>(?:s?[1-9]\d{0,2}[a-z]?|[a-z][1-9]\d{0,2}))"
    r"(?:\s*\(|\s+as\s+[^.;\n]{1,100}\bin\s+\d+(?:\.\d+)?%\s+yield\b)",
    re.I,
)
_ARTICLE_PRODUCT = re.compile(
    r"^([^:%;\n]{3,300}?)\s+\((?P<label>[1-9]\d{0,2}[a-z]{0,3})\)[.:]\s+"
    r"The title compound was prepared\b", re.I
)
_ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*)")
_ADDUCT = re.compile(r"\[M([+-])(Na|H|K)\]([+\-−])")


def _composition(formula):
    pieces = _ELEMENT.findall(formula)
    atoms = Counter()
    if not pieces or "".join(symbol + count for symbol, count in pieces) != formula:
        return None
    for symbol, count in pieces:
        atoms[symbol] += int(count or 1)
    return atoms


def _plausible_claimed_mass(formula, text_after, *, charge=1):
    """Abstain when an adjacent numeric calculated mass contradicts the formula."""
    match = re.match(r"[\s,:]+(\d+\.\d{2,})\b", text_after)
    if not match:
        return True
    atoms = _composition(formula)
    if not atoms:
        return False
    table = Chem.GetPeriodicTable()
    try:
        with rdBase.BlockLogs():
            exact = sum(table.GetMostCommonIsotopeMass(element) * count for element, count in atoms.items())
    except (RuntimeError, ValueError):
        return False
    # Formulas here represent singly charged ions; account for electron mass.
    return abs(float(match.group(1)) - (exact - charge * 0.00054858)) <= 0.01


def neutral_hrms_formula(text):
    claims = [*_FORMULA.finditer(text), *_ADDUCT_FIRST_FORMULA.finditer(text), *_PAREN_ADDUCT_FORMULA.finditer(text),
              *_EI_MOLECULAR_FORMULA.finditer(text), *_NEGATIVE_ADDUCT_FIRST_FORMULA.finditer(text)]
    if len(claims) != 1:
        return None
    claim, = claims
    atoms = _composition(claim["formula"])
    if atoms is None:
        return None
    if claim.re is _NEGATIVE_ADDUCT_FIRST_FORMULA:
        if not _plausible_claimed_mass(claim["formula"], text[claim.end():], charge=-1):
            return None
        atoms["H"] += 1
        return claim, dict(atoms)
    if claim.re is _EI_MOLECULAR_FORMULA:
        if not _plausible_claimed_mass(claim["formula"], text[claim.end():]):
            return None
        return claim, dict(atoms)
    if claim.re is _PAREN_ADDUCT_FORMULA:
        if not _plausible_claimed_mass(claim["formula"], text[claim.end():]):
            return None
        atoms[claim["ion"]] -= 1
        return (claim, dict(+atoms)) if all(count >= 0 for count in atoms.values()) else None
    adduct = "".join(claim["adduct"].split()).replace("−", "-")
    sign, ion, charge = _ADDUCT.fullmatch(adduct).groups()
    stated_charge = claim.groupdict().get("formula_charge", charge).replace("−", "-")
    if stated_charge != charge or (sign == "+" and charge != "+") or (sign == "-" and (ion != "H" or charge == "+")):
        return None
    atoms[ion] += -1 if sign == "+" else 1
    if any(count < 0 for count in atoms.values()):
        return None
    return claim, dict(+atoms)


def _source_formulas(paragraphs, normalize_label):
    candidates = defaultdict(list)
    si_heading = None
    for index, paragraph in enumerate(paragraphs):
        text = paragraph["text"]
        if paragraph["doc"].startswith("si"):
            product_pattern = _PRODUCT
            pages = paragraph.get("pages") or []
            heading = _SI_CHARACTERIZATION_HEADING.match(text)
            if heading and len(pages) == 1:
                si_heading = {"doc": paragraph["doc"], "page": pages[0], "label": normalize_label(heading["label"]),
                              "id": paragraph["id"], "quote": heading[0], "distance": 0}
            elif _SI_NUMBERED_HEADING.match(text):
                si_heading = None
            elif si_heading:
                si_heading["distance"] += 1
                if (paragraph["doc"] != si_heading["doc"] or pages != [si_heading["page"]]
                        or si_heading["distance"] > 30):
                    si_heading = None
        elif paragraph["doc"] == "main":
            product_pattern = _ARTICLE_PRODUCT
            si_heading = None
        else:
            si_heading = None
            continue
        source = neutral_hrms_formula(text)
        continuation = None
        if (source is None and re.search(r"\bHR[- ]?MS\b", text, re.I) and index + 1 < len(paragraphs)):
            following = paragraphs[index + 1]
            next_text = following.get("text") or ""
            if (following.get("doc") == paragraph["doc"] and following.get("pages") == paragraph.get("pages")
                    and len(paragraph.get("pages") or []) == 1
                    and re.match(r"^\s*(?:for\s+)?(?:[A-Z][a-z]?\d*){2,}\b", next_text)):
                combined = text + " " + next_text
                joined_source = neutral_hrms_formula(combined)
                if joined_source and joined_source[0].start() < len(text) < joined_source[0].end():
                    source = joined_source
                    continuation = following
        if source is None:
            continue
        formula, atoms = source
        labels = {normalize_label(m["label"]) for m in product_pattern.finditer(text, 0, formula.start())} - {None}
        if not labels and si_heading and si_heading["label"]:
            labels = {si_heading["label"]}
        section = _PRODUCT_SECTION.fullmatch(paragraph.get("section") or "") if paragraph["doc"].startswith("si") else None
        if not labels and section and len(paragraph.get("pages") or []) == 1:
            labels = {normalize_label(section["label"])} - {None}
        if len(labels) != 1:
            continue
        label, = labels
        evidence = {"neutral_atoms": atoms, "paragraph_id": paragraph["id"],
                    "pages": paragraph["pages"], "quote": formula[0]}
        if section and normalize_label(section["label"]) == label and not si_heading and not product_pattern.search(text, 0, formula.start()):
            evidence["section_heading"] = section[0]
        if continuation is not None:
            evidence["quote"] = text[formula.start():]
            evidence["continuation_paragraph_id"] = continuation["id"]
            evidence["continuation_quote"] = continuation["text"][:formula.end() - len(text) - 1]
        if si_heading and label == si_heading["label"] and not _PRODUCT.search(text, 0, formula.start()):
            evidence["heading_id"] = si_heading["id"]
            evidence["heading_quote"] = si_heading["quote"]
        candidates[label].append(evidence)
    return {label: evidence for label, evidence in candidates.items()
            if all(item["neutral_atoms"] == evidence[0]["neutral_atoms"] for item in evidence)}


def annotate_product_formulas(document, normalize_label):
    """Flag disagreements for review while preserving the source claim and extracted graph."""
    source = _source_formulas(document["paragraphs"], normalize_label)
    counts = {"referenced_labels": len(source), "checked_products": 0, "disagreements": 0}
    with rdBase.BlockLogs():
        for row in document["reactions"]:
            if row.get("proposed_step"):
                continue
            for product in row.get("products") or []:
                label = normalize_label(product.get("label"))
                smiles = product.get("smiles")
                if label not in source or not isinstance(smiles, str) or "." in smiles or "*" in smiles:
                    continue
                molecule = Chem.MolFromSmiles(smiles) if smiles else None
                if molecule is None or Chem.GetFormalCharge(molecule):
                    continue
                observed = CalcMolFormula(molecule)
                atoms = _composition(observed)
                if atoms is None:
                    continue
                evidence = source[label]
                matches = dict(atoms) == evidence[0]["neutral_atoms"]
                product["formula_check"] = {"matches": matches, "smiles_formula": observed, "sources": evidence}
                counts["checked_products"] += 1
                counts["disagreements"] += not matches
    return counts
