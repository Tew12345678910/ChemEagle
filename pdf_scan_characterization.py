"""Conservative source-linked observations from scanned characterization pages."""

from copy import deepcopy
from hashlib import sha256
import re
import subprocess


_HEADING = re.compile(
    r"\((?P<label>\d{1,3}[a-z]{1,3})\)[^\n;]{0,30}?\byield\s*[:=]\s*"
    r"(?P<approx>ca\.?|approx(?:imately)?\.?|~)?\s*(?P<value>\d{1,3}(?:\.\d+)?)\s*%", re.I,
)
_VALUE = re.compile(r"\s*(?:(ca\.?|approx(?:imately)?\.?|~)\s*)?(\d{1,3}(?:\.\d+)?)\s*%\s*", re.I)
_GCMS = re.compile(r"\bGC\s*[-–]?\s*MS\b", re.I)


def _headings(text):
    found = {}
    for line in (text or "").splitlines():
        match = _HEADING.search(line)
        if not match or float(match["value"]) > 100:
            continue
        label = match["label"].lower()
        yield_clause = line[match.end():].split(";", 1)[0]
        found.setdefault(label, []).append({"value": float(match["value"]),
            "approx": bool(match["approx"]), "gcms": bool(_GCMS.search(yield_clause)), "line": line.strip()})
    return found


def ocr_characterization_text(image):
    """Read two layouts; a failed pass cannot supply a corroborated observation."""
    texts = []
    for mode in (3, 6):
        try:
            result = subprocess.run(["tesseract", str(image), "stdout", "--psm", str(mode)],
                                    capture_output=True, text=True, check=True, timeout=25)
        except (OSError, subprocess.SubprocessError, UnicodeError):
            return None
        texts.append(result.stdout)
    return texts


def scan_characterization(row, figure, image, ocr_texts):
    """Return an OCR-corroborated yield observation, or None without changing the input."""
    if (not str(figure.get("doc") or "").startswith("si")
            or figure.get("detector_label") != "raster_page" or row.get("reactants")
            or row.get("proposed_step") or len(row.get("products") or ()) != 1
            or not isinstance(ocr_texts, (tuple, list)) or len(ocr_texts) != 2):
        return None
    product = row["products"][0]
    if not isinstance(product, dict):
        return None
    label = str(product.get("label") or "").strip().lower()
    entry = str(row.get("entry") or "").strip().lower()
    if entry and entry != label:
        return None
    if row.get("doc_reaction_id") and not str(row["doc_reaction_id"]).startswith(f'{figure["figure_id"]}:'):
        return None
    evidence = row.get("evidence") or {}
    if evidence.get("source_id") != "image":
        return None
    yields = [item for item in row.get("additional_info") or () if item.get("role") == "yield"]
    if len(yields) != 1 or not (value := _VALUE.fullmatch(str(yields[0].get("text") or ""))):
        return None
    readings = [_headings(text).get(label, []) for text in (*ocr_texts, evidence.get("quote") or "")]
    if any(len(matches) != 1 for matches in readings):
        return None
    records = [matches[0] for matches in readings]
    triples = [(x["value"], x["approx"], x["gcms"]) for x in records]
    if len(set(triples)) != 1 or (float(value[2]), bool(value[1])) != triples[0][:2]:
        return None
    basis = str(yields[0].get("basis") or "")
    if basis and not _GCMS.search(basis):
        return None
    if bool(_GCMS.search(basis)) != triples[0][2]:
        return None
    try:
        image_sha = sha256(image.read_bytes()).hexdigest()
    except OSError:
        return None
    source = {"source": "scan OCR and figure", "figure_id": figure["figure_id"],
              "image_sha256": image_sha, "ocr_quotes": [x["line"] for x in records[:2]],
              "model_quote": evidence["quote"]}
    if isinstance(row.get("doc_reaction_id"), str) and row["doc_reaction_id"]:
        source["source_reaction_id"] = row["doc_reaction_id"]
    return {"entry": label, "doc": figure["doc"], "page": figure["page"],
            "products": [deepcopy(product)], "additional_info": [deepcopy(yields[0])],
            "evidence": source}
