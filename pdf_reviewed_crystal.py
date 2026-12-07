"""Apply explicitly reviewed crystal assignments to uniquely identified products."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula


def _digest(path):
    with Path(path).open("rb") as source:
        digest = sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reference_records(path, document, out_dir):
    """Validate document and image identities and the printed deposition locator."""
    spec = json.loads(Path(path).read_bytes())
    sources = {item["doc"]: item for item in document["document"]["files"]}
    if (not isinstance(spec, dict) or not isinstance(spec.get("products"), list) or not spec["products"]
            or _digest(sources["main"]["path"]) != spec.get("article_sha256")):
        raise ValueError("Reviewed crystal spec does not match the article")
    figures = {figure["figure_id"]: figure for figure in document["figures"]}
    records = {}
    crop_hashes = {}
    source_hashes = {}
    pages = {}
    for entry in spec["products"]:
        if not isinstance(entry, dict):
            raise ValueError("Invalid reviewed crystal product")
        figure_id, label, doc = (entry.get(key) for key in ("figure_id", "label", "si_doc"))
        page, deposition = entry.get("si_page"), entry.get("ccdc")
        if (not isinstance(figure_id, str) or not isinstance(label, str) or not re.fullmatch(r"[1-9]\d{0,2}[a-z]{0,3}", label)
                or not isinstance(doc, str) or not doc.startswith("si") or doc not in sources
                or type(page) is not int or not 1 <= page <= sources[doc]["pages"]
                or type(deposition) is not int or deposition <= 0):
            raise ValueError(f"Invalid reviewed crystal identity for {figure_id!r}")
        key = figure_id, label
        figure = figures.get(figure_id)
        if key in records or not figure or figure["doc"] != "main":
            raise ValueError(f"Invalid or duplicate reviewed crystal target {key!r}")
        if figure_id not in crop_hashes:
            crop_hashes[figure_id] = _digest(Path(out_dir) / figure["image"])
        if doc not in source_hashes:
            source_hashes[doc] = _digest(sources[doc]["path"])
        if (crop_hashes[figure_id] != entry.get("crop_sha256")
                or source_hashes[doc] != entry.get("si_sha256")):
            raise ValueError(f"Reviewed crystal source or crop checksum differs for {key!r}")
        quote = entry.get("quote", f"Absolute configuration of {label} (CCDC {deposition})")
        if (not isinstance(quote, str) or not re.search(rf"\b{re.escape(label)}\b", quote)
                or not re.search(rf"\bCCDC\s+{deposition}\b", quote, re.I)):
            raise ValueError(f"Reviewed crystal quote lacks the product label or deposition for {key!r}")
        quote = " ".join(quote.split())
        if (doc, page) not in pages:
            text = subprocess.check_output(["pdftotext", "-f", str(page), "-l", str(page), "-layout",
                                            sources[doc]["path"], "-"], text=True, timeout=30)
            pages[doc, page] = " ".join(text.split())
        if pages[doc, page].count(quote) != 1:
            raise ValueError(f"Reviewed crystal deposition is absent or ambiguous for {key!r}")
        smiles = entry.get("smiles")
        molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and "." not in smiles and "*" not in smiles else None
        centres = Chem.FindMolChiralCenters(molecule, includeUnassigned=True, useLegacyImplementation=False) if molecule else []
        if (not centres or any(assignment == "?" for _, assignment in centres)
                or CalcMolFormula(molecule) != entry.get("formula")):
            raise ValueError(f"Invalid reviewed crystal structure for {key!r}")
        records[key] = {
            "smiles": Chem.MolToSmiles(molecule),
            "evidence": {
                "si_doc": doc, "si_page": page, "si_sha256": source_hashes[doc], "ccdc": deposition,
                "quote": quote, "crop_sha256": crop_hashes[figure_id], "formula": entry["formula"],
            },
        }
    return records


def apply_reviewed_crystals(path, document, out_dir, *, verify=False):
    """Apply or audit the pinned replacements. Preserve the previous graph and provenance."""
    records = _reference_records(path, document, out_dir)
    targets = defaultdict(list)
    for row in document["reactions"]:
        for product in row.get("products") or ():
            if not isinstance(product, dict):
                continue
            key = row.get("figure_id"), product.get("label")
            if key in records and not row.get("proposed_step"):
                targets[key].append(product)
            elif verify and ("crystal_reference" in product or product.get("smiles_source") == "publisher crystallography"):
                raise ValueError(f"Unpinned reviewed crystal target {key!r}")
    if targets.keys() != records.keys() or any(len(products) != 1 for products in targets.values()):
        raise ValueError("Reviewed crystal products did not match unique extraction rows")
    for key, record in records.items():
        product, = targets[key]
        if verify:
            observed = product.get("crystal_reference") or {}
            if (product.get("smiles") != record["smiles"] or product.get("smiles_source") != "publisher crystallography"
                    or not isinstance(observed.get("previous_structure"), dict)
                    or {field: value for field, value in observed.items() if field != "previous_structure"}
                    != record["evidence"]):
                raise ValueError(f"Reviewed crystal result differs from its pinned spec for {key!r}")
            continue
        previous = {field: product.pop(field) for field in (
            "smiles", "smiles_source", "label_structure_from", "scope_graph_confirmation", "formula_check",
        ) if field in product}
        product.update(smiles=record["smiles"], smiles_source="publisher crystallography",
                       crystal_reference={**record["evidence"], "previous_structure": previous})
    return len(records)
