"""Bind native RxnIM graphs to source-backed SI procedures."""

from collections import defaultdict
from pathlib import Path
import re
from subprocess import SubprocessError, check_output

from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from pdf_formula_qc import _composition, neutral_hrms_formula
from pdf_targeted import _file_sha256


_SYNTHESIS_HEADING = re.compile(
    r"^\s*Synthesis of (?P<label>[1-9]\d{0,2}[a-z]{0,3})\.(?:\s*\d+)?\s*$", re.I | re.M
)


def _matches_known_precursor(row, template):
    known = {_canonical(part.get("smiles")) for part in row.get("reactants", [])} - {None}
    drawn = {_canonical(part.get("smiles")) for part in template.get("reactants", [])} - {None}
    return bool(known) and known <= drawn


def _molecule(smiles):
    if not isinstance(smiles, str) or not smiles or "." in smiles or "*" in smiles:
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) or any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        return None
    return mol


def _canonical(smiles):
    mol = _molecule(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def _formula_for_procedure(first, following, label):
    headings = list(_SYNTHESIS_HEADING.finditer(first))
    matching = [i for i, entry in enumerate(headings) if entry["label"].lower() == label.lower()]
    if len(matching) != 1:
        return None
    i, = matching
    if i + 1 < len(headings):
        region = first[headings[i].end():headings[i + 1].start()]
    else:
        next_heading = _SYNTHESIS_HEADING.search(following)
        region = first[headings[i].end():]
        if not re.search(r"\bHR[- ]?MS\b", region, re.I) and next_heading:
            region += following[:next_heading.start()]
    result = neutral_hrms_formula(" ".join(region.split()))
    if result is None:
        return None
    match, atoms = result
    return match[0], atoms


def _read_formula(sources, tag, page, label, readouts):
    key = (tag, page)
    if key not in readouts:
        text = check_output(["pdftotext", "-f", str(page), "-l", str(page + 1),
                             "-layout", str(sources[tag]), "-"], text=True, timeout=30)
        readouts[key] = (text.split("\f") + [""])[:2]
    return _formula_for_procedure(*readouts[key], label)


def attach_si_procedure_graphs(rows, document, sources, images, predict):
    """Add a graph only for a sole product with a matching precursor and printed formula."""
    paragraphs = {entry["id"]: entry for entry in document["paragraphs"] if entry.get("source_figure_id")}
    counts = defaultdict(int)
    readouts = {}
    for row in rows:
        source = paragraphs.get((row.get("evidence") or {}).get("source_id"))
        products = row.get("products") or []
        if source is None or len(products) != 1:
            continue
        product, = products
        label = product.get("label")
        if product.get("smiles") or not label:
            continue
        tag, figure_id, (page,) = source["doc"], source["source_figure_id"], source["pages"]
        if figure_id not in images or tag not in sources:
            continue
        try:
            formula = _read_formula(sources, tag, page, label, readouts)
            if formula is None:
                counts["missing_formula"] += 1
                continue
            image = images[figure_id]
            digest = _file_sha256(image)
            templates = predict(image)
        except (OSError, SubprocessError, RuntimeError, ValueError) as exc:
            counts["read_errors"] += 1
            product["si_procedure_graph"] = {"status": "review", "figure_id": figure_id,
                                             "reason": f"{type(exc).__name__}: {str(exc)[:180]}"}
            continue
        quote, atoms = formula
        provenance = {"status": "review", "figure_id": figure_id, "doc": tag, "page": page,
                      "image_sha256": digest, "hrms_quote": quote, "neutral_atoms": atoms}
        product["si_procedure_graph"] = provenance
        if (len(templates) != 1 or len(templates[0].get("products") or []) != 1
                or not _matches_known_precursor(row, templates[0])):
            provenance["reason"] = "reaction roles or precursor disagree"
            counts["unverified_pair"] += 1
            continue
        molecule = _molecule(templates[0]["products"][0].get("smiles"))
        observed = CalcMolFormula(molecule) if molecule is not None else None
        provenance["observed_formula"] = observed
        if observed is None or _composition(observed) != atoms:
            provenance["reason"] = "product formula or valence disagrees"
            counts["formula_disagreement"] += 1
            continue
        product["smiles"] = Chem.MolToSmiles(molecule)
        product["smiles_source"] = "RxnIM SI procedure drawing with HRMS formula check"
        product.pop("smiles_unresolved", None)
        provenance["status"] = "formula_matched"
        counts["attached"] += 1
    return dict(counts)


def audit_si_procedure_graphs(document, sources, image_root):
    """Recheck attached structures and the recorded source bindings during batch audit."""
    paragraphs = {entry["id"]: entry for entry in document["paragraphs"] if entry.get("source_figure_id")}
    figures = {entry["figure_id"]: entry for entry in document["figures"]}
    readouts = {}
    attached = 0
    for row in document["reactions"]:
        for product in row.get("products") or []:
            graph = product.get("si_procedure_graph")
            if graph is None:
                continue
            source = paragraphs.get((row.get("evidence") or {}).get("source_id"))
            figure_id = graph.get("figure_id")
            figure = figures.get(figure_id)
            if not source or source["source_figure_id"] != figure_id or not figure:
                raise ValueError("SI procedure structure does not match its crop paragraph")
            if graph.get("status") == "review":
                if product.get("smiles"):
                    raise ValueError("Unresolved SI procedure structure has an exported graph")
                continue
            tag, page = figure["doc"], figure["page"]
            molecule = _molecule(product.get("smiles"))
            expected = (graph.get("hrms_quote"), graph.get("neutral_atoms"))
            try:
                observed_source = _read_formula(sources, tag, page, product.get("label", ""), readouts)
            except SubprocessError as exc:
                raise ValueError(f"Cannot read the SI procedure formula for {figure_id}") from exc
            if (graph.get("status") != "formula_matched" or source["doc"] != tag or source["pages"] != [page]
                    or graph.get("doc") != tag or graph.get("page") != page or molecule is None
                    or _composition(CalcMolFormula(molecule)) != expected[1]
                    or CalcMolFormula(molecule) != graph.get("observed_formula")
                    or _file_sha256(Path(image_root) / figure["image"]) != graph.get("image_sha256")
                    or observed_source != expected):
                raise ValueError(f"SI procedure structure provenance differs for {figure_id}")
            attached += 1
    if attached != document["summary"].get("si_procedure_graphs", {}).get("attached", 0):
        raise ValueError("SI procedure structure count differs from the extraction summary")
