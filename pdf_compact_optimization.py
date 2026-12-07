"""Source-reviewed compact extraction for figures with a shared optimization reaction."""

from base64 import b64encode
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from math import ceil, floor, isfinite
from pathlib import Path
import re
from subprocess import CalledProcessError, check_output
from time import monotonic
import unicodedata

import llm_client as llm
from performance_profile import pdf_stage
from pdf_layout_bundle import _pixel_hash
from pdf_targeted import _cached_response, _file_sha256, _response_cache_key


class CompactOptimizationError(ValueError):
    """The compact response failed the reviewed optimization contract."""


PROMPT = """Extract the performed optimization experiments printed in this figure. Use source context to interpret the
figure. Ignore outcomes present only in context. The image includes a common reaction and a grid varying its conditions.
Preserve every explicitly measured yield, including separately printed time, light-source and footnoted variants.
Preserve names or formulas of drawn promoters and the printed sources of measurement when available.
Copy exact concise evidence from the image. Use null for an uncertain molecule name or structure.
Use JSON with these keys:
reactants and products: arrays of common molecules, with keys label, name, smiles.
basis: default measurement basis as printed, or null.
conditions: array of common conditions as [role,text].
rows: array of objects, each with promoter (what distinguishes the cell), yield (as printed), quote (short exact
text), and conditions (an array of [role,text] for that row's overrides only, or empty). Use the same condition role
as in the common conditions when a condition changes. If a yield has a different measurement basis, add row key basis.
If a row uses different molecules, add its reactants or products array explicitly.
Never infer a measurement basis for a footnote whose text is outside this crop and absent from context.
Represent the variants separately and keep explicit uncertainty. Return just one JSON object."""

_HASH = re.compile(r"[a-f0-9]{64}")
_YIELD = re.compile(r"(?P<value>\d{1,3}(?:\.\d+)?)\s*%\s*(?P<marker>[a-z])?")
_NUMBERED_YIELD = re.compile(r"(?P<bound>[<>≤≥])?\s*(?P<value>\d{1,3}(?:\.\d+)?)\s*%?")
_ENTRY = re.compile(r"[1-9]\d*(?P<marker>[a-z])?")


def _words(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _alias(value):
    return re.sub(r"[^a-z0-9]", "", _words(value))


def _measurement(value, *, numbered=False):
    normalized = _words(value) if isinstance(value, str) else ""
    if numbered:
        if normalized in {"trace", "traces", "nd"}:
            return value.strip(), None
        match = _NUMBERED_YIELD.fullmatch(normalized)
        if match and 0 <= float(match["value"]) <= 100:
            return f'{match["bound"] or ""}{match["value"]}%', None
        raise CompactOptimizationError("Optimization yield is invalid")
    match = _YIELD.fullmatch(normalized)
    if not match or not 0 <= float(match["value"]) <= 100:
        raise CompactOptimizationError("Optimization yield is invalid")
    return f'{match["value"]}%', match["marker"]


def _side(molecules):
    from rdkit import Chem, rdBase

    if not isinstance(molecules, list) or not molecules:
        raise CompactOptimizationError("Expected the shared reaction participants")
    structures = {}
    with rdBase.BlockLogs():
        for item in molecules:
            if not isinstance(item, dict) or not isinstance(label := item.get("label"), str) or not label:
                raise CompactOptimizationError("Unlabeled shared participant")
            smiles = item.get("smiles")
            mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and "*" not in smiles else None
            if mol is None or label in structures:
                raise CompactOptimizationError("Unresolved or duplicate shared structure")
            structures[label] = Chem.MolToSmiles(mol)
    return structures


def _drawn_reactants(spec):
    return [item for item in spec["reactants"] if item["label"] not in spec.get("printed_reactants", {})]


def _formula_counts(formula):
    pattern = re.compile(r"([A-Z][a-z]?)([1-9]\d*)?")
    if not isinstance(formula, str) or not re.fullmatch(r"(?:[A-Z][a-z]?(?:[1-9]\d*)?)+", formula):
        return None
    atoms = Counter()
    for element, count in pattern.findall(formula):
        atoms[element] += int(count) if count else 1
    return atoms


def _validate_printed_reactants(spec, figure_id):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    notes = spec["printed_reactants"]
    reviewed = _side(spec["reactants"])
    if not isinstance(notes, dict) or not notes or not notes.keys() < reviewed.keys() or "native_numbered_table" not in spec:
        raise ValueError(f"Invalid reviewed printed reactants for {figure_id}")
    for label, note in notes.items():
        if (not isinstance(note, dict) or type(note.get("page")) is not int or note["page"] < 1
                or not isinstance(note.get("quote"), str) or not isinstance(note.get("formula"), str)
                or not _condition_agrees(note["quote"], note["formula"]) or not _formula_counts(note["formula"])
                or _formula_counts(note["formula"]) != _formula_counts(CalcMolFormula(Chem.MolFromSmiles(reviewed[label])))):
            raise ValueError(f"Invalid reviewed printed reactant {label} for {figure_id}")


def _validate_isocyanide_sources(spec, figure_id):
    notes = spec.get("isocyanide_sources", {})
    drawn = {item["label"]: item for item in _drawn_reactants(spec)}
    if (not isinstance(notes, dict) or not notes.keys() <= drawn.keys()
            or notes.keys() & set(spec.get("unspecified_double_bond_labels", []))):
        raise ValueError(f"Invalid reviewed isocyanides for {figure_id}")
    for label, note in notes.items():
        expected_name = drawn[label].get("name")
        if (not isinstance(note, dict) or type(note.get("page")) is not int or note["page"] < 1
                or not isinstance(note.get("doc"), str) or not note["doc"]
                or not isinstance(note.get("quote"), str) or not isinstance(expected_name, str)
                or not re.search(r"isocyan(?:o|ide)", _words(expected_name))
                or not _condition_agrees(note["quote"], expected_name)
                or not _HASH.fullmatch(str(note.get("source_sha256", "")))):
            raise ValueError(f"Invalid reviewed isocyanide {label} for {figure_id}")


def load_optimization_specs(path, *, draft=False):
    specs = json.loads(Path(path).read_bytes())
    if not isinstance(specs, dict) or not specs:
        raise ValueError("An optimization spec must name at least one figure")
    for figure_id, spec in specs.items():
        if not isinstance(spec, dict) or any(not _HASH.fullmatch(str(spec.get(key, "")))
                                             for key in ("image_sha256", "source_sha256")):
            raise ValueError(f"Invalid optimization crop or source hash for {figure_id}")
        for side in ("reactants", "products"):
            _side(spec.get(side))
        if "printed_reactants" in spec:
            _validate_printed_reactants(spec, figure_id)
        unspecified = spec.get("unspecified_double_bond_labels", [])
        if (not isinstance(unspecified, list) or not all(isinstance(label, str) for label in unspecified)
                or len(set(unspecified)) != len(unspecified) or not set(unspecified) <= _side(_drawn_reactants(spec)).keys()):
            raise ValueError(f"Invalid source-reviewed unspecified double bonds for {figure_id}")
        if "isocyanide_sources" in spec:
            _validate_isocyanide_sources(spec, figure_id)
        if "native_header" in spec:
            header = spec["native_header"]
            if (not draft or not isinstance(header, dict) or "native_product" in spec
                    or not isinstance(header.get("product_label"), str)
                    or header["product_label"] not in _side(spec["products"])):
                raise ValueError(f"Invalid unfinished native optimization header for {figure_id}")
        if "model" in spec and (not isinstance(spec["model"], str)
                                or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/@-]{0,99}", spec["model"])):
            raise ValueError(f"Invalid compact optimization model for {figure_id}")
        if (native := spec.get("native_product")) is not None:
            if (not isinstance(native, dict) or native.get("kind") != "original RxnIM optimization header"
                    or native.get("source_crop_sha256") != spec["image_sha256"]
                    or not _HASH.fullmatch(str(native.get("header_pixel_sha256", "")))
                    or not _HASH.fullmatch(str(native.get("checkpoint_sha256", "")))
                    or not isinstance(native.get("producer"), dict)
                    or not all(isinstance(native["producer"].get(key), str) and native["producer"][key]
                               for key in ("job_id", "gpu"))):
                raise ValueError(f"Invalid native product evidence for {figure_id}")
            product = _side([native.get("product")])
            if any(_side(spec["products"]).get(label) != graph for label, graph in product.items()):
                raise ValueError(f"Native product evidence disagrees with the reviewed structure for {figure_id}")
            if "reactants" in native and _side(native["reactants"]) != _side(_drawn_reactants(spec)):
                raise ValueError(f"Native reactant evidence disagrees with the reviewed structures for {figure_id}")
            for item in native.get("reactants", []):
                if "raw_abbreviation" in item and (item["raw_abbreviation"] != "[NC]" or "raw_smiles" not in item):
                    raise ValueError(f"Invalid native reactant abbreviation for {figure_id}")
                if "raw_smiles" in item:
                    correction = _correct_native_reactant(item, spec, item["raw_smiles"], item["smiles"])
                    if correction != item["smiles"]:
                        raise ValueError(f"Invalid native reactant correction for {figure_id}")
        rows = spec.get("rows")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Missing optimization rows for {figure_id}")
        numbered = isinstance(rows[0], dict) and "entry" in rows[0]
        if (not _reviewed_conditions(spec.get("shared_conditions")) or "basis" not in spec
                or (not (numbered and spec["basis"] is None)
                    and (not isinstance(spec["basis"], str) or not spec["basis"].strip()))):
            raise ValueError(f"Missing reviewed optimization basis or conditions for {figure_id}")
        entries = set()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"Invalid reviewed optimization row for {figure_id}")
            if numbered:
                entry = row.get("entry")
                if (not isinstance(entry, str) or not _ENTRY.fullmatch(entry) or entry in entries
                        or "promoter" in row):
                    raise ValueError(f"Invalid or duplicate reviewed entry for {figure_id}")
                entries.add(entry)
            elif "entry" in row or not re.fullmatch(r"[a-z0-9]+", str(row.get("promoter", ""))):
                raise ValueError(f"Invalid reviewed promoter for {figure_id}")
            _measurement(row.get("yield"), numbered=numbered)
            conditions = row.get("conditions", {})
            if not _reviewed_conditions(conditions):
                raise ValueError(f"Invalid reviewed row conditions for {figure_id}")
            if "basis_source" in row:
                note = row["basis_source"]
                if (not numbered or not isinstance(note, dict) or type(note.get("page")) is not int
                        or note["page"] < 1 or not isinstance(note.get("quote"), str)
                        or not isinstance(note.get("basis"), str) or not note["basis"].strip()
                        or not note["quote"].strip()):
                    raise ValueError(f"Invalid reviewed optimization row basis for {figure_id}")
        if "native_numbered_table" in spec:
            grid = spec["native_numbered_table"]
            roles = grid.get("condition_roles") if isinstance(grid, dict) else None
            if (not numbered or not isinstance(roles, list) or not roles
                    or not all(isinstance(role, str) and role.strip() for role in roles)
                    or len(roles) != len(set(roles)) or not _reviewed_native_layout(grid, spec["basis"])):
                raise ValueError(f"Invalid reviewed native optimization grid for {figure_id}")
            _validate_native_entry_footnotes(grid, rows, figure_id)
            _validate_numbered_cell_notes(grid, rows, figure_id)
        elif any({"blank_conditions", "yield_footnote", "condition_footnotes"} & row.keys() for row in rows):
            raise ValueError(f"Reviewed numbered cell notes need a native optimization grid for {figure_id}")
        if "_native_table_result" in spec:
            raise ValueError(f"Native optimization rows must be read from the PDF for {figure_id}")
        footnotes = spec.get("footnotes", {})
        if not isinstance(footnotes, dict) or set(footnotes) != {
                marker for row in rows if (marker := _measurement(row["yield"], numbered=numbered)[1])}:
            raise ValueError(f"Missing or unexpected optimization footnotes for {figure_id}")
        for marker, note in footnotes.items():
            if (not isinstance(note, dict) or type(note.get("page")) is not int or note["page"] < 1
                    or not re.fullmatch(r"\d+(?:\.\d+)? mmol", str(note.get("scale", "")))
                    or note.get("basis") != "isolated yield"):
                raise ValueError(f"Invalid optimization footnote {marker} for {figure_id}")
    return specs


def _reviewed_conditions(conditions):
    return isinstance(conditions, dict) and all(isinstance(value, str) and value.strip() for value in conditions.values())


def _entry_marker(entry):
    match = _ENTRY.fullmatch(entry)
    return match["marker"] if match else None


def _reviewed_native_layout(grid, basis):
    if "infer_layout" in grid:
        return grid["infer_layout"] is True and "header" not in grid and "footer" not in grid
    footer = grid.get("footer")
    return (isinstance(grid.get("header"), str) and grid["header"].strip()
            and isinstance(footer, list) and footer and all(isinstance(line, str) and line.strip() for line in footer)
            and (basis is None or _condition_agrees(" ".join(footer), basis)))


def _validate_native_entry_footnotes(grid, rows, figure_id):
    notes = grid.get("entry_footnotes", {})
    markers = {marker for row in rows if (marker := _entry_marker(row["entry"]))}
    if not isinstance(notes, dict) or set(notes) != markers:
        raise ValueError(f"Missing or unexpected native optimization entry footnotes for {figure_id}")
    footer = _words(" ".join(grid.get("footer", [])))
    for marker, note in notes.items():
        if (not isinstance(note, dict) or not isinstance(note.get("quote"), str)
                or not _words(note["quote"]).startswith(marker)
                or (not grid.get("infer_layout") and _words(note["quote"]) not in footer)
                or not _reviewed_conditions(note.get("conditions")) or not note["conditions"]):
            raise ValueError(f"Invalid native optimization entry footnote {marker} for {figure_id}")
    for row in rows:
        entry_note = notes.get(_entry_marker(row["entry"]), {})
        columns = set(grid["condition_roles"])
        blanks = row.get("blank_conditions", [])
        cell_notes = grid.get("condition_footnotes", {})
        if (not isinstance(blanks, list) or not all(isinstance(role, str) for role in blanks)
                or len(set(blanks)) != len(blanks) or not set(blanks) <= columns):
            raise ValueError(f"Invalid reviewed blank cells for {figure_id}")
        overrides = entry_note.get("conditions", {})
        expected = row.get("conditions", {})
        cell_overrides = _condition_footnote_overrides(row, cell_notes, columns, figure_id)
        merged = {**overrides, **cell_overrides}
        if (columns & merged.keys() or overrides.keys() & cell_overrides.keys()
                or expected.keys() != (columns - set(blanks)).union(merged)
                or any(not _row_condition_agrees(role, expected.get(role), cell, numbered=True)
                       for role, cell in merged.items())):
            raise ValueError(f"Reviewed native optimization row conditions do not match the grid for {figure_id}")


def _condition_footnote_overrides(row, notes, columns, figure_id):
    anchors = row.get("condition_footnotes", {})
    if not isinstance(notes, dict) or not isinstance(anchors, dict) or not anchors.keys() <= columns:
        raise ValueError(f"Invalid reviewed condition footnotes for {figure_id}")
    overrides = {}
    for role, markers in anchors.items():
        value = row.get("conditions", {}).get(role, "")
        printed = {letter for group in re.findall(r"(?<=[0-9A-Z%)])([a-z](?:,[a-z])*)(?=\s|$)", value)
                   for letter in group.split(",")}
        if (not isinstance(markers, list) or not markers or not all(isinstance(marker, str) for marker in markers)
                or len(set(markers)) != len(markers) or not set(markers) <= notes.keys() & printed):
            raise ValueError(f"Condition footnote marker did not match its printed cell for {figure_id}")
        for marker in markers:
            note = notes[marker]
            if not isinstance(note, dict) or not _reviewed_conditions(note.get("conditions")):
                raise ValueError(f"Invalid reviewed condition footnote {marker} for {figure_id}")
            if overrides.keys() & note["conditions"].keys():
                raise ValueError(f"Ambiguous reviewed condition footnote {marker} for {figure_id}")
            overrides.update(note["conditions"])
    return overrides


def _validate_numbered_cell_notes(grid, rows, figure_id):
    if not grid.get("infer_layout") and (any(row.get("blank_conditions") or row.get("yield_footnote")
                                              or row.get("condition_footnotes") for row in rows)
                                            or "yield_footnotes" in grid or "condition_footnotes" in grid):
        raise ValueError(f"Reviewed numbered cell notes need the inferred layout for {figure_id}")
    yield_markers = set()
    condition_markers = set()
    for row in rows:
        if "yield_footnote" in row:
            marker = row["yield_footnote"]
            if not isinstance(marker, str) or "basis_source" in row:
                raise ValueError(f"Invalid numbered yield footnote for {figure_id}")
            yield_markers.add(marker)
        condition_markers.update(marker for markers in row.get("condition_footnotes", {}).values() for marker in markers)
    for field, markers in (("yield_footnotes", yield_markers), ("condition_footnotes", condition_markers)):
        notes = grid.get(field, {})
        if not isinstance(notes, dict) or notes.keys() != markers:
            raise ValueError(f"Missing or unexpected numbered cell footnotes for {figure_id}")
        for marker, note in notes.items():
            if (not re.fullmatch(r"[a-z]", marker) or not isinstance(note, dict)
                    or not isinstance(note.get("quote"), str) or not _words(note["quote"]).startswith(marker)
                    or (field == "yield_footnotes" and (not isinstance(note.get("basis"), str) or not note["basis"].strip()))):
                raise ValueError(f"Invalid numbered cell footnote {marker} for {figure_id}")


def verify_optimization_sources(specs, figures, sources, *, image_root=None, check_footnotes=True):
    by_id = {figure["figure_id"]: figure for figure in figures}
    for figure_id, spec in specs.items():
        figure = by_id.get(figure_id)
        source = sources.get(figure["doc"]) if figure else None
        if not source or _file_sha256(source) != spec["source_sha256"]:
            raise ValueError(f"Optimization PDF did not match the reviewed source for {figure_id}")
        image = Path(figure["image"])
        if image_root is not None:
            image = image_root / image
        if _file_sha256(image) != spec["image_sha256"]:
            raise ValueError(f"Optimization crop did not match the reviewed image for {figure_id}")
        if native := spec.get("native_product"):
            _verify_native_header(image, native)
        if not check_footnotes:
            continue
        for label, note in spec.get("isocyanide_sources", {}).items():
            alias_source = sources.get(note["doc"])
            if not alias_source or _file_sha256(alias_source) != note["source_sha256"]:
                raise ValueError(f"Optimization isocyanide {label} did not match its reviewed PDF for {figure_id}")
            page = str(note["page"])
            source_text = check_output(["pdftotext", "-f", page, "-l", page, str(alias_source), "-"], text=True)
            if _words(note["quote"]) not in _words(source_text):
                raise ValueError(f"Optimization isocyanide {label} did not match page {page} for {figure_id}")
        for label, note in spec.get("printed_reactants", {}).items():
            page = str(note["page"])
            source_text = check_output(["pdftotext", "-f", page, "-l", page, str(source), "-"], text=True)
            if _words(note["quote"]) not in _words(source_text):
                raise ValueError(f"Optimization reactant {label} did not match page {page} for {figure_id}")
        for row in spec["rows"]:
            if basis_source := row.get("basis_source"):
                page = str(basis_source["page"])
                source_text = check_output(["pdftotext", "-f", page, "-l", page, str(source), "-"], text=True)
                if _words(basis_source["quote"]) not in _words(source_text):
                    raise ValueError(f"Optimization measurement note did not match page {page} for {figure_id}")
        spec.pop("_native_table_result", None)
        if spec.get("native_numbered_table") and spec.get("native_product", {}).get("reactants"):
            try:
                with pdf_stage("native_numbered_optimization"):
                    spec["_native_table_result"] = _read_native_numbered_table(figure, source, spec)
            except (CompactOptimizationError, OSError, CalledProcessError):
                pass
        for marker, note in spec.get("footnotes", {}).items():
            quote = f'{marker}) Isolated yield on {note["scale"]} scale.'
            page = note["page"]
            text = check_output(["pdftotext", "-f", str(page), "-l", str(page), str(source), "-"], text=True)
            if _words(quote) not in _words(text):
                raise ValueError(f"Optimization footnote {marker} does not match page {page} for {figure_id}")
            note["evidence"] = {"source_id": f"native_pdf:fn_{marker}", "doc": figure["doc"],
                                "page": page, "quote": quote}


def crop_native_header(path, box):
    """Crop the reviewed pixel rectangle from the pinned parent image."""
    from PIL import Image

    if not isinstance(box, list) or len(box) != 4 or any(type(value) is not int for value in box):
        raise ValueError("Invalid native optimization header geometry")
    x0, y0, x1, y1 = box
    with Image.open(path) as image:
        if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
            raise ValueError("Native optimization header is outside the figure")
        return image.crop(box)


def _verify_native_header(path, native):
    buffer = BytesIO()
    crop_native_header(path, native.get("header_box")).save(buffer, format="PNG")
    buffer.seek(0)
    if _pixel_hash(buffer) != native["header_pixel_sha256"]:
        raise ValueError("Native optimization header pixels do not match the original RxnIM evidence")


def optimization_header_product(templates, spec, label):
    """Pick a single model product that agrees with the reviewed labeled graph."""
    expected = _side(spec["products"])[label]
    found = []
    for template in templates:
        for product in template["products"]:
            if not isinstance(product, dict):
                continue
            candidate = {"label": label, "smiles": product.get("smiles")}
            try:
                if _side([candidate])[label] == expected:
                    found.append(candidate)
            except CompactOptimizationError:
                continue
    return found[0] if len(found) == 1 else None


def optimization_header_reactants(templates, spec):
    """Use the reviewed left-to-right labels only when every native graph agrees."""
    drawn = _drawn_reactants(spec)
    if len(templates) != 1 or len(templates[0]["reactants"]) != len(drawn):
        return None
    native = templates[0]["reactants"]
    positions = [item.get("bbox") if isinstance(item, dict) else None for item in native]
    if any(not isinstance(box, list) or len(box) != 4 or type(box[0]) not in (float, int)
           or not isfinite(box[0]) for box in positions):
        return None
    if len({box[0] for box in positions}) != len(positions):
        return None
    raw = sorted(native, key=lambda item: item["bbox"][0])
    reactants = [{"label": expected["label"], "smiles": item.get("smiles")}
                 for expected, item in zip(drawn, raw, strict=True)]
    reviewed = _side(drawn)
    for item, prediction in zip(reactants, raw, strict=True):
        if item["label"] in spec.get("isocyanide_sources", {}) and "[NC]" in prediction.get("symbols", []):
            item["raw_abbreviation"] = "[NC]"
        smiles = item["smiles"]
        match = _correct_native_reactant(item, spec, smiles, reviewed[item["label"]])
        if match:
            item.update(smiles=match, raw_smiles=smiles)
        else:
            item.pop("raw_abbreviation", None)
    try:
        return reactants if _side(reactants) == reviewed else None
    except CompactOptimizationError:
        return None


def _correct_native_reactant(item, spec, raw, reviewed):
    if item["label"] in spec.get("unspecified_double_bond_labels", []):
        return _unspecified_double_bond(raw, reviewed)
    if item["label"] in spec.get("isocyanide_sources", {}) and item.get("raw_abbreviation") == "[NC]":
        return _reviewed_isocyanide(raw, reviewed)
    return None


def _reviewed_isocyanide(raw, reviewed):
    from rdkit import Chem, rdBase

    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(raw) if isinstance(raw, str) else None
        if mol is None:
            return None
        nitrile = Chem.MolFromSmarts("[C;X2]#[N;X1]")
        isocyanide = Chem.MolFromSmiles("[N+]#[C-]")
        if len(mol.GetSubstructMatches(nitrile)) != 1:
            return None
        (corrected,) = Chem.ReplaceSubstructs(mol, nitrile, isocyanide)
        if Chem.SanitizeMol(corrected, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
            return None
    return reviewed if Chem.MolToSmiles(corrected) == reviewed else None


def _unspecified_double_bond(raw, reviewed):
    from rdkit import Chem, rdBase

    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(raw) if isinstance(raw, str) else None
        expected = Chem.MolFromSmiles(reviewed)
    if molecule is None or expected is None:
        return None
    double_bonds = [entry for entry in Chem.FindPotentialStereo(expected) if entry.type == Chem.StereoType.Bond_Double]
    if len(double_bonds) != 1 or double_bonds[0].specified != Chem.StereoSpecified.Unspecified:
        return None
    matches = set()
    for bond in molecule.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE or bond.GetStereo() == Chem.BondStereo.STEREONONE:
            continue
        cleared = Chem.Mol(molecule)
        cleared.GetBondWithIdx(bond.GetIdx()).SetStereo(Chem.BondStereo.STEREONONE)
        for atom in (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()):
            for adjacent in cleared.GetAtomWithIdx(atom).GetBonds():
                if adjacent.GetBondDir() in (Chem.BondDir.ENDUPRIGHT, Chem.BondDir.ENDDOWNRIGHT):
                    adjacent.SetBondDir(Chem.BondDir.NONE)
        candidate = Chem.MolToSmiles(cleared)
        if candidate == Chem.MolToSmiles(expected):
            matches.add(candidate)
    return next(iter(matches)) if len(matches) == 1 else None


def _shared_products(products, native):
    if not native or not isinstance(products, list):
        return products
    product = native["product"]
    resolved = []
    for model_product in products:
        if (isinstance(model_product, dict) and model_product.get("label") == product["label"]
                and model_product.get("smiles") in (None, "")):
            model_product = {**model_product, "smiles": product["smiles"], "smiles_source": "original RxnIM",
                             "native_product_evidence": _native_evidence(native)}
        resolved.append(model_product)
    return resolved


def _native_evidence(native):
    return {key: native[key] for key in ("source_crop_sha256", "header_box", "header_pixel_sha256",
                                         "checkpoint_sha256", "producer")}


def _printed_column_value(role, cell, header):
    if role == "temperature" and "(°C)" in header:
        return f"{cell} °C"
    if role == "time" and "(h)" in header:
        return f"{cell} h"
    return cell


def _native_reactants(figure, spec, native):
    drawn = {item["label"]: item for item in native["reactants"]}
    for item in spec["reactants"]:
        label = item["label"]
        if note := spec.get("printed_reactants", {}).get(label):
            yield {**item, "smiles_source": "reviewed PDF text",
                   "printed_reactant_evidence": {**note, "doc": figure["doc"], "source_id": "native_pdf"}}
        else:
            evidence = _native_evidence(native)
            if drawn[label].get("raw_abbreviation") == "[NC]":
                evidence["abbreviation_source"] = spec["isocyanide_sources"][label]
            yield {**drawn[label], "smiles_source": "original RxnIM", "native_reactant_evidence": evidence}


def _read_numbered_layout(layout, grid, basis):
    if grid.get("infer_layout"):
        from pdf_native_table import numbered_yield_layout_regions

        regions = numbered_yield_layout_regions(layout)
        if len(regions) != 1 or regions[0]["following_caption"]:
            raise CompactOptimizationError("Native optimization table must have one complete region")
        region = regions[0]
        if len(region["columns"]) != len(grid["condition_roles"]):
            raise CompactOptimizationError("Native optimization table columns did not match")
        footer = _words(" ".join(region["footer"]))
        notes = [note for key in ("entry_footnotes", "yield_footnotes", "condition_footnotes")
                 for note in grid.get(key, {}).values()]
        if ((basis is not None and not _condition_agrees(footer, basis))
                or any(_words(note["quote"]) not in footer for note in notes)):
            raise CompactOptimizationError("Native optimization table footer changed")
        return region["header"], region["footer"], region["rows"]
    lines = [line.strip() for line in layout.splitlines() if line.strip()]
    headers = [index for index, line in enumerate(lines) if _words(line) == _words(grid["header"])]
    footer_count = len(grid["footer"])
    if len(headers) != 1 or [_words(line) for line in lines[-footer_count:]] != list(map(_words, grid["footer"])):
        raise CompactOptimizationError("Native optimization table header or footer changed")
    rows = []
    for line in lines[headers[0] + 1:-footer_count]:
        cells = re.split(r"\s{2,}", line)
        if len(cells) != len(grid["condition_roles"]) + 2:
            raise CompactOptimizationError("Native optimization table columns did not match")
        entry, *conditions, value = cells
        rows.append({"entry": entry, "cells": conditions, "yield": value, "quote": " ".join(line.split())})
    return grid["header"], lines[-footer_count:], rows


def _read_native_numbered_table(figure, source, spec):
    grid = spec["native_numbered_table"]
    native = spec["native_product"]
    left, top, right, bottom = figure["bbox"]
    left, top, page = floor(left), floor(top), str(figure["page"])
    layout = check_output(["pdftotext", "-layout", "-f", page, "-l", page, "-r", "72",
                           "-x", str(left), "-y", str(top), "-W", str(ceil(right) - left),
                           "-H", str(ceil(bottom) - top), str(source), "-"], text=True)
    header, footer, source_rows = _read_numbered_layout(layout, grid, spec["basis"])
    rows = []
    roles = grid["condition_roles"]
    entry_notes = grid.get("entry_footnotes", {})
    condition_notes = grid.get("condition_footnotes", {})
    yield_notes = grid.get("yield_footnotes", {})
    expected_rows = {row["entry"]: row for row in spec["rows"]}
    for source_row in source_rows:
        entry = _words(source_row["entry"])
        expected = expected_rows.get(entry, {})
        blank_cells = {role for role, cell in zip(roles, source_row["cells"], strict=True) if cell is None}
        marker = source_row.get("footnote_marker")
        if blank_cells != set(expected.get("blank_conditions", [])) or marker != expected.get("yield_footnote"):
            raise CompactOptimizationError(f"Blank condition or measurement footnote changed in entry {entry}")
        fields = [[role, _printed_column_value(role, cell, header)]
                  for role, cell in zip(roles, source_row["cells"], strict=True) if cell is not None]
        if note := entry_notes.get(_entry_marker(entry)):
            fields.extend([role, value] for role, value in note["conditions"].items())
        for markers in expected.get("condition_footnotes", {}).values():
            fields.extend([role, value] for marker_name in markers
                          for role, value in condition_notes[marker_name]["conditions"].items())
        printed_yield = source_row["yield"].removesuffix(marker).rstrip() if marker else source_row["yield"]
        rows.append({"entry": entry, "yield": printed_yield, "quote": source_row["quote"],
                     "conditions": fields, "basis": _expected_basis(spec, expected) if
                     marker or "basis_source" in expected else None})
    reactants = list(_native_reactants(figure, spec, native))
    basis = footer[-1] if footer and _basis_matches(footer[-1], spec["basis"]) else spec["basis"]
    reply = {"rows": rows, "basis": basis,
             "conditions": [[role, value] for role, value in spec["shared_conditions"].items()],
             "reactants": reactants, "products": [{"label": native["product"]["label"], "smiles": None}]}
    result = _parse_optimization(reply, figure["figure_id"], spec)
    for row in result["output"]["reactions"]:
        row["extraction_source"] = "native_pdf_optimization"
        row["evidence"].update(source_id="native_pdf", doc=figure["doc"], page=figure["page"])
        if note := entry_notes.get(_entry_marker(row["entry"])):
            row["evidence"]["entry_footnote"] = note["quote"]
        expected = expected_rows[row["entry"]]
        if expected.get("blank_conditions"):
            row["evidence"]["blank_conditions"] = expected["blank_conditions"]
        if notes := expected.get("condition_footnotes"):
            row["evidence"]["condition_footnotes"] = [
                {"role": role, "marker": marker_name, "quote": condition_notes[marker_name]["quote"]}
                for role, markers in notes.items() for marker_name in markers]
        if marker := expected.get("yield_footnote"):
            row["additional_info"][0]["evidence"] = {"source_id": "native_pdf", "doc": figure["doc"],
                                                     "page": figure["page"], "quote": yield_notes[marker]["quote"],
                                                     "marker": marker}
        if note := expected.get("basis_source"):
            row["additional_info"][0]["evidence"] = {"source_id": "native_pdf", "doc": figure["doc"],
                                                     "page": note["page"], "quote": note["quote"]}
    return {**result, "compact_optimization_input": "native_pdf"}


def _participant_evidence_matches(saved, source, *fields):
    expected = {item["label"]: item for item in source}
    return all(all(item.get(key) == expected[item["label"]].get(key) for key in fields) for item in saved)


def audit_optimization_results(path, document, sources, image_root):
    specs = load_optimization_specs(path)
    figures = document["figures"]
    verify_optimization_sources(specs, figures, sources, image_root=image_root)
    observed = {figure["figure_id"]: figure["compact_optimization"] for figure in figures
                if "compact_optimization" in figure}
    if observed.keys() != specs.keys() or set(observed.values()) - {"accepted", "fallback"}:
        raise ValueError("Optimization routes differ from the pinned spec")
    if document["summary"].get("compact_optimization") != dict(Counter(observed.values())):
        raise ValueError("Optimization summary differs from its saved figure routes")
    native_figures = {figure["figure_id"] for figure in figures if figure.get("compact_optimization_input") == "native_pdf"}
    expected_native = {figure_id for figure_id, spec in specs.items() if "_native_table_result" in spec}
    if native_figures != expected_native or any(observed[figure_id] != "accepted" for figure_id in native_figures):
        raise ValueError("Saved native optimization routes differ from the verified source")
    for figure_id, spec in specs.items():
        rows = [row for row in document["reactions"] if row.get("figure_id") == figure_id]
        if observed[figure_id] == "fallback":
            if any(product.get("native_product_evidence") for row in rows for product in row.get("products", [])):
                raise ValueError("Fallback optimization unexpectedly used an imported product")
            continue
        if len(rows) != len(spec["rows"]):
            raise ValueError("Saved optimization row count differs from the pinned spec")
        native = spec.get("native_product")
        structures = {side: _side(spec[side]) for side in ("reactants", "products")}
        saved_native = spec.get("_native_table_result", {}).get("output", {}).get("reactions", [])
        for index, (row, expected) in enumerate(zip(rows, spec["rows"], strict=True)):
            conditions = {item["role"]: item["text"] for item in row["conditions"]}
            numbered = "entry" in expected
            value, marker = _measurement(expected["yield"], numbered=numbered)
            (outcome,) = [item for item in row["additional_info"] if item["role"] == "yield"]
            if (not _row_anchor_matches(expected, row.get("entry"), conditions.get("promoter"))
                    or outcome["text"] != value
                    or any(_side(row[side]) != graph for side, graph in structures.items())
                    or any(not _row_condition_agrees(role, conditions.get(role), target, numbered=numbered)
                           for role, target in expected.get("conditions", {}).items())
                    or set(expected.get("blank_conditions", [])) & conditions.keys()
                    or (not marker and not _basis_matches(outcome.get("basis"), _expected_basis(spec, expected)))):
                raise ValueError("Saved optimization outcome differs from the pinned spec")
            if numbered and not _quote_matches(row.get("evidence", {}).get("quote"), value, expected["entry"],
                                               expected.get("yield_footnote")):
                raise ValueError("Saved optimization quote differs from the pinned row")
            if saved_native:
                from_source = saved_native[index]
                if (row.get("evidence") != from_source["evidence"]
                        or conditions != {item["role"]: item["text"] for item in from_source["conditions"]}
                        or outcome != from_source["additional_info"][0]
                        or row.get("extraction_source") != "native_pdf_optimization"
                        or not _participant_evidence_matches(row["reactants"], from_source["reactants"], "smiles_source",
                                                             "raw_smiles", "raw_abbreviation", "native_reactant_evidence",
                                                             "printed_reactant_evidence")
                        or not _participant_evidence_matches(row["products"], from_source["products"], "smiles_source",
                                                             "native_product_evidence")):
                    raise ValueError("Saved native optimization evidence differs from the verified source")
            if marker:
                note = spec["footnotes"][marker]
                if (outcome["basis"] != note["basis"] or conditions.get("scale") != note["scale"]
                        or outcome.get("evidence", {}).get("footnote") != note["evidence"]):
                    raise ValueError("Saved optimization footnote differs from the pinned source")
            for product in row["products"]:
                evidence = product.get("native_product_evidence")
                if evidence or product.get("smiles_source") == "original RxnIM":
                    if (not native or product["label"] != native["product"]["label"]
                            or evidence != _native_evidence(native)):
                        raise ValueError("Saved optimization product differs from its native evidence")


def _conditions(value):
    if not isinstance(value, list):
        raise CompactOptimizationError("Expected optimization condition pairs")
    conditions = {}
    for pair in value:
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(isinstance(field, str) and field.strip() for field in pair)
                or pair[0] in conditions):
            raise CompactOptimizationError("Invalid or duplicate optimization condition")
        conditions[pair[0]] = pair[1]
    return conditions


def _condition_agrees(value, expected):
    if not isinstance(value, str):
        return False
    expected = re.escape(_words(expected)).replace(r"\ ", r"\s*")
    return bool(re.search(rf"(?<!\w){expected}(?!\w)", _words(value)))


def _basis_matches(value, expected):
    return value is None if expected is None else _condition_agrees(value, expected)


def _expected_basis(spec, row):
    if marker := row.get("yield_footnote"):
        return spec["native_numbered_table"]["yield_footnotes"][marker]["basis"]
    return row["basis_source"]["basis"] if "basis_source" in row else spec["basis"]


def _row_condition_agrees(role, value, expected, *, numbered):
    if not numbered:
        return _condition_agrees(value, expected)
    if not isinstance(value, str):
        return False
    actual = re.sub(r"\s+", "", _words(value))
    target = re.sub(r"\s+", "", _words(expected))
    if role == "temperature" and re.fullmatch(r"-?\d+(?:\.\d+)?", target):
        actual = actual.removesuffix("°c")
    if role == "time" and re.fullmatch(r"\d+(?:\.\d+)?", target):
        actual = actual.removesuffix("h")
    return actual == target


def _row_anchor_matches(expected, entry, promoter):
    if "entry" in expected:
        return expected["entry"] == entry
    return entry is None and isinstance(promoter, str) and expected["promoter"] in _alias(promoter)


def _quote_matches(quote, value, entry, yield_footnote=None):
    if not isinstance(quote, str) or len(quote) > 320:
        return False
    if entry is None:
        return value in quote
    cells = _words(quote).split()
    if len(cells) <= 2 or cells[0] != entry:
        return False
    tail = cells[-1]
    if yield_footnote:
        if not tail.endswith(yield_footnote):
            return False
        tail = tail.removesuffix(yield_footnote)
    if cells[-2] in {"<", ">", "≤", "≥"}:
        tail = cells[-2] + tail
    return tail.rstrip("%") == _words(value).rstrip("%")


def _parse_optimization(reply, figure_id, spec):
    raw = reply.get("rows") if isinstance(reply, dict) else None
    if not isinstance(raw, list) or len(raw) != len(spec["rows"]):
        raise CompactOptimizationError("Optimization row count did not match")
    common_graphs = {side: _side(spec[side]) for side in ("reactants", "products")}
    shared = {"reactants": reply.get("reactants"),
              "products": _shared_products(reply.get("products"), spec.get("native_product"))}
    if any(_side(shared[side]) != graphs for side, graphs in common_graphs.items()):
        raise CompactOptimizationError("Shared reaction graph did not match the reviewed structure")
    basis = reply.get("basis")
    if not _basis_matches(basis, spec["basis"]):
        raise CompactOptimizationError("The shared measurement basis did not match")
    common = _conditions(reply.get("conditions"))
    mismatches = [role for role, value in spec["shared_conditions"].items()
                  if not _condition_agrees(common.get(role), value)]
    if mismatches:
        raise CompactOptimizationError(f"The shared optimization conditions did not match: {', '.join(mismatches)}")
    records = []
    for index, (row, expected) in enumerate(zip(raw, spec["rows"], strict=True)):
        if not isinstance(row, dict):
            raise CompactOptimizationError("Invalid optimization row")
        numbered = "entry" in expected
        entry = row.get("entry") if numbered else None
        if isinstance(entry, str):
            entry = _words(entry)
        promoter = row.get("promoter")
        name = promoter.get("name") if isinstance(promoter, dict) else promoter
        value, marker = _measurement(row.get("yield"), numbered=numbered)
        expected_value = _measurement(expected["yield"], numbered=numbered)
        if not _row_anchor_matches(expected, entry, name) or (value, marker) != expected_value:
            raise CompactOptimizationError(f"Optimization row label or yield did not match row {index + 1}")
        conditions = {**common, **_conditions(row.get("conditions"))}
        mismatches = [role for role, value in expected.get("conditions", {}).items()
                      if not _row_condition_agrees(role, conditions.get(role), value, numbered=numbered)]
        if mismatches:
            raise CompactOptimizationError(f"Optimization conditions did not match row {index + 1}: {', '.join(mismatches)}")
        if set(expected.get("blank_conditions", [])) & conditions.keys():
            raise CompactOptimizationError(f"Unexpected values in reviewed blank cells for row {index + 1}")
        quote = row.get("quote")
        if not _quote_matches(quote, value, entry, expected.get("yield_footnote")):
            raise CompactOptimizationError(f"Optimization quote did not match row {index + 1}")
        participants = {side: row.get(side, shared[side]) for side in common_graphs}
        if any(_side(participants[side]) != graphs for side, graphs in common_graphs.items()):
            raise CompactOptimizationError(f"Optimization graph did not match row {index + 1}")
        row_basis = row.get("basis") or basis
        if not marker and not _basis_matches(row_basis, _expected_basis(spec, expected)):
            raise CompactOptimizationError(f"Optimization basis did not match row {index + 1}")
        measurement = {"role": "yield", "text": value, "basis": row_basis}
        evidence = {"source_id": "image", "quote": quote}
        if marker:
            note = spec["footnotes"][marker]
            measurement.update(basis=note["basis"], evidence={"footnote": note["evidence"]})
            conditions["scale"] = note["scale"]
        records.append({
            "reaction_id": str(index), "entry": entry,
            **{side: [dict(item) for item in value] for side, value in participants.items()},
            "conditions": ([{"role": "promoter", "text": name}] if not numbered else []) + [
                {"role": role, "text": value} for role, value in conditions.items()],
            "additional_info": [measurement], "evidence": evidence, "extraction_source": "targeted_crop",
        })
    return {"figure_id": figure_id, "status": "ok", "targeted_role": "optimization",
            "output": {"reactions": records}, "compact_optimization": "accepted"}


def read_compact_optimization(figure, sources, client, model, options, spec, *, response_cache_dir=None):
    started = monotonic()
    image = Path(figure["image"]).read_bytes()
    if sha256(image).hexdigest() != spec["image_sha256"]:
        raise CompactOptimizationError("Optimization crop changed after source verification")
    if "_native_table_result" in spec:
        return {**spec["_native_table_result"], "seconds": round(monotonic() - started, 3)}
    context = "\n".join(f"[{source}] {quote}" for source, quote in sources)
    roles = ", ".join(spec["shared_conditions"])
    prompt = (f"{PROMPT}\n\nIn conditions, use these exact role names for the printed shared fields: {roles}. "
              "Give each role its own pair, keep the printed units, and use the same role names in row overrides. "
              "Keep each footnote letter attached to its percentage.")
    if "entry" in spec["rows"][0]:
        row_roles = ", ".join(dict.fromkeys(role for row in spec["rows"] for role in row.get("conditions", {})))
        prompt = prompt.replace("promoter (what distinguishes the cell)", "entry (the printed entry number as a string)")
        prompt += (f" The grid has numbered entries. Preserve entry footnote letters and inequality signs. "
                   f"Use these exact condition roles for the row columns: {row_roles}. "
                   "Use the printed cell alone as the value of a row condition. Keep shared loadings under their own roles. "
                   "Keep trace, traces and ND literally as printed. For each quote, copy the entire printed row "
                   "as space-separated text with the entry first and its yield cell last.")
    if spec.get("native_product"):
        prompt += (" The verified reaction image reader supplies the common product graph. "
                   "Transcribe its printed label and return null for its SMILES.")
    prompt += "\n\n" + context
    message = [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64encode(image).decode("ascii")}},
    ]}]
    started = monotonic()
    def parse(raw):
        return _parse_optimization(llm.loads_lenient(raw), figure["figure_id"], spec)

    def extract():
        with pdf_stage("compact_optimization"):
            response, _ = llm.final_json_call(client, model, message, options, stream=True, max_rounds=1)
        if not response.choices or response.choices[0].finish_reason != "stop":
            raise CompactOptimizationError("Compact optimization reply was incomplete")
        raw = response.choices[0].message.content
        return parse(raw), raw

    if response_cache_dir is None:
        result, _ = extract()
    else:
        key = _response_cache_key(client, model, options, message)
        result = _cached_response(response_cache_dir / f"{key}.json", key, parse, extract)
    return {**result, "seconds": round(monotonic() - started, 3)}
