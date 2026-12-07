"""Read reviewed native scope grids before launching compact figure inference."""

from hashlib import sha256
from pathlib import Path
import re
from time import monotonic
import unicodedata

from pdf_scope_ee import read_scope_native
from pdf_targeted import _file_sha256


_TIME_QUOTE = re.compile(r"^[1-9]\d{0,2}[a-z]{0,3},(\d+(?:\.\d+)?)(min|h),", re.I)


def native_grid_evidence(crop, grid):
    """Require the complete reviewed condition region and exactly one typed row per label."""
    quote = crop.crop(grid["conditions_bbox"]).extract_text()
    if not quote or sha256(quote.encode()).hexdigest() != grid["conditions_sha256"]:
        return None
    header_quote = ""
    if header := grid.get("header"):
        header_quote = crop.crop(header["bbox"]).extract_text()
        if not header_quote or sha256(header_quote.encode()).hexdigest() != header["sha256"]:
            return None
    precursor = grid.get("precursor")
    if precursor and crop.crop(precursor["bbox"]).extract_text().strip() != precursor["label"]:
        return None

    def text_key(text):
        return "".join(unicodedata.normalize("NFKC", text).casefold().split())

    source_texts = [text_key(quote), text_key(header_quote)]
    fields = grid.get("condition_fields", {})
    if any(not any(text_key(value) in source for source in source_texts) for value in fields.values()):
        return None
    rows = {}
    for label, readings in read_scope_native(crop).items():
        if len(readings) != 1:
            return None
        [reading] = readings
        if not (duration := _TIME_QUOTE.match(reading[2])):
            return None
        rows[label] = {"yield": reading[0], "ee": reading[1], "time": f"{duration[1]} {duration[2].lower()}",
                       "quote": reading[2], "bbox": reading[3]}
    return {"conditions": quote, "condition_fields": fields, "precursor": precursor, "rows": rows} if rows else None


def with_native_grid_evidence(specs, figures, sources):
    import pdfplumber

    enriched = dict(specs)
    for figure in figures:
        key = figure["figure_id"]
        spec = specs.get(key, {})
        if not (grid := spec.get("native_scope_grid")):
            continue
        try:
            source = sources[figure["doc"]]
            if _file_sha256(Path(source)) != grid["pdf_sha256"]:
                continue
            with pdfplumber.open(source) as pdf:
                crop = pdf.pages[figure["page"] - 1].crop(figure["bbox"])
                evidence = native_grid_evidence(crop, grid)
        except (OSError, ValueError):
            continue
        if evidence and evidence["rows"].keys() == spec["products"].keys():
            enriched[key] = {**spec, "_native_scope_grid_evidence": evidence}
    return enriched


def read_native_scope_grid(figure, spec):
    """Assemble verified product records, leaving ordinary fallback available."""
    from rdkit import Chem, rdBase

    from pdf_compact_scope import CompactScopeError
    from pdf_compact_stereo import _cip, verify_compact_stereo

    started = monotonic()
    if not (evidence := spec.get("_native_scope_grid_evidence")):
        return None
    if _file_sha256(Path(figure["image"])) != spec["image_sha256"]:
        return None
    grid = spec["native_scope_grid"]
    reactions = []
    with rdBase.BlockLogs():
        for label, row in evidence["rows"].items():
            pair = [row["yield"], row["ee"]]
            candidates = [item for item in spec.get("_native_graph_sources", {}).get(label, ()) if item["values"] == pair]
            if label in grid.get("reviewed_connectivity", {}):
                graph = Chem.MolFromSmiles(grid["reviewed_connectivity"][label])
                if graph is None or _cip(graph) != "?":
                    return None
                confirmation = {}
            elif len(candidates) == 1:
                [reference] = candidates
                graph = Chem.MolFromSmiles(reference["smiles"])
                confirmation = {"scope_graph_confirmation": {**reference, "figure_quote": row["quote"],
                                "figure_quote_bbox": row["bbox"], "figure_quote_source": "native_pdf_text"}}
            else:
                return None
            if graph is None or len(Chem.GetMolFrags(graph)) != 1 or any(a.GetAtomicNum() == 0 for a in graph.GetAtoms()):
                return None
            precursor = evidence.get("precursor")
            reactants = [{"label": precursor["label"], "smiles": None}] if precursor else []
            reactions.append({"reaction_id": str(len(reactions)), "entry": label,
                              "reactants": reactants, "products": [{"label": label, "smiles": Chem.MolToSmiles(graph), **confirmation}],
                              "conditions": [{"role": "reaction_conditions", "text": evidence["conditions"]},
                                             {"role": "time", "text": row["time"]},
                                             *({"role": role, "text": value} for role, value in evidence["condition_fields"].items())],
                              "additional_info": [{"role": field, "text": row[field]} for field in ("yield", "ee")],
                              "evidence": {"source_id": "native_pdf_scope_grid", "quote": row["quote"], "bbox": row["bbox"]},
                              "extraction_source": "targeted_crop"})
    result = {"status": "ok", "figure_id": figure["figure_id"], "targeted_role": "substrate_scope",
              "output": {"reactions": reactions}, "compact_scope": "accepted", "native_scope_grid": True}
    if grid.get("reviewed_connectivity"):
        try:
            result = verify_compact_stereo(result, figure, spec)
        except CompactScopeError:
            return None
    result["seconds"] = round(monotonic() - started, 3)
    return result


def audit_native_scope_grids(specs, document, sources, attempt):
    """Re-read saved native outcomes from the pinned PDFs for artifact verification."""
    from pdf_compact_scope import CompactScopeError

    figures = [figure for figure in document["figures"] if figure.get("native_scope_grid")]
    rows_by_figure = {}
    for row in document["reactions"]:
        if (row.get("evidence") or {}).get("source_id") == "native_pdf_scope_grid":
            rows_by_figure.setdefault(row.get("figure_id"), []).append(row)
    if rows_by_figure.keys() != {figure["figure_id"] for figure in figures}:
        raise CompactScopeError("Native scope rows differ from the recorded figures")
    checked = with_native_grid_evidence(specs, figures, sources)
    for figure in figures:
        key = figure["figure_id"]
        spec = checked.get(key, {})
        evidence = spec.get("_native_scope_grid_evidence")
        if not evidence or _file_sha256(attempt / figure["image"]) != spec["image_sha256"]:
            raise CompactScopeError(f"Native scope grid differs from the pinned crop for {key}")
        rows = rows_by_figure[key]
        if len(rows) != len(evidence["rows"]) or {row["entry"] for row in rows} != evidence["rows"].keys():
            raise CompactScopeError(f"Native scope grid coverage differs for {key}")
        for row in rows:
            label = row["entry"]
            expected = evidence["rows"][label]
            products = row.get("products") or []
            precursor = evidence.get("precursor")
            precursor_labels = [molecule.get("label") for molecule in row.get("reactants") or ()]
            outcomes = [(item["role"], item["text"]) for item in row["additional_info"] if item["role"] in {"yield", "ee"}]
            conditions = [(item["role"], item["text"]) for item in row["conditions"]
                          if item["role"] in {"reaction_conditions", "time"}]
            if (len(products) != 1 or products[0].get("label") != label or not products[0].get("smiles")
                    or precursor_labels != ([precursor["label"]] if precursor else [])
                    or outcomes != [("yield", expected["yield"]), ("ee", expected["ee"])]
                    or conditions != [("reaction_conditions", evidence["conditions"]), ("time", expected["time"])]
                    or any({item["text"] for item in row["conditions"] if item["role"] == role} != {value}
                           for role, value in evidence["condition_fields"].items())
                    or row["evidence"].get("quote") != expected["quote"] or row["evidence"].get("bbox") != expected["bbox"]):
                raise CompactScopeError(f"Native scope row differs for {key}, {label}")
