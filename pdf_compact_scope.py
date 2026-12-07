"""Guarded compact reads for source-reviewed substrate-scope figures."""

import base64
from collections import defaultdict
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
from time import monotonic

from openai import APIError

import llm_client as llm
from performance_profile import pdf_stage
from pdf_scope_ee import SI_PAIR, read_scope_native, read_scope_ocr
from pdf_targeted import _cached_response, _file_sha256, _response_cache_key


FIELDS = ("yield", "ee", "selectivity_factor", "time")
PERCENT = re.compile(r"(?:[<>≤≥]=?\s*)?\d{1,3}(?:\.\d+)?\s*%?(?:\s*[-–−]\s*\d{1,3}(?:\.\d+)?\s*)?%")
SELECTIVITY = re.compile(r"(?:s\s*=\s*)?[<>≤≥]?\s*\d+(?:\.\d+)?", re.I)
DURATION = re.compile(r"\d+(?:\.\d+)?\s*(?:s|min|h|d)", re.I)
EE_SUFFIX = re.compile(r"\s*e\.?\s*e\.?\s*$", re.I)
SHA256 = re.compile(r"[a-f0-9]{64}")
SOURCE_LABEL = re.compile(r"[1-9]\d{0,2}[a-z]{0,3}")


class CompactScopeError(ValueError):
    """The response or image identity did not meet the compact read contract."""


def load_scope_specs(path):
    specs = json.loads(Path(path).read_bytes())
    if not isinstance(specs, dict) or not specs:
        raise ValueError("A compact scope spec must name at least one crop")
    for figure_id, spec in specs.items():
        if (not isinstance(spec, dict) or not SHA256.fullmatch(str(spec.get("image_sha256") or ""))
                or not isinstance(spec.get("products"), dict) or not spec["products"]):
            raise ValueError(f"Invalid compact scope spec for {figure_id}")
        spec.pop("_native_graph_sources", None)
        spec.pop("_native_scope_measurements", None)
        spec.pop("_reviewed_scope_names", None)
        spec.pop("_localized_graph_references", None)
        spec.pop("_local_stereo_sources", None)
        spec.pop("_local_stereo_measurements", None)
        spec.pop("_native_scope_grid_evidence", None)
        if "native_graph_hints" in spec and type(spec["native_graph_hints"]) is not bool:
            raise ValueError(f"Invalid native graph hint switch for {figure_id}")
        for label, product in spec["products"].items():
            if (not label or not isinstance(product, dict) or not isinstance(product.get("fields"), list)
                    or any(field not in FIELDS for field in product["fields"])):
                raise ValueError(f"Invalid compact scope product {label!r} in {figure_id}")
        if "source_scope" in spec:
            _validate_source_scope(spec, figure_id)
        if "localized_graph_review" in spec:
            _validate_localized_review(spec, figure_id)
        if "local_stereo_review" in spec:
            _validate_local_stereo_review(spec, figure_id)
        if "native_scope_grid" in spec:
            _validate_native_scope_grid(spec, figure_id)
    return specs


def _valid_fractional_box(box):
    return (isinstance(box, list) and len(box) == 4
            and all(type(value) in (int, float) and 0 <= value <= 1 for value in box)
            and box[2] > box[0] and box[3] > box[1])


def _validate_localized_review(spec, figure_id):
    review = spec["localized_graph_review"]
    if not isinstance(review, dict) or "source_scope" in spec:
        raise ValueError(f"Invalid localized scope review for {figure_id}")
    boxes = review.get("boxes")
    if (not isinstance(review.get("model"), str) or not review["model"].strip()
            or not re.fullmatch(r"si\d*", str(review.get("si_doc") or ""))
            or not SHA256.fullmatch(str(review.get("si_sha256") or ""))
            or not _valid_fractional_box(review.get("context_box"))
            or not isinstance(review.get("context_note", ""), str) or len(review.get("context_note", "")) > 500
            or not isinstance(boxes, dict) or not 1 <= len(boxes) <= 12
            or not boxes.keys() <= spec["products"].keys()
            or any(not SOURCE_LABEL.fullmatch(label) or not _valid_fractional_box(box)
                   or spec["products"][label].get("summary") for label, box in boxes.items())):
        raise ValueError(f"Invalid localized scope review for {figure_id}")


def _validate_local_stereo_review(spec, figure_id):
    review = spec["local_stereo_review"]
    if not isinstance(review, dict) or "source_scope" in spec:
        raise ValueError(f"Invalid local stereo review for {figure_id}")
    boxes = review.get("boxes")
    if (not re.fullmatch(r"si\d*", str(review.get("si_doc") or ""))
            or not SHA256.fullmatch(str(review.get("si_sha256") or ""))
            or review.get("device", "cpu") not in ("cpu", "mps", "cuda")
            or not isinstance(boxes, dict) or not 1 <= len(boxes) <= 12
            or not boxes.keys() <= spec["products"].keys()
            or any(not SOURCE_LABEL.fullmatch(label) or not _valid_fractional_box(box)
                   or not {"yield", "ee"} <= set(spec["products"][label]["fields"])
                   or spec["products"][label].get("summary") for label, box in boxes.items())):
        raise ValueError(f"Invalid local stereo review for {figure_id}")


def _validate_native_scope_grid(spec, figure_id):
    from math import isfinite

    def valid_box(box):
        return (isinstance(box, list) and len(box) == 4
                and all(type(value) in (float, int) and isfinite(value) for value in box)
                and box[0] < box[2] and box[1] < box[3])

    grid = spec["native_scope_grid"]
    if not isinstance(grid, dict) or "source_scope" in spec:
        raise ValueError(f"Invalid native scope grid for {figure_id}")
    box, graphs = grid.get("conditions_bbox"), grid.get("reviewed_connectivity", {})
    header = grid.get("header")
    fields = grid.get("condition_fields", {})
    precursor = grid.get("precursor")
    local = spec.get("local_stereo_review", {}).get("boxes", {})
    if (not all(SHA256.fullmatch(str(grid.get(key) or "")) for key in ("pdf_sha256", "conditions_sha256"))
            or not valid_box(box)
            or (header is not None and (not isinstance(header, dict) or not valid_box(header.get("bbox"))
                                       or not SHA256.fullmatch(str(header.get("sha256") or ""))))
            or not isinstance(fields, dict) or any(not re.fullmatch(r"[a-z_]+", role)
                   or role in {"time", "reaction_conditions"} or not isinstance(value, str) or not value.strip()
                   for role, value in fields.items())
            or (precursor is not None and (not isinstance(precursor, dict) or not valid_box(precursor.get("bbox"))
                                           or not SOURCE_LABEL.fullmatch(str(precursor.get("label") or ""))))
            or not isinstance(graphs, dict) or graphs.keys() != local.keys()
            or any(not isinstance(value, str) or not value for value in graphs.values())
            or any(item.get("summary") or item.get("reactant") or set(item["fields"]) != {"yield", "ee", "time"}
                   for item in spec["products"].values())):
        raise ValueError(f"Invalid native scope grid for {figure_id}")


def with_localized_scope_references(specs, named, files):
    """Resolve the independently named graphs from the pinned intact supplement."""
    updated = dict(specs)
    digests = {}
    for figure_id, spec in specs.items():
        if not (review := spec.get("localized_graph_review")) or review["si_doc"] not in files:
            continue
        doc = review["si_doc"]
        if doc not in digests:
            digests[doc] = _file_sha256(Path(files[doc]))
        if digests[doc] != review["si_sha256"]:
            continue
        references = {label: named[label] for label in review["boxes"] if label in named
                      and named[label].get("smiles") and (named[label].get("named_source") or {}).get("doc") == doc}
        if references:
            updated[figure_id] = {**spec, "_localized_graph_references": references}
    return updated


def _validate_source_scope(spec, figure_id):
    scope = spec["source_scope"]
    if not isinstance(scope, dict):
        raise ValueError(f"Invalid named scope for {figure_id}")
    doc, digest, roles, graphs = (scope.get(key) for key in ("doc", "sha256", "conditions", "graphs"))
    if (not isinstance(doc, str) or not re.fullmatch(r"si\d*", doc)
            or not SHA256.fullmatch(str(digest or ""))
            or not isinstance(roles, list) or not roles
            or any(not isinstance(role, str) or not re.fullmatch(r"[a-z_]+", role) for role in roles)
            or len(roles) != len(set(roles)) or not isinstance(graphs, dict)
            or ("model" in spec and (not isinstance(spec["model"], str) or not spec["model"].strip()))):
        raise ValueError(f"Invalid named scope source or condition roles for {figure_id}")
    labels = set(spec["products"])
    for label, row in spec["products"].items():
        reactant = row.get("reactant")
        if (not SOURCE_LABEL.fullmatch(label) or not SOURCE_LABEL.fullmatch(str(reactant or ""))
                or not isinstance(reactant, str) or row["fields"] != ["yield"] or row.get("summary")):
            raise ValueError(f"Invalid source-backed scope pair for {label!r} in {figure_id}")
        labels.add(reactant)
    if graphs.keys() != labels:
        raise ValueError(f"Named scope requires exactly the paired source labels for {figure_id}")
    for label, graph in graphs.items():
        if (not isinstance(graph, dict) or type(graph.get("page")) is not int or graph["page"] < 1
                or not SHA256.fullmatch(str(graph.get("quote_sha256") or ""))
                or not re.fullmatch(r"(?:[A-Z][a-z]?\d*){2,}", str(graph.get("formula") or ""))):
            raise ValueError(f"Invalid source graph evidence for {label!r} in {figure_id}")


def with_reviewed_scope_names(specs, named, files):
    """Require the reviewed supplement, physical headings and molecular formulas before a compact call."""
    from rdkit import Chem, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    digests = {}
    updated = dict(specs)
    with rdBase.BlockLogs():
        for figure_id, spec in specs.items():
            scope = spec.get("source_scope")
            if scope is None or scope["doc"] not in files:
                continue
            doc = scope["doc"]
            if doc not in digests:
                digests[doc] = _file_sha256(Path(files[doc]))
            if digests[doc] != scope["sha256"]:
                continue
            graphs = {}
            for label, expected in scope["graphs"].items():
                entry = named.get(label) or {}
                evidence = entry.get("named_source") or {}
                smiles = entry.get("smiles")
                quote = evidence.get("quote")
                if (evidence.get("doc") != doc or evidence.get("page") != expected["page"]
                        or not isinstance(quote, str) or sha256(quote.encode()).hexdigest() != expected["quote_sha256"]
                        or not isinstance(smiles, str) or "*" in smiles):
                    break
                molecule = Chem.MolFromSmiles(smiles)
                if molecule is None or len(Chem.GetMolFrags(molecule)) != 1 or CalcMolFormula(molecule) != expected["formula"]:
                    break
                graphs[label] = {
                    "label": label, "smiles": Chem.MolToSmiles(molecule), "name": entry.get("name"),
                    "smiles_source": "label registry",
                    "label_structure_from": {"origin": "named", "figure_id": None, "figure": None,
                                             "name": entry.get("name"), "named_source": evidence},
                    "scope_graph_confirmation": {"basis": "named_scope", "si_source": evidence,
                                                 "si_sha256": scope["sha256"], "formula": expected["formula"]},
                }
            if graphs.keys() == scope["graphs"].keys():
                updated[figure_id] = {**spec, "_reviewed_scope_names": graphs}
    return updated


def with_native_graph_sources(specs, headings, opsin_command):
    """Pin source-derived graphs and their printed outcomes in each crop contract."""
    from chemietoolkit.helper import resolve_opsin_batch

    labels = {label for spec in specs.values() for label in spec["products"]}
    candidates = defaultdict(dict)
    for label, name, source in headings:
        if label not in labels or not (match := SI_PAIR.search(source["quote"])):
            continue
        if (source["quote"][:match.start()].rstrip().endswith(("<", ">", "≤", "≥", "="))
                or any(Decimal(match[field]) > 100 for field in ("yield", "ee"))):
            continue
        key = (f'{match["yield"]}%', f'{match["ee"]}%')
        candidates[label, key].setdefault(name, source)
    names = tuple(dict.fromkeys(next(iter(choices)) for choices in candidates.values() if len(choices) == 1))
    if not names:
        return specs
    graphs = resolve_opsin_batch(names, opsin_command)
    sources = defaultdict(list)
    for (label, values), choices in candidates.items():
        if len(choices) != 1:
            continue
        (name, source), = choices.items()
        if graph := graphs[name]:
            sources[label].append({"values": list(values), "smiles": graph, "name": name, "si_source": source})
    return {key: {**spec, "_native_graph_sources": {label: sources[label] for label in spec["products"]
                                                   if label in sources}}
            for key, spec in specs.items()}


def with_native_scope_measurements(specs, figures, sources):
    """Attach measurements from the exact physical PDF crop to graph recovery."""
    import pdfplumber

    updated = dict(specs)
    for figure in figures:
        figure_id = figure["figure_id"]
        spec = specs.get(figure_id, {})
        stereo_boxes = spec.get("local_stereo_review", {}).get("boxes", {})
        if (not spec.get("_native_graph_sources") and not stereo_boxes) or "source_scope" in spec:
            continue
        source = sources[figure["doc"]]
        try:
            with pdfplumber.open(source) as pdf:
                native = read_scope_native(pdf.pages[figure["page"] - 1].crop(figure["bbox"]))
        except (OSError, ValueError):
            continue
        updated[figure_id] = {**spec, "_native_scope_measurements": {
            label: rows for label, rows in native.items() if label in spec.get("_native_graph_sources", {})
        }}
        if stereo_boxes:
            updated[figure_id]["_local_stereo_measurements"] = {
                label: rows for label, rows in native.items() if label in stereo_boxes
            }
    return updated


def _matches_field(field, value):
    if not isinstance(value, str):
        return False
    value = value.strip()
    if field in ("yield", "ee"):
        return bool(PERCENT.fullmatch(value))
    return bool((SELECTIVITY if field == "selectivity_factor" else DURATION).fullmatch(value))


def incomplete_scope_products(result, spec):
    """Report labels without one full-reader row covering their contracted measurements."""
    reactions = (result.get("output") or {}).get("reactions") or []
    required = spec["products"]
    observed = set()
    for row in reactions:
        products = {product.get("label") for product in row.get("products") or []
                    if isinstance(product, dict) and isinstance(product.get("label"), str)}
        common = set()
        if any(re.search(r"(?<!\w)\d+(?:\.\d+)?\s*(?:s|min|h|d)\b", str(item.get("text") or ""), re.I)
               for item in row.get("conditions") or [] if item.get("role") in {"time", "reaction_conditions"}):
            common.add("time")
        fields = defaultdict(set)
        for item in row.get("additional_info") or []:
            role = item.get("role")
            raw = str(item.get("text") or "")
            if role in {"enantiomeric_excess", "enantioselectivity"}:
                role = "ee"
            if role in {"selectivity", "selectivity_factor"}:
                match = re.fullmatch(r"\s*s\s*=\s*(.+?)\s*", raw, re.I)
                if (match or role == "selectivity_factor") and _matches_field(
                        "selectivity_factor", match[1] if match else raw):
                    common.add("selectivity_factor")
                continue
            if role not in {"yield", "ee"}:
                continue
            prefix = re.match(r"^([^:]{1,32}):\s*", raw)
            label = item.get("label")
            if prefix:
                if label and label != prefix[1]:
                    continue
                label, raw = prefix[1], raw[prefix.end():]
            if not label and len(products) == 1:
                label, = products
            if role == "ee":
                raw = EE_SUFFIX.sub("", raw)
            if isinstance(label, str) and label in products and _matches_field(role, raw):
                fields[label].add(role)
        observed.update(label for label in products & required.keys()
                        if set(required[label]["fields"]) <= common | fields[label])
    return sorted(required.keys() - observed)


def _parse_compact_scope(result, figure_id, spec, *, recover_graph=None, deferred_graphs=()):
    from rdkit import Chem, rdBase

    if not isinstance(result, dict):
        raise CompactScopeError("Compact scope did not return an object")
    rows, names, common = (result.get(key) for key in ("rows", "molecules", "common_conditions"))
    if not isinstance(rows, list) or not isinstance(names, dict) or not isinstance(common, dict):
        raise CompactScopeError("Compact scope did not return rows, molecules and panel conditions")
    required = spec["products"]
    used = set()
    reactions = []
    with rdBase.BlockLogs():
        for row in rows:
            if not isinstance(row, list) or len(row) != 8:
                raise CompactScopeError("Compact scope returned a malformed row")
            panel, product, reactant, *measurements, quote = row
            if isinstance(measurements[1], str):
                measurements[1] = EE_SUFFIX.sub("", measurements[1])
            if (not isinstance(product, str) or product not in required or product in used
                    or not isinstance(panel, str) or panel not in common or not isinstance(common[panel], str)
                    or not isinstance(quote, str) or not quote.strip()):
                raise CompactScopeError("Compact scope returned a duplicate or unrecognized row")
            provided = {field for field, value in zip(FIELDS, measurements, strict=True) if value is not None}
            if provided != set(required[product]["fields"]) or not all(
                    _matches_field(field, value) for field, value in zip(FIELDS, measurements, strict=True)
                    if value is not None):
                raise CompactScopeError(f"Unexpected measurements for {product}")
            graph = names.get(product)
            confirmation = None
            if not graph and recover_graph is not None and not required[product].get("summary"):
                confirmation = recover_graph(product, measurements[0], measurements[1])
                if confirmation:
                    graph = confirmation["smiles"]
            can_defer = graph is None and product in deferred_graphs
            if not required[product].get("summary") and not can_defer and (
                    not isinstance(graph, str) or "*" in graph or Chem.MolFromSmiles(graph) is None):
                raise CompactScopeError(f"Missing concrete product graph for {product}")
            if reactant is not None and (not isinstance(reactant, str) or not reactant.strip() or reactant not in names):
                raise CompactScopeError(f"Missing reactant dictionary entry for {product}")
            conditions = [{"role": "reaction_conditions", "text": common[panel]}] if common[panel] else []
            if measurements[-1] is not None:
                conditions.append({"role": "time", "text": measurements[-1]})
            product_row = {"label": product, "smiles": graph}
            if confirmation:
                product_row["scope_graph_confirmation"] = confirmation
            reactions.append({"reaction_id": str(len(reactions)), "entry": product,
                              "reactants": [{"label": reactant, "smiles": names[reactant]}] if reactant else [],
                              "products": [product_row], "conditions": conditions,
                              "additional_info": [{"role": field, "text": value} for field, value in
                                                  zip(FIELDS[:3], measurements[:3], strict=True) if value is not None],
                              "evidence": {"source_id": "image", "quote": quote}, "extraction_source": "targeted_crop"})
            used.add(product)
    if used != required.keys():
        raise CompactScopeError("Compact scope omitted required products")
    return {"figure_id": figure_id, "status": "ok", "targeted_role": "substrate_scope",
            "output": {"reactions": reactions}, "compact_scope": "accepted"}


def _parse_named_scope(result, figure_id, spec):
    if not isinstance(result, dict):
        raise CompactScopeError("Named scope did not return an object")
    rows, conditions = result.get("rows"), result.get("conditions")
    roles = spec["source_scope"]["conditions"]
    if (not isinstance(conditions, dict) or conditions.keys() != set(roles)
            or any(not isinstance(value, str) or not value.strip() for value in conditions.values())):
        raise CompactScopeError("Named scope response omitted shared printed conditions")
    pairs = {label: row["reactant"] for label, row in spec["products"].items()}
    if not isinstance(rows, list) or len(rows) != len(pairs):
        raise CompactScopeError("Named scope response omitted contracted outcomes")
    graphs = spec["_reviewed_scope_names"]
    reactions = []
    seen = set()
    for row in rows:
        if not isinstance(row, list) or len(row) != 3:
            raise CompactScopeError("Named scope response has a malformed outcome")
        reactant, product, value = row
        if not isinstance(product, str) or product in seen or product not in pairs or pairs[product] != reactant:
            raise CompactScopeError(f"Named scope response has an unexpected pair for {str(product)[:24]}")
        if type(value) not in (int, float) or not 0 <= value <= 100:
            raise CompactScopeError(f"Named scope response did not give a numeric percentage for {product}")
        seen.add(product)
        reactions.append({
            "reaction_id": str(len(reactions)), "entry": product, "extraction_source": "targeted_crop",
            "reactants": [deepcopy(graphs[reactant])], "products": [deepcopy(graphs[product])],
            "conditions": [{"role": role, "text": conditions[role].strip()} for role in roles],
            "additional_info": [{"role": "yield", "text": f"{Decimal(str(value)).normalize():f}%"}],
            "evidence": {"source_id": "image"},
        })
    return {"figure_id": figure_id, "status": "ok", "targeted_role": "substrate_scope",
            "output": {"reactions": reactions}, "compact_scope": "named_source_accepted"}


def _named_scope_prompt(spec):
    roles = ", ".join(spec["source_scope"]["conditions"])
    return (
        "Read the printed scope measurements and shared arrow conditions in this image. Return a JSON object with "
        f'"conditions" (object with exactly {roles}), and "rows" (triples of '
        "[printed precursor label, printed product label, numeric yield]). "
        "Read only the relationships indicated by the scheme, preserving the label series. Use "
        "null for an unreadable field. Include the catalyst amount, additive amount, addition time and "
        "final concentration where printed. Do not derive chemical structures."
    )


def _native_scope_graph_labels(spec):
    """Find labels whose native outcome uniquely confirms an SI graph."""
    graphs = spec.get("_native_graph_sources", {})
    labels = []
    for label, rows in spec.get("_native_scope_measurements", {}).items():
        values = {(measured, excess) for measured, excess, _, _ in rows}
        if len(values) == 1 and sum(tuple(source["values"]) in values for source in graphs.get(label, ())) == 1:
            labels.append(label)
    return sorted(labels)


def _complete_localized_scope(result, figure, client, spec, cache_dir):
    from PIL import Image
    from rdkit import Chem, rdBase

    from pdf_structure_review import _read_batch

    references = spec.get("_localized_graph_references", {})
    pending = {product["label"]: product for row in result["output"]["reactions"] for product in row["products"]
               if product["label"] in references and product.get("smiles") is None}
    if not pending:
        return result
    review = spec["localized_graph_review"]
    model = llm.resolve_model(review["model"])
    reference_graphs = {label: Chem.MolFromSmiles(references[label]["smiles"]) for label in pending}

    def verify(label, candidate):
        with rdBase.BlockLogs():
            drawn = Chem.MolFromSmiles(candidate) if isinstance(candidate, str) and candidate else None
        named = reference_graphs[label]
        if (drawn is None or named is None or any(atom.GetAtomicNum() == 0 for atom in drawn.GetAtoms())
                or len(Chem.GetMolFrags(drawn)) != 1):
            return False, False
        if Chem.MolToSmiles(drawn) == Chem.MolToSmiles(named):
            return True, False
        # Recheck only a less specified rendering with the same graph, never an opposed assignment.
        return False, (drawn.GetNumAtoms() == named.GetNumAtoms() and drawn.GetNumBonds() == named.GetNumBonds()
                       and named.HasSubstructMatch(drawn, useChirality=True))

    try:
        with Image.open(figure["image"]) as image:
            scale = (image.width, image.height) * 2
            context = tuple(round(value * size) for value, size in zip(review["context_box"], scale, strict=True))
            regions = [{"label": label, "crop_bbox": tuple(round(value * size) for value, size in
                        zip(review["boxes"][label], scale, strict=True))} for label in pending]
            with pdf_stage("compact_scope_localized_graphs"):
                proposal = _read_batch(image, regions, client, model, cache_dir, context_box=context,
                                       context_note=review.get("context_note", ""))["products"]
                states = {label: verify(label, proposal.get(label)) for label in pending}
                recheck = [region for region in regions if states[region["label"]][1]]
                if recheck and all(accepted or missing_stereo for accepted, missing_stereo in states.values()):
                    retry = _read_batch(image, recheck, client, model, cache_dir, context_box=context,
                                        context_note=review.get("context_note", "") +
                                        " Recheck the wedge and dashed bonds in the header and panel. "
                                        "Include the stereochemistry in the requested product when drawn.")["products"]
                    proposal.update({region["label"]: retry.get(region["label"]) for region in recheck})
    except (APIError, OSError, ValueError) as exc:
        raise CompactScopeError("Localized scope structure read failed") from exc
    completed = deepcopy(result)
    for row in completed["output"]["reactions"]:
        for molecule in row["products"]:
            label = molecule["label"]
            if label not in pending:
                continue
            candidate = proposal.get(label)
            reference = references[label]
            if not verify(label, candidate)[0]:
                raise CompactScopeError(f"Localized graph did not agree with the SI for {label}")
            graph = Chem.MolToSmiles(reference_graphs[label])
            molecule.update(smiles=graph, scope_graph_confirmation={
                "basis": "localized_scope", "model": model, "figure_box_fraction": review["boxes"][label],
                "context_box_fraction": review["context_box"], "si_source": reference["named_source"],
                "si_sha256": review["si_sha256"], "figure_crop_sha256": spec["image_sha256"],
                "reference_smiles": graph,
            })
    return completed


def audit_localized_scopes(specs, document, source_hashes, attempt):
    """Check that exported localized graph provenance matches the pinned inputs."""
    figures = {figure["figure_id"]: figure for figure in document["figures"]}
    checked_crops = set()
    for row in document["reactions"]:
        for molecule in row.get("products") or ():
            evidence = molecule.get("scope_graph_confirmation") or {}
            if evidence.get("basis") != "localized_scope":
                continue
            figure_id = row.get("figure_id")
            figure = figures.get(figure_id, {})
            spec = specs.get(figure_id, {})
            review = spec.get("localized_graph_review", {})
            source = evidence.get("si_source") or {}
            label = molecule.get("label")
            if (figure.get("compact_scope") != "accepted" or label not in review.get("boxes", {})
                    or evidence.get("figure_box_fraction") != review["boxes"][label]
                    or evidence.get("context_box_fraction") != review["context_box"]
                    or evidence.get("model") != llm.resolve_model(review["model"])
                    or evidence.get("si_sha256") != review["si_sha256"]
                    or source_hashes.get(review["si_doc"]) != review["si_sha256"]
                    or source.get("doc") != review["si_doc"] or not source.get("quote")
                    or type(source.get("page")) is not int or source["page"] < 1
                    or evidence.get("figure_crop_sha256") != spec["image_sha256"]
                    or not molecule.get("smiles") or molecule["smiles"] != evidence.get("reference_smiles")):
                raise CompactScopeError(f"Localized compact scope evidence differs for {figure_id}, {label}")
            if figure_id not in checked_crops:
                if _file_sha256(attempt / figure["image"]) != spec["image_sha256"]:
                    raise CompactScopeError(f"Localized scope crop differs for {figure_id}")
                checked_crops.add(figure_id)


def audit_named_scopes(specs, document, source_hashes, attempt):
    """Check named-scope export rows against their staged source contract."""
    from rdkit import Chem, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    accepted = {figure["figure_id"]: figure for figure in document["figures"]
                if figure.get("compact_scope") == "named_source_accepted"}
    if len(accepted) != document["summary"].get("compact_scope", {}).get("named_source_accepted", 0):
        raise CompactScopeError("Named compact scope count differs from the staged figures")
    rows_by_figure = defaultdict(list)
    for row in document["reactions"]:
        if row.get("figure_id") in accepted:
            rows_by_figure[row["figure_id"]].append(row)
    with rdBase.BlockLogs():
        for figure_id, figure in accepted.items():
            spec = specs.get(figure_id) or {}
            scope = spec.get("source_scope")
            if (not scope or source_hashes.get(scope["doc"]) != scope["sha256"]
                    or _file_sha256(attempt / figure["image"]) != spec["image_sha256"]):
                raise CompactScopeError(f"Named scope sources differ for {figure_id}")
            rows = rows_by_figure[figure_id]
            products = spec["products"]
            if len(rows) != len(products) or {row.get("entry") for row in rows} != products.keys():
                raise CompactScopeError(f"Named scope coverage differs for {figure_id}")
            for row in rows:
                label = row["entry"]
                measured_yields = [field.get("text") for field in row.get("additional_info", ())
                                   if field.get("role") == "yield"]
                condition_roles = {field.get("role") for field in row.get("conditions", ())
                                   if field.get("text")}
                if (len(measured_yields) != 1 or not _matches_field("yield", measured_yields[0])
                        or not set(scope["conditions"]) <= condition_roles):
                    raise CompactScopeError(f"Named scope measurement or condition evidence differs for {figure_id}, {label}")
                for side, expected_label in (("products", label), ("reactants", products[label]["reactant"])):
                    molecules = row.get(side) or []
                    if len(molecules) != 1 or molecules[0].get("label") != expected_label:
                        raise CompactScopeError(f"Named scope pairing differs for {figure_id}, {label}")
                    molecule = molecules[0]
                    evidence = molecule.get("scope_graph_confirmation") or {}
                    heading = evidence.get("si_source") or {}
                    expected = scope["graphs"][expected_label]
                    structure = Chem.MolFromSmiles(molecule.get("smiles") or "")
                    if (evidence.get("basis") != "named_scope" or evidence.get("si_sha256") != scope["sha256"]
                            or heading.get("doc") != scope["doc"] or heading.get("page") != expected["page"]
                            or sha256(str(heading.get("quote") or "").encode()).hexdigest() != expected["quote_sha256"]
                            or structure is None or CalcMolFormula(structure) != expected["formula"]):
                        raise CompactScopeError(f"Named scope graph evidence differs for {figure_id}, {expected_label}")


def read_compact_scope(figure, sources, client, model, options, spec, *, response_cache_dir=None):
    image = Path(figure["image"]).read_bytes()
    if sha256(image).hexdigest() != spec["image_sha256"]:
        raise CompactScopeError("Compact scope crop did not match the source-reviewed image")
    named_scope = "source_scope" in spec
    if named_scope and "_reviewed_scope_names" not in spec:
        raise CompactScopeError("Named scope source graphs did not match the reviewed supplement")
    context = "\n".join(f"[{source}] {text}" for source, text in sources)
    prompt = (
        "Transcribe all printed outcomes in the attached substrate-scope image. Use the image as the source of "
        "values and do not infer missing measurements. Return one valid JSON object with molecules, "
        "common_conditions and rows. Molecules is a dictionary mapping the printed labels to SMILES. "
        "A racemic reactant with no individual printed label may use the corresponding derivative label "
        "prefixed with (±)-, and must have unspecified stereochemistry. Keep null for an uncertain graph. "
        "common_conditions is a map of panel identifier to the complete shared printed conditions excluding time. "
        "Use the panel identifier 'scope' if there is a single group. Rows contain fixed eight-item arrays "
        "[panel, product_label, reactant_label_or_null, yield_or_null, ee_or_null, selectivity_or_null, "
        "time_or_null, short_verbatim_quote]. Use strings for measurements and keep ranges and bounds as printed. "
        "Record panel-common time on each row only where it applies. Keep a printed summary range under its "
        "own generic label. Preserve exact product labels, including the last panel. "
        f"Source-reviewed product labels: {', '.join(spec['products'])}.\n{context}"
    )
    if named_scope:
        prompt = _named_scope_prompt(spec)
    elif spec.get("native_graph_hints") is True and len(local_labels := _native_scope_graph_labels(spec)) >= 4:
        prompt += (
            "\nThe following product labels have an independently checked graph in the supporting information: "
            f"{', '.join(local_labels)}. Omit their product graph or use null. Still provide their complete printed rows. "
            "If a label is also used as a reactant, keep its dictionary entry and read the reactant as usual. "
            "Provide the visible graphs normally for every other product."
        )
    encoded = base64.b64encode(image).decode("ascii")
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt},
                 {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}]}]
    start = monotonic()
    source_graphs = spec.get("_native_graph_sources", {})
    source_measurements = spec.get("_native_scope_measurements", {})
    ocr = None

    def recover_graph(label, measured, ee):
        nonlocal ocr
        candidates = [source for source in source_graphs.get(label, []) if source["values"] == [measured, ee]]
        if len(candidates) != 1:
            return None
        if readings := source_measurements.get(label):
            if {(value, excess) for value, excess, _, _ in readings} == {(measured, ee)}:
                _, _, quote, bbox = readings[0]
                return {**candidates[0], "figure_quote": quote, "figure_quote_bbox": bbox,
                        "figure_quote_source": "native_pdf_text"}
            return None
        if ocr is None:
            ocr = read_scope_ocr(figure)
        readings = ocr.get(label, [])
        if readings and {(value, excess) for value, excess, _ in readings} == {(measured, ee)}:
            return {**candidates[0], "figure_quote": readings[0][2]}
        return None

    def parse(raw):
        payload = llm.loads_lenient(raw)
        if named_scope:
            return _parse_named_scope(payload, figure["figure_id"], spec)
        return _parse_compact_scope(payload, figure["figure_id"], spec,
                                    recover_graph=recover_graph if source_graphs else None,
                                    deferred_graphs=spec.get("_localized_graph_references", ()))

    def extract():
        with pdf_stage("compact_scope"):
            answer, _ = llm.final_json_call(client, model, messages, options, stream=True, max_rounds=1)
        if not answer.choices or answer.choices[0].finish_reason != "stop":
            raise CompactScopeError("Compact scope reply was incomplete")
        raw = answer.choices[0].message.content
        return parse(raw), raw

    if response_cache_dir is None:
        result, _ = extract()
    else:
        key = _response_cache_key(client, model, options, messages)
        result = _cached_response(response_cache_dir / f"{key}.json", key, parse, extract)
    if spec.get("_localized_graph_references"):
        result = _complete_localized_scope(result, figure, client, spec, response_cache_dir)
    if "local_stereo_review" in spec:
        from pdf_compact_stereo import verify_compact_stereo

        result = verify_compact_stereo(deepcopy(result), figure, spec)
    return {**result, "seconds": round(monotonic() - start, 3)}
