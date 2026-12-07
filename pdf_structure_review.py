"""Read localized product drawings as source-linked review candidates."""

from base64 import b64encode
from collections import defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import re
import subprocess
import unicodedata

from openai import APIError
from PIL import Image
from rdkit import Chem, rdBase

import llm_client as llm
from pdf_targeted import _cached_response, _provider_scope, _response_transport_sha256, ordered_request_results


_VARIANT_DEFINITION = re.compile(r"\b(?:r\s*\d*|n|x)\s*=", re.IGNORECASE)
_QUALIFIED_COMPOUND_LABEL = re.compile(r"^\(\s*(?P<qualifier>±|\+/-|R|S)\s*\)\s*-?\s*"
                                      r"(?P<label>\d{1,3}[a-z]{1,3})$", re.I)


def is_si_structure_observation(row):
    """Identify a structure-only SI figure result without dropping its evidence."""
    return (str(row.get("doc") or "").startswith("si") and row.get("figure_role") == "compound_structures"
            and bool(row.get("products")) and not row.get("reactants") and not row.get("conditions")
            and not row.get("additional_info") and not row.get("text_mentions")
            and not any(row.get(k) for k in ("yield", "conversion", "selectivity", "ee", "dr", "recovery")))


def annotate_qualified_structure_conflicts(observations, registry):
    """Compare connectivity under qualified labels without assigning stereo."""
    def connectivity(smiles):
        if not isinstance(smiles, str) or not smiles:
            return None
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()):
            return None
        Chem.RemoveStereochemistry(molecule)
        return Chem.MolToSmiles(molecule)

    count = 0
    for observation in observations:
        for product in observation.get("products") or []:
            if not isinstance(product, dict):
                continue
            product.pop("qualified_label_connectivity_conflict", None)
            match = _QUALIFIED_COMPOUND_LABEL.fullmatch(str(product.get("label") or "").strip())
            if not match:
                continue
            label = match["label"].lower()
            entry = registry.get(label)
            if not entry or entry.get("ambiguous") or entry.get("conflicts"):
                continue
            current, reference = connectivity(product.get("smiles")), connectivity(entry.get("smiles"))
            if current and reference and current != reference:
                product["qualified_label_connectivity_conflict"] = {
                    "base_label": label, "qualifier": match["qualifier"], "registry_smiles": entry["smiles"],
                    "figure_id": entry.get("figure_id"), "figure": entry.get("figure"),
                }
                count += 1
    return count


def _concrete_smiles(raw):
    if not isinstance(raw, str) or not raw.strip():
        return None
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(raw)
    if molecule is None or not molecule.GetNumAtoms() or any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()):
        return None
    return Chem.MolToSmiles(molecule, isomericSmiles=True)


def annotate_stereo_disagreements(reactions, registry, normalize_label):
    """Flag contrary explicit assignments for the same labeled molecular graph."""
    @lru_cache(maxsize=2048)
    def structures(smiles):
        if not isinstance(smiles, str) or not smiles:
            return None
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetStereoGroups() or any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()):
            return None
        sites = Chem.FindPotentialStereo(molecule)
        if not sites or any(site.specified != Chem.StereoSpecified.Specified for site in sites):
            return None
        isomer = Chem.MolToSmiles(molecule)
        Chem.RemoveStereochemistry(molecule)
        return Chem.MolToSmiles(molecule), isomer

    count = 0
    for row in reactions:
        if not row.get("figure_id") or row.get("source") == "text" or row.get("proposed_step"):
            continue
        for product in row.get("products") or ():
            if not isinstance(product, dict):
                continue
            product.pop("stereo_disagreement", None)
            if product.get("crystal_reference"):
                continue
            entry = registry.get(normalize_label(product.get("label")))
            if not entry or entry.get("ambiguous") or entry.get("conflicts"):
                continue
            current_smiles, reference_smiles = product.get("smiles"), entry.get("smiles")
            if not isinstance(current_smiles, str) or not isinstance(reference_smiles, str):
                continue
            current = structures(current_smiles)
            reference = structures(reference_smiles)
            if not current or not reference or current[0] != reference[0] or current[1] == reference[1]:
                continue
            disagreement = {"registry_smiles": entry["smiles"], "origin": entry["origin"]}
            for field in ("figure_id", "figure", "named_in", "named_source"):
                if entry.get(field):
                    disagreement[field] = entry[field]
            product["stereo_disagreement"] = disagreement
            count += 1
    return count


def annotate_stereo_specificity_differences(reactions, registry, normalize_label):
    """Flag a specified drawing when another source leaves its stereo unspecified.

    This is a review signal, not proof that either drawing is wrong. A later
    drawing can legitimately provide stereochemistry absent from the first.
    """
    @lru_cache(maxsize=2048)
    def structures(smiles):
        if not isinstance(smiles, str) or not smiles:
            return None
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetStereoGroups() or any(a.GetAtomicNum() == 0 for a in molecule.GetAtoms()):
            return None
        sites = Chem.FindPotentialStereo(molecule)
        specified = sum(site.specified == Chem.StereoSpecified.Specified for site in sites)
        Chem.RemoveStereochemistry(molecule)
        return Chem.MolToSmiles(molecule), specified

    count = 0
    for row in reactions:
        figure_id = row.get("figure_id")
        if not figure_id or row.get("source") == "text" or row.get("proposed_step"):
            continue
        for product in row.get("products") or ():
            if not isinstance(product, dict):
                continue
            product.pop("stereo_specificity_difference", None)
            entry = registry.get(normalize_label(product.get("label")))
            if (product.get("crystal_reference") or not entry or entry.get("ambiguous") or entry.get("conflicts")
                    or not entry.get("figure_id") or entry["figure_id"] == figure_id):
                continue
            current, reference = structures(product.get("smiles")), structures(entry.get("smiles"))
            if not current or not reference or current[0] != reference[0] or not current[1] or reference[1]:
                continue
            product["stereo_specificity_difference"] = {
                "registry_smiles": entry["smiles"], "origin": entry["origin"],
                "figure_id": entry["figure_id"], "figure": entry.get("figure"),
            }
            count += 1
    return count


def annotate_unassigned_stereo(reactions):
    """Flag potentially unassigned double bonds and reported stereoselectivity gaps.

    The reported ratio does not identify an absolute configuration, so this is
    review evidence only and never changes a structure.
    """
    count = 0
    for row in reactions:
        for product in row.get("products") or []:
            if isinstance(product, dict):
                product.pop("unassigned_stereo_review", None)
                product.pop("stereo_mixture_review", None)
        if not row.get("figure_id") or row.get("source") == "text" or row.get("proposed_step"):
            continue
        observations = []
        for field in (row.get("additional_info") or []) + (row.get("conditions") or []):
            if not isinstance(field, dict):
                continue
            role = str(field.get("role") or "").casefold().replace(" ", "_")
            text = str(field.get("text") or "").strip()
            if not text:
                continue
            basis = str(field.get("basis") or "").strip()
            if (role.startswith(("reactant_", "starting_material_", "recovered_"))
                    or re.match(r"^(?:starting|recovered|unreacted)\b", basis, re.I)):
                continue
            label = str(field.get("product_label") or field.get("label") or "").strip().casefold()
            if re.search(r"\b[EZ]\s*/\s*[EZ]\b", text, re.I):
                observations.append(("double_bond", text, label))
            elif (role in {"ee", "enantioselectivity", "enantiomeric_excess", "enantiomeric_ratio",
                            "dr", "diastereomeric_ratio", "diastereoselectivity"}
                  or re.search(r"\b(?:ee\b|e\.?r\.?(?=\W|$)|d\.?r\.?(?=\W|$)|"
                               r"(?:enantiomeric|diastereomeric)\s+(?:excess|ratio)\b)", text, re.I)):
                observations.append(("tetrahedral", text, label))
        products = [product for product in row.get("products") or [] if isinstance(product, dict)]
        mixtures = [field for field in row.get("additional_info") or [] if isinstance(field, dict)
                    and field.get("role") == "yield"
                    and re.search(r"\b(?:cis\s*/\s*trans|diastereomer(?:ic|s)?)\b.*\bmixture\b",
                                  str(field.get("basis") or ""), re.I)]
        for product in products:
            label = str(product.get("label") or "").strip().casefold()
            relevant = [(kind, text) for kind, text, target in observations
                        if (target and label and target == label) or (not target and len(products) == 1)]
            raw = product.get("smiles")
            with rdBase.BlockLogs():
                molecule = Chem.MolFromSmiles(raw) if isinstance(raw, str) and raw else None
            centers = Chem.FindMolChiralCenters(molecule, includeUnassigned=True) if molecule is not None else []
            if (len(products) == 1 and mixtures and centers
                    and all(configuration != "?" for _, configuration in centers)):
                product["stereo_mixture_review"] = {
                    "reason": "mixture_yield_with_single_stereospecific_product",
                    "measurements": [{"text": item.get("text"), "basis": item.get("basis")}
                                     for item in mixtures],
                    "status": "source_review_required"}
            if molecule is None:
                if relevant:
                    product["unassigned_stereo_review"] = {"reason": "missing_structure", "observations": relevant}
                    count += 1
                continue
            unresolved = {"tetrahedral" if site.type == Chem.StereoType.Atom_Tetrahedral else "double_bond"
                          for site in Chem.FindPotentialStereo(molecule)
                          if site.specified != Chem.StereoSpecified.Specified
                          and site.type in {Chem.StereoType.Atom_Tetrahedral, Chem.StereoType.Bond_Double}}
            applicable = [(kind, text) for kind, text in relevant if kind in unresolved]
            if applicable:
                product["unassigned_stereo_review"] = {"reason": "unassigned_stereochemistry",
                                                       "observations": applicable}
                count += 1
            elif "double_bond" in unresolved:
                product["unassigned_stereo_review"] = {"reason": "potential_double_bond", "observations": []}
                count += 1
    return count


def _review_label(raw, normalize_label):
    """Keep explicit stereochemical qualifiers distinct for review only."""
    ordinary = normalize_label(raw)
    if ordinary:
        return ordinary
    text = unicodedata.normalize("NFKC", str(raw or "")).strip().casefold()
    text = re.sub(r"\s+", "", text).replace("–", "-").replace("−", "-")
    match = re.fullmatch(r"(cis|trans)-(\d{1,3}[a-z]{0,3})", text)
    if match and normalize_label(match.group(2)) == match.group(2):
        return f"{match.group(1)}-{match.group(2)}"
    match = re.fullmatch(r"\(((?:\d{1,3}[rs],)+\d{1,3}[rs])\)-(\d{1,3}[a-z]{0,3})", text)
    if match and normalize_label(match.group(2)) == match.group(2):
        locants = [part[:-1] for part in match.group(1).split(",")]
        if len(locants) == len(set(locants)):
            return f"({match.group(1)})-{match.group(2)}"
    return None


def _biaryl_ring_risk(smiles, *, external_only=False):
    """Flag separately connected aromatic rings for a possible fused-ring reread."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if molecule is None:
        return False
    return any(bond.GetBondType() == Chem.BondType.SINGLE
               and (not external_only or not bond.IsInRing())
               and bond.GetBeginAtom().GetIsAromatic() and bond.GetEndAtom().GetIsAromatic()
               and bond.GetBeginAtom().IsInRing() and bond.GetEndAtom().IsInRing()
               for bond in molecule.GetBonds())


def _review_labels(reactions, selected, normalize_label, *, all_products=False, biaryl_risk=False,
                   biaryl_external_only=False):
    graphs = defaultdict(set)
    labels = defaultdict(set)
    for row in reactions:
        figure_id = row.get("figure_id")
        if not figure_id or ("all" not in selected and figure_id not in selected):
            continue
        for product in row.get("products", []):
            if label := _review_label(product.get("label"), normalize_label):
                if all_products:
                    labels[figure_id].add(label)
                if biaryl_risk and _biaryl_ring_risk(product.get("smiles"), external_only=biaryl_external_only):
                    labels[figure_id].add(label)
                candidates = graphs[figure_id, label]
                if smiles := _concrete_smiles(product.get("smiles")):
                    candidates.add(smiles)
                if (product.get("stereo_disagreement") or product.get("stereo_specificity_difference")
                        or product.get("unassigned_stereo_review") or product.get("cross_figure_stereo_review")
                        or product.get("native_stereo_review") or product.get("related_stereo_review")
                        or product.get("native_product_crop_review")
                        or (product.get("formula_check") or {}).get("matches") is False):
                    labels[figure_id].add(label)
    for (figure_id, label), candidates in graphs.items():
        if len(candidates) != 1:
            labels[figure_id].add(label)
    return labels


def _ambiguous_review_labels(reactions, selected, normalize_label):
    """Identify labels reused for more than one product in the same source row."""
    ambiguous = set()
    for row in reactions:
        figure_id = row.get("figure_id")
        if not figure_id or ("all" not in selected and figure_id not in selected):
            continue
        seen = set()
        for product in row.get("products") or []:
            if not isinstance(product, dict):
                continue
            label = _review_label(product.get("label"), normalize_label)
            if label and label in seen:
                ambiguous.add((figure_id, label))
            if label:
                seen.add(label)
    return ambiguous


def annotate_localized_structure_review(reactions, candidates, selected, normalize_label, *, all_products=False,
                                        biaryl_risk=False, biaryl_external_only=False):
    """Expose missing or disagreeing rereads without changing the extracted graphs."""
    wanted = _review_labels(reactions, selected, normalize_label, all_products=all_products, biaryl_risk=biaryl_risk,
                            biaryl_external_only=biaryl_external_only)
    ambiguous = _ambiguous_review_labels(reactions, selected, normalize_label)
    by_label = defaultdict(list)
    for candidate in candidates:
        key = (candidate.get("figure_id"), _review_label(candidate.get("label"), normalize_label))
        if key[1] and key[1] in wanted.get(key[0], set()) and key not in ambiguous:
            by_label[key].append(candidate)
    expected = {(figure_id, label) for figure_id, labels in wanted.items() for label in labels}
    missing = sorted(expected - set(by_label))
    warning_records = 0
    for row in reactions:
        figure_id = row.get("figure_id")
        for product in row.get("products") or []:
            if not isinstance(product, dict):
                continue
            product.pop("localized_structure_review", None)
            label = _review_label(product.get("label"), normalize_label)
            key = (figure_id, label)
            if key not in expected:
                continue
            reads = by_label.get(key, [])
            read_graphs = {_concrete_smiles(read.get("smiles")) for read in reads}
            graphs = read_graphs - {None}
            candidate_graph = next(iter(graphs)) if len(graphs) == 1 and None not in read_graphs else None
            if key not in ambiguous and candidate_graph and _concrete_smiles(product.get("smiles")) == candidate_graph:
                continue
            reason = "ambiguous_product_label" if key in ambiguous else ("no_localized_candidate" if not reads else (
                "multiple_localized_candidates" if len(graphs) > 1 else (
                    "invalid_localized_candidate" if not candidate_graph else "localized_structure_disagrees")))
            product["localized_structure_review"] = {"status": "source_review_required", "reason": reason,
                                                     "figure_id": figure_id, "label": label}
            warning_records += 1
    return {"expected_labels": len(expected), "candidate_labels": len(expected & set(by_label)),
            "missing_labels": [{"figure_id": figure_id, "label": label} for figure_id, label in missing],
            "warning_records": warning_records}


def _structure_regions(image_size, detection, ocr, wanted, normalize_label, *, ocr_scale=1):
    width, height = image_size
    dimensions = (width, height, width, height)

    def pixels(box):
        return tuple(max(0, min(size, round(edge * size))) for edge, size in zip(box, dimensions, strict=True))

    words = [
        (row["text"], (int(row["left"]) + int(row["width"]) / 2) / ocr_scale,
         (int(row["top"]) + int(row["height"]) / 2) / ocr_scale, float(row["conf"]))
        for row in csv.DictReader(StringIO(ocr), delimiter="\t", quoting=csv.QUOTE_NONE)
        if row["text"].strip()
    ]
    proposals = defaultdict(dict)
    labels_by_molecule = defaultdict(set)
    boxes = detection["bboxes"]
    for molecule, identifier in detection["corefs"]:
        drawing, text = boxes[molecule], boxes[identifier]
        if drawing["category"] != "[Mol]" or text["category"] != "[Idt]":
            continue
        x1, y1, x2, y2 = pixels(text["bbox"])
        nearby = [(token, confidence) for token, x, y, confidence in words if x1 <= x <= x2 and y1 <= y <= y2]
        definition = _VARIANT_DEFINITION.search(unicodedata.normalize("NFKC", " ".join(token for token, _ in nearby)))
        for token, confidence in nearby:
            label = normalize_label(token)
            if label in wanted and confidence >= 75:
                labels_by_molecule[molecule].add(label)
                proposals[label][molecule] = {"molecule_bbox": pixels(drawing["bbox"]),
                                               "identifier_bbox": (x1, y1, x2, y2),
                                               "ocr_confidence": confidence, "ocr_scale": ocr_scale,
                                               "variant_definition": bool(definition)}
    regions = []
    for label, choices in sorted(proposals.items()):
        if len(choices) != 1:
            continue
        (molecule, region), = choices.items()
        if len(labels_by_molecule[molecule]) != 1:
            continue
        x1, y1, x2, y2 = region["molecule_bbox"]
        if x1 >= x2 or y1 >= y2:
            continue
        margin = 7
        regions.append({"label": label, **region,
                        "crop_bbox": (max(0, x1-margin), max(0, y1-margin),
                                      min(width, x2+margin), min(height, y2+margin))})
    return regions


def _merge_regions(first, second):
    labels = defaultdict(dict)
    molecules = defaultdict(set)
    for region in (*first, *second):
        label, box = region["label"], region["molecule_bbox"]
        previous = labels[label].get(box)
        if previous is None or (region["variant_definition"] and not previous["variant_definition"]):
            labels[label][box] = region
        molecules[box].add(label)
    return [
        region for label, choices in sorted(labels.items()) if len(choices) == 1
        for box, region in choices.items() if molecules[box] == {label}
    ]


def _image_part(image, box):
    with BytesIO() as buffer:
        image.crop(box).save(buffer, format="PNG")
        encoded = b64encode(buffer.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}


def _ocr_regions(image, content, detection, wanted, normalize_label, *, scale):
    ocr = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "11", "tsv"],
                         input=content, capture_output=True, check=True, timeout=20,
                         env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    return _structure_regions(image.size, detection, ocr.stdout.decode(), wanted, normalize_label, ocr_scale=scale)


def _ocr_identifier_regions(image, detection, wanted, normalize_label):
    """Retry OCR on detector-linked identifier boxes when whole-page OCR misses labels."""
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=["text", "left", "top", "width", "height", "conf"],
                            delimiter="\t", lineterminator="\n")
    writer.writeheader()
    boxes = detection["bboxes"]
    identifiers = {identifier for molecule, identifier in detection["corefs"]
                   if boxes[molecule]["category"] == "[Mol]" and boxes[identifier]["category"] == "[Idt]"}
    for identifier in sorted(identifiers):
        coords = boxes[identifier]["bbox"]
        x1, y1, x2, y2 = (round(edge * size) for edge, size in
                          zip(coords, (image.width, image.height, image.width, image.height), strict=True))
        left, top = max(0, x1 - 12), max(0, y1 - 12)
        right, bottom = min(image.width, x2 + 12), min(image.height, y2 + 12)
        if left >= right or top >= bottom:
            continue
        crop = image.crop((left, top, right, bottom))
        with BytesIO() as buffer:
            crop.resize((crop.width * 3, crop.height * 3), Image.Resampling.LANCZOS).save(buffer, format="PNG")
            result = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "6", "tsv"],
                                    input=buffer.getvalue(), capture_output=True, check=True, timeout=20,
                                    env={**os.environ, "OMP_THREAD_LIMIT": "1"})
        for row in csv.DictReader(StringIO(result.stdout.decode()), delimiter="\t", quoting=csv.QUOTE_NONE):
            if not row["text"].strip():
                continue
            writer.writerow({"text": row["text"], "left": left + round(int(row["left"]) / 3),
                             "top": top + round(int(row["top"]) / 3),
                             "width": round(int(row["width"]) / 3), "height": round(int(row["height"]) / 3),
                             "conf": row["conf"]})
    regions = _structure_regions(image.size, detection, output.getvalue(), wanted, normalize_label)
    for region in regions:
        region["ocr_method"] = "identifier_crop_3x"
    return regions


def _read_batch(image, regions, client, model, cache_dir, *, context_box=None, context_note=""):
    input_parts = [{"type": "text", "text": (
        "Read the drawn product structures for the labels below. Convert molecular connectivity and visible "
        "absolute stereochemistry to isomeric SMILES. Check each ring and stereocenter independently. "
        "Preserve any differences between the drawings. Do not infer a whole structure from a compound name. "
        'Return JSON with a "products" object mapping each supplied label to a SMILES string or null.'
    )}]
    if context_box is not None:
        input_parts.extend((
            {"type": "text", "text": "This shared header explains the label series and the drawn abbreviation keys. "
             "Use it with the individual panel for the requested label. Apply a transformation only when the header "
             "explicitly shows that relationship. Preserve visible stereochemistry and use null when it is unclear. "
             + context_note},
            _image_part(image, context_box),
        ))
    for region in regions:
        input_parts.extend(({"type": "text", "text": f'Drawing labeled {region["label"]}:'},
                            _image_part(image, region["crop_bbox"])))
        if region.get("variant_definition"):
            label = region["label"]
            input_parts.extend((
                {"type": "text", "text": (
                    f"Printed variant rows under this drawing. Apply only the definitions for label {label}. "
                    "Read that row first, then inspect the drawing for every occurrence of each defined variable. "
                    "Apply the selected definition at each occurrence and preserve all other groups. "
                    "Return null if any required group remains unresolved."
                )},
                _image_part(image, region["identifier_bbox"]),
            ))
    messages = [{"role": "user", "content": input_parts}]
    options = llm.model_kwargs(model, max_tokens=8000)

    def parse(content):
        payload = llm.loads_lenient(content)
        products = payload.get("products") if isinstance(payload, dict) else None
        if not isinstance(products, dict):
            raise ValueError("Localized structure response did not contain a product map")
        return {"products": products}

    def extract():
        response, _ = llm.final_json_call(client, model, messages, options, stream=True, max_rounds=1)
        choice = response.choices[0]
        if choice.finish_reason != "stop":
            raise ValueError("Localized structure response was incomplete")
        raw = choice.message.content
        return parse(raw), raw

    if cache_dir is None:
        return extract()[0]
    key_fields = ["localized_structure", _provider_scope(client), model, options, messages,
                  _response_transport_sha256()]
    key = sha256(json.dumps(key_fields, sort_keys=True).encode()).hexdigest()
    return _cached_response(cache_dir / f"{key}.json", key, parse, extract)


def _read_full_figure_labels(image, labels, client, model, cache_dir):
    """Reread unresolved labels with their complete figure and substitution context."""
    prompt = ("Read product structures for these labels from the figure: " + ", ".join(labels) + ". "
              "Each label may use a shared scaffold and its own printed substituent definition. Apply only "
              "the definition for that label to every matching position on the drawn scaffold. Preserve "
              "visible stereochemistry; do not guess missing details. Return JSON with a products object "
              "mapping each requested label to its isomeric SMILES, or null when uncertain.")
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt},
                                               _image_part(image, (0, 0, image.width, image.height))]}]
    options = llm.model_kwargs(model, max_tokens=8000)

    def parse(content):
        payload = llm.loads_lenient(content)
        products = payload.get("products") if isinstance(payload, dict) else None
        if not isinstance(products, dict):
            raise ValueError("Full figure structure response did not contain a product map")
        return {"products": products}

    def extract():
        response, _ = llm.final_json_call(client, model, messages, options, stream=True, max_rounds=1)
        choice = response.choices[0]
        if choice.finish_reason != "stop":
            raise ValueError("Full figure structure response was incomplete")
        return parse(choice.message.content), choice.message.content

    if cache_dir is None:
        return extract()[0]
    key_fields = ["full_figure_structure_fallback", _provider_scope(client), model, options, messages,
                  _response_transport_sha256()]
    key = sha256(json.dumps(key_fields, sort_keys=True).encode()).hexdigest()
    return _cached_response(cache_dir / f"{key}.json", key, parse, extract)


def review_localized_structures(figures, reactions, out_dir, selected, normalize_label, client, model,
                                cache_dir=None, workers=1, all_products=False, full_figure_fallback=False,
                                full_figure_compare=False, biaryl_risk=False, biaryl_external_only=False):
    """Return candidates and retryable failures while leaving primary reaction rows intact."""
    labels = _review_labels(reactions, selected, normalize_label, all_products=all_products, biaryl_risk=biaryl_risk,
                            biaryl_external_only=biaryl_external_only)
    ambiguous = _ambiguous_review_labels(reactions, selected, normalize_label)
    labels = {figure_id: {label for label in wanted if (figure_id, label) not in ambiguous}
              for figure_id, wanted in labels.items()}
    if not any(labels.values()):
        return [], []
    from chemietoolkit import ChemIEToolkit

    toolkit = ChemIEToolkit(device="cpu")
    normalize_review_label = lambda raw: _review_label(raw, normalize_label)
    if cache_dir is not None:
        cache_dir = Path(cache_dir) / "localized-structure-responses"
        cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    candidates = []
    failures = []
    for figure in figures:
        figure_id = figure["figure_id"]
        if figure["status"] != "ok" or figure_id not in labels:
            continue
        try:
            content = (Path(out_dir) / figure["image"]).read_bytes()
            with Image.open(BytesIO(content)) as opened:
                image = opened.convert("RGB")
            detection, = toolkit.extract_molecule_corefs_from_figures([image], batch_size=1, molnextr=False, ocr=False)
            wanted = labels[figure_id]
            regions = _ocr_regions(image, content, detection, wanted, normalize_review_label, scale=1)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            failures.append({"figure_id": figure_id, "stage": "localization", "error_type": type(error).__name__})
            continue
        if len(regions) < len(wanted):
            try:
                with BytesIO() as buffer:
                    image.resize((2*image.width, 2*image.height), Image.Resampling.LANCZOS).save(buffer, format="PNG")
                    expanded = _ocr_regions(image, buffer.getvalue(), detection, wanted, normalize_review_label, scale=2)
                regions = _merge_regions(regions, expanded)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                failures.append({"figure_id": figure_id, "stage": "ocr_2x", "error_type": type(error).__name__})
        if len(regions) < len(wanted):
            try:
                expanded = _ocr_identifier_regions(image, detection, wanted, normalize_review_label)
                regions = _merge_regions(regions, expanded)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                failures.append({"figure_id": figure_id, "stage": "identifier_ocr", "error_type": type(error).__name__})
        image_sha256 = sha256(content).hexdigest()
        local_batches = [regions[start:start+4] for start in range(0, len(regions), 4)]

        def run_tasks(tasks):
            def read(task):
                kind, batch = task
                try:
                    if kind == "localized":
                        return _read_batch(image, batch, client, model, cache_dir), None
                    return _read_full_figure_labels(image, batch, client, model, cache_dir), None
                except (APIError, OSError, ValueError) as error:
                    return None, type(error).__name__

            with ordered_request_results(tasks, read, workers) as results:
                for (kind, batch), (response, error_type) in zip(tasks, results, strict=True):
                    if error_type:
                        failures.append({"figure_id": figure_id, "stage": "model" if kind == "localized" else "full_figure_fallback",
                                         "error_type": error_type,
                                         "labels": [item["label"] for item in batch] if kind == "localized" else batch})
                        continue
                    normalized_products = defaultdict(list)
                    for raw_label, raw_smiles in response["products"].items():
                        if normalized := normalize_review_label(raw_label):
                            normalized_products[normalized].append(raw_smiles)
                    for item in batch:
                        label = item["label"] if kind == "localized" else item
                        values = normalized_products.get(label, [])
                        if len(values) == 1 and (smiles := _concrete_smiles(values[0])):
                            source = item if kind == "localized" else {"label": label, "method": "full_figure_fallback",
                                                                       "crop_bbox": (0, 0, image.width, image.height)}
                            candidates.append({**source, "smiles": smiles, "model": model, "doc": figure["doc"],
                                               "page": figure["page"], "figure_id": figure_id, "figure_bbox": figure["bbox"],
                                               "image_size": image.size, "image_sha256": image_sha256})

        local_tasks = [("localized", batch) for batch in local_batches]
        if full_figure_compare:
            labels_to_read = sorted(wanted)
            full_tasks = [("full", labels_to_read[start:start+12]) for start in range(0, len(labels_to_read), 12)]
            tasks = []
            for index in range(max(len(local_tasks), len(full_tasks))):
                if index < len(full_tasks):
                    tasks.append(full_tasks[index])
                if index < len(local_tasks):
                    tasks.append(local_tasks[index])
            run_tasks(tasks)
        else:
            run_tasks(local_tasks)
            if full_figure_fallback:
                covered = {item["label"] for item in candidates if item["figure_id"] == figure_id}
                missing = sorted(wanted - covered)
                run_tasks([("full", missing[start:start+12]) for start in range(0, len(missing), 12)])
    return candidates, failures
