"""Check an explicit SI assignment against a local reader of the article drawing."""

from functools import lru_cache
from pathlib import Path
import re
from threading import Lock

from pdf_scope_ee import SI_PAIR
from pdf_targeted import _file_sha256


@lru_cache(maxsize=2)
def _molnextr(weights, device):
    import torch

    from molnextr.interface import MolNexTR

    return MolNexTR(str(weights), device=torch.device(device))


_PREDICT_LOCK = Lock()


def _read_drawing(path, box, device):
    import numpy as np
    from PIL import Image

    from huggingface_hub import try_to_load_from_cache

    from pdf_rxnim_checkpoint import _local_hash

    weights = try_to_load_from_cache("CYF200127/ChemEAGLEModel", "molnextr.pth")
    if not isinstance(weights, str):
        raise ValueError("Local MolNexTR checkpoint unavailable")
    weights = Path(weights)
    with Image.open(path) as image:
        pixels = tuple(round(value * size) for value, size in zip(box, image.size * 2, strict=True))
        crop = np.array(image.crop(pixels).convert("RGB"))
    with _PREDICT_LOCK:
        graph = _molnextr(weights, device).predict_image(crop)["smiles"]
    return graph, _local_hash(weights)


def with_compact_stereo_sources(specs, headings, files):
    """Attach unique explicit single-center assignments from the checked SI."""
    updated = dict(specs)
    digests = {}
    for key, spec in specs.items():
        if not (config := spec.get("local_stereo_review")) or config["si_doc"] not in files:
            continue
        doc = config["si_doc"]
        if doc not in digests:
            digests[doc] = _file_sha256(Path(files[doc]))
        if digests[doc] != config["si_sha256"]:
            continue
        references = {}
        for label in config["boxes"]:
            candidates = [(name, source) for lab, name, source in headings if lab == label and source["doc"] == doc]
            if len(candidates) != 1:
                continue
            [(name, source)] = candidates
            stereo, pair = re.match(r"^\(([RS])\)-", name), SI_PAIR.search(source["quote"])
            if stereo and pair:
                prefix = source["quote"][:pair.start()].rstrip()
                if not prefix.endswith(("<", ">", "≤", "≥", "=")):
                    references[label] = {"configuration": stereo[1], "values": [f'{pair["yield"]}%', f'{pair["ee"]}%'],
                                         "si_source": source}
        updated[key] = {**spec, "_local_stereo_sources": references}
    return updated


def _cip(graph):
    from rdkit import Chem

    centers = Chem.FindMolChiralCenters(graph, includeUnassigned=True, useLegacyImplementation=False)
    return centers[0][1] if len(centers) == len(Chem.FindPotentialStereo(graph)) == 1 else None


def _constitution(graph):
    from rdkit import Chem

    molecule = Chem.Mol(graph)
    Chem.RemoveStereochemistry(molecule)
    return Chem.MolToSmiles(molecule)


def verify_compact_stereo(result, figure, spec):
    """Correct only a same-connectivity drawing whose CIP assignment agrees with SI."""
    from rdkit import Chem, rdBase
    from pdf_compact_scope import CompactScopeError
    from performance_profile import pdf_stage

    config = spec["local_stereo_review"]
    references = spec.get("_local_stereo_sources", {})
    rows = {row["entry"]: row for row in result["output"]["reactions"]}
    for label, box in config["boxes"].items():
        row = rows[label]
        product, = row["products"]
        evidence = references.get(label)
        measurements = {field["role"]: field["text"] for field in row["additional_info"]}
        expected = [measurements.get("yield"), measurements.get("ee")]
        native = spec.get("_local_stereo_measurements", {}).get(label, [])
        if not evidence or evidence["values"] != expected or {tuple(item[:2]) for item in native} != {tuple(expected)}:
            raise CompactScopeError(f"Local stereochemistry review lacks matching source outcomes for {label}")
        primary = Chem.MolFromSmiles(product.get("smiles") or "")
        if primary is None or _cip(primary) is None:
            raise CompactScopeError(f"Local stereochemistry review requires one known or potential center for {label}")
        if _cip(primary) == evidence["configuration"]:
            continue
        try:
            with pdf_stage("compact_scope_molnextr_stereo"):
                smiles, checkpoint = _read_drawing(figure["image"], box, config.get("device", "cpu"))
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise CompactScopeError(f"Local stereochemistry drawing could not be read for {label}") from exc
        with rdBase.BlockLogs():
            drawn = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
        if drawn is None or _cip(drawn) != evidence["configuration"] or _constitution(primary) != _constitution(drawn):
            raise CompactScopeError(f"Local drawing did not confirm the SI stereochemistry for {label}")
        product["scope_stereo_review"] = {**evidence, "prior_smiles": product["smiles"], "box_fraction": box,
                                          "checkpoint_sha256": checkpoint, "si_sha256": config["si_sha256"],
                                          "crop_sha256": spec["image_sha256"], "figure_pair": native[0]}
        product["smiles"] = Chem.MolToSmiles(drawn)
    return result


def audit_compact_stereo(specs, document, source_hashes, attempt):
    """Verify each exported correction against the pinned crop and source assignment."""
    from rdkit import Chem
    from pdf_compact_scope import CompactScopeError, SHA256

    figures = {figure["figure_id"]: figure for figure in document["figures"]}
    checked = set()
    for row in document["reactions"]:
        for product in row.get("products") or ():
            evidence = product.get("scope_stereo_review")
            if not evidence:
                continue
            figure_id, label = row.get("figure_id"), product.get("label")
            spec = specs.get(figure_id, {})
            config = spec.get("local_stereo_review", {})
            figure = figures.get(figure_id, {})
            source = evidence.get("si_source") or {}
            measurements = {field.get("role"): field.get("text") for field in row.get("additional_info", ())}
            pair = [measurements.get("yield"), measurements.get("ee")]
            graph = Chem.MolFromSmiles(product.get("smiles") or "")
            prior = Chem.MolFromSmiles(evidence.get("prior_smiles") or "")
            if (figure.get("compact_scope") != "accepted" or label not in config.get("boxes", {})
                    or config["boxes"][label] != evidence.get("box_fraction")
                    or source.get("doc") != config["si_doc"] or not source.get("quote")
                    or not source["quote"].startswith(f'({evidence.get("configuration")})')
                    or evidence.get("values") != pair or (evidence.get("figure_pair") or [])[:2] != pair
                    or source_hashes.get(config["si_doc"]) != evidence.get("si_sha256")
                    or config["si_sha256"] != evidence.get("si_sha256")
                    or spec["image_sha256"] != evidence.get("crop_sha256")
                    or not SHA256.fullmatch(str(evidence.get("checkpoint_sha256") or ""))
                    or graph is None or prior is None or _constitution(graph) != _constitution(prior)
                    or evidence.get("configuration") not in {"R", "S"}
                    or _cip(graph) != evidence.get("configuration") or _cip(graph) == _cip(prior)):
                raise CompactScopeError(f"Saved local stereo review differs for {figure_id}, {label}")
            if figure_id not in checked and _file_sha256(attempt / figure["image"]) != spec["image_sha256"]:
                raise CompactScopeError(f"Saved local stereo review crop differs for {figure_id}")
            checked.add(figure_id)
