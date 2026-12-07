"""Recover source-linked compound drawings from supporting-information figures."""

from pathlib import Path
from copy import deepcopy


def require_screened_drawing_crops(doc):
    """Reject missing screened crops when drawing recovery was requested."""
    screened = doc.get("layout_screened_spectra") or {}
    if not screened:
        return
    figures = {figure.get("figure_id"): figure for figure in doc.get("figures") or []}
    missing = [identifier for identifier in screened
               if identifier not in figures or not Path(figures[identifier].get("image") or "").is_file()]
    if missing:
        raise ValueError(f"SI drawing recovery needs {len(missing)} screened spectrum crop(s) omitted from the "
                         "transported layout; use a full layout or recover drawings before transport")


def is_spectrum_drawing_eligible(fig):
    return (fig["doc"].startswith("si") and fig["status"] in {"ok", "skipped"}
            and fig["n_reactions"] == 0
            and (fig.get("role") or {}).get("role") in {"spectra_or_data", "compound_structures"})


def link_registry_candidates(observations, compounds):
    """Attach other-figure graph matches as review evidence, never as labels."""
    from rdkit import Chem

    def graph(smiles):
        molecule = Chem.MolFromSmiles(smiles or "")
        return Chem.MolToSmiles(molecule, isomericSmiles=True) if molecule else None

    index = {}
    for compound in compounds:
        key = graph(compound.get("smiles"))
        if key and compound.get("label"):
            index.setdefault(key, []).append(compound)
    for observation in observations:
        for candidate in observation["candidates"]:
            if candidate.get("partial"):
                continue
            matches = index.get(graph(candidate.get("smiles")), [])
            # Multiple labels, conflicts and same-figure matches cannot provide this review lead.
            if len(matches) != 1:
                continue
            match = matches[0]
            sources = sorted(set(match.get("seen_in") or []) - {observation["figure_id"]})
            if match.get("ambiguous") or match.get("conflicts") or not sources:
                continue
            candidate["registry_graph_match"] = {
                "label": match["label"], "source_figure_ids": sources,
                "status": "review_only",
            }


def compare_registry_label_candidates(observations, compounds):
    """Record exact-label graph disagreements as unverified review leads."""
    from rdkit import Chem, rdBase

    def graph(value, stereo):
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(value or "")
        return Chem.MolToSmiles(mol, isomericSmiles=stereo) if mol and mol.GetNumAtoms() else None

    by_label = {}
    for compound in compounds:
        label = str(compound.get("label") or "").strip().casefold()
        if label:
            by_label.setdefault(label, []).append(compound)
    for observation in observations:
        for candidate in observation.get("candidates") or []:
            candidate.pop("registry_label_comparison", None)
            if candidate.get("partial"):
                continue
            graph_plain, graph_stereo = graph(candidate.get("smiles"), False), graph(candidate.get("smiles"), True)
            if not graph_plain or not graph_stereo:
                continue
            labels = {str(label).strip().casefold() for label in candidate.get("ocr_label_candidates") or []}
            matches = [(label, by_label[label][0]) for label in labels if len(by_label.get(label, [])) == 1]
            if len(matches) != 1:
                continue
            label, compound = matches[0]
            if compound.get("ambiguous") or compound.get("conflicts"):
                continue
            sources = sorted(set(compound.get("seen_in") or []) - {observation.get("figure_id")})
            existing_plain, existing_stereo = graph(compound.get("smiles"), False), graph(compound.get("smiles"), True)
            if not sources or not existing_plain or not existing_stereo:
                continue
            comparison = ("connectivity_differs" if graph_plain != existing_plain else
                          "stereochemistry_differs" if graph_stereo != existing_stereo else "graph_agrees")
            candidate["registry_label_comparison"] = {
                "label": label, "source_figure_ids": sources, "comparison": comparison,
                "status": "source_review_required", "label_binding": "ocr_candidate_unverified"}


def recover_unresolved_rotations(figures, out_dir, observations, compounds, *, detector_device=None,
                                 verify_labels=False, toolkit=None):
    """Try both quarter-turns for unresolved figures without a recorded orientation.

    Every reading remains a separate review observation. A registry match is a
    lead, not a reason to silently replace the original reading.
    """
    by_figure = {row["figure_id"]: row for row in observations}
    retries = []
    for fig in figures:
        if not is_spectrum_drawing_eligible(fig):
            continue
        evidence = (fig.get("role") or {}).get("evidence") or {}
        if evidence.get("rotation_degrees") is not None:
            continue
        candidates = (by_figure.get(fig["figure_id"]) or {}).get("candidates") or []
        if candidates and all(candidate.get("registry_graph_match") for candidate in candidates):
            continue
        for angle in (90, 270):
            rotated = deepcopy(fig)
            rotated["role"]["evidence"] = {**evidence, "rotation_degrees": angle}
            retries.append(rotated)
    reads = recover_spectrum_drawings(retries, out_dir, detector_device=detector_device,
                                      verify_labels=verify_labels, toolkit=toolkit)
    link_registry_candidates(reads, compounds)
    compare_registry_label_candidates(reads, compounds)
    return reads


def make_spectrum_toolkit(detector_device=None):
    """Create the local detector once so the initial and retry passes can share it."""
    from chemietoolkit import ChemIEToolkit

    toolkit = ChemIEToolkit(device=detector_device)
    if detector_device == "mps":
        toolkit.init_coref(graph_device="cpu")
    return toolkit


def recover_spectrum_drawings(figures, out_dir, *, detector_device=None, verify_labels=False, toolkit=None):
    """Read spectra and structure-only crops without promoting guesses to the compound registry."""
    eligible = [fig for fig in figures if is_spectrum_drawing_eligible(fig)]
    if not eligible:
        return []

    from chemietoolkit.helper import drawn_labels_from_mol_result
    from PIL import Image
    from rdkit import Chem

    if verify_labels:
        from shutil import which
        from pdf_spectrum_label_ocr import refine_drawing_labels

        if not which("tesseract"):
            raise ValueError("Tesseract is required for SI drawing label verification")
    if toolkit is None:
        toolkit = make_spectrum_toolkit(detector_device)
    observations = []
    batch_size = 4
    for start in range(0, len(eligible), batch_size):
        batch = eligible[start:start + batch_size]
        images = []
        rotations = []
        for fig in batch:
            evidence = (fig.get("role") or {}).get("evidence") or {}
            angle = evidence.get("rotation_degrees")
            with Image.open(Path(out_dir) / fig["image"]) as crop:
                image = crop.convert("RGB")
            if angle in (90, 270):
                image = image.rotate(angle, expand=True)
                rotations.append(angle)
            else:
                rotations.append(None)
            images.append(image)
        predictions = toolkit.extract_molecule_corefs_from_figures(images, batch_size=batch_size)
        for fig, image, prediction, rotation in zip(batch, images, predictions, rotations, strict=True):
            labels = drawn_labels_from_mol_result([prediction])
            candidates = {}
            for box in prediction["bboxes"]:
                smiles = box.get("smiles")
                if not smiles or smiles in candidates or not Chem.MolFromSmiles(smiles):
                    continue
                candidates[smiles] = {
                    "smiles": smiles,
                    "partial": "*" in smiles,
                    "ocr_label_candidates": sorted(label for label, graph in labels.items() if graph == smiles),
                }
            if candidates:
                if verify_labels:
                    refine_drawing_labels(image, prediction, candidates)
                observation = {
                    "doc": fig["doc"],
                    "page": fig["page"],
                    "figure_id": fig["figure_id"],
                    "figure_bbox": fig["bbox"],
                    "candidates": list(candidates.values()),
                }
                if rotation is not None:
                    observation["source_rotation_degrees"] = rotation
                observations.append(observation)
    return observations
