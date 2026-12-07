"""Flag same-figure stereo disagreements against pinned native RxnIM evidence."""
from collections import defaultdict

from rdkit import Chem, rdBase

from pdf_scaffold_legend import _agrees_beyond_stereochemistry, _assigned_stereo_sites


def _molecule(value):
    if not isinstance(value, str) or not value or "*" in value:
        return None
    with rdBase.BlockLogs():
        return Chem.MolFromSmiles(value)


def _signature(mol):
    stereo = _assigned_stereo_sites(mol)
    if not stereo or mol.GetStereoGroups():
        return None
    plain = Chem.Mol(mol)
    Chem.RemoveStereochemistry(plain)
    return Chem.MolToSmiles(plain, isomericSmiles=False), len(stereo)


def annotate_native_stereo_conflicts(reactions, native_by_figure):
    """Keep conflicting alternatives for source review; never replace a graph.

    Only compare the same figure and reaction side. Identical connectivity and
    matching assigned stereo sites do not prove two drawings are the same
    compound, so these are review hints, not validated labels or corrections.
    """
    candidates = {}
    extracted = defaultdict(set)
    for row in reactions:
        for side in ("reactants", "products"):
            for item in row.get(side) or []:
                mol = _molecule(item.get("smiles")) if isinstance(item, dict) else None
                signature = _signature(mol) if mol else None
                if signature:
                    extracted[(row.get("figure_id"), side, signature)].add(Chem.MolToSmiles(mol, isomericSmiles=True))
    for figure_id, result in native_by_figure.items():
        producer = result.get("native_producer") or {}
        if not producer.get("image_sha256") or not producer.get("templates_sha256"):
            continue
        sides = {"reactants": defaultdict(dict), "products": defaultdict(dict)}
        for template in result.get("native_templates") or []:
            for side in sides:
                for item in template.get(side) or []:
                    mol = _molecule(item.get("smiles")) if isinstance(item, dict) else None
                    signature = _signature(mol) if mol else None
                    if signature:
                        sides[side][signature][Chem.MolToSmiles(mol, isomericSmiles=True)] = mol
        candidates[figure_id] = (producer, sides)
    flagged = 0
    for row in reactions:
        entry = candidates.get(row.get("figure_id"))
        if not entry:
            continue
        producer, sides = entry
        for side in sides:
            for item in row.get(side) or []:
                if not isinstance(item, dict):
                    continue
                mol = _molecule(item.get("smiles"))
                signature = _signature(mol) if mol else None
                alternatives = sides[side].get(signature, {}) if signature else {}
                # Conflicting native candidates are ambiguous; do not select one.
                if len(alternatives) != 1:
                    continue
                native_smiles, native_mol = next(iter(alternatives.items()))
                if Chem.MolToSmiles(mol, isomericSmiles=True) == native_smiles:
                    continue
                # A second predicted isomer on the same figure may be the
                # native drawing; connectivity alone cannot bind the label.
                if native_smiles in extracted[(row["figure_id"], side, signature)]:
                    continue
                if not (_agrees_beyond_stereochemistry(Chem.Mol(mol), Chem.Mol(native_mol))
                        and _agrees_beyond_stereochemistry(Chem.Mol(native_mol), Chem.Mol(mol))):
                    continue
                item["native_stereo_review"] = {
                    "status": "source_review_required", "reason": "same_figure_native_stereo_disagreement",
                    "native_smiles": native_smiles, "figure_id": row["figure_id"],
                    "image_sha256": producer["image_sha256"], "templates_sha256": producer["templates_sha256"],
                }
                flagged += 1
    return flagged


def annotate_cross_figure_stereo_conflicts(reactions):
    """Flag same-label connectivity matches with incompatible assigned stereo.

    Label reuse and mixtures are possible, so alternatives remain review-only.
    Require two distinct figures in the same source document.
    """
    grouped = defaultdict(lambda: defaultdict(set))
    for row in reactions:
        doc, figure = row.get("doc"), row.get("figure_id")
        if not isinstance(doc, str) or not isinstance(figure, str):
            continue
        for side in ("reactants", "products"):
            for item in row.get(side) or []:
                if not isinstance(item, dict) or not isinstance(item.get("label"), str):
                    continue
                label = item["label"].strip().casefold()
                mol = _molecule(item.get("smiles"))
                signature = _signature(mol) if mol else None
                if label and signature:
                    key = (doc, label, signature)
                    grouped[key][Chem.MolToSmiles(mol, isomericSmiles=True)].add(figure)
    count = 0
    for row in reactions:
        if not isinstance(row.get("doc"), str) or not isinstance(row.get("figure_id"), str):
            continue
        for side in ("reactants", "products"):
            for item in row.get(side) or []:
                if not isinstance(item, dict) or not isinstance(item.get("label"), str):
                    continue
                mol = _molecule(item.get("smiles"))
                signature = _signature(mol) if mol else None
                if not signature:
                    continue
                label = item["label"].strip().casefold()
                own = Chem.MolToSmiles(mol, isomericSmiles=True)
                alternatives = []
                for smiles, figures in grouped.get((row.get("doc"), label, signature), {}).items():
                    if smiles == own:
                        continue
                    other = _molecule(smiles)
                    if not (_agrees_beyond_stereochemistry(Chem.Mol(mol), Chem.Mol(other))
                            and _agrees_beyond_stereochemistry(Chem.Mol(other), Chem.Mol(mol))):
                        continue
                    alternatives.extend({"figure_id": f, "smiles": smiles} for f in sorted(figures)
                                        if f != row.get("figure_id"))
                if alternatives:
                    item["cross_figure_stereo_review"] = {
                        "status": "source_review_required", "reason": "same_label_cross_figure_stereo_disagreement",
                        "alternatives": sorted(alternatives, key=lambda x: (x["figure_id"], x["smiles"])),
                    }
                    count += 1
    return count


def _stereo_neighborhoods(mol):
    """Stereo-free two-bond neighborhoods of explicitly assigned centers."""
    fragments = set()
    for center, _ in Chem.FindMolChiralCenters(mol, includeUnassigned=False):
        bonds = list(Chem.FindAtomEnvironmentOfRadiusN(mol, 2, center))
        atoms = {center}
        for index in bonds:
            bond = mol.GetBondWithIdx(index)
            atoms.update((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        fragments.add(Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms), bondsToUse=bonds,
                                                isomericSmiles=False))
    return fragments


def annotate_related_stereo_review(reactions):
    """Flag related products in a scope where an anchor has a stereo conflict.

    Shared local neighborhoods do not establish absolute configuration, or even
    prove the molecules are analogues. These are review prompts only.
    """
    anchors = defaultdict(list)
    for row in reactions:
        if row.get("figure_role") != "synthetic_application" or not row.get("figure_id") or not row.get("doc"):
            continue
        for item in row.get("products") or []:
            if not isinstance(item, dict) or not item.get("cross_figure_stereo_review") or not isinstance(item.get("label"), str) or not item["label"].strip():
                continue
            mol = _molecule(item.get("smiles"))
            if mol:
                for neighborhood in _stereo_neighborhoods(mol):
                    anchors[(row["doc"], row["figure_id"], neighborhood)].append(
                        {"label": item["label"], "smiles": item["smiles"],
                         "alternatives": item["cross_figure_stereo_review"]["alternatives"]})
    count = 0
    for row in reactions:
        if row.get("figure_role") != "synthetic_application":
            continue
        for item in row.get("products") or []:
            if not isinstance(item, dict) or item.get("cross_figure_stereo_review") or not isinstance(item.get("label"), str) or not item["label"].strip():
                continue
            mol = _molecule(item.get("smiles"))
            if not mol:
                continue
            evidence = []
            for neighborhood in _stereo_neighborhoods(mol):
                evidence.extend(anchors.get((row.get("doc"), row.get("figure_id"), neighborhood), []))
            unique = { (a["label"], a["smiles"]): a for a in evidence }
            if unique:
                item["related_stereo_review"] = {"status": "source_review_required",
                    "reason": "shared_local_stereo_neighborhood_with_conflicting_product",
                    "anchors": [unique[k] for k in sorted(unique)]}
                count += 1
    return count
