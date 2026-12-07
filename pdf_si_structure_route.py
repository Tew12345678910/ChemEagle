"""Validate source-reviewed single-molecule crops before bypassing hosted vision."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from pdf_si_names import systematic_name_headings


def _digest(path):
    with Path(path).open("rb") as source:
        digest = sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reviewed_si_structure_records(path, figures, supplements, opsin_command):
    """Check the crop, supplement, printed heading and exact structure agreement."""
    from rdkit import Chem, rdBase

    from chemietoolkit.helper import resolve_opsin_batch

    specs = json.loads(Path(path).read_bytes())
    if not isinstance(specs, dict) or not specs:
        raise ValueError("A reviewed SI drawing spec must name at least one crop")

    by_id = {figure["figure_id"]: figure for figure in figures}
    pdfs = dict(supplements)
    grouped = defaultdict(list)
    required = ("doc", "label", "image_sha256", "pdf_sha256", "heading_quote", "drawn_smiles")
    for figure_id, spec in specs.items():
        if (not isinstance(spec, dict) or any(not isinstance(spec.get(key), str) or not spec[key] for key in required)
                or type(spec.get("page")) is not int or spec["page"] < 1
                or not re.fullmatch(r"[1-9]\d{0,2}[a-z]{0,3}", spec["label"])
                or any(not re.fullmatch(r"[a-f0-9]{64}", spec[key]) for key in ("image_sha256", "pdf_sha256"))):
            raise ValueError(f"Invalid reviewed SI drawing spec for {figure_id}")
        figure = by_id.get(figure_id)
        box_text = (figure.get("box_text") or "").strip() if figure is not None else ""
        reviewed_box_text = spec.get("box_text", "")
        if (figure is None or spec["doc"] not in pdfs or figure["doc"] != spec["doc"]
                or figure["page"] != spec["page"] or figure["detector_label"] != "figure"
                or any(figure.get(key) for key in ("name", "caption", "kind"))
                or reviewed_box_text not in ("", "J") or box_text != reviewed_box_text):
            raise ValueError(f"Reviewed SI drawing does not match an unnamed supplement crop: {figure_id}")
        if _digest(figure["image"]) != spec["image_sha256"]:
            raise ValueError(f"Reviewed SI drawing checksum differs for {figure_id}")
        grouped[spec["doc"]].append((figure_id, spec))

    matched_names = {}
    for doc, entries in grouped.items():
        pdf = pdfs[doc]
        digest = _digest(pdf)
        if any(spec["pdf_sha256"] != digest for _, spec in entries):
            raise ValueError(f"Reviewed SI drawing source checksum differs for {doc}")
        text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True, timeout=120)
        names = defaultdict(set)
        for label, name, source in systematic_name_headings(text, doc):
            names[(label, source["page"], source["quote"])].add(name)
        for figure_id, spec in entries:
            choices = names[(spec["label"], spec["page"], spec["heading_quote"])]
            if len(choices) != 1:
                raise ValueError(f"Reviewed SI drawing has no unique matching printed heading: {figure_id}")
            matched_names[figure_id], = choices

    graphs = resolve_opsin_batch(dict.fromkeys(matched_names.values()), opsin_command)
    records = {}
    with rdBase.BlockLogs():
        for figure_id, spec in specs.items():
            reference = graphs.get(matched_names[figure_id])
            drawn = spec["drawn_smiles"]
            read = Chem.MolFromSmiles(drawn) if "*" not in drawn else None
            named = Chem.MolFromSmiles(reference) if reference and "*" not in reference else None
            if (read is None or named is None or read.GetNumAtoms() == 0
                    or Chem.MolToSmiles(read) != Chem.MolToSmiles(named)):
                raise ValueError(f"Reviewed SI drawing disagrees with its source name: {figure_id}")
            records[figure_id] = {
                "figure_id": figure_id, "status": "ok", "image_extractor": "reviewed local SI drawing",
                "vision_labels": {spec["label"]: drawn}, "output": {"reactions": []},
                "reviewed_si_drawing": {**{key: spec[key] for key in (*required, "page")},
                                        **({"box_text": spec["box_text"]} if spec.get("box_text") else {}),
                                        "systematic_name": matched_names[figure_id], "named_smiles": reference},
            }
    return records
