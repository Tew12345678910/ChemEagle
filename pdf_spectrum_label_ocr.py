"""Read short compound identifiers around a detected SI drawing."""

import csv
import io
import os
import re
import subprocess

from PIL import Image, ImageOps


_PRINTED_LABEL = re.compile(r"[0-9]{1,3}[a-z]{1,3}", re.ASCII)


def _read_label(image, psm, minimum):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    try:
        response = subprocess.run(
            ["tesseract", "stdin", "stdout", "--psm", str(psm), "tsv"],
            input=stream.getvalue(), capture_output=True, check=True, timeout=15,
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    words = csv.DictReader(io.StringIO(response.stdout.decode()), delimiter="\t", quoting=csv.QUOTE_NONE)
    matches = set()
    for row in words:
        label = row["text"].strip().lower().removesuffix(",")
        if _PRINTED_LABEL.fullmatch(label) and float(row["conf"]) >= minimum:
            matches.add(label)
    return next(iter(matches)) if len(matches) == 1 else None


def refine_drawing_labels(image, prediction, candidates):
    """Recheck numeric OCR and read below a single drawing whose label box was missed."""
    boxes = prediction["bboxes"]
    linked = {}
    for molecule_id, label_id in prediction.get("corefs") or ():
        linked.setdefault(molecule_id, []).append(label_id)

    scaled = None
    width, height = image.size
    single_molecule = sum(box.get("category_id") == 1 for box in boxes) == 1
    for index, box in enumerate(boxes):
        smiles = box.get("smiles")
        candidate = candidates.get(smiles)
        if not candidate or candidate["partial"]:
            continue
        baseline = candidate["ocr_label_candidates"]
        if baseline and not all(label.isdecimal() for label in baseline):
            continue
        label = None
        method = None
        identifiers = linked.get(index, ())
        if len(identifiers) == 1 and 0 <= identifiers[0] < len(boxes):
            identifier = boxes[identifiers[0]]
            if identifier.get("category_id") != 3:
                continue
            if scaled is None:
                import cv2
                import numpy as np

                scaled = Image.fromarray(cv2.resize(np.asarray(image), None, fx=3, fy=3))
            x1, y1, x2, y2 = identifier["bbox"]
            patch = scaled.crop((max(0, int(x1*scaled.width)), max(0, int(y1*scaled.height)),
                                 min(scaled.width, int(x2*scaled.width)),
                                 min(scaled.height, int(y2*scaled.height))))
            if patch.width and patch.height:
                label = _read_label(patch, 8, 65)
                method = "linked_identifier_box"
        elif not identifiers and not baseline and single_molecule:
            left, top, right, bottom = (int(v*n) for v, n in zip(box["bbox"], (width, height, width, height), strict=True))
            wide, tall = right-left, bottom-top
            patch = image.crop((max(0, left-wide//10), max(0, bottom-tall//20), min(width, right+wide//10),
                                min(height, bottom+max(10, min(tall//2, height//9)))))
            if patch.width and patch.height:
                resized = patch.resize((patch.width*3, patch.height*3), Image.Resampling.BICUBIC)
                label = _read_label(ImageOps.expand(resized, border=10, fill="white"), 11, 75)
                method = "below_unlinked_molecule"
        if label:
            candidate["baseline_ocr_label_candidates"] = baseline
            candidate["ocr_label_candidates"] = [label]
            candidate["ocr_label_evidence"] = {"reader": "tesseract", "region": method}
