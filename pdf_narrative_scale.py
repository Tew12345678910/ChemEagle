"""Preserve explicitly reported scale-up measurements as observations."""

import re


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_SCALE = re.compile(r"\b(?:gram[ -]scale|(?:on|at)\s+(?:a\s+)?gram\s+scale)\b", re.I)
_CROSSREF = re.compile(r"\b(Table|Scheme)\s+(\d+)(?:\s*,\s*entry\s+(\d+))?\b", re.I)
_MASS = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(mg|g|kg)\b(?!\s*/)", re.I)
_YIELD = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%\s*(?:isolated\s+)?yield\b", re.I)
_PAREN_RESULT = re.compile(r"\(\s*\d+(?:\.\d+)?\s*(?:mg|g|kg)\s*,\s*(\d+(?:\.\d+)?)\s*%(?!\s*(?:ee|er|de|dr)\b)", re.I)


def collect_scale_observations(paragraphs):
    observations = []
    for paragraph in paragraphs:
        if paragraph.get("doc") != "main" or not paragraph.get("id") or not paragraph.get("pages"):
            continue
        for sentence in _SENTENCE.split(paragraph.get("text") or ""):
            crossref = _CROSSREF.search(sentence)
            masses = list(_MASS.finditer(sentence))
            yields = list(_YIELD.finditer(sentence)) or list(_PAREN_RESULT.finditer(sentence))
            if not (_SCALE.search(sentence) and len(masses) == len(yields) == 1
                    and re.search(r"\b(?:synthesi[sz]ed|prepared|obtained|produced|performed|carried\s+out|isolated|affording)\b", sentence, re.I)
                    and 0 <= float(yields[0][1]) <= 100):
                continue
            observation = {"status": "source_review_required", "doc": paragraph["doc"],
                "pages": paragraph["pages"], "source_id": paragraph["id"], "quote": sentence.strip(),
                "mass": masses[0][1] + " " + masses[0][2], "yield": yields[0][1] + "%",
                "reason": "scale_up_may_be_a_separate_experiment"}
            if crossref:
                observation["source_reference"] = crossref[1].title() + " " + crossref[2]
                if crossref[3]:
                    observation["entry"] = crossref[3]
            observations.append(observation)
    return observations
