"""Typed review of ambiguous printed SI labels without creating reaction records."""

from collections import Counter
import math
import re

from pdf_clairic import ClairicAPIError, ClairicClient
from pdf_si_text import _IMPLICIT_LABEL


CLEF_MODELS = ("clef", "clef-flash", "clef-omni")
_PRINTED_ID = re.compile(
    rf"(?<![\w.])(?:{_IMPLICIT_LABEL.pattern})(?:\([A-Z0-9+-]{{1,8}},\s*[A-Z0-9+-]{{1,8}}\))?(?![\w.%])",
    re.I,
)


class ClefClient(ClairicClient):
    models = CLEF_MODELS

    def decide(self, state, questions):
        return self._extract_hosted({"model": self.model, "state": state, "questions": questions})


def review_implicit_labels(doc, anchors, rows, client):
    """Review each ambiguous SI claim. Terra's source-verified rows remain authoritative."""
    from performance_profile import pdf_stage

    report = {"doc": doc, "configured": client.configured, "requests": 0, "failed_requests": 0,
              "input_tokens": 0, "requests_with_token_usage": 0, "outcomes": []}
    if not client.configured:
        return report
    existing = {(row["page"], row["evidence"]["line"]): row["entry"] for row in rows}
    for start in range(0, len(anchors), 8):
        excerpts, questions, candidates = [], {}, {}
        for location, (value, _, _, _, context, marked) in anchors[start:start + 8]:
            page, line = location
            tag = f"p{page}_l{line}"
            excerpt = "\n".join((">>> " if index == marked else "") + text for index, text in enumerate(context))
            labels = list(dict.fromkeys(match[0].lower() for match in _PRINTED_ID.finditer(excerpt)))
            if not 1 <= len(labels) <= 24:
                continue
            choices = {f"id_{index}": label for index, label in enumerate(labels)}
            criteria = {key: f"The explicitly printed product identifier {label}" for key, label in choices.items()}
            criteria["none"] = "The marked procedure does not support a unique printed product identifier."
            questions[tag] = {"type": "choice", "criteria": criteria,
                              "instructions": f"For {tag} only, select the printed identifier of the product obtained "
                                              "in the marked procedure. Ignore starting materials, citations, "
                                              "quantities and neighboring procedures."}
            excerpts.append(f"Excerpt {tag}\n{excerpt}")
            candidates[tag] = (location, value, choices)
        if not questions:
            continue
        report["requests"] += 1
        try:
            with pdf_stage("clef_si_review"):
                response = client.decide("\n\n".join(excerpts), questions)
        except ClairicAPIError:
            report["failed_requests"] += 1
            continue
        usage = response.get("usage") or {}
        if type(usage.get("input_tokens")) is int and usage["input_tokens"] >= 0:
            report["input_tokens"] += usage["input_tokens"]
            report["requests_with_token_usage"] += 1
        for tag, (location, value, choices) in candidates.items():
            answer = response["answers"].get(tag)
            choice = answer.get("choice") if isinstance(answer, dict) else None
            if not isinstance(choice, str) or (choice != "none" and choice not in choices):
                continue
            selected = choices.get(choice)
            accepted = existing.get(location)
            row = {"page": location[0], "line": location[1], "printed_yield": value,
                   "clef_label": selected, "terra_label": accepted,
                   "decision": "agreement" if selected == accepted else "disagreement"}
            confidence = answer.get("confidence")
            if type(confidence) in (int, float) and math.isfinite(confidence) and 0 <= confidence <= 1:
                row["confidence"] = confidence
            report["outcomes"].append(row)
    report["decisions"] = dict(Counter(row["decision"] for row in report["outcomes"]))
    return report
