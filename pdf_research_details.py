"""Extract source-linked experimental details from the native PDF paragraphs."""

import argparse
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path


_NUMBER = r"[+−-]?\d+(?:\.\d+)?"
_UNIT = (
    r"mol\s*%|equiv\.?|eq\.?|mmol|[μµu]mol|mol|mg|[μµu]g|kg|g|mL|[μµu]L|L|"
    r"mM|M|°\s*[CF]|℃|℉|°\s*K|K|hours?|hrs?\.?|h|minutes?|mins?\.?|"
    r"seconds?|secs?\.?|s|days?|nm|rpm|bar|atm|Pa|kPa|MPa"
)
_QUANTITY = re.compile(
    rf"(?<![\w.])(?:(?P<qualifier>[<>]=?|[≤≥~≈]|\bca\.)\s*)?"
    rf"(?P<first>{_NUMBER})(?:\s*[-–−]\s*(?P<last>{_NUMBER}))?\s*"
    rf"(?P<unit>{_UNIT})(?![\w%]|\.\d)"
)
_GROUP = re.compile(r"\([^()\n]+\)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_EXCLUDED_SECTION = re.compile(r"^(?:\d+[. ]+)?(?:references(?: and notes)?|bibliography|acknowledg\w*)\b", re.I)
_PROCEDURE_VERB = re.compile(
    r"\b(?:added|charged|dissolved|suspended|combined|stirred|heated|cooled|warmed|irradiated|"
    r"refluxed|transferred|injected|sonicated|maintained|performed|placed|afforded|obtained|yielded)\b", re.I
)
_REPORTED_MATERIAL = re.compile(r"^\s*(?:[\w-]+\s+){0,3}(?:solid|oil|powder|crystals?)\s*[,;:(]", re.I)
_STEPS = re.compile(
    r"\b(?:(?P<quench>quenched)|(?P<extract>extracted)|(?P<wash>washed)|"
    r"(?P<dry>dried\s+(?:over|with|under|in|by))|(?P<filter>filtered)|"
    r"(?P<concentrate>concentrated|evaporated|solvent was removed)|"
    r"(?P<purify>purified|recrystallized|recrystallised|distilled))\b"
    r"(?!\s+(?:product|material|sample|compound|layer)\b)", re.I
)
_ANALYTICAL = re.compile(
    r"(?P<nmr>\b(?:(?:1[Hh]|13[Cc]|19[Ff]|31[Pp]|11[Bb])\s*[-–]?\s*)?NMR\s*\(\s*"
    r"(?P<frequency>\d+(?:\.\d+)?)\s*MHz\b[^)]{0,100}\)\s*[:;,]?\s*δ)"
    r"|(?P<hrms>\bHRMS\b[^;.]{0,200}?\bcalc(?:d|ulated)\.?\s*[^;.]{0,110}?"
    r"(?P<calculated>\d+\.\d+)\s*[,;]?\s*\bfound\b\s*[:=]?\s*(?P<found>\d+\.\d+))"
    r"|(?P<melting_point>\b(?:m\s*\.\s*p\s*\.|melting point)\s*[:=]?\s*"
    r"(?P<melting_start>\d+(?:\.\d+)?)(?:\s*[-–−]\s*(?P<melting_end>\d+(?:\.\d+)?))?\s*(?:°\s*C|℃))"
)
_ANALYTICAL_START = re.compile(r"\b(?:(?:1[Hh]|13[Cc]|19[Ff]|31[Pp]|11[Bb])\s*[-–]?\s*)?NMR\s*\(|\b(?:HRMS|IR)\s*[(:]")

_UNIT_ALIASES = {
    "eq": "equiv", "℃": "°C", "℉": "°F", "°K": "K",
    "hour": "h", "hours": "h", "hr": "h", "hrs": "h",
    "minute": "min", "minutes": "min", "mins": "min",
    "second": "s", "seconds": "s", "sec": "s", "secs": "s",
    "day": "d", "days": "d",
}
_QUANTITY_KINDS = {
    "mass": ("kg", "g", "mg", "µg"),
    "amount": ("mol", "mmol", "µmol"),
    "volume": ("L", "mL", "µL"),
    "equivalents": ("equiv",),
    "molar_percentage": ("mol%",),
    "concentration": ("M", "mM"),
    "temperature": ("°C", "°F", "K"),
    "duration": ("h", "min", "s", "d"),
    "wavelength": ("nm",),
    "stirring_rate": ("rpm",),
    "pressure": ("Pa", "kPa", "MPa", "bar", "atm"),
}
_KIND_BY_UNIT = {unit: kind for kind, units in _QUANTITY_KINDS.items() for unit in units}


def _number(raw):
    return str(Decimal(raw.replace("−", "-")))


def _quantity(match, offset):
    raw_unit = re.sub(r"\s+", "", match["unit"]).rstrip(".").replace("μ", "µ")
    unit = _UNIT_ALIASES.get(raw_unit, raw_unit)
    if unit in ("ug", "umol", "uL"):
        unit = "µ" + unit[1:]
    quantity = {
        "kind": _KIND_BY_UNIT[unit], "unit": unit, "raw": match[0],
        "span": [offset + match.start(), offset + match.end()],
    }
    if match["last"] is None:
        quantity["value"] = _number(match["first"])
    else:
        a, b = sorted(Decimal(_number(raw)) for raw in (match["first"], match["last"]))
        quantity.update(lower=str(a), upper=str(b))
    if match["qualifier"] is not None:
        quantity["qualifier"] = match["qualifier"]
    return quantity


def _body_details(text):
    quantities, steps = [], []
    analytical = _ANALYTICAL_START.search(text)
    procedure = text[:analytical.start()] if analytical else text
    start = 0
    for end in [*(m.start() for m in _SENTENCE_END.finditer(procedure)), len(procedure)]:
        sentence = procedure[start:end]
        operations = list(_STEPS.finditer(sentence))
        for i, match in enumerate(operations):
            next_start = operations[i + 1].start() if i + 1 < len(operations) else len(sentence)
            action = sentence[match.start():next_start].rstrip(" ,;.")
            steps.append({"operation": match.lastgroup, "text": action,
                          "span": [start + match.start(), start + match.start() + len(action)]})
        if operations or _PROCEDURE_VERB.search(sentence) or _REPORTED_MATERIAL.match(sentence):
            groups = [m for m in _GROUP.finditer(sentence) if _QUANTITY.search(m[0])]
            for match in _QUANTITY.finditer(sentence):
                quantity = _quantity(match, start)
                for group in groups:
                    if group.start() <= match.start() < group.end():
                        quantity["group_span"] = [start + group.start(), start + group.end()]
                        break
                quantities.append(quantity)
        start = end
    return quantities, steps


def _characterization(text):
    measurements = []
    for match in _ANALYTICAL.finditer(text):
        if match["nmr"] is not None:
            fields = {"method": "nmr", "frequency_mhz": match["frequency"]}
        elif match["hrms"] is not None:
            fields = {"method": "hrms", "m_z_calculated": match["calculated"], "m_z_found": match["found"]}
        else:
            fields = {"method": "melting_point", "unit": "°C", "first": match["melting_start"]}
            if match["melting_end"] is not None:
                fields["last"] = match["melting_end"]
        measurements.append({**fields, "text": match[0], "span": [match.start(), match.end()]})
    return measurements


def extract_research_details(paragraphs):
    """Return candidates tied to paragraph IDs and exact character spans.

    A paragraph can span multiple pages. The export retains that page set and
    leaves compound and experiment assignment to later reconciliation.
    """
    findings = []
    for paragraph in paragraphs:
        if _EXCLUDED_SECTION.match(paragraph["section"]):
            continue
        text = paragraph["text"]
        quantities, workup = _body_details(text)
        characterization = _characterization(text)
        if quantities or workup or characterization:
            findings.append({
                "paragraph_id": paragraph["id"], "doc": paragraph["doc"], "pages": paragraph["pages"],
                "section": paragraph["section"], "quantities": quantities, "workup": workup,
                "characterization": characterization,
            })
    counts = Counter()
    for item in findings:
        for field in ("quantities", "workup", "characterization"):
            counts[field] += len(item[field])
    return {"schema_version": 1, "paragraphs": findings, "counts": dict(counts)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay research extraction from an existing document.json.")
    parser.add_argument("document", type=Path)
    args = parser.parse_args(argv)
    source = json.loads(args.document.read_text(encoding="utf-8"))
    print(json.dumps(extract_research_details(source["paragraphs"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
