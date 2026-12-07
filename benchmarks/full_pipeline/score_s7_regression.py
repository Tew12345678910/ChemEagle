"""Score the source-checked S7 conversion table missed in the pilot.

This is one regression case, not a whole-document accuracy benchmark.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = "ba73689621b1471ac314bb78e7b5ba6d90765f969efbebe068002a9574c405e2"
EXPECTED = Counter({
    ("1", "A", "conversion", "60%", "nmr analysis"): 1,
    ("1", "B", "conversion", "27%", "nmr analysis"): 1,
    ("2", "A", "conversion", "73%", "nmr analysis"): 1,
    ("2", "B", "conversion", "27%", "nmr analysis"): 1,
    ("3", "A", "conversion", "73%", "nmr analysis"): 1,
    ("3", "B", "conversion", "27%", "nmr analysis"): 1,
    ("4", "A", "conversion", "100%", "nmr analysis"): 1,
    ("4", "B", "conversion", "0%", "nmr analysis"): 1,
    ("4", "A", "yield", "90%", "isolated"): 1,
    ("4", "B", "yield", "<5%", "isolated"): 1,
})


def score(document, source):
    if hashlib.sha256(Path(source).read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Source PDF hash does not match the checked S7 reference")
    actual = Counter()
    for row in document.get("reactions") or []:
        if (row.get("doc"), row.get("page"), row.get("figure_id")) != ("si", 12, "si_p12_1"):
            continue
        if "table s7" not in str((row.get("evidence") or {}).get("quote") or "").lower():
            continue
        labels = [str(p.get("label") or "").strip().upper() for p in row.get("products") or []]
        for label in labels:
            for value in row.get("additional_info") or []:
                key = (str(row.get("entry") or "").strip(), label, str(value.get("role") or "").strip().lower(),
                       str(value.get("text") or "").strip(), str(value.get("basis") or "").strip().lower())
                if key[2] in ("conversion", "yield"):
                    actual[key] += 1
    return {"matched": sum((EXPECTED & actual).values()), "expected": sum(EXPECTED.values()),
            "missing": [list(key) for key in (EXPECTED - actual).elements()],
            "unexpected": [list(key) for key in (actual - EXPECTED).elements()]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument("source_pdf", type=Path)
    args = parser.parse_args()
    result = score(json.loads(args.document.read_text()), args.source_pdf)
    print(json.dumps(result, indent=2))
    if result["missing"] or result["unexpected"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
