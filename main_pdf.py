"""ChemEagle over a whole PDF: the article (and optionally its SI) handled as one document.

VisualHeist cuts figures and tables out of the pages. The selected crop pipeline processes each region
and reconciles its output with the rest of the document:

1. Document layer: the text layer (pdfplumber) in reading order, split into paragraphs with their section;
   every figure with its printed name (Scheme 2, Table S3), caption, footnotes, page and box; and per
   paragraph the figures it cites (Scheme 2, Table 1 entry 5) and the compound labels it names (bold 3a).
2. Compound labels across figures: one label -> structure table for the document, from the structures the
   molecule agent saw drawn next to each label, then from the compound names of characterisation paragraphs
   ("tert-Butyl Benzoyl-L-phenylalaninate (3a). ...", turned into structures by OPSIN), then from labelled
   molecules of the extracted reactions. A reactant, product or condition that only names a label gets that structure. When a figure
   does not draw a label but gives it a structure anyway (built from a template row), the structure drawn
   elsewhere replaces it; a figure that draws the label itself keeps its own, flagged if the two differ.
3. Text context: every figure gets its caption, footnotes and the paragraphs that cite it or name its
   compounds. Optionally (on by default) one text-only LLM call per figure adds the conditions, yields and
   selectivities the text states for its reactions. An item is kept only when its quoted evidence is found
   verbatim in the cited text; it is marked ``"source": "text"``.
4. Main text agent: before the extraction, every figure gets its role (substrate scope, optimization,
   mechanism, control experiment, spectra ...) from its caption and the sentences citing it; spectra and
   data plots are not extracted, and reactions of a mechanism are marked proposed_step. After it, the
   article and SI text are read for the reactions they state were run: a reaction a figure already holds
   gets the passage as a text_mention, a new one is added with ``"source": "text"``. Structures come from
   the label table or OPSIN, never from the LLM; every quote is checked against the cited paragraph.

    from main_pdf import ChemEagle_PDF
    doc = ChemEagle_PDF('paper.pdf', si_paths=['paper_si.pdf'], out_dir='paper_out')
    doc['reactions'], doc['figures'], doc['compounds'], doc['paragraphs']

    python main_pdf.py paper.pdf [--si paper_si.pdf] [--out paper_out] [--model gemini-3.7-flash]

The hybrid route runs main.ChemEagle on each figure. The Clairic route also uses it on reaction diagrams.
The original image results are cached so an interrupted run can resume.
"""
import argparse
import contextlib
import copy
import datetime
import json
import os
import re
import statistics
import sys
import time
import traceback
import unicodedata
from pathlib import Path
from typing import List, Optional, Sequence

from performance_profile import pdf_figure, pdf_profile, pdf_stage
from pdf_scan_ocr import has_printed_kinetic_isotope_ratio
from pdf_table_fields import is_outcome_header, is_table

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

FIGURE_KINDS = {"scheme": "Scheme", "schemes": "Scheme", "table": "Table", "tables": "Table",
                "figure": "Figure", "figures": "Figure", "fig.": "Figure", "figs.": "Figure",
                "chart": "Chart", "charts": "Chart"}
CAPTION_RE = re.compile(r"^(Scheme|Table|Figure|Fig\.|Chart)\s+(S?\d{1,3}s?)(\s*[.:|]|\s+(?=[A-Z(]))")
PDF_PIPELINE_NAMES = {
    "hybrid": "PDF Specialist Hybrid",
    "targeted": "PDF Targeted Crops",
    "optimized": "PDF Targeted Crops with SI Evidence",
    "cascade": "PDF Evidence Cascade",
    "research": "PDF Research Extraction",
    "clairic": "PDF Clairic Evidence Cascade",
}
FIGURE_ROUTES = tuple(PDF_PIPELINE_NAMES)
_RESEARCH_ROUTES = ("research", "clairic")
REF_RE = re.compile(r"\b(Schemes?|Tables?|Figures?|Figs?\.|Charts?)\s+"
                    r"(S?\d{1,3}[a-z]?(?:\s*(?:,|and|&|to|[-‐-―−])\s*S?\d{1,3}[a-z]?)*)")
ENTRY_RE = re.compile(r"\bentr(?:y|ies)\s+(\d{1,3}[a-z]?\b"
                      r"(?:\s*(?:,|and|&|to|[-‐-―−])\s*\d{1,3}[a-z]?\b)*)", re.I)
BOLD_FONT_RE = re.compile(r"(bold|smbd|semibold|demibold|demi|black|heavy|,b$|-b$)", re.I)
LABEL_RE = re.compile(
    r"^(?:(?:ent-|rac-)?(?:\d{1,3}[a-z]{0,3}|s\d{1,3}[a-z]{0,2}|[a-z]\d{1,3})|[ez]-\d{1,3}[a-z]{0,3})'{0,2}$",
)
MARKER_RE = re.compile(r"^[a-z*†‡§](?:,[a-z])*$")
NO_LINK_SECTIONS = ("references", "notes", "associated content", "author information", "acknowledgment",
                    "acknowledgement", "supporting information")
CHEMICAL_ROLES = {"reagent", "catalyst", "solvent", "additive", "ligand", "base", "acid", "oxidant",
                  "reductant", "promoter", "initiator", "photocatalyst"}
CONDITION_ROLES = CHEMICAL_ROLES | {"temperature", "time", "atmosphere", "light", "pressure", "scale",
                                    "concentration", "other"}
RESULT_ROLES = {"yield", "ee", "er", "dr", "de", "conversion", "selectivity", "note"}


# ================================================================== text helpers
def norm_text(s):
    """Comparison form: NFKC, one dash, one quote style, no soft hyphens, single spaces, lower case."""
    s = unicodedata.normalize("NFKC", str(s or ""))
    s = re.sub(r"[‐-―−﹘﹣－]", "-", s)
    s = re.sub(r"[‘’‚′]", "'", s)
    s = re.sub(r"[“”„″]", '"', s)
    s = s.replace("­", "")
    return re.sub(r"\s+", " ", s).strip().lower()


def norm_label(raw) -> Optional[str]:
    """A printed compound label in comparison form ('(3a)' -> '3a', "1a′" -> "1a'"), or None."""
    s = unicodedata.normalize("NFKC", str(raw or "")).strip()
    s = re.sub(r"^(compounds?|cpd\.?)\s+", "", s, flags=re.I)
    s = s.strip("()[]{}").rstrip(",.;:").strip("()[]{}")
    s = re.sub(r"^([EZez])\)[-‐−–](?=\d)", r"\1-", s)
    s = re.sub(r"[′’‘`´]", "'", s).replace("″", "''")
    s = re.sub(r"\s+", "", s).lower()
    return s if s and LABEL_RE.match(s) else None


def expand_label_token(token) -> List[str]:
    """Labels a bold token names: '3a' -> [3a]; '3a,b' -> [3a, 3b]; '3a−3d' / '3a-d' -> [3a .. 3d]."""
    t = unicodedata.normalize("NFKC", str(token or "")).strip().strip("()[]").rstrip(",.;:")
    t = re.sub(r"[‐-―−]", "-", t)
    m = re.match(r"^(\d{1,3})([a-z])\s*-\s*(?:\1)?([a-z])$", t)
    if m and m.group(2) < m.group(3) and ord(m.group(3)) - ord(m.group(2)) < 26:
        return [m.group(1) + chr(c) for c in range(ord(m.group(2)), ord(m.group(3)) + 1)]
    m = re.match(r"^(\d{1,3})([a-z](?:,[a-z])+)$", t)
    if m:
        return [m.group(1) + c for c in m.group(2).split(",")]
    lab = norm_label(t)
    return [lab] if lab else []


def _numbers(spec, *, keep_suffix=False) -> List[str]:
    """'2-4' -> ['2', '3', '4']; '1 and 2' -> ['1', '2']; 'S1, S3' -> ['S1', 'S3']."""
    if not keep_suffix:
        spec = re.sub(r"(?<!\w)(\d{1,3})s\b", r"S\1", spec)
    spec = re.sub(r"[‐-―−]", "-", spec)
    out = []
    for part in re.split(r"\s*(?:,|and|&)\s*", spec):
        m = re.match(r"^(S?)(\d{1,3})\s*(?:-|to)\s*(S?)(\d{1,3})$", part.strip())
        if m and int(m.group(4)) - int(m.group(2)) in range(1, 30):
            out += [m.group(1) + str(n) for n in range(int(m.group(2)), int(m.group(4)) + 1)]
        elif part.strip():
            out.append(part.strip().lower() if keep_suffix else re.sub(r"[a-z]$", "", part.strip()))
    return out


def _family(fontname):
    name = str(fontname or "").split("+")[-1]
    return re.split(r"[-,]", name)[0].lower()


def _is_bold(fontname):
    return bool(BOLD_FONT_RE.search(str(fontname or "").split("+")[-1]))


STYLE_HINT_RE = re.compile(r"(regular|roman|book|italic|oblique|light|medium|bold|smbd|semibold|demi|black|heavy|"
                           r"condensed|-it|it$|mt$)", re.I)
LABELISH_RE = re.compile(r"^\(?\d{1,3}[a-z]{0,3}\)?[,.;:]?$")


def mark_emphasis(words):
    """Set w["bold"] on every word. Fonts named bold count; so does a full-size font whose name has no style
    hint (subset aliases such as AdvOT51c1769e) when label-like tokens (1a, 2b) make up a quarter of it."""
    if not words:
        return
    typical = statistics.median([w["size"] for w in words])
    stats = {}
    for w in words:
        if w["size"] >= 0.85 * typical:
            st = stats.setdefault(w["fontname"], [0, 0])
            st[0] += 1
            st[1] += bool(LABELISH_RE.match(w["text"]))
    emphasis = {f for f in stats if _is_bold(f)}
    for f, (n, labelish) in stats.items():
        if f not in emphasis and not STYLE_HINT_RE.search(f.split("+")[-1]) and labelish >= 3 and labelish >= 0.25 * n:
            emphasis.add(f)
    for w in words:
        w["bold"] = w["fontname"] in emphasis or _is_bold(w["fontname"])


# ================================================================== page text layout
def _rows(words):
    """Words grouped into visual rows. A word joins a row when its box overlaps the row's core (the box of
    its main-size text) by half the smaller height, so sub- and superscripts and footnote markers stay with
    their line while the next line, which does not overlap, starts a new row."""
    if not words:
        return []

    def share(row, w):
        overlap = min(row["bottom"], w["bottom"]) - max(row["top"], w["top"])
        return overlap / max(1e-6, min(w["bottom"] - w["top"], row["bottom"] - row["top"]))

    def beside(row, w, gap=12.0):
        return any(max(w["x0"], v["x0"]) - min(w["x1"], v["x1"]) <= gap for v in row["words"])

    typical = statistics.median([w["size"] for w in words])
    rows = []
    # full-size text first: it defines the lines
    for w in sorted((w for w in words if w["size"] >= 0.8 * typical), key=lambda w: (w["top"], w["x0"])):
        best = max(rows[-8:], key=lambda r: share(r, w), default=None)
        if best is None or share(best, w) < 0.5:
            rows.append({"top": w["top"], "bottom": w["bottom"], "size": w["size"], "words": [w]})
        else:
            best["words"].append(w)
    # then sub- and superscripts and footnote markers, each to the overlapping line it sits next to
    for w in sorted((w for w in words if w["size"] < 0.8 * typical), key=lambda w: (w["top"], w["x0"])):
        near = [r for r in rows if share(r, w) >= 0.3 and beside(r, w)]
        best = max(near, key=lambda r: share(r, w), default=None)
        if best is None:
            rows.append({"top": w["top"], "bottom": w["bottom"], "size": w["size"], "words": [w]})
        else:
            best["words"].append(w)
    return sorted(rows, key=lambda r: r["top"])


def _clean_words(words):
    """Upright text only (no rotated margin notes), without oversized glyphs (section squares, drop caps)."""
    words = [w for w in words if w.get("upright", True) and w["text"].strip()]
    if not words:
        return words
    typical = statistics.median([w["size"] for w in words])
    return [w for w in words if not (w["size"] > 2.5 * typical and len(w["text"]) <= 2)]


def _segment(words):
    words = sorted(words, key=lambda w: w["x0"])
    text = ""
    for i, w in enumerate(words):
        if i and w["x0"] - words[i - 1]["x1"] > 0.8:
            text += " "
        text += w["text"]
    sizes = [w["size"] for w in words]
    nchar = sum(len(w["text"]) for w in words) or 1
    fam = {}
    for w in words:
        fam[_family(w["fontname"])] = fam.get(_family(w["fontname"]), 0) + len(w["text"])
    return {"words": words, "text": text, "x0": min(w["x0"] for w in words), "x1": max(w["x1"] for w in words),
            "top": min(w["top"] for w in words), "bottom": max(w["bottom"] for w in words),
            "size": statistics.median(sizes),
            "bold": sum(len(w["text"]) for w in words if w.get("bold", _is_bold(w["fontname"]))) / nchar,
            "family": max(fam, key=fam.get)}


def page_segments(words, gutter=12.0, *, page_width=None):
    """Rows split at wide horizontal gaps: one segment per column piece of a line."""
    rows = [sorted(row["words"], key=lambda word: word["x0"]) for row in _rows(words)]
    narrow_gutters = set()
    if page_width is not None:
        middle = page_width / 2
        gaps = _count(
            (round(left["x1"] / 2), round(right["x0"] / 2))
            for row in rows if row[0]["x0"] <= 0.28 * page_width and row[-1]["x1"] >= 0.72 * page_width
            for left, right in zip(row, row[1:])
            if left["x1"] <= middle <= right["x0"] and 8 <= right["x0"] - left["x1"] <= gutter
        )
        narrow_gutters = {gap for gap, count in gaps.items() if count >= 4}
    out = []
    for ws in rows:
        cuts = [i for i, (left, right) in enumerate(zip(ws, ws[1:]), start=1)
                if right["x0"] - left["x1"] > gutter
                or (round(left["x1"] / 2), round(right["x0"] / 2)) in narrow_gutters]
        start = 0
        for i in (*cuts, len(ws)):
            out.append(_segment(ws[start:i]))
            start = i
    return out


def reading_order(segs, page_width):
    """Segments in reading order: full-width bands top to bottom, two-column bands left then right."""
    mid = page_width / 2
    wide = [s for s in segs if s["x1"] - s["x0"] > 0.25 * page_width]
    two_col = (sum(1 for s in wide if s["x1"] <= mid + 4) >= 4 and sum(1 for s in wide if s["x0"] >= mid - 4) >= 4)
    for s in segs:
        s["col"] = ("L" if s["x1"] <= mid + 4 else "R" if s["x0"] >= mid - 4 else "S") if two_col else "S"
    bands = []
    for s in sorted(segs, key=lambda s: s["top"]):
        kind = "span" if s["col"] == "S" else "cols"
        if not bands or bands[-1]["kind"] != kind:
            bands.append({"kind": kind, "segs": []})
        bands[-1]["segs"].append(s)
        s["band"] = len(bands) - 1
    ordered = []
    for b in bands:
        if b["kind"] == "span":
            ordered += sorted(b["segs"], key=lambda s: s["top"])
        else:
            ordered += sorted([s for s in b["segs"] if s["col"] == "L"], key=lambda s: s["top"])
            ordered += sorted([s for s in b["segs"] if s["col"] == "R"], key=lambda s: s["top"])
    return ordered


def _is_heading(seg):
    t = seg["text"].strip()
    return bool(t) and len(t) < 100 and bool(re.search(r"[A-Za-z]{3}", t)) and (t.startswith("■") or (seg["bold"] >= 0.85 and not t.endswith((".", ","))
                                                                      and not CAPTION_RE.match(t)))


def _si_product_headings_inside_figures(words, consumed, page_width):
    """Retain a figure-masked product heading only next to characterization text."""
    body = page_segments([word for word in words if id(word) not in consumed], page_width=page_width)
    restored = set()
    for segment in page_segments([word for word in words if id(word) in consumed], page_width=page_width):
        if (not re.fullmatch(r"Product\s+\d{1,3}[a-z]{1,3}", segment["text"].strip(), re.I)
                or not _is_heading(segment)):
            continue
        nearby = [other for other in body if 0 <= other["top"] - segment["top"] <= 80]
        if any(re.search(r"\byield\s*[:=]", other["text"], re.I)
               and re.search(r"\bNMR\s*\(", other["text"], re.I) for other in nearby):
            restored.update(id(word) for word in segment["words"])
    return restored


def _si_hrms_found_values_inside_figures(words, consumed, page_width):
    """Restore a uniquely adjacent found value masked by a figure box."""
    body = page_segments([word for word in words if id(word) not in consumed], page_width=page_width)
    masked = page_segments([word for word in words if id(word) in consumed], page_width=page_width)
    restored = set()
    for line in body:
        if not (re.search(r"\bHRMS\b", line["text"], re.I)
                and re.search(r"\bcalc(?:d|ulated)\b", line["text"], re.I)
                and re.search(r"\bfound\s*[:=]\s*$", line["text"], re.I)):
            continue
        values = [part for part in masked if 0 <= part["top"] - line["bottom"] <= 20
                  and re.fullmatch(r"\d{2,5}\.\d{3,7}\.?", part["text"].strip())]
        if len(values) == 1 and not any(line["bottom"] <= part["top"] < values[0]["top"] for part in body):
            restored.update(id(word) for word in values[0]["words"])
    return restored


def _join(a, b):
    if re.search(r"[A-Za-z]-$", a) and re.match(r"^[a-z]", b):
        return a[:-1] + b
    return a + " " + b


def _stitch_paragraph(left, right):
    """Preserve the exact merged text and the ending offset of each physical page."""
    joined = _join(left["text"], right["text"])
    if left["pages"][-1] != right["pages"][0]:
        left.setdefault("page_ends", [len(left["text"])])
        left["page_ends"][-1] = min(left["page_ends"][-1], len(joined) - len(right["text"]))
        left["page_ends"].append(len(joined))
        left["pages"].append(right["pages"][0])
    elif "page_ends" in left:
        left["page_ends"][-1] = len(joined)
    left["text"] = joined
    left["words"] += right["words"]


def _quote_pages(paragraph, quote):
    """Locate a unique quote in the normalized text without changing the saved quote."""
    if not (ends := paragraph.get("page_ends")):
        return []
    text = paragraph["text"]
    normalized, quoted = norm_text(text), norm_text(quote)
    position = normalized.find(quoted)
    if not quoted or position < 0 or normalized.find(quoted, position + 1) >= 0:
        return []
    boundaries = [0, *(len(norm_text(text[:end])) for end in ends)]
    return [page for page, start, end in zip(paragraph["pages"], boundaries[:-1], boundaries[1:], strict=True)
            if end > position and start < position + len(quoted)]


# ================================================================== figures
def _caption_label_at_edge(segment, match, body_family, box):
    # Some publishers use opaque embedded font names instead of a detectable bold face.
    if segment["family"] == body_family:
        return False
    distance = (segment["top"] - box[1] if match.group(1).lower() == "table"
                else box[3] - segment["bottom"])
    if not -3 <= distance <= 38:
        return False
    label_chars = len(match.group(1)) + len(match.group(2))
    label_fonts = set()
    for word in segment["words"]:
        if label_chars <= 0:
            return len(label_fonts) == 1 and word["fontname"] not in label_fonts
        label_fonts.add(word["fontname"])
        label_chars -= len(word["text"])
    return False


def _caption_and_footnotes(fsegs, body_family, *, caption_box=None):
    """Caption, footnotes and other printed text of one figure box (segments inside the box)."""
    fsegs = sorted(fsegs, key=lambda s: (s["top"], s["x0"]))
    caption, cap_idx = None, set()
    for i, s in enumerate(fsegs):
        m = CAPTION_RE.match(s["text"].strip())
        if m and (s["bold"] > 0.2 or m.group(3).strip() or
                  (caption_box is not None and _caption_label_at_edge(s, m, body_family, caption_box))):
            caption, cap_idx = s["text"].strip(), {i}
            last = s
            for j in range(i + 1, len(fsegs)):
                t = fsegs[j]
                if (t["top"] - last["bottom"] < 0.9 * last["size"] and t["family"] == s["family"]
                        and not _marker(t) and t["x0"] < last["x1"] and t["x1"] > s["x0"]):
                    caption = _join(caption, t["text"].strip())
                    cap_idx.add(j)
                    last = t
                elif t["top"] - last["bottom"] >= 0.2 * last["size"]:
                    break
            break
    footnotes, other = _footnotes([s for i, s in enumerate(fsegs) if i not in cap_idx and s["family"] == body_family])
    return caption, footnotes, other


def _footnotes(segs):
    """Footnotes ('aReaction conditions: ...') among text segments, and the segments that are none."""
    footnotes, other, current = [], [], None
    for s in sorted(segs, key=lambda s: (s["top"], s["x0"])):
        mk = _marker(s)
        if mk:
            current = {"marker": mk, "text": s["text"].strip()[len(mk):].strip(), "bottom": s["bottom"]}
            footnotes.append(current)
        elif current is not None and s["top"] - current["bottom"] < 0.9 * s["size"]:
            current["text"] = _join(current["text"], s["text"].strip())
            current["bottom"] = s["bottom"]
        else:
            current = None
            other.append(s["text"].strip())
    for k, fn in enumerate(footnotes):
        fn["id"] = "fn_%s" % (re.sub(r"[^a-z0-9]", "", fn["marker"]) or str(k + 1))
        fn.pop("bottom", None)
    return footnotes, other


def _marker(seg):
    """The footnote marker a segment starts with ('a' of 'aReaction conditions'), or None."""
    ws = seg["words"]
    if len(ws) < 2:
        return None
    first = ws[0]
    rest = statistics.median([w["size"] for w in ws[1:]])
    if MARKER_RE.match(first["text"]) and first["size"] <= 0.85 * rest:
        return first["text"]
    return None


def _figure_name(caption, doc_tag):
    m = CAPTION_RE.match(caption or "")
    if not m:
        return None, None, None
    kind = FIGURE_KINDS.get(m.group(1).lower(), m.group(1).title())
    number, = _numbers(m.group(2))
    return "%s %s" % (kind, number), kind, number


def _recover_printed_table_captions(doc):
    changed = False
    for fig in doc["figures"]:
        if fig.get("caption") or not is_table(fig):
            continue
        first, *header = (fig.get("box_text") or "").splitlines()[:7] or [""]
        prefix = "Supplementary "
        supplementary = fig["doc"].startswith("si") and first.startswith(prefix + "Table ")
        name, kind, number = _figure_name(first.removeprefix(prefix) if supplementary else first, fig["doc"])
        # Require the printed entry and outcome column headings beneath the title.
        if (kind == "Table" and any(re.match(r"^Entry\b", line, re.I) for line in header)
                and any(is_outcome_header(line) for line in header)):
            if supplementary and not number.startswith("S"):
                number = "S" + number
                name = f"{kind} {number}"
            fig.update(caption=first, name=name, kind=kind, number=number)
            changed = True
    return changed


def _paragraph_links(para, figures_by_name, doc_of):
    refs, last_table = [], None
    text = para["text"]
    for m in REF_RE.finditer(text):
        kind = FIGURE_KINDS.get(m.group(1).lower(), None)
        if not kind:
            continue
        for num in _numbers(m.group(2)):
            name = "%s %s" % (kind, num)
            ids = figures_by_name.get(name, [])
            ids = [i for i in ids if doc_of[i] == para["doc"]] or ids   # the article's Scheme 1, not the SI's
            entries = []
            tail = text[m.end():m.end() + 40]
            em = ENTRY_RE.match(tail.lstrip(" ,;("))
            if kind == "Table" and em:
                entries = _numbers(em.group(1), keep_suffix=True)
            refs.append({"figure": name, "figure_ids": ids, "entries": entries})
            if kind == "Table":
                last_table = refs[-1]
    for em in ENTRY_RE.finditer(text):   # "(entries 6 and 7)" without a table name: the last table cited
        before = text[max(0, em.start() - 45):em.start()]
        if last_table is not None and not re.search(r"Tables?\s+S?\d", before):
            for e in _numbers(em.group(1), keep_suffix=True):
                if e not in last_table["entries"]:
                    last_table["entries"].append(e)
    return refs


# ================================================================== document layer
def _detector(large, *, device=None):
    """VisualHeist (pdfmodel.methods), using CUDA when available by default."""
    import torch
    from pdfmodel.methods import BASE_MODEL_ID, LARGE_MODEL_ID, _create_model
    model, processor = _create_model(LARGE_MODEL_ID, "large") if large else _create_model(BASE_MODEL_ID, "base")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), processor


def _detect(image, model, processor):
    """pdfmodel.methods._tf_id_detection with the inputs on the model's device (same prompt and decoding)."""
    import torch
    inputs = processor(text="<OD>", images=image, return_tensors="pt")
    device = next(model.parameters()).device
    with torch.no_grad():
        ids = model.generate(input_ids=inputs["input_ids"].to(device), pixel_values=inputs["pixel_values"].to(device),
                             max_new_tokens=1024, do_sample=False, num_beams=3)
    text = processor.batch_decode(ids, skip_special_tokens=False)[0]
    return processor.post_process_generation(text, task="<OD>", image_size=(image.width, image.height))["<OD>"]


def render_pages(path, page_count, *, dpi, batch_pages=4):
    """Yield Poppler images in physical page order with bounded buffering."""
    from pdf2image import convert_from_path

    if batch_pages < 1:
        raise ValueError("render batch size must be positive")
    for first_page in range(1, page_count + 1, batch_pages):
        last_page = min(first_page + batch_pages - 1, page_count)
        images = convert_from_path(path, dpi=dpi, first_page=first_page, last_page=last_page)
        if len(images) != last_page - first_page + 1:
            raise ValueError(f"Poppler did not render pages {first_page}–{last_page} of {path}")
        yield from images
        del images


def _raster_reader_input(figure, scale, directory, *, regions=False, ocr_tsv=None):
    """Prepare a smaller hosted image without altering the source layout or native reader inputs."""
    if figure.get("detector_label") != "raster_page":
        return figure
    from PIL import Image

    selected = dict(figure)
    selected["original_raster_image"] = figure["image"]
    if regions:
        from pdf_scan_ocr import write_region_view

        overview = Path(directory) / f'{figure["figure_id"]}-regions.png'
        if not write_region_view(figure["image"], overview, scale, ocr_tsv=ocr_tsv):
            return figure
        selected["image"] = str(overview)
        selected["raster_region_view"] = True
    for field in ("image", "previous_page_image"):
        if field == "image" and regions:
            continue
        if selected.get(field):
            path = Path(directory) / f'{figure["figure_id"]}-{field}.png'
            with Image.open(selected[field]) as source:
                bounds = tuple(max(1, round(item * scale / 100)) for item in source.size)
                source.resize(bounds, Image.Resampling.LANCZOS).save(path)
            selected[field] = str(path)
    return selected


def _hosted_crop_views(figures, scale, directory, *, regions, ocr_hints=False):
    from pdf_scan_ocr import read_raster_ocr

    for figure in figures:
        raster_page = figure.get("detector_label") == "raster_page"
        ocr_text = ocr_tsv = None
        if raster_page and regions and ocr_hints:
            with pdf_stage("raster_ocr"):
                ocr_text, ocr_tsv = read_raster_ocr(figure["image"])
        with pdf_stage("prepare_raster_views"):
            selected = _raster_reader_input(figure, scale, directory, regions=regions, ocr_tsv=ocr_tsv)
        if raster_page:
            view = "regions" if selected.get("raster_region_view") else "scaled" if selected is not figure else "full"
            figure["hosted_raster_view"] = view
        if ocr_text is not None:
            selected = {**selected, "raster_ocr_text": ocr_text}
        yield selected


def _pdf_files(pdf_path, si_paths):
    supplements = [os.path.abspath(p) for p in si_paths]
    return [("main", os.path.abspath(pdf_path))] + [
        (f"si{i + 1}" if len(supplements) > 1 else "si", path)
        for i, path in enumerate(supplements)
    ]


def _layout_settings(route, *, dpi, large_detector, render_batch_pages, screen_si_spectra,
                     link_caption_labels, extract_si_yield_evidence, use_figure_roles, skip_spectra,
                     si_procedure_quantities=False, scan_page_fallback=False):
    if route in _RESEARCH_ROUTES:
        route = "cascade"
        si_procedure_quantities = scan_page_fallback = True
    optimized = route in ("optimized", "cascade")
    settings = {
        "dpi": dpi,
        "large_detector": large_detector,
        "render_batch_pages": render_batch_pages,
        "screen_si_spectra": (screen_si_spectra or optimized) and route != "hybrid" and use_figure_roles and skip_spectra,
        "link_caption_labels": link_caption_labels or optimized,
        "extract_si_yield_evidence": extract_si_yield_evidence or optimized or si_procedure_quantities,
        "screen_si_plot_axes": route == "cascade",
    }
    if si_procedure_quantities:
        settings["si_procedure_quantities"] = True
    if scan_page_fallback:
        settings["scan_page_fallback"] = True
    return settings


def parse_document(files: Sequence, out_dir: str, *, dpi: int = 200, large_detector: bool = True,
                   render_batch_pages: int = 4,
                   detector=None, link_caption_labels: bool = False, screen_si_spectra: bool = False,
                   extract_si_yield_evidence: bool = False, screen_si_plot_axes: bool = False,
                   si_procedure_quantities: bool = False, scan_page_fallback: bool = False) -> dict:
    """Pages, paragraphs and figures of the PDFs in ``files`` = [(doc_tag, path), ...]; crops are saved to
    out_dir/crops. Deterministic and offline (no LLM)."""
    import pdfplumber
    loaded = []

    def detect(image):
        if not loaded:
            loaded.append(detector or _detector(large_detector))
        return _detect(image, *loaded[0])

    crop_dir = os.path.join(out_dir, "crops")
    os.makedirs(crop_dir, exist_ok=True)
    det_dir = os.path.join(out_dir, "detections")
    os.makedirs(det_dir, exist_ok=True)
    doc = {"files": [], "figures": [], "paragraphs": []}
    if extract_si_yield_evidence:
        from pdf_si_yields import collect_si_yields, native_si_rules_sha256
        doc["reported_si_yields"] = []
        doc["native_si_rules_sha256"] = native_si_rules_sha256()
    distinct_stems = {Path(path).stem for _, path in files}
    disambiguate_crops = len(distinct_stems) != len(files)
    for doc_tag, path in files:
        screen_document = screen_si_spectra and doc_tag != "main"
        if screen_document:
            from pdf_targeted import nmr_plot_axis, nmr_spectrum_heading
        stem = os.path.splitext(os.path.basename(path))[0]
        crop_stem = f"{doc_tag}_{stem}" if disambiguate_crops else stem
        pdf = pdfplumber.open(path)
        if extract_si_yield_evidence and doc_tag != "main":
            doc["reported_si_yields"].extend(
                collect_si_yields(pdf.pages, doc_tag, _is_bold, extended_quantities=si_procedure_quantities)
            )
        pages = []
        all_words = []
        for pno, page in enumerate(pdf.pages, start=1):
            words = _clean_words(page.extract_words(x_tolerance=1.5, y_tolerance=2.5, keep_blank_chars=False,
                                                    extra_attrs=["fontname", "size"]))
            image_only = scan_page_fallback and not words and any(
                img["width"] * img["height"] >= 0.5 * page.width * page.height for img in page.images
            )
            pages.append({"page": pno, "width": float(page.width), "height": float(page.height),
                          "words": words, "image_only": image_only})
            if screen_document:
                pages[-1]["native_words"] = page.extract_words()
            all_words += words
        mark_emphasis(all_words)
        fam = {}
        for w in all_words:
            fam[_family(w["fontname"])] = fam.get(_family(w["fontname"]), 0) + len(w["text"])
        body_family = max(fam, key=fam.get) if fam else ""
        doc["files"].append({"doc": doc_tag, "path": os.path.abspath(path), "pages": len(pages),
                             "body_font": body_family})

        # ---- figures: VisualHeist boxes, crops, captions and footnotes
        figs_here, consumed = [], {}
        det_cache = os.path.join(det_dir, "%s_%s_dpi%d_%s.json" % (doc_tag, stem, dpi, "large" if large_detector else "base"))
        detections = json.load(open(det_cache, encoding="utf-8")) if os.path.exists(det_cache) else {}
        previous_scan = None
        for pg, image in zip(pages, render_pages(path, len(pages), dpi=dpi, batch_pages=render_batch_pages), strict=True):
            if str(pg["page"]) not in detections:
                found = detect(image)
                detections[str(pg["page"])] = {"bboxes": [[float(v) for v in b] for b in found.get("bboxes") or []],
                                               "labels": list(found.get("labels") or [])}
                json.dump(detections, open(det_cache, "w", encoding="utf-8"), indent=1)
            ann = detections[str(pg["page"])]
            if pg["image_only"] and not ann.get("bboxes"):
                ann = {"bboxes": [[0, 0, image.width, image.height]], "labels": ["raster_page"]}
            sx, sy = pg["width"] / image.width, pg["height"] / image.height
            if screen_document:
                native_page_text = " ".join(w["text"] for w in pg["native_words"])
            for k, (box, det_label) in enumerate(zip(ann.get("bboxes") or [], ann.get("labels") or [])):
                x1, y1, x2, y2 = [float(v) for v in box]
                fid = "%s_p%d_%d" % (doc_tag, pg["page"], k + 1)
                img_path = os.path.join(crop_dir, "%s_image_%d_%d.png" % (crop_stem, pg["page"], k + 1))
                image.crop((x1, y1, x2, y2)).save(img_path)
                bbox = [round(x1 * sx, 1), round(y1 * sy, 1), round(x2 * sx, 1), round(y2 * sy, 1)]
                inside = [w for w in pg["words"]
                          if bbox[0] - 3 <= (w["x0"] + w["x1"]) / 2 <= bbox[2] + 3
                          and bbox[1] - 3 <= (w["top"] + w["bottom"]) / 2 <= bbox[3] + 3]
                caption, footnotes, other = _caption_and_footnotes(
                    page_segments(inside), body_family, caption_box=bbox if link_caption_labels else None)
                figs_here.append({"figure_id": fid, "doc": doc_tag, "page": pg["page"], "bbox": bbox,
                                  "detector_label": det_label, "image": img_path, "caption": caption,
                                  "footnotes": footnotes, "box_text": "\n".join(other)[:4000]})
                if det_label == "raster_page" and previous_scan:
                    figs_here[-1]["previous_page_image"] = previous_scan
                if screen_document:
                    crop_text = " ".join(w["text"] for w in pg["native_words"]
                                         if bbox[0] <= (w["x0"] + w["x1"]) / 2 <= bbox[2]
                                         and bbox[1] <= (w["top"] + w["bottom"]) / 2 <= bbox[3])
                    heading = nmr_spectrum_heading(crop_text, native_page_text)
                    if heading:
                        figs_here[-1]["nmr_spectrum_heading"] = heading
                    elif screen_si_plot_axes and (axis := nmr_plot_axis(crop_text, native_page_text)):
                        figs_here[-1]["nmr_plot_axis"] = axis
                for w in inside:
                    consumed[id(w)] = fid
            previous_scan = None
            if (doc_tag != "main" and pg["image_only"] and pg["page"] < len(pages)
                    and pages[pg["page"]]["image_only"]):
                previous_scan = os.path.join(crop_dir, f"{crop_stem}_context_{pg['page']}.png")
                image.crop((0, int(image.height * 0.58), image.width, image.height)).save(previous_scan)
            del image

        # ---- body text: everything outside the figure boxes, minus running headers and footers
        segs_by_page = {}
        margin_text = {}

        def in_margin(s, pg):
            return s["top"] < 0.09 * pg["height"] or s["bottom"] > 0.93 * pg["height"]

        for pg in pages:
            restored = (_si_product_headings_inside_figures(pg["words"], consumed, pg["width"])
                        if doc_tag != "main" else set())
            if doc_tag != "main":
                restored |= _si_hrms_found_values_inside_figures(pg["words"], consumed, pg["width"])
            body = [w for w in pg["words"] if id(w) not in consumed or id(w) in restored]
            segs = reading_order(page_segments(body, page_width=pg["width"]), pg["width"])
            for s in segs:
                s["page"] = pg["page"]
                if in_margin(s, pg):
                    key = re.sub(r"\d+", "#", s["text"].lower()).strip()
                    margin_text[key] = margin_text.get(key, 0) + 1
            segs_by_page[pg["page"]] = segs
        for pg in pages:
            kept = []
            for s in segs_by_page[pg["page"]]:
                key = re.sub(r"\d+", "#", s["text"].lower()).strip()
                if in_margin(s, pg) and (margin_text.get(key, 0) >= 2 or re.fullmatch(r"[#\s.\-]*", key)
                                         or "doi.org" in key or "pubs.acs.org" in key):
                    continue
                kept.append(s)
            segs_by_page[pg["page"]] = kept

        def overlaps(s, box, share=0.3):
            return min(s["x1"], box[2]) - max(s["x0"], box[0]) > share * min(s["x1"] - s["x0"], box[2] - box[0])

        # footnotes printed just below their box ('aReaction conditions: ...' under a scheme)
        for f in figs_here:
            segs = sorted((s for s in segs_by_page[f["page"]] if overlaps(s, f["bbox"]) and s["top"] >= f["bbox"][3] - 2),
                          key=lambda s: s["top"])
            if not segs or segs[0]["top"] > f["bbox"][3] + 25 or not _marker(segs[0]):
                continue
            chain = [segs[0]]
            for s in segs[1:]:
                if s["top"] - chain[-1]["bottom"] < 0.9 * s["size"] and not _is_heading(s):
                    chain.append(s)
                elif s["top"] > chain[-1]["bottom"]:
                    break
            notes, _ = _footnotes(chain)
            if notes:
                known = {fn["id"] for fn in f["footnotes"]}
                f["footnotes"] += [fn for fn in notes if fn["id"] not in known]
                for s in chain:
                    s["_footnote_of"] = f["figure_id"]

        # captions printed outside their box (above or below it)
        for f in figs_here:
            if f["caption"]:
                continue
            near = [s for s in segs_by_page[f["page"]]
                    if (f["bbox"][1] - 45 <= s["bottom"] <= f["bbox"][1] + 2 or f["bbox"][3] - 2 <= s["top"] <= f["bbox"][3] + 45)
                    and min(s["x1"], f["bbox"][2]) - max(s["x0"], f["bbox"][0]) > 0.3 * (f["bbox"][2] - f["bbox"][0])]
            for s in sorted(near, key=lambda s: s["top"]):
                if CAPTION_RE.match(s["text"].strip()):
                    f["caption"] = s["text"].strip()
                    s["_caption_of"] = f["figure_id"]
                    break
        for f in figs_here:
            f["name"], f["kind"], f["number"] = _figure_name(f["caption"], doc_tag)
        doc["figures"] += figs_here

        # ---- paragraphs
        paras, cur, prev = [], None, None
        section = ""
        col_left = {}
        for pg in pages:
            for s in segs_by_page[pg["page"]]:
                key = (pg["page"], s["band"], s["col"])
                col_left[key] = min(col_left.get(key, 1e9), s["x0"])
        for pg in pages:
            for s in segs_by_page[pg["page"]]:
                if s.get("_caption_of") or s.get("_footnote_of"):
                    continue
                heading = _is_heading(s)
                key = (pg["page"], s["band"], s["col"])
                new = (cur is None or heading or cur.get("heading") or prev is None
                       or (s["page"], s["band"], s["col"]) != (prev["page"], prev["band"], prev["col"])
                       or s["top"] - prev["bottom"] > 0.9 * prev["size"]
                       or s["x0"] > col_left[key] + 0.7 * s["size"])
                if new:
                    if heading:
                        section = re.sub(r"^■\s*", "", s["text"].strip()).strip()
                    cur = {"doc": doc_tag, "pages": [s["page"]], "section": section, "heading": heading,
                           "text": s["text"].strip(), "words": list(s["words"])}
                    paras.append(cur)
                else:
                    cur["text"] = _join(cur["text"], s["text"].strip())
                    cur["words"] += s["words"]
                    if s["page"] not in cur["pages"]:
                        cur["pages"].append(s["page"])
                prev = s
        merged = []   # a paragraph broken by a column or page change continues in lower case
        for p in paras:
            if (merged and not p["heading"] and not merged[-1]["heading"] and re.match(r"^[a-z(]", p["text"])
                    and not re.search(r"[.!?:]$", merged[-1]["text"])):
                _stitch_paragraph(merged[-1], p)
            else:
                merged.append(p)
        for p in merged:
            if p["heading"]:
                continue
            lead = []
            for w in p["words"]:
                if w["bold"]:
                    lead.append(w["text"])
                else:
                    break
            p["lead"] = " ".join(lead) if len(lead) >= 2 else ""
            labels = []
            for w in p["words"]:
                if w["bold"]:
                    for lab in expand_label_token(w["text"]):
                        if lab not in labels:
                            labels.append(lab)
            p["labels"] = labels
        doc["paragraphs"] += [p for p in merged if not p["heading"]]

    # ---- ids and links (after every file is read: the article cites SI figures and the other way round)
    for k, p in enumerate(doc["paragraphs"]):
        p["id"] = "%s:p%d" % (p["doc"], k + 1)
        p.pop("heading", None)
        p.pop("words", None)
    _link_document_figures(doc)
    return doc


def _link_document_figures(doc):
    by_name, doc_of = {}, {f["figure_id"]: f["doc"] for f in doc["figures"]}
    for f in doc["figures"]:
        if f["name"]:
            by_name.setdefault(f["name"], []).append(f["figure_id"])
    for p in doc["paragraphs"]:
        linkable = not any(x in p["section"].lower() for x in NO_LINK_SECTIONS)
        p["figure_refs"] = _paragraph_links(p, by_name, doc_of) if linkable else []
        if not linkable:
            p["labels"] = []
    for f in doc["figures"]:
        f["cited_by"] = [p["id"] for p in doc["paragraphs"]
                         if any(f["figure_id"] in r["figure_ids"] for r in p["figure_refs"])]


# ================================================================== per-figure extraction
@contextlib.contextmanager
def _in_repo():
    old = os.getcwd()
    os.chdir(_HERE)
    try:
        yield
    finally:
        os.chdir(old)


def run_figure(fig, out_dir, chemeagle_kwargs, resume=True):
    """main.ChemEagle on one crop, cached as out_dir/figures/<figure_id>.json (log in out_dir/logs)."""
    cache = os.path.join(out_dir, "figures", fig["figure_id"] + ".json")
    if resume and os.path.exists(cache):
        rec = json.load(open(cache, encoding="utf-8"))
        if rec.get("status") == "ok":
            return rec
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    # Some original agents read the legacy API_KEY variable when they are imported.
    legacy_key = os.environ.get("API_KEY")
    if chemeagle_kwargs.get("include_rxnim_prediction") and not legacy_key:
        from llm_client import resolve_key

        os.environ["API_KEY"] = resolve_key(chemeagle_kwargs.get("api_key"))
    try:
        import get_molecular_agent
        import main
    finally:
        if chemeagle_kwargs.get("include_rxnim_prediction") and not legacy_key:
            if legacy_key is None:
                os.environ.pop("API_KEY", None)
            else:
                os.environ["API_KEY"] = legacy_key
    art, rec, t0 = {}, {"figure_id": fig["figure_id"], "image": fig["image"]}, time.time()
    with open(os.path.join(out_dir, "logs", fig["figure_id"] + ".log"), "w", encoding="utf-8", errors="replace") as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            rec["output"] = main.ChemEagle(fig["image"], artifacts=art, **chemeagle_kwargs)
            rec["status"] = "ok"
        except Exception as exc:
            rec["status"], rec["error"] = "error", "%s: %s" % (type(exc).__name__, str(exc)[:400])
            traceback.print_exc()
    rec["seconds"] = round(time.time() - t0, 1)
    try:
        rec["label_structures"] = get_molecular_agent.label_structures(fig["image"])
    except Exception as exc:
        if not chemeagle_kwargs.get("include_rxnim_prediction"):
            raise
        rec["label_structure_error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
    rec["agents"] = art.get("ordered_agents")
    rec["failed_agents"] = art.get("failed_agents")
    if chemeagle_kwargs.get("include_rxnim_prediction"):
        rec["rxnim_image_agents"] = [
            agent["name"] for agent in art.get("execution_logs", [])
            if (agent["name"] == "get_full_reaction_template" and isinstance(agent["result"], dict)
                and agent["result"].get("reaction_prediction"))
            or (agent["name"] in ("process_reaction_image_with_product_variant_R_group",
                                  "process_reaction_image_with_table_R_group") and agent["result"])
        ]
    json.dump(rec, open(cache, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    return rec


def _reactions(output):
    return [r for r in (output or {}).get("reactions") or [] if isinstance(r, dict)] if isinstance(output, dict) else []


def _is_reaction_image(fig):
    """Route reaction diagrams to the image pipeline and tables or scanned pages to the PDF reader."""
    role = (fig.get("role") or {}).get("role")
    return (not is_table(fig) and fig.get("detector_label") != "raster_page"
            and (role in {"reaction_scheme", "substrate_scope", "optimization", "control_experiment",
                          "mechanism", "synthetic_application", "scale_up"}
                 or (role in {None, "other"} and fig.get("kind") in {None, "Figure", "Scheme"})))


def _scheme_identity(row):
    """Include every participant and its stereochemistry when matching a PDF observation."""
    sides = []
    for side in ("reactants", "products"):
        smiles = [_canon(m.get("smiles")) for m in (row.get(side) or []) if isinstance(m, dict)]
        if not smiles or any(not value or "*" in value for value in smiles):
            return None
        sides.append(tuple(sorted(smiles)))
    return tuple(sides)


def _scheme_labels(row):
    return {label for product in (row.get("products") or []) if isinstance(product, dict)
            if (label := norm_label(product.get("label"))) is not None}


# Numeric yields, limits, ranges and explicit textual outcomes are already used in PDF records.
_IMAGE_YIELD = re.compile(
    r"^(?:trace(?:\s+yield)?|quant(?:itative(?:ly)?)?\.?(?:\s+yield)?|"
    r"(?:[<>≤≥]=?\s*)?\d{1,3}(?:\.\d+)?(?:\s*%?\s*[-–−]\s*\d{1,3}(?:\.\d+)?)?\s*%?"
    r"(?:\s+(?:isolated\s+)?yield)?)$", re.I,
)
_PROPOSED_IMAGE = re.compile(r"\b(?:proposed|hypothetical|plausible)\b", re.I)


def _image_yield(item):
    if not isinstance(item, dict) or item.get("role") != "yield":
        return False
    text = str(item.get("text") or "").strip()
    return bool(_IMAGE_YIELD.fullmatch(text)) and all(
        float(number) <= 100 for number in re.findall(r"\d+(?:\.\d+)?", text)
    )


def _normalize_image_outcomes(row):
    """Retain printed image yields in the fields read by the PDF exporter."""
    info = row.get("additional_info") or []
    conditions = row.get("conditions") or []
    measured = [item for item in conditions + info if _image_yield(item)]
    if not measured and any(isinstance(item, dict) and item.get("role") == "mechanism"
                            and _PROPOSED_IMAGE.search(str(item.get("text") or "")) for item in info):
        row["proposed_step"] = True
    if row.get("proposed_step"):
        return
    row["conditions"] = [item for item in conditions if item not in measured]
    for item in measured:
        if item not in info:
            info.append(item)
    row["additional_info"] = info


def _needs_rxnim(fig, pdf, policy):
    scope_header = bool(fig.get("native_scope_scheme_header") and pdf.get("targeted_role") == "substrate_scope")
    if not (_is_reaction_image(fig) or scope_header):
        return False
    if policy == "all":
        return True
    source_role = fig.get("role") or {}
    excluded_roles = {"mechanism", "spectra_or_data", "toc_graphic", "compound_structures"}
    if source_role.get("verified") and source_role.get("role") in excluded_roles:
        return False
    if scope_header:
        return True
    role = pdf.get("targeted_role") or source_role.get("role")
    if role in excluded_roles:
        return False
    rows = [row for row in _reactions(pdf.get("output")) if not row.get("proposed_step")]
    if any(row.get("reactants") and row.get("products") for row in rows):
        if has_printed_kinetic_isotope_ratio(fig) or any(
            isinstance(field, dict) and field.get("role") == "kinetic_isotope_effect" and field.get("text")
            for row in rows if isinstance(row.get("evidence"), dict) and row["evidence"].get("quote")
            for field in row.get("additional_info") or []
        ):
            return True
    if fig.get("kind") != "Scheme" or not fig.get("name"):
        return False
    return (pdf.get("compact_scope") == "named_source_accepted"
            or not rows or any(_scheme_identity(row) is None for row in rows))


def _native_rxnim_reader(device=None, *, molnextr_path=None):
    import torch
    from rxnim import RxnIM

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type != "mps":
        return RxnIM("./rxn.ckpt", device=device, molnextr_path=molnextr_path)
    reader = RxnIM("./rxn.ckpt", device=torch.device("cpu"), molnextr_path=molnextr_path)
    reader.model.to(device)
    reader.device = device
    return reader


def _merge_pdf_image_record(original, pdf):
    """Keep the original image chemistry and use the PDF reader for source-backed additions."""
    rows = _reactions(original.get("output"))
    for row in rows:
        _normalize_image_outcomes(row)
    pdf_output = pdf.get("output") or {}
    unverified = []
    if (original.get("status") == pdf.get("status") == "ok"
            and pdf.get("targeted_role") in {"other", "mechanism"}
            and isinstance(pdf_output, dict) and pdf_output.get("reactions") == []):
        supported = []
        for row in rows:
            if row.get("proposed_step") or any(map(_image_yield, row.get("additional_info") or [])):
                supported.append(row)
            else:
                unverified.append(row)
        rows = supported
    review = {"status": pdf.get("status"), "error": pdf.get("error"), "unmatched_rows": []}
    if unverified:
        review["native_only_unverified"] = unverified
    original_rows = [row for row in rows if _scheme_identity(row)]
    status = original.get("status")
    if status != "ok" or not original_rows or not original.get("rxnim_image_agents"):
        image_status = original.get("error") or (
            "no usable RxnIM prediction" if not original.get("rxnim_image_agents") else "no complete original reaction"
        )
        if pdf.get("status") == "ok" and (_reactions(pdf.get("output")) or (unverified and not rows)):
            return {**pdf, "image_extractor": "pdf_fallback", "original_image_status": image_status,
                    "pdf_image_review": review}
        if unverified:
            original = {**original, "output": {**original["output"], "reactions": rows},
                        "targeted_role": pdf.get("targeted_role")}
        return {**original, "image_extractor": "original_chemeagle_partial", "original_image_status": image_status,
                "pdf_image_review": review}

    sources = _reactions(pdf.get("output"))
    from collections import Counter

    original_ids = Counter(map(_scheme_identity, rows))
    pdf_ids = Counter(map(_scheme_identity, sources))
    by_identity = {_scheme_identity(row): row for row in original_rows}
    original_labels = set().union(*map(_scheme_labels, rows))
    has_labeled_originals = all(_scheme_labels(row) for row in original_rows)
    used_products = {identity[1] for identity in by_identity}
    entries = {str(row["entry"]).strip() for row in rows if row.get("entry")}
    for row in rows:
        row["extraction_source"] = "chemeagle_rxnim"

    used_ids = {str(row.get("reaction_id", index)) for index, row in enumerate(rows)}
    for index, source in enumerate(sources):
        key = _scheme_identity(source)
        target = by_identity.get(key)
        evidence = source.get("evidence")
        source_labels = _scheme_labels(source)
        if target is not None and original_ids[key] == pdf_ids[key] == 1:
            conflicting_entry = (source.get("entry") and target.get("entry")
                                 and str(source["entry"]) != str(target["entry"]))
            target_labels = _scheme_labels(target)
            compatible_labels = not source_labels or not target_labels or target_labels == source_labels
            if not conflicting_entry and compatible_labels and isinstance(evidence, dict) and evidence.get("quote"):
                target["pdf_crop_evidence"] = evidence
                for field in ("conditions", "additional_info"):
                    existing = target.setdefault(field, [])
                    if existing is None:
                        target[field] = existing = []
                    roles = {item.get("role") for item in existing if isinstance(item, dict)}
                    for item in source.get(field) or []:
                        role, value = item.get("role"), item.get("text")
                        if not role or not value:
                            continue
                        if role not in roles:
                            existing.append({**item, "evidence": evidence})
                        elif not any(m.get("role") == role and norm_text(m.get("text")) == norm_text(value)
                                     for m in existing if isinstance(m, dict)):
                            target.setdefault("pdf_crop_conflicts", {}).setdefault(field, []).append(
                                {**item, "evidence": evidence})
                if not target.get("entry") and source.get("entry"):
                    target["entry"] = source["entry"]
                continue
        if (key is not None and original_ids[key] == 0 and pdf_ids[key] == 1
                and original_labels and source_labels and original_labels.isdisjoint(source_labels)
                and isinstance(evidence, dict) and evidence.get("quote")
                and has_labeled_originals and key[1] not in used_products
                and (not source.get("entry") or str(source["entry"]).strip() not in entries)):
            reaction_id = f"pdf-{index}"
            while reaction_id in used_ids:
                reaction_id += "-pdf"
            used_ids.add(reaction_id)
            used_products.add(key[1])
            original_labels.update(source_labels)
            if source.get("entry"):
                entries.add(str(source["entry"]).strip())
            rows.append({**source, "reaction_id": reaction_id, "extraction_source": "pdf_crop_recovery"})
        else:
            review["unmatched_rows"].append(source)

    return {**original, "output": {**original["output"], "reactions": rows},
            "image_extractor": "chemeagle_rxnim", "pdf_image_review": review,
            "targeted_role": pdf.get("targeted_role")}


# ================================================================== compound labels across figures
def _mol(smiles):
    from rdkit import Chem
    if not isinstance(smiles, str) or not smiles.strip() or smiles.strip().lower() in ("none", "null", "n/a"):
        return None
    return Chem.MolFromSmiles(smiles)


def _canon(smiles, stereo=True):
    from rdkit import Chem
    m = _mol(smiles)
    if m is None:
        return None
    if not stereo:
        Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def _skeleton(smiles):
    """Largest fragment without charges, explicit hydrogens, isotopes or stereo: '[NH3+]...[Cl-]' and 'N...'
    are the same compound written as salt or free base."""
    from rdkit import Chem
    m = _mol(smiles)
    if m is None:
        return None
    m = Chem.RWMol(max(Chem.GetMolFrags(m, asMols=True), key=lambda f: f.GetNumHeavyAtoms()))
    for a in m.GetAtoms():
        a.SetFormalCharge(0)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(False)
        a.SetIsotope(0)
    try:
        Chem.SanitizeMol(m)
    except Exception:
        pass
    return Chem.MolToSmiles(m, isomericSmiles=False)


def _concrete(smiles, min_atoms=5):
    m = _mol(smiles)
    return m is not None and "*" not in smiles and m.GetNumHeavyAtoms() >= min_atoms


NAMED_RE = re.compile(r"^(.{3,300}?)\s\(([^()]{1,12})\)[.:](?:\s|$)")   # the name may be a paragraph of its own
UNIT_LABEL_RE = re.compile(r"^\d+(?:\.\d+)?(?:ml|mg|kg|mmol|mol|min|nm|μl|ul)$")   # not g, h, l: those are label letters
CHARACTERISATION_RE = re.compile(r"NMR|HRMS|\bIR\b|m/z|\bmp\b|\bRf\b|yield|solid|\boil\b", re.I)
SI_STEREO_HEADING_RE = re.compile(
    r"^(?P<name>\([\dRSrsEZ,]+\)[-−–][^:]{4,210}?)\s+\((?P<label>\d[a-z]{0,3})\)\s*:", re.I,
)


def _native_si_names(supplements, *, include_following_line=False, include_systematic_headings=False):
    """Read explicit systematic headings anchored to physical supplement pages."""
    import subprocess

    from pdf_scope_ee import SI_PAIR
    from pdf_si_names import bare_stereo_heading

    for tag, path in supplements:
        text = subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True)
        if include_systematic_headings:
            from pdf_si_names import systematic_name_headings

            yield from systematic_name_headings(text, tag)
        for page, block in enumerate(text.split("\f"), 1):
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            for index, printed in enumerate(lines):
                normalized = unicodedata.normalize("NFKC", printed)
                match = SI_STEREO_HEADING_RE.match(normalized)
                if not match and include_following_line and index + 1 < len(lines) and SI_PAIR.search(lines[index + 1]):
                    if bare := bare_stereo_heading(normalized):
                        label, name = bare
                        yield label, name, {"doc": tag, "page": page, "quote": printed + "\n" + lines[index + 1]}
                    continue
                if not match or not CHARACTERISATION_RE.search(" ".join(lines[index:index + 2])):
                    continue
                name = "".join(match["name"].replace("−", "-").replace("–", "-").split())
                quote = printed
                if include_following_line and index + 1 < len(lines) and not SI_STEREO_HEADING_RE.match(lines[index + 1]):
                    quote += "\n" + lines[index + 1]
                source = {"doc": tag, "page": page, "quote": quote}
                yield norm_label(match["label"]), name, source


def named_compounds(doc, out_dir=None, *, opsin_command=None, supplements=()):
    """label -> {name, smiles, paragraph}: the compounds the text names in characterisation paragraphs
    ("tert-Butyl Benzoyl-L-phenylalaninate (3a). Compound 3a was purified ..."), turned into structures by
    OPSIN (the pipeline's resolver: the web service, else the bundled jar). Cached in out_dir/named_compounds.json."""
    from chemietoolkit import helper
    java_dir = os.path.join(sys.prefix, "Library", "bin")   # a conda env ships its own Java for local OPSIN
    if os.path.exists(os.path.join(java_dir, "java.exe")) and java_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = java_dir + os.pathsep + os.environ.get("PATH", "")
    cache_path = os.path.join(out_dir, "named_compounds.json") if out_dir and opsin_command is None else None
    cache = json.load(open(cache_path, encoding="utf-8")) if cache_path and os.path.exists(cache_path) else {}
    candidates = {}
    paras = doc["paragraphs"]
    for k, p in enumerate(paras):
        m = NAMED_RE.match(p["text"])
        # characterisation data follow the name, sometimes in the next paragraph (a page or column break)
        nxt = paras[k + 1]["text"] if k + 1 < len(paras) else ""
        if not m or not (CHARACTERISATION_RE.search(p["text"]) or CHARACTERISATION_RE.search(nxt[:400])):
            continue
        lab = norm_label(m.group(2))
        # a citation number glued to a word ("tert-Butyl589") and a small-caps gap ("L -phenyl") are not the name
        name = re.sub(r"(?<=[a-z])\d+(?=\s|$)", "", m.group(1))
        name = re.sub(r"(?<=[DLdl])\s+-", "-", name).strip()
        if (not lab or UNIT_LABEL_RE.match(lab) or (opsin_command is None and lab in candidates)
                or len(re.findall(r"[A-Za-z]", name)) < 4):
            continue
        candidates.setdefault(lab, {}).setdefault(name, []).append(p["id"])
    native = {}
    if opsin_command is not None:
        paragraphs_by_id = {paragraph["id"]: paragraph for paragraph in paras}
        for lab, name, source in _native_si_names(supplements, include_systematic_headings=True):
            native.setdefault(lab, {}).setdefault(name, source)
            lines = source["quote"].splitlines()
            if len(lines) > 1 and (tail := NAMED_RE.match(lines[-1].strip())) and norm_label(tail[2]) == lab:
                choices = candidates.get(lab, {})
                fragments = []
                for candidate, paragraph_ids in choices.items():
                    if (norm_text(candidate) == norm_text(tail[1]) and norm_text(candidate) != norm_text(name)
                            and all(paragraphs_by_id[pid].get("doc") == source["doc"]
                                    and source["page"] in paragraphs_by_id[pid].get("pages", [])
                                    for pid in paragraph_ids)):
                        fragments.append(candidate)
                for fragment in fragments:
                    del choices[fragment]
        candidates = {lab: choices for lab, choices in candidates.items() if choices}
    all_names = dict.fromkeys(name for collection in (candidates, native) for choices in collection.values()
                              for name in choices)
    # "carboxybenzylamino" can be interpreted as N-benzyl carbamic acid,
    # while an accompanying Z-protected drawing can mean benzyloxycarbonyl.
    # Do not silently choose either connectivity from the name alone.
    ambiguous_names = {name for name in all_names if re.search(r"\bcarboxybenzylamino\b", name, re.I)}
    for name in ambiguous_names:
        cache[name] = None  # override stale previously resolved name caches too
    names = dict.fromkeys(name for name in all_names if name not in cache)
    if opsin_command is not None and names:
        cache.update(helper.resolve_opsin_batch(names, opsin_command))
    elif opsin_command is None:
        for name in names:
            try:
                cache[name] = helper._query_opsin_smiles(name)
            except Exception:
                cache[name] = None
    out = {}
    for lab, choices in candidates.items():
        name = next(iter(choices))
        smiles = cache[name]
        graphs = {_canon(cache[variant]) for variant in choices}
        out[lab] = {"name": name, "smiles": smiles if len(graphs) == 1 and None not in graphs else None,
                    "paragraph": choices[name][0]}
    for lab, choices in native.items():
        name, source = next(iter(choices.items()))
        graphs = {_canon(cache[variant]) for variant in choices}
        compared = {_canon(cache[variant]) for variant in candidates.get(lab, {})} - {None}
        consensus = len(graphs) == 1 and None not in graphs and compared <= graphs
        out[lab] = {"name": name, "smiles": cache[name] if consensus else None, "paragraph": None,
                    "named_source": source}
    for entry in out.values():
        if entry.get("name") in ambiguous_names:
            entry["name_resolution_review"] = {"reason": "ambiguous_carboxybenzylamino_connectivity",
                                               "status": "source_review_required"}
    if cache_path:
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return out


def build_label_registry(figures, records, named=None, known_labels=None):
    """label -> {smiles, figure_id, figure, origin, seen_in, conflicts}. Origins in order of trust: "drawn" (the
    molecule agent saw the structure next to the label), "named" (the text names the compound, OPSIN gives the
    structure), "vision" (drawn in a figure that is not extracted, a spectrum, read by the vision models
    alone; kept only for labels the document uses elsewhere, known_labels, since the recogniser can read
    3o as 30), "reaction" (a labelled molecule of an extracted reaction). Within the best origin the structure
    seen in most figures wins, ties go to the earliest figure."""
    from rdkit.rdBase import BlockLogs
    cand = {}

    def add(label, smiles, source_id, origin):
        lab = norm_label(label)
        if not lab or not _concrete(smiles):
            return
        key = _canon(smiles)
        slot = cand.setdefault(lab, {}).setdefault(origin, {}).setdefault(key, {"smiles": smiles, "figures": []})
        if source_id not in slot["figures"]:
            slot["figures"].append(source_id)

    with BlockLogs():
        for fig in figures:
            rec = records.get(fig["figure_id"]) or {}
            for lab, smi in (rec.get("label_structures") or {}).items():
                add(lab, smi, fig["figure_id"], "drawn")
            for lab, smi in (rec.get("vision_labels") or {}).items():   # a skipped spectrum's compound
                if known_labels is None or norm_label(lab) in known_labels:
                    add(lab, smi, fig["figure_id"], "vision")
            for rx in _reactions(rec.get("output")):
                for side in ("reactants", "products", "conditions"):
                    for m in rx.get(side) or []:
                        if isinstance(m, dict) and m.get("smiles_source") != "label registry":
                            add(m.get("label"), m.get("smiles"), fig["figure_id"], "reaction")
        for lab, e in (named or {}).items():   # a paragraph id stands in for the figure
            if e.get("smiles"):
                add(lab, e["smiles"], e["paragraph"], "named")
        rank = {f["figure_id"]: i for i, f in enumerate(figures)}
        order = lambda x: rank.get(x, len(rank))   # noqa: E731  (text sources after every figure)
        names = {f["figure_id"]: f.get("name") for f in figures}
        registry = {}
        for lab, by_origin in cand.items():
            origin = next(o for o in ("drawn", "named", "vision", "reaction") if by_origin.get(o))
            options = by_origin[origin]
            best = max(options, key=lambda k: (len(options[k]["figures"]), -min(order(x) for x in options[k]["figures"])))
            first = min(options[best]["figures"], key=order)
            others = [{"smiles": v["smiles"], "figures": v["figures"], "origin": o}
                      for o, opts in by_origin.items() for k, v in opts.items()
                      if k != best and _skeleton(v["smiles"]) != _skeleton(options[best]["smiles"])]
            # a series label ("5" for every aryl iodide of a scope) names several compounds: one figure gives
            # it two different skeletons, or the document gives it three or more. It is listed, never used.
            per_fig, skels = {}, set()
            for opts in by_origin.values():
                for v in opts.values():
                    sk = _skeleton(v["smiles"])
                    skels.add(sk)
                    for fid in v["figures"]:
                        per_fig.setdefault(fid, set()).add(sk)
            ambiguous = len(skels) >= 3 or any(len(s) > 1 for s in per_fig.values())
            entry = {"label": lab, "smiles": options[best]["smiles"], "figure_id": first if first in rank else None,
                     "figure": names.get(first), "origin": origin, "ambiguous": ambiguous,
                     "seen_in": sorted({x for o in by_origin.values() for v in o.values() for x in v["figures"] if x in rank},
                                       key=order),
                     "conflicts": others}
            if named and lab in named:
                entry["name"] = named[lab]["name"]
                entry["named_in"] = named[lab]["paragraph"]
                if source := named[lab].get("named_source"):
                    entry["named_source"] = source
            registry[lab] = entry
    return registry


def normalize_scope_superscript_footnotes(figure, record, named):
    """Separate a numeric product label from a corroborated superscript note."""
    if (figure.get("kind") != "Scheme" or record.get("targeted_role") != "substrate_scope"
            or record.get("status") != "ok"):
        return 0
    markers = {str(note.get("marker") or "").strip().lower() for note in figure.get("footnotes") or []}
    rows = _reactions(record.get("output"))
    changes = 0
    for row in rows:
        for product in row.get("products") or []:
            if not isinstance(product, dict):
                continue
            printed = product.get("label")
            match = re.fullmatch(r"([1-9][0-9]{0,2})([ᵃᵇᶜᵈᵉᶠ])", printed or "") if isinstance(printed, str) else None
            if not match:
                continue
            base, marker = match[1], unicodedata.normalize("NFKC", match[2]).lower()
            suffixed = base + marker
            named_entry = named.get(base) or {}
            reference = named_entry.get("smiles")
            source = named_entry.get("named_source") or {}
            if (marker not in markers or not reference or not str(source.get("doc") or "").startswith("si")
                    or suffixed in named
                    or _canon(reference, stereo=False) is None
                    or _canon(product.get("smiles"), stereo=False) != _canon(reference, stereo=False)):
                continue
            if any(other is not row and any(isinstance(item, dict) and item.get("label") in {base, suffixed}
                                            for item in other.get("products") or []) for other in rows):
                continue
            product.update(label=base, printed_label=printed, label_footnote_marker=marker)
            if row.get("entry") == printed:
                row.update(entry=base, printed_entry=printed)
            for field in row.get("additional_info") or []:
                if isinstance(field, dict) and field.get("label") == printed:
                    field.update(label=base, printed_label=printed)
                if isinstance(field, dict) and field.get("product_label") == printed:
                    field.update(product_label=base, printed_product_label=printed)
            changes += 1
    return changes


def resolve_labels(fig, rec, registry):
    """Molecules of one figure's reactions take the registry structure of their label (in place) when they have
    none, only a template with placeholders, or a structure this figure did not draw (built from a template
    row) that differs from the one drawn elsewhere. A structure the figure draws itself is kept; a different
    registry structure is then recorded under label_conflict. Salt and free-base forms count as the same."""
    from rdkit import Chem
    from rdkit.rdBase import BlockLogs
    from chemietoolkit import helper
    stats = {"filled": 0, "replaced_template": 0, "replaced_built": 0,
             "stereo_from_name": 0, "conflicts": 0, "conditions": 0}
    usable = {lab: e for lab, e in registry.items() if not e.get("ambiguous")}
    own_labels = {norm_label(lab) for lab in (rec.get("label_structures") or {})}

    def protected_scope_evidence(value):
        if value is None:
            return False
        if isinstance(value, dict):
            return value.get("source_id") == "native_pdf_scope_grid"
        if isinstance(value, list):
            return any(not isinstance(item, dict) or item.get("source_id") == "native_pdf_scope_grid"
                       for item in value)
        return True

    def mark(m, entry):
        m["smiles_source"] = "label registry"
        src = {"figure_id": entry["figure_id"], "figure": entry["figure"], "origin": entry["origin"]}
        if entry["origin"] == "named":
            src.update(name=entry.get("name"), paragraph=entry.get("named_in"))
            if source := entry.get("named_source"):
                src["named_source"] = source
        m["label_structure_from"] = src

    with BlockLogs():
        for rx in _reactions(rec.get("output")):
            if rx.get("extraction_source") == "native_pdf_table_continuation":
                # The header identifies the table's labels. A registry entry from
                # another figure can name a different compound or isomer.
                continue
            for side in ("reactants", "products"):
                for m in rx.get(side) or []:
                    if not isinstance(m, dict):
                        continue
                    entry = usable.get(norm_label(m.get("label")) or "")
                    if not entry:
                        continue
                    cur = m.get("smiles")
                    if _mol(cur) is None:
                        if cur not in (None, "", "None"):
                            m["smiles_unreadable"] = cur
                        m["smiles"] = entry["smiles"]
                        mark(m, entry)
                        stats["filled"] += 1
                    elif "*" in str(cur):
                        m["smiles_template"] = cur
                        m["smiles"] = entry["smiles"]
                        mark(m, entry)
                        stats["replaced_template"] += 1
                    elif _skeleton(cur) != _skeleton(entry["smiles"]):
                        drawn_here = norm_label(m.get("label")) in own_labels
                        original_image = (rx.get("extraction_source") in {"chemeagle_rxnim", "native_pdf_optimization"}
                                          or protected_scope_evidence(rx.get("evidence"))
                                          or m.get("smiles_source") == "native_rxnim_legend" or m.get("scope_stereo_review"))
                        pinned_scope_name = (m.get("scope_graph_confirmation") or {}).get("basis") in {"named_scope", "localized_scope"}
                        # A named reactant with a same-figure graph that conflicts
                        # with an SI name needs review, not a silent overwrite.
                        named_reactant_conflict = (
                            side == "reactants" and bool(str(m.get("name") or "").strip())
                            and entry["origin"] == "named" and any(
                                fig["figure_id"] in alternative.get("figures", ())
                                and _skeleton(alternative.get("smiles")) == _skeleton(cur)
                                for alternative in entry.get("conflicts", ())
                            )
                        )
                        if (entry["origin"] in ("drawn", "named") and entry["figure_id"] != fig["figure_id"]
                                and not drawn_here and not original_image and not pinned_scope_name
                                and not named_reactant_conflict):
                            # this figure does not draw the label, so its structure was built (a template with
                            # the row's substituents, a guess); a drawing elsewhere or the compound's name wins
                            m["smiles_before_label"] = cur
                            m["smiles"] = entry["smiles"]
                            mark(m, entry)
                            stats["replaced_built"] += 1
                        else:
                            m["label_conflict"] = {"registry_smiles": entry["smiles"], "figure_id": entry["figure_id"],
                                                   "figure": entry["figure"]}
                            stats["conflicts"] += 1
                    elif (side == "products" and rx.get("extraction_source") == "targeted_crop"
                          and m.get("smiles_source") != "native_rxnim_legend"
                          and not m.get("scope_stereo_review")
                          and not protected_scope_evidence(rx.get("evidence"))
                          and (m.get("scope_graph_confirmation") or {}).get("basis") != "localized_scope"
                          and entry["origin"] == "named" and entry.get("named_source")
                          and norm_label(m.get("label")) not in own_labels
                          and _canon(cur, stereo=False) == _canon(entry["smiles"], stereo=False)
                          and _canon(cur) != _canon(entry["smiles"])):
                        sites = Chem.FindPotentialStereo(_mol(entry["smiles"]))
                        fully_named = (bool(sites) and all(
                            site.specified == Chem.StereoSpecified.Specified
                            and site.type in {Chem.StereoType.Atom_Tetrahedral, Chem.StereoType.Bond_Double}
                            for site in sites))
                        if fully_named:
                            m["smiles_before_label"] = cur
                            m["smiles"] = entry["smiles"]
                            mark(m, entry)
                            stats["stereo_from_name"] += 1
            for item in rx.get("conditions") or []:
                if not isinstance(item, dict) or helper._condition_role(item) not in helper._CHEMICAL_CONDITION_ROLES:
                    continue
                # only an entry that IS the label ("B17", label field "5a") takes its structure; a label
                # number inside free text ("NaOH (5 equiv)", "5 equiv of 2") is an amount, not a compound
                keys = [norm_label(item.get("label")), norm_label(_name_only(item.get("text")))]
                entry = next((usable[k] for k in keys if k and k in usable), None)
                if entry is None:
                    continue
                cur = item.get("smiles")
                m = _mol(cur)
                if m is not None and (m.GetNumHeavyAtoms() > helper._DEGENERATE_LOOKUP_ATOMS
                                      or _skeleton(cur) == _skeleton(entry["smiles"])):
                    continue
                item["smiles"] = entry["smiles"]
                mark(item, entry)
                item.pop("smiles_unresolved", None)
                stats["conditions"] += 1
    return stats


# ================================================================== text context
TEXT_CONTEXT_PROMPT = """You add information that the article text states about reactions already extracted from one figure of the same article. You never invent, infer or use chemical knowledge.

Figure: {name} (page {page})

Text sources, each with an id:
{sources}

Reactions extracted from this figure (JSON):
{reactions}

Tasks:
1. "figure_conditions": conditions that the caption or a footnote states for all reactions of this figure (for example "Reaction conditions: 1a (0.2 mmol), 2a (0.3 mmol), CuI (10 mol %), DMF (2 mL), 80 °C, 12 h"). Give one item per reagent, catalyst, solvent, temperature, time or atmosphere. Leave out the substrates and products themselves.
2. "reactions": for each reaction id, the items the text states for that specific reaction (the text names its product or reactant label, or its table entry) that the reaction does not already contain:
   - "conditions": role reagent, catalyst, solvent, additive, ligand, base, temperature, time, atmosphere, light or other;
   - "additional_info": role yield, ee, er, dr, conversion, selectivity or note.

Rules:
- Every item has "role", "text", "evidence" and "source". "evidence" is an exact, verbatim quote (5 to 40 words) copied from the source named by "source". Items whose evidence is not literally in that source are discarded.
- "text" is the value as printed (for example "CuI (10 mol %)", "80 °C", "92% ee"), and it must appear inside the evidence.
- Skip anything the reaction already contains (the same reagent, temperature or yield, even if written differently).
- Do not write SMILES. If nothing applies, return empty lists.

Respond with one JSON object and nothing else:
{{"figure_conditions": [{{"role": "solvent", "text": "DMF", "evidence": "...", "source": "fn_a"}}], "reactions": [{{"reaction_id": "...", "conditions": [], "additional_info": []}}]}}
"""


def text_sources(fig, doc, rec, max_paragraphs=8, max_chars=9000):
    """The caption, footnotes, printed box text and related paragraphs of one figure, as (id, text)."""
    out = []
    if fig.get("caption"):
        out.append(("caption", fig["caption"]))
    for fn in fig.get("footnotes") or []:
        out.append((fn["id"], "%s %s" % (fn["marker"], fn["text"])))
    if fig.get("box_text"):
        out.append(("box", fig["box_text"][:3000]))
    labels = set()
    for rx in _reactions(rec.get("output")):
        for side in ("reactants", "products"):
            for m in rx.get(side) or []:
                lab = norm_label(m.get("label")) if isinstance(m, dict) else None
                if lab:
                    labels.add(lab)
    scored = []
    for k, p in enumerate(doc["paragraphs"]):
        cites = p["id"] in fig.get("cited_by", [])
        hits = len(labels & set(p.get("labels") or []))
        if cites or hits:
            scored.append((-(10 * cites + hits), k, p))
    used = sum(len(t) for _, t in out)
    picked = []
    for _, _, p in sorted(scored)[:max_paragraphs]:
        if used + len(p["text"]) > max_chars:
            continue
        picked.append(p)
        used += len(p["text"])
    for p in sorted(picked, key=lambda p: doc["paragraphs"].index(p)):
        out.append((p["id"], p["text"]))
    return out


def _compact_reaction(rx, k):
    def mol(m):
        d = {"label": m.get("label")} if str(m.get("label") or "").strip() not in ("", "None") else {}
        d["smiles"] = m.get("smiles")
        return d
    return {"reaction_id": str(rx.get("reaction_id", k)),
            "reactants": [mol(m) for m in rx.get("reactants") or [] if isinstance(m, dict)],
            "products": [mol(m) for m in rx.get("products") or [] if isinstance(m, dict)],
            "conditions": [{x: c.get(x) for x in ("role", "text") if c.get(x)} for c in rx.get("conditions") or [] if isinstance(c, dict)],
            "additional_info": [{x: c.get(x) for x in ("role", "text") if c.get(x)} for c in rx.get("additional_info") or [] if isinstance(c, dict)]}


def reaction_context_json(reactions, *, compact=False):
    return json.dumps([_compact_reaction(row, i) for i, row in enumerate(reactions)], ensure_ascii=False,
                      separators=(",", ":") if compact else None)


RECOVERED_STARTING_MATERIAL_BASIS = "based on recovered starting material"
_RECOVERED_YIELD_BASIS = re.compile(r"\bbased on (?:the )?recovered starting material\b", re.I)
_PERCENT_VALUE = re.compile(r"\d+(?:\.\d+)?\s*%")


def _valid_item(item, sources, roles):
    if not isinstance(item, dict):
        return None, "not an object"
    role = str(item.get("role") or "").strip().lower()
    text, ev, src = str(item.get("text") or "").strip(), str(item.get("evidence") or "").strip(), str(item.get("source") or "").strip()
    if role not in roles:
        return None, "role %r" % role
    if not text or not ev or src not in sources:
        return None, "missing text, evidence or source"
    if norm_text(ev) not in norm_text(sources[src]):
        return None, "evidence not in source"
    if norm_text(text) not in norm_text(ev):
        return None, "text not in evidence"
    validated = {"role": role, "text": text, "source": "text", "evidence": {"source_id": src, "quote": ev}}
    if (role == "yield" and _PERCENT_VALUE.fullmatch(text)
            and len(_PERCENT_VALUE.findall(ev)) == 1 and _RECOVERED_YIELD_BASIS.search(ev)):
        validated["basis"] = RECOVERED_STARTING_MATERIAL_BASIS
    return validated, None


GENERIC_NAMES = {"ligand", "base", "acid", "catalyst", "solvent", "additive", "reagent", "oxidant", "reductant",
                 "promoter", "initiator", "photocatalyst", "substrate", "reactant", "product", "starting material"}


AMOUNT_RE = re.compile(r"^\s*\d+(?:\.\d+)?\s*(?:equiv\.?|eq\.?|mol\s*%|mmol|mol|mg|g|kg|ml|μl|ul|l|mm|m)(?![A-Za-z])\.?"
                       r"\s*(?:of\s+)?", re.I)
MASS_RE = re.compile(r"\d\s*(?:mg|g|kg)(?![A-Za-z])")


AMOUNT_IN_BRACKETS_RE = re.compile(r"\d\s*(?:equiv|eq(?![a-z])|mol|mmol|mg|g(?![a-z])|kg|ml|μl|ul|l(?![a-z])|m(?![a-z])"
                                   r"|%|°|h(?![a-z])|min)", re.I)


def _name_only(text):
    """'triethylamine (3 equiv)' or '20 mol % of TfOH' -> the substance name alone. Only brackets holding an
    amount go; formula brackets stay (Pd(OAc)2, Pd(PPh3)4)."""
    s = re.sub(r"\s*\(([^()]*)\)", lambda m: "" if AMOUNT_IN_BRACKETS_RE.search(m.group(1)) else m.group(0),
               str(text or ""))
    return AMOUNT_RE.sub("", s).strip(" ,;:")


def _already_has(rx, item):
    """The reaction already names this item (same text) or already holds its structure (same skeleton,
    among conditions, reactants or products)."""
    t = norm_text(item["text"])
    for key in ("conditions", "additional_info"):
        for c in rx.get(key) or []:
            if isinstance(c, dict):
                if (item.get("role") == c.get("role") == "yield"
                        and (item.get("basis") == RECOVERED_STARTING_MATERIAL_BASIS)
                        != (c.get("basis") == RECOVERED_STARTING_MATERIAL_BASIS)):
                    continue
                have = norm_text(c.get("text") or c.get("smiles") or "")
                if have and (t in have or have in t):
                    return True
    skel = _skeleton(item.get("smiles"))
    if skel:
        for key in ("conditions", "reactants", "products"):
            for c in rx.get(key) or []:
                if isinstance(c, dict) and _skeleton(c.get("smiles")) == skel:
                    return True
    return False


def add_text_context(fig, doc, rec, client, model_name, mk, *, compact_prompt=False):
    """One text-only call per figure; verified items are added to its reactions (in place)."""
    import llm_client as llm
    from chemietoolkit import helper
    rxns = _reactions(rec.get("output"))
    sources = text_sources(fig, doc, rec)
    report = {"sources": [s for s, _ in sources], "added": 0, "dropped": [], "model": model_name}
    if not rxns or not sources:
        return report
    src_map = dict(sources)
    prompt = TEXT_CONTEXT_PROMPT.format(
        name=fig.get("name") or fig["figure_id"], page=fig["page"],
        sources="\n\n".join("[%s] %s" % (sid, txt) for sid, txt in sources),
        reactions=reaction_context_json(rxns, compact=compact_prompt))
    response, _ = llm.final_json_call(
        client, model_name,
        [{"role": "system", "content": "You attach text evidence to extracted chemical reactions."},
         {"role": "user", "content": prompt}], mk, stream=True)
    reply = llm.loads_lenient(response.choices[0].message.content)
    report["raw"] = response.choices[0].message.content
    by_id = {str(rx.get("reaction_id", k)): rx for k, rx in enumerate(rxns)}
    structures = {}
    distinct = set()

    def checked(raw, roles):
        """The verified item with its structure (names resolved the way the pipeline resolves conditions),
        or None with the reason recorded."""
        item, why = _valid_item(raw, src_map, roles)
        if item is None:
            report["dropped"].append({"item": raw, "reason": why})
            return None
        if item["role"] == "yield" and "%" not in item["text"] and MASS_RE.search(item["text"]):
            report["dropped"].append({"item": raw, "reason": "a mass, not a yield"})
            return None
        if item["role"] in CHEMICAL_ROLES:
            name = _name_only(item["text"])
            if len(re.findall(r"[A-Za-z]", name)) < 2 or name.lower() in GENERIC_NAMES:
                report["dropped"].append({"item": raw, "reason": "no substance named (an amount or a generic word)"})
                return None
            if name not in structures:
                probe = {"role": item["role"], "text": name}
                try:
                    helper.fallback_resolve_condition_smiles_in_data({"conditions": [probe]})
                except Exception:
                    pass
                structures[name] = probe.get("smiles") if _mol(probe.get("smiles")) is not None else None
            if structures[name]:
                item["smiles"] = structures[name]
        return item

    def add(rx, item, key):
        if _already_has(rx, item):
            return
        rx.setdefault(key, []).append(copy.deepcopy(item))
        report["added"] += 1
        distinct.add((key, item["role"], item["text"], item.get("applies_to")))

    if isinstance(reply, dict):
        for raw in reply.get("figure_conditions") or []:
            item = checked(raw, CONDITION_ROLES)
            if item is not None:
                item["applies_to"] = "all reactions of the figure"
                for rx in rxns:
                    add(rx, item, "conditions")
        for entry in reply.get("reactions") or []:
            rx = by_id.get(str((entry or {}).get("reaction_id")))
            if rx is None:
                continue
            for raw in entry.get("conditions") or []:
                item = checked(raw, CONDITION_ROLES)
                if item is not None:
                    add(rx, item, "conditions")
            for raw in entry.get("additional_info") or []:
                item = checked(raw, RESULT_ROLES)
                if item is not None:
                    add(rx, item, "additional_info")
    report["distinct_added"] = len(distinct)
    return report


# ================================================================== main text agent: figure roles
FIGURE_ROLES = ("reaction_scheme", "substrate_scope", "optimization", "mechanism", "control_experiment",
                "synthetic_application", "scale_up", "compound_structures", "spectra_or_data", "toc_graphic", "other")
REACTIONS_ARE = ("performed", "proposed", "none")
ROLE_RULES = ((r"mechanis|catalytic cycle", "mechanism", "proposed"),
              (r"control experiment|mechanistic (?:study|studies|experiment|investigation)", "control_experiment", "performed"),
              (r"optimi[sz]ation|screening of", "optimization", "performed"),
              (r"gram[- ]scale|scale[- ]up|large[- ]scale", "scale_up", "performed"),
              (r"scope", "substrate_scope", "performed"),
              (r"application|transformation|derivati[sz]ation|total synthesis", "synthetic_application", "performed"),
              (r"\bnmr\b|spectr|chromatogram|hplc|x-ray|crystal structure|voltammogram|uv[- ]vis", "spectra_or_data", "none"),
              (r"bioactive|natural products|representative (?:compounds|molecules|drugs)|structures of", "compound_structures", "none"))
SPECTRA_BOX_RE = re.compile(r"\bppm\b|\bf1\b|chemical shift|\bm/z\b|absorbance|wavelength|retention time|intensity", re.I)
REACTION_WORDS_RE = re.compile(r"reaction|synthes|scope|condition|yield|preparation|cycli|coupling", re.I)

FIGURE_ROLE_PROMPT = """You label what each figure of a chemistry article shows, from its caption, footnotes, printed text and the sentences that cite it. Do not guess from chemical knowledge.

Roles:
- reaction_scheme: a reaction or a synthetic route
- substrate_scope: one reaction applied to many substrates (products with yields)
- optimization: the same reaction under different conditions (entries)
- mechanism: a proposed or plausible mechanism, catalytic cycle or intermediates
- control_experiment: control or mechanistic experiments that were run
- synthetic_application: products used further (derivatization, transformations, total synthesis)
- scale_up: gram-scale or large-scale runs
- compound_structures: structures only (bioactive compounds, catalysts, ligands), no reaction
- spectra_or_data: spectra, chromatograms, plots, crystal structures, data tables that are not reactions
- toc_graphic: the graphical abstract
- other

For every figure give "role", "reactions_are" ("performed": reactions that were run; "proposed": hypothetical steps such as a mechanism; "none"), "evidence": a verbatim quote (3 to 30 words) from that figure's texts below, and "source": the id of the text the quote comes from.

Figures:
{figures}

Respond with one JSON object and nothing else:
{{"figures": [{{"figure_id": "main_p2_1", "role": "substrate_scope", "reactions_are": "performed", "evidence": "...", "source": "caption"}}]}}
"""


def _sentences_citing(text, name):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if name and name in s][:2]


def figure_texts(fig, doc):
    """The texts a figure's role is read from: caption, footnotes, printed box text, sentences citing it."""
    out = []
    if fig.get("caption"):
        out.append(("caption", fig["caption"][:600]))
    footnotes = fig.get("footnotes") or []
    limit = 8 if fig.get("native_table_footnotes") == footnotes else 3
    for fn in footnotes[:limit]:
        out.append((fn["id"], ("%s %s" % (fn["marker"], fn["text"]))[:300]))
    if fig.get("box_text"):
        out.append(("box", re.sub(r"\s+", " ", fig["box_text"])[:300]))
    by_id = {p["id"]: p for p in doc["paragraphs"]}
    for pid in (fig.get("cited_by") or [])[:3]:
        for s in _sentences_citing(by_id[pid]["text"], fig.get("name")):
            out.append((pid, s[:300]))
    return out


def _has_table_outcomes(fig):
    return is_table(fig) and any(is_outcome_header(line) for line in (fig.get("box_text") or "").splitlines())


def _role_by_rule(fig):
    from pdf_scan_ocr import optical_spectrum_caption

    caption = re.sub(CAPTION_RE, "", fig.get("caption") or "").lower()
    box_text = fig.get("box_text") or ""
    if (fig.get("doc", "").startswith("si") and is_table(fig)
            and re.match(r"\s*photovoltaic\s+(?:properties|parameters|performance)\b", caption)
            and all(re.search(pattern, box_text, re.I) for pattern in (
                r"\bJ\s*SC\b", r"\bV\s*OC\b", r"\b(?:FF|fill\s+factor)\b"))
            and not _has_table_outcomes(fig)
            and not REACTION_WORDS_RE.search(f"{caption}\n{box_text}")
            and not has_printed_kinetic_isotope_ratio(fig)):
        return {"role": "spectra_or_data", "reactions_are": "none", "by": "photovoltaic table caption", "verified": True,
                "evidence": {"source_id": "caption", "quote": fig["caption"][:120]}}
    for pattern, role, are in ROLE_RULES:
        if caption and re.search(pattern, caption):
            if role == "spectra_or_data" and _has_table_outcomes(fig):
                return None
            return {"role": role, "reactions_are": are, "by": "caption rule", "verified": True,
                    "evidence": {"source_id": "caption", "quote": fig["caption"][:120]}}
    if optical := optical_spectrum_caption(fig):
        return {"role": "spectra_or_data", "reactions_are": "none", "by": "SI optical spectrum caption",
                "verified": True, "evidence": {"source_id": "box", "quote": optical}}
    if not fig.get("caption") and not _has_table_outcomes(fig) and SPECTRA_BOX_RE.search(fig.get("box_text") or ""):
        return {"role": "spectra_or_data", "reactions_are": "none", "by": "box text rule", "verified": True,
                "evidence": {"source_id": "box", "quote": (fig.get("box_text") or "")[:120]}}
    return None


def classify_figures(doc, client, model_name, mk, batch=25, image_fallback=True):
    """fig["role"] for every figure: the text-based label first (verbatim evidence required), else the
    caption or box-text rule, else the unverified label. One call per `batch` figures with text; a figure
    with no text at all is read from its image (one call each, image_fallback)."""
    import llm_client as llm
    reports = []
    with_text = [f for f in doc["figures"] if figure_texts(f, doc)]
    for start in range(0, len(with_text), batch):
        chunk = with_text[start:start + batch]
        texts = {f["figure_id"]: dict(figure_texts(f, doc)) for f in chunk}
        listing = "\n\n".join("%s (%s):\n%s" % (f["figure_id"], f.get("name") or "unnamed",
                                                 "\n".join("  [%s] %s" % kv for kv in texts[f["figure_id"]].items()))
                              for f in chunk)
        reply = {}
        try:
            response, _ = llm.final_json_call(
                client, model_name,
                [{"role": "system", "content": "You classify the figures of chemistry articles."},
                 {"role": "user", "content": FIGURE_ROLE_PROMPT.format(figures=listing)}], mk, stream=True)
            reply = llm.loads_lenient(response.choices[0].message.content) or {}
        except Exception as exc:
            reports.append("figure roles call failed: %r" % exc)
        answers = {str(x.get("figure_id")): x for x in (reply.get("figures") or []) if isinstance(x, dict)} if isinstance(reply, dict) else {}
        for f in chunk:
            a = answers.get(f["figure_id"])
            if a and a.get("role") in FIGURE_ROLES:
                src = str(a.get("source") or "")
                ev = str(a.get("evidence") or "")
                verified = bool(ev) and src in texts[f["figure_id"]] and norm_text(ev) in norm_text(texts[f["figure_id"]][src])
                are = a.get("reactions_are") if a.get("reactions_are") in REACTIONS_ARE else None
                f["role"] = {"role": a["role"], "reactions_are": are, "by": "text", "verified": verified,
                             "evidence": {"source_id": src, "quote": ev}}
    for f in doc["figures"]:
        rule = _role_by_rule(f)
        current = f.get("role")
        if current is None or not current.get("verified"):
            f["role"] = rule or current or {"role": "other", "reactions_are": None, "by": "no text", "verified": False}
        if image_fallback and f["role"]["by"] == "no text":
            try:
                f["role"] = classify_by_image(f, client, model_name, mk) or f["role"]
            except Exception as exc:
                reports.append("image role of %s failed: %r" % (f["figure_id"], exc))
    return reports


IMAGE_ROLE_PROMPT = """The image is one region cut from a page of a chemistry article or its supporting information. It has no caption or printed text to go by. Say what it shows.

Roles: reaction_scheme, substrate_scope, optimization, mechanism, control_experiment, synthetic_application, scale_up, compound_structures (structures only, no reaction), spectra_or_data (NMR, MS or IR spectra, chromatograms, plots, crystal structures, even when a structure is drawn beside them), toc_graphic, other.

Respond with one JSON object and nothing else:
{"role": "spectra_or_data", "reactions_are": "none", "description": "1H and 13C NMR spectra of 3b"}
"""


def classify_by_image(fig, client, model_name, mk):
    """The role of a figure without any text, read from its image (one call); marked "by": "image"."""
    import base64
    import llm_client as llm
    with open(fig["image"], "rb") as f:
        img = base64.b64encode(f.read()).decode()
    response, _ = llm.final_json_call(
        client, model_name,
        [{"role": "system", "content": "You classify the figures of chemistry articles."},
         {"role": "user", "content": [{"type": "text", "text": IMAGE_ROLE_PROMPT},
                                      {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}}]}],
        mk, stream=True)
    reply = llm.loads_lenient(response.choices[0].message.content) or {}
    if not isinstance(reply, dict) or reply.get("role") not in FIGURE_ROLES:
        return None
    are = reply.get("reactions_are") if reply.get("reactions_are") in REACTIONS_ARE else None
    return {"role": reply["role"], "reactions_are": are, "by": "image", "verified": False,
            "description": str(reply.get("description") or "")[:200]}


def skip_extraction(fig):
    """Spectra, chromatograms and data plots hold no reaction: no main.ChemEagle run for them. A text label
    needs its evidence; an image label or the box-text rule (axis text such as 'ppm') is enough on its own."""
    role = fig.get("role") or {}
    if role.get("role") != "spectra_or_data" or _has_table_outcomes(fig) or has_printed_kinetic_isotope_ratio(fig):
        return False
    if role.get("by") in ("box text rule", "image", "SI spectrum heading", "SI spectrum axis", "SI spectrum OCR",
                          "native SI ee time series", "native SI chromatography"):
        return True
    caption = fig.get("caption") or ""
    if fig.get("doc", "").startswith("si") and role.get("by") == "caption rule":
        title = CAPTION_RE.sub("", caption).strip()
        caption = re.sub(r"^cyclic\s+voltammograms?\b", "", title, count=1, flags=re.I)
    return bool(role.get("verified")) and not REACTION_WORDS_RE.search(caption)


def harvest_drawn_labels(fig, out_dir):
    """label -> SMILES drawn in a figure that is not extracted (a spectrum with its compound beside it), read by
    the local vision models alone (MolDetector, Image2Graph, OCR; no LLM). Cached in out_dir/figures."""
    cache = os.path.join(out_dir, "figures", fig["figure_id"] + "_vision_labels.json")
    if os.path.exists(cache):
        return json.load(open(cache, encoding="utf-8"))
    import get_molecular_agent
    from chemietoolkit import helper
    try:
        labels = helper.drawn_labels_from_mol_result(get_molecular_agent.extract_molecule_corefs(fig["image"]))
    except Exception as exc:
        print("[pdf] WARNING vision labels of %s failed: %r" % (fig["figure_id"], exc), flush=True)
        return {}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(labels, open(cache, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return labels


# ================================================================== main text agent: reactions in the text
TEXT_REACTION_PROMPT = """You read part of the text of a chemistry article and list the chemical reactions it says were carried out. You never invent, infer or use chemical knowledge.

Compounds of this article (label: name when the text names it):
{compounds}

Reactions already extracted from the article's figures (product <- reactants, by label):
{figure_reactions}

Text (each paragraph starts with its id in brackets):
{text}

List every reaction the text states was performed in this work: a procedure (general or for one compound), the preparation of a starting material, a transformation of a product, a control experiment. Skip reactions that are only cited from other work or only proposed (mechanisms).
For each reaction give:
- "reactants" and "products": lists of {{"label": the printed compound label or "", "name": the compound name as printed or ""}}, each with a label or a name;
- "conditions": [{{"role": "reagent|catalyst|solvent|temperature|time|atmosphere|other", "text": "..."}}], as printed;
- "yield": as printed, or "";
- "evidence": an exact, verbatim quote (5 to 60 words) from the paragraph that states the reaction, and "source": that paragraph id;
- "in_figure": true when it is one of the figure reactions listed above.
Never write SMILES. Copy labels and names exactly as printed. If there is none, return an empty list.

Respond with one JSON object and nothing else:
{{"reactions": [{{"reactants": [{{"label": "1a", "name": ""}}], "products": [{{"label": "3a", "name": ""}}], "conditions": [], "yield": "85%", "evidence": "...", "source": "main:p12", "in_figure": false}}]}}
"""
DATA_START_RE = re.compile(r"\b(?:1H|13C|19F|31P)\s*NMR\b|\bHRMS\b|\bIR\s*\(|\bRf\s*=")


_PEER_REVIEW_TITLE = re.compile(
    r"(?:peer[- ]review (?:file|reports?|history)|reviewers?[’']? comments\s*:?)", re.I
)
_CROPPED_PROCEDURE_START = re.compile(
    r"^To an?\s+\d+(?:\.\d+)?\s*-?\s*mL\b.{0,100}\b(?:vial|flask|tube|glassware|vessel|reactor)\b",
    re.I,
)
_CROPPED_PROCEDURE_YIELD = re.compile(
    r"\b(?:give|gave|afford(?:ed|ing)?|obtain(?:ed)?|yielded)\b.{1,160}\d+(?:\.\d+)?\s*%\s+yield\b",
    re.I,
)


def _peer_review_supplements(files):
    """Identify labelled peer-review files from their first-page title."""
    import pdfplumber

    review_tags = []
    for tag, path in files:
        if tag == "main":
            continue
        with pdfplumber.open(path, pages=[1]) as pdf:
            heading = next((line.strip() for line in (pdf.pages[0].extract_text() or "").splitlines()
                            if line.strip()), "") if pdf.pages else ""
        if _PEER_REVIEW_TITLE.fullmatch(heading):
            review_tags.append(tag)
    return review_tags


def _recover_cropped_si_procedures(doc):
    """Restore native prose swallowed by figure boxes without changing crop geometry."""
    existing = {(paragraph["doc"], page, norm_text(paragraph["text"]))
                for paragraph in doc["paragraphs"] for page in paragraph["pages"]}
    review_tags = set(doc.get("peer_review_supplements", ()))
    for figure in doc["figures"]:
        tag = figure["doc"]
        if tag == "main" or tag in review_tags or figure.get("kind") in ("Scheme", "Table"):
            continue
        text = " ".join((figure.get("box_text") or "").split())
        if match := DATA_START_RE.search(text):
            text = text[:match.start()].rstrip()
        key = (tag, figure["page"], norm_text(text))
        if (not _CROPPED_PROCEDURE_START.match(text) or not _CROPPED_PROCEDURE_YIELD.search(text)
                or key in existing):
            continue
        doc["paragraphs"].append({
            "id": f"{tag}:procedure:{figure['figure_id']}", "doc": tag, "pages": [figure["page"]],
            "section": "", "text": text, "lead": "", "labels": [], "figure_refs": [],
            "source_figure_id": figure["figure_id"], "bbox": figure["bbox"],
        })
        existing.add(key)


def _text_chunks(doc, max_chars=6000):
    """Paragraphs of the article and SI (references and front matter left out), characterisation data cut,
    grouped into chunks of about max_chars."""
    chunks, cur, size = [], [], 0
    review_tags = set(doc.get("peer_review_supplements", ()))
    for p in doc["paragraphs"]:
        if p.get("doc") in review_tags or any(x in p["section"].lower() for x in NO_LINK_SECTIONS):
            continue
        text = p["text"]
        m = DATA_START_RE.search(text)
        if m and m.start() > 60:
            text = text[:m.start()].rstrip()
        if len(text) < 40:
            continue
        if cur and size + len(text) > max_chars:
            chunks.append(cur)
            cur, size = [], 0
        cur.append((p["id"], text))
        size += len(text)
    if cur:
        chunks.append(cur)
    return chunks


def _label_in(label, text):
    lab = norm_label(label)
    return bool(lab) and any(lab in expand_label_token(t) for t in re.findall(r"[\w'’′‐-―−,]+", text))


_NARRATIVE_PERCENT = re.compile(r"(?<![\w.])(?:[<>≤≥]=?\s*)?\d{1,3}(?:\.\d+)?\s*%")
_NARRATIVE_OUTCOME = re.compile(r"\b(?:yield\w*|afford\w*|giv(?:e|en|ing)|gave|obtain\w*|isolat\w*)\b", re.I)


def _narrative_yield_quote(text, reaction_quote, printed_yield):
    value = norm_text(printed_yield)
    if not _NARRATIVE_PERCENT.fullmatch(value):
        return None
    value = "".join(value.split())
    if any("".join(match.group().split()) == value for match in _NARRATIVE_PERCENT.finditer(reaction_quote)):
        return None
    matches = [match for match in _NARRATIVE_PERCENT.finditer(text) if "".join(match.group().split()) == value]
    if len(matches) != 1 or text.count(reaction_quote) != 1:
        return None
    match, = matches
    anchor = text.find(reaction_quote)
    if anchor == -1 or not -320 <= match.start() - anchor <= len(reaction_quote) + 320:
        return None
    boundaries = [0, *(split.end() for split in re.finditer(r"(?<=[.!?;])\s+", text)), len(text)]
    start, end = next((start, end) for start, end in zip(boundaries, boundaries[1:])
                      if start <= match.start() < end)
    quote = text[start:end].strip()
    return quote if len(quote.split()) <= 60 and _NARRATIVE_OUTCOME.search(quote) else None


def extract_text_reactions(doc, registry, named, figure_reactions, client, model_name, mk, out_dir=None, *,
                           workers=1, checkpoint_dir=None, local_context=False, reviewed=(), request_model=True):
    """Reactions the text states were run. Each is kept only with its quote found verbatim in the cited
    paragraph and with every compound's label or name printed there; structures come from the label table
    or OPSIN, never from the LLM. A reaction a figure already holds becomes a text_mention of it."""
    import llm_client as llm
    from chemietoolkit import helper
    usable = {lab: e for lab, e in registry.items() if not e.get("ambiguous")}
    compounds = []
    for lab, e in sorted(usable.items(), key=lambda kv: (len(kv[0]), kv[0]))[:200]:
        name = e.get("name") or (named.get(lab) or {}).get("name")
        compounds.append((lab, name, f"{lab}: {name or '(drawn)'}"))
    figure_context = []
    for rx in figure_reactions[:150]:
        prods = [m.get("label") for m in rx.get("products") or [] if isinstance(m, dict) and m.get("label")]
        reacts = [m.get("label") for m in rx.get("reactants") or [] if isinstance(m, dict) and m.get("label")]
        if prods:
            line = "%s: %s <- %s" % (rx.get("figure") or rx.get("figure_id"), ", ".join(map(str, prods)),
                                     " + ".join(map(str, reacts)) or "?")
            figure_context.append((rx.get("figure_id"), set(map(norm_label, prods + reacts)) - {None}, line))
    cache_path = os.path.join(out_dir, "named_compounds.json") if out_dir else None
    names_cache = json.load(open(cache_path, encoding="utf-8")) if cache_path and os.path.exists(cache_path) else {}
    para_text = {p["id"]: p["text"] for p in doc["paragraphs"]}
    para_of = {p["id"]: p for p in doc["paragraphs"]}
    figures_by_name, doc_of = {}, {}
    for figure in doc.get("figures", []):
        if figure.get("name"):
            figures_by_name.setdefault(figure["name"], []).append(figure["figure_id"])
            doc_of[figure["figure_id"]] = figure["doc"]
    report = {"calls": 0, "proposed": 0, "kept": 0, "dropped": []}
    found = []

    def structure(mol):
        lab = norm_label(mol.get("label"))
        if lab and lab in usable:
            return usable[lab]["smiles"], "label registry (%s)" % usable[lab]["origin"]
        name = str(mol.get("name") or "").strip()
        if len(re.findall(r"[A-Za-z]", name)) >= 4:
            if name not in names_cache:
                try:
                    names_cache[name] = helper._query_opsin_smiles(name)
                except Exception:
                    names_cache[name] = None
            if _mol(names_cache[name]) is not None:
                return names_cache[name], "name (OPSIN)"
        return None, None

    if checkpoint_dir is not None:
        import fcntl
        import hashlib
        from tempfile import NamedTemporaryFile

        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        checkpoint_scope = [str(getattr(client, "base_url", "")), model_name, mk,
                            hashlib.sha256(Path(llm.__file__).read_bytes()).hexdigest()]
        report["checkpoint_hits"] = 0

    parse_retry_events = []

    def request(chunk):
        use_local = bool(local_context)
        if local_context in ("si", "si-guarded"):
            use_local = all(para_of[pid]["doc"] != "main" for pid, _ in chunk)
        if use_local and local_context == "si-guarded":
            use_local = not any(_NARRATIVE_OUTCOME.search(text) and len(_NARRATIVE_PERCENT.findall(text)) >= 2
                                for _, text in chunk)
        if use_local:
            text = "\n".join(value for _, value in chunk)
            normalized = norm_text(text)
            labels = {label for token in re.findall(r"[\w'′‐-―−,]+", text) for label in expand_label_token(token)}
            mentioned = {lab for lab, name, _ in compounds if lab in labels or name and norm_text(name) in normalized}
            references = {figure_id for pid, value in chunk
                          for ref in _paragraph_links({"text": value, "doc": para_of[pid]["doc"]},
                                                      figures_by_name, doc_of)
                          for figure_id in ref["figure_ids"]}
            comp_lines = [line for lab, _, line in compounds if lab in mentioned]
            related = labels | mentioned
            fig_lines = list(dict.fromkeys(line for figure_id, row_labels, line in figure_context
                                           if figure_id in references or row_labels & related))
        else:
            comp_lines = [line for _, _, line in compounds]
            fig_lines = [line for _, _, line in figure_context]
        prompt = TEXT_REACTION_PROMPT.format(
            compounds="\n".join(comp_lines) or "(none)", figure_reactions="\n".join(fig_lines) or "(none)",
            text="\n\n".join("[%s] %s" % (pid, t) for pid, t in chunk))
        messages = [{"role": "system", "content": "You extract the reactions stated in chemistry article text."},
                    {"role": "user", "content": prompt}]

        def read_model():
            for attempt in range(2):
                response, _ = llm.final_json_call(client, model_name, messages, mk, stream=True)
                choice = response.choices[0]
                try:
                    return llm.loads_lenient(choice.message.content) or {}, getattr(choice, "finish_reason", None)
                except json.JSONDecodeError:
                    if attempt:
                        raise
                    parse_retry_events.append(1)

        try:
            if checkpoint_dir is None:
                reply, _ = read_model()
                return reply, None, False

            def valid(reply):
                return (isinstance(reply, dict) and isinstance(reply.get("reactions"), list)
                        and all(isinstance(row, dict) and isinstance(row.get("source"), str)
                                and row["source"] in source_ids and isinstance(row.get("evidence"), str)
                                and bool(norm_text(row["evidence"]))
                                and norm_text(row["evidence"]) in norm_text(para_text[row["source"]])
                                and all(row.get(field) is None or isinstance(row[field], list)
                                        for field in ("reactants", "products", "conditions"))
                                for row in reply["reactions"]))

            source_ids = {pid for pid, _ in chunk}
            scope = json.dumps([1, checkpoint_scope, messages], sort_keys=True, ensure_ascii=False)
            key = hashlib.sha256(scope.encode("utf-8")).hexdigest()
            path = checkpoint_dir / f"{key}.json"
            with path.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    cached = json.loads(path.read_text(encoding="utf-8"))
                    if cached["key"] == key and valid(cached["reply"]):
                        return cached["reply"], None, True
                except (OSError, ValueError, KeyError, TypeError):
                    pass
                reply, reason = read_model()
                if reason == "stop" and valid(reply):
                    temporary = None
                    try:
                        with NamedTemporaryFile(mode="w", dir=checkpoint_dir, encoding="utf-8",
                                                delete=False) as stream:
                            temporary = Path(stream.name)
                            json.dump({"key": key, "reply": reply}, stream, ensure_ascii=False)
                        temporary.replace(path)
                    except OSError:
                        pass
                    finally:
                        if temporary is not None:
                            temporary.unlink(missing_ok=True)
                return reply, None, False
        except Exception as exc:
            return None, {"reason": "call failed: %r" % exc}, False

    from pdf_targeted import ordered_request_results

    chunks = _text_chunks(doc) if request_model else []
    with ordered_request_results(chunks, request, workers) as results:
        responses = list(results)
    report["calls"] = sum(not hit for _, _, hit in responses) + len(parse_retry_events)
    if parse_retry_events:
        report["parse_retries"] = len(parse_retry_events)
    if checkpoint_dir is not None:
        report["checkpoint_hits"] = sum(hit for _, _, hit in responses)
    reviewed_by_quote = {(row["source"], norm_text(row["evidence"])): row for row in reviewed}
    if reviewed:
        chunks = [[(row["source"], para_text[row["source"]])] for row in reviewed] + chunks
        responses = [({"reactions": [row]}, None, False) for row in reviewed] + responses
        report["reviewed"] = len(reviewed)

    def participant_keys(raw, side):
        return {(norm_label(mol.get("label")) or norm_text(mol.get("name") or ""))
                for mol in raw.get(side) or [] if isinstance(mol, dict)}

    def condition_keys(raw):
        return {(str(condition.get("role") or "other").lower(), norm_text(condition.get("text")))
                for condition in raw.get("conditions") or [] if isinstance(condition, dict) and condition.get("text")}

    for chunk, (reply, error, _) in zip(chunks, responses, strict=True):
        if error is not None:
            report["dropped"].append(error)
            continue
        ids = {pid for pid, _ in chunk}
        for raw in (reply.get("reactions") or []) if isinstance(reply, dict) else []:
            if not isinstance(raw, dict):
                continue
            report["proposed"] += 1
            src, ev = str(raw.get("source") or ""), str(raw.get("evidence") or "")
            pinned = reviewed_by_quote.get((src, norm_text(ev)))
            if pinned is not None and pinned is not raw and all(
                participant_keys(pinned, side) == participant_keys(raw, side) for side in ("reactants", "products")
            ) and norm_text(raw.get("yield") or "") == norm_text(pinned.get("yield") or "") and (
                condition_keys(raw) <= condition_keys(pinned)
            ):
                continue
            if src not in ids or not ev or norm_text(ev) not in norm_text(para_text[src]):
                report["dropped"].append({"reaction": raw, "reason": "evidence not in the cited paragraph"})
                continue
            text = para_text[src]
            sides = {}
            for side in ("reactants", "products"):
                mols = []
                for m in raw.get(side) or []:
                    if not isinstance(m, dict):
                        continue
                    lab, name = str(m.get("label") or "").strip(), str(m.get("name") or "").strip()
                    lab_ok = bool(lab) and _label_in(lab, text)
                    name_ok = bool(name) and norm_text(name) in norm_text(text)
                    if not (lab_ok or name_ok):
                        continue          # a compound the paragraph does not print
                    mol = {"label": lab if lab_ok else "", "name": name if name_ok else ""}
                    smi, how = structure(mol)
                    mol["smiles"] = smi
                    if how:
                        mol["smiles_source"] = how
                    else:
                        mol["smiles_unresolved"] = True
                    mols.append({k: v for k, v in mol.items() if v not in ("", None)} | {"smiles": smi})
                sides[side] = mols
            if not sides.get("products"):
                report["dropped"].append({"reaction": raw, "reason": "no product printed in the paragraph"})
                continue
            if not sides.get("reactants"):   # "4e was synthesized according to ref 40" states a product, not a reaction
                report["dropped"].append({"reaction": raw, "reason": "no reactant printed in the paragraph"})
                continue
            conds = [{"role": str(c.get("role") or "other").lower(), "text": str(c.get("text")).strip(), "source": "text"}
                     for c in raw.get("conditions") or [] if isinstance(c, dict) and c.get("text")
                     and norm_text(c.get("text")) in norm_text(text)]
            chem = [c for c in conds if c["role"] in CHEMICAL_ROLES | {"reagent"}]
            for c in chem:
                name = _name_only(c["text"])
                if len(re.findall(r"[A-Za-z]", name)) >= 2 and name.lower() not in GENERIC_NAMES:
                    probe = {"role": c["role"], "text": name}
                    try:
                        helper.fallback_resolve_condition_smiles_in_data({"conditions": [probe]})
                    except Exception:
                        pass
                    if _mol(probe.get("smiles")) is not None:
                        c["smiles"] = probe["smiles"]
            info = []
            y = str(raw.get("yield") or "").strip()
            if y and norm_text(y) in norm_text(text):
                if para_of[src]["doc"] != "main":
                    from pdf_si_text import normalize_si_yield_text

                    y = normalize_si_yield_text(y)
                field = {"role": "yield", "text": y, "source": "text"}
                if yield_quote := _narrative_yield_quote(text, ev, y):
                    field["evidence"] = {"source_id": src, "quote": yield_quote}
                    if yield_pages := _quote_pages(para_of[src], yield_quote):
                        field["evidence"]["pages"] = yield_pages
                info.append(field)
            paragraph = para_of[src]
            evidence = {"source_id": src, "quote": ev}
            pages = _quote_pages(paragraph, ev)
            if pages:
                evidence["pages"] = pages
            found.append({"reactants": sides.get("reactants") or [], "products": sides["products"],
                          "conditions": conds, "additional_info": info,
                          "evidence": evidence, "llm_in_figure": bool(raw.get("in_figure")),
                          "doc": paragraph["doc"], "page": (pages or paragraph["pages"])[0], "section": paragraph["section"]})
    if cache_path:
        json.dump(names_cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def product_key(rx):
        skels = sorted(filter(None, (_skeleton(m.get("smiles")) for m in rx.get("products") or [] if isinstance(m, dict))))
        if skels:
            return ("skel",) + tuple(skels)
        labs = sorted(filter(None, (norm_label(m.get("label")) for m in rx.get("products") or [] if isinstance(m, dict))))
        return ("label",) + tuple(labs) if labs else None

    def product_keys(rx):
        labs = sorted(filter(None, (norm_label(m.get("label")) for m in rx.get("products") or []
                                     if isinstance(m, dict))))
        return tuple(dict.fromkeys(filter(None, (product_key(rx), ("label", *labs) if labs else None))))

    by_key = {}
    figure_rows = {}
    for rx in figure_reactions:
        for key in product_keys(rx):
            by_key.setdefault(key, rx)
            figure_rows.setdefault(key, []).append(rx)
    new, mentions = [], 0
    for t in found:
        keys = product_keys(t)
        mention = dict(t["evidence"])
        refs = _paragraph_links({"text": mention["quote"], "doc": t["doc"]}, figures_by_name, doc_of)
        if refs:
            candidates = {
                id(rx): rx
                for key in keys
                for rx in figure_rows.get(key, [])
                if any(rx.get("figure_id") in ref["figure_ids"]
                       and (not ref["entries"] or norm_label(rx.get("entry")) in ref["entries"])
                       for ref in refs)
            }
            hit = next(iter(candidates.values())) if len(candidates) == 1 else None
        else:
            hit = next((by_key[key] for key in keys if key in by_key), None)
        if t["additional_info"]:
            yield_field = t["additional_info"][0]
            mention["yield"] = yield_field["text"]
            if yield_field.get("evidence"):
                mention["yield_evidence"] = yield_field["evidence"]
        if hit is not None:
            if mention not in hit.setdefault("text_mentions", []):
                hit["text_mentions"].append(mention)
                mentions += 1
            continue
        if not any(m.get("label") or m.get("smiles") for m in t["products"]):
            t["general_procedure"] = True   # "the desired product" of "a phenol": a procedure, no compound named
        t["reaction_id"] = "t%d" % (len(new) + 1)
        t["doc_reaction_id"] = "text:" + t["reaction_id"]
        t["source"] = "text"
        t["figure_id"] = t["figure"] = None
        for key in keys:
            by_key[key] = t
        new.append(t)
    report.update(kept=len(new), mentions=mentions)
    return new, report


# ================================================================== the whole document
def _iter_pdf_pages_releasing_cache(pdf):
    """Drop each page's parsed geometry once the single-pass reader advances."""
    for page in pdf.pages:
        yield page
        page.close()


def _refresh_layout_si_yields(doc, supplements, *, extended_quantities):
    """Refresh native evidence from verified PDFs without rebuilding the crops."""
    from pdf_si_yields import collect_si_yields, native_si_rules_sha256

    doc.setdefault("reported_si_yields", [])
    if not supplements:
        return False
    rules = native_si_rules_sha256()
    if doc.get("native_si_rules_sha256") == rules:
        return False

    import pdfplumber

    refreshed = []
    for tag, path in supplements:
        with pdfplumber.open(path) as pdf:
            pages = _iter_pdf_pages_releasing_cache(pdf)
            refreshed.extend(collect_si_yields(pages, tag, _is_bold, extended_quantities=extended_quantities))
    doc["reported_si_yields"] = refreshed
    doc["native_si_rules_sha256"] = rules
    return True


def _collect_document_si_yields(files, existing, client, model, options, bind_yields, include_implicit=False,
                                implicit_workers=1, implicit_batch_size=8, *, checkpoint_dir=None,
                                checkpoint_stats=None, review_labels=None):
    from pdf_si_text import collect_text_si_yields

    notes = []
    with pdf_stage("si_text_yields"):
        for doc_tag, path in files:
            kwargs = {"include_implicit": True} if include_implicit else {}
            if implicit_workers != 1:
                kwargs["implicit_workers"] = implicit_workers
            if implicit_batch_size != 8:
                kwargs["implicit_batch_size"] = implicit_batch_size
            if checkpoint_dir is not None:
                kwargs.update(checkpoint_dir=checkpoint_dir, checkpoint_stats=checkpoint_stats)
            if review_labels is not None:
                kwargs["review_labels"] = review_labels
            rows, rejected = collect_text_si_yields(path, doc_tag, existing, client, model, options,
                                                    bind_yields=bind_yields, **kwargs)
            existing.extend(rows)
            if rejected:
                notes.append(f"{doc_tag}: rejected {rejected} unsupported SI yield observations")
    return notes


def ChemEagle_PDF(
    pdf_path: str,
    *,
    si_paths: Optional[Sequence[str]] = None,
    out_dir: Optional[str] = None,
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    use_plan_observer: bool = False,
    use_action_observer: bool = False,
    use_network: Optional[bool] = None,
    use_confidence: Optional[bool] = None,
    confidence_llm: Optional[bool] = None,
    confidence_checker: Optional[str] = None,
    use_label_registry: bool = True,
    use_text_names: bool = True,
    opsin_jar: Optional[Path] = None,
    opsin_java: Optional[Path] = None,
    use_text_context: bool = True,
    use_figure_roles: bool = True,
    skip_spectra: bool = True,
    use_text_reactions: bool = True,
    text_model: Optional[str] = None,
    dpi: int = 200,
    large_detector: bool = True,
    resume: bool = True,
    render_batch_pages: int = 4,
    compact_context_prompt: bool = False,
    local_narrative_context: bool = False,
    figure_route: str = "hybrid",
    figure_workers: Optional[int] = None,
    text_workers: Optional[int] = None,
    table_bindings: bool = False,
    screen_si_spectra: bool = False,
    link_caption_labels: bool = False,
    extract_si_yield_evidence: bool = False,
    si_procedure_quantities: bool = False,
    si_text_fallback: bool = False,
    parallel_si_text: bool = False,
    implicit_si_yields: bool = False,
    implicit_si_workers: int = 1,
    implicit_si_batch_size: int = 8,
    scan_page_fallback: bool = False,
    layout_bundle: Optional[Path] = None,
    accept_screened_layout: bool = False,
    clairic_model: str = "clairic",
    clairic_crop_mode: Optional[str] = None,
    clairic_ee_verify: bool = False,
    clairic_crop_model: str = "clairic-flash",
    clairic_crop_batch_size: int = 8,
    clairic_raster_scale: int = 100,
    clairic_localize_missing: bool = False,
    raster_image_scale: int = 100,
    raster_ocr_hints: bool = False,
    raster_regions: bool = False,
    si_spectrum_ocr: bool = False,
    si_crystallography_tables: bool = False,
    si_chromatography_tables: bool = False,
    scan_characterization_ocr: bool = False,
    recover_sparse_scanned_text: bool = False,
    native_table_yields: Optional[str] = None,
    native_ee_routing: bool = False,
    clairic_si_model: Optional[str] = None,
    clef_si_review: Optional[str] = None,
    clairic_local_port: Optional[int] = None,
    image_agent_model: Optional[str] = None,
    rxnim_policy: Optional[str] = None,
    rxnim_native_only: bool = False,
    rxnim_device: Optional[str] = None,
    localized_structure_review: Sequence[str] = (),
    localized_structure_model: Optional[str] = None,
    localized_structure_review_all_products: bool = False,
    localized_structure_full_figure_fallback: bool = False,
    localized_structure_full_figure_compare: bool = False,
    localized_structure_biaryl_risk: bool = False,
    localized_structure_biaryl_external_only: bool = False,
    recover_si_spectrum_drawings: bool = False,
    bounded_si_drawings: bool = False,
    si_drawing_timeout: float = 60,
    review_crosspage_si_tables: bool = False,
    si_drawing_detector_device: Optional[str] = None,
    verify_si_drawing_labels: bool = False,
    retry_si_drawing_rotations: bool = False,
    verify_formulas: bool = False,
    adaptive_figure_reasoning: bool = False,
    propose_missing_product_graphs: bool = False,
    dense_figure_output: bool = False,
    table_graph_review_model: Optional[str] = None,
    compact_table_review_model: Optional[str] = None,
    compact_table_review_figures: Sequence[str] = (),
    native_product_review_model: Optional[str] = None,
    scaffold_legend_model: Optional[str] = None,
    compact_scope_spec: Optional[Path] = None,
    compact_optimization_spec: Optional[Path] = None,
    reviewed_si_drawings: Optional[Path] = None,
    reviewed_crystals: Optional[Path] = None,
    reviewed_conditions: Optional[Path] = None,
    reviewed_text_reactions: Optional[Path] = None,
    native_rxnim_results: Optional[Path] = None,
    targeted_cache_dir: Optional[Path] = None,
    text_checkpoint_dir: Optional[Path] = None,
) -> dict:
    """Extract every reaction of an article PDF (plus its SI PDFs) as one document.

    Args:
        pdf_path: the article PDF. si_paths: SI PDFs read into the same document (labels and figure
            references cross between them).
        out_dir: where crops, per-figure results, logs and document.json go (default: <pdf name>_chemeagle
            next to the PDF). Per-figure results are reused on a rerun unless resume=False.
        model_name, base_url, api_key, use_plan_observer, use_action_observer, use_network, use_confidence,
            confidence_llm, confidence_checker: passed to main.ChemEagle for every figure.
        use_label_registry: fill molecules that only name a compound label with the structure drawn for that
            label elsewhere in the document (no API cost).
        use_text_names: also take label structures from the compound names of characterisation paragraphs
            ("tert-Butyl Benzoyl-L-phenylalaninate (3a). ...") through OPSIN; ranked below drawn structures.
        opsin_jar, opsin_java: local OPSIN CLI and Java executable for batched compound-name resolution.
        use_text_context: one text-only LLM call per figure that adds conditions, yields and selectivities
            the text states, each with verbatim evidence.
        use_figure_roles: label each figure (substrate scope, optimization, mechanism, control experiment,
            spectra ...) from its caption and citing sentences; reactions keep their figure's role, and those
            of a mechanism are marked proposed_step. skip_spectra: no extraction run for figures labelled
            spectra or data plots (they hold no reaction).
        use_text_reactions: read the article and SI text for reactions it states were run; one already in a
            figure gets the passage as a text_mention, a new one is added with "source": "text".
        text_model: the model of every text-only call (figure roles, text context, text reactions); default
            the extraction model.
        dpi, large_detector: page rendering resolution and VisualHeist size for the figure crops.
        render_batch_pages: number of pages per Poppler call.
        compact_context_prompt: omit JSON formatting whitespace from reaction evidence sent for text context.
        local_narrative_context: limit supplement requests to local labels and figures when no paragraph compares measured outcomes.
        figure_route: "hybrid" runs the specialist agents. "targeted" reads each eligible crop and its context
            in one model request. "optimized" also enables SI spectrum screening, printed caption recovery
            and source-backed SI yield evidence. "research" applies the tuned cascade settings and adds
            experimental quantities, workup operations and characterization from native PDF text.
            "clairic" uses the original ChemEagle/RxnIM path for diagram crops, retains PDF crop evidence,
            and binds source-checked SI yield anchors before using the normal text fallback.
        clairic_model: Workers AI extraction model for the Clairic route.
        verify_formulas: flag neutral product formulas that disagree with an explicit label-linked SI HRMS claim.
        adaptive_figure_reasoning: let Sol read tables and schemes at low effort before rereading missing structures.
        dense_figure_output: give dense article reaction crops a larger first Sol output budget.
        table_graph_review_model: reread measured tables whose labeled products lack structures.
        native_product_review_model: reread a single native RxnIM optimization-product box as review evidence.
        scaffold_legend_model: transcribe supported scope legends for original RxnIM graph expansion.
        compact_scope_spec: source-reviewed crop hashes, product labels and required measurement fields for compact reads.
        compact_optimization_spec: source-reviewed optimization crops, shared structures, and checked experimental rows.
        reviewed_si_drawings: verified single-molecule SI crops to read as corroborating structure evidence.
        reviewed_crystals: source-reviewed crystal structures to use for named figure products.
        reviewed_conditions: reviewed shared conditions and product-specific footnotes.
        reviewed_text_reactions: source-pinned narrative evidence to preserve across extraction variants.
        native_rxnim_results: source-pinned native scheme results from a separate worker.
        rxnim_policy: "all" uses the original image path on eligible diagrams.
            "selective" uses it for named schemes with missing or incomplete structures.
        figure_workers: maximum concurrent crop requests. Defaults to four for cascade and research routes.
        text_workers: maximum concurrent document text requests. Validation and reconciliation remain ordered.
        table_bindings: request explicit row and column bindings for recognized tables on targeted routes.
        layout_bundle: optionally reuse the output of the offline `--prepare-layout` command.
        screen_si_spectra: use native NMR headings to screen some supporting-information crops on the targeted route.
        si_spectrum_ocr: screen supporting-information crops with local spectral-axis OCR before sending them to the figure model.
        si_crystallography_tables: retain source-identified crystallographic data from native SI text without hosted figure reads.
        link_caption_labels: recognize captions with distinct embedded label fonts at crop edges.
        extract_si_yield_evidence: expose explicit SI product yields with source quotes and page numbers.
        si_procedure_quantities: also read yields reported beside mass and amount in named SI procedures.
        si_text_fallback: resolve reported yield lines in SI not covered by native evidence using the text model.
        parallel_si_text: overlap supplement text extraction with figure extraction before reconciliation.
        implicit_si_yields: additionally read source-linked mass and percentage outcomes without the word yield.
        implicit_si_workers: maximum concurrent model requests for implicit SI yields within one supplement.
        implicit_si_batch_size: maximum printed yield excerpts per implicit SI request.
        scan_page_fallback: read a scanned page in full when the layout detector finds no crop.

    Returns the document: {document, figures, paragraphs, compounds, reactions, summary}, also written to
    out_dir/document.json.
    """
    pdf_path = os.path.abspath(pdf_path)
    opsin_command = None
    if opsin_jar is not None or opsin_java is not None:
        if not (opsin_jar and opsin_java and use_label_registry and use_text_names):
            raise ValueError("Local OPSIN needs a JAR and Java executable with name and label extraction enabled")
        opsin_jar, opsin_java = Path(opsin_jar).resolve(), Path(opsin_java).resolve()
        if not (opsin_jar.is_file() and opsin_java.is_file() and os.access(opsin_java, os.X_OK)):
            raise ValueError("Local OPSIN needs an existing JAR and executable Java")
        opsin_command = (str(opsin_java), "-jar", str(opsin_jar), "-o", "smi")
    if figure_route not in FIGURE_ROUTES:
        raise ValueError(f"figure_route must be one of {', '.join(FIGURE_ROUTES)}")
    if si_spectrum_ocr and (figure_route == "hybrid" or not use_figure_roles or not skip_spectra):
        raise ValueError("SI spectrum OCR requires targeted extraction with figure roles and spectrum skipping enabled")
    if si_crystallography_tables and (figure_route == "hybrid" or not use_figure_roles or not skip_spectra):
        raise ValueError("SI crystallography routing requires targeted extraction with figure roles and spectrum skipping enabled")
    if si_chromatography_tables and (figure_route == "hybrid" or not use_figure_roles or not skip_spectra):
        raise ValueError("SI chromatography routing requires targeted extraction with figure roles and spectrum skipping enabled")
    if rxnim_policy not in (None, "all", "selective"):
        raise ValueError("rxnim_policy must be 'all' or 'selective'")
    if rxnim_policy is not None and figure_route == "hybrid":
        raise ValueError("rxnim_policy requires a targeted crop route")
    if rxnim_native_only and (rxnim_policy is None or figure_route == "clairic"):
        raise ValueError("rxnim_native_only requires an explicit rxnim_policy on a non-Clairic targeted route")
    if native_rxnim_results is not None and not rxnim_native_only:
        raise ValueError("Native RxnIM results require rxnim_native_only")
    if rxnim_device is not None and (rxnim_device not in ("cpu", "cuda", "mps") or not rxnim_native_only):
        raise ValueError("rxnim_device must be cpu, cuda or mps and requires rxnim_native_only")
    if figure_route == "clairic" and rxnim_policy is None:
        rxnim_policy = "all"
    if clairic_crop_mode not in (None, "seed", "verify") or (clairic_crop_mode and figure_route == "hybrid"):
        raise ValueError("Clairic crop mode must be seed or verify on a targeted route")
    if clairic_crop_batch_size not in (4, 8, 16):
        raise ValueError("Clairic crop batch size must be 4, 8 or 16")
    if clairic_raster_scale not in (45, 60, 100):
        raise ValueError("Clairic raster scale must be 45, 60 or 100 percent")
    if clairic_localize_missing and clairic_crop_mode != "verify":
        raise ValueError("Localized Clairic rechecks require crop verification")
    if clairic_ee_verify and clairic_crop_mode != "verify":
        raise ValueError("Clairic ee verification requires crop verification")
    if clairic_local_port is not None and not 1 <= clairic_local_port <= 65535:
        raise ValueError("Clairic local port must be in 1–65535")
    if raster_image_scale not in (45, 60, 75, 100) or (raster_image_scale != 100 and figure_route == "hybrid"):
        raise ValueError("Hosted raster scale must be 45, 60, 75 or 100 percent on a targeted route")
    if raster_ocr_hints and figure_route == "hybrid":
        raise ValueError("Raster OCR hints require a targeted route")
    if raster_regions and raster_image_scale == 100:
        raise ValueError("Raster region views require a reduced overview scale")
    if native_table_yields not in (None, "verify", "bind", "bind-ee") or (
        native_table_yields in ("bind", "bind-ee") and figure_route == "hybrid"
    ):
        raise ValueError("Native table yield binding requires a targeted route")
    if native_ee_routing:
        if figure_route == "hybrid" or not use_figure_roles or not skip_spectra:
            raise ValueError("Native ee routing requires targeted extraction with figure roles and spectrum skipping")
        native_table_yields = native_table_yields or "verify"
    research = figure_route in _RESEARCH_ROUTES
    clairic_metrics, bind_yields = None, None
    clairic_transport = {"local_port": clairic_local_port} if clairic_local_port is not None else {}
    if figure_route == "clairic" or clairic_si_model:
        from functools import partial
        from pdf_clairic import ClairicClient, bind_clairic_yields

        clairic_client = ClairicClient(clairic_si_model or clairic_model, **clairic_transport)
        clairic_metrics = {"model": clairic_client.model, "configured": clairic_client.configured, "requests": 0,
                           "failed_requests": 0, "eligible_anchors": 0, "accepted_anchors": 0,
                           "fallback_anchors": 0, "recovery_anchors": 0, "input_tokens": 0, "requests_with_token_usage": 0}
        bind_yields = partial(bind_clairic_yields, client=clairic_client, metrics=clairic_metrics)
        text_model = text_model or "gpt-6.1-terra"
        si_text_fallback = True
    if clairic_crop_mode:
        from pdf_clairic import ClairicClient, crop_anchors, crop_ee_anchors, read_crop_yields, verify_crop_yields

        crop_reader = ClairicClient(clairic_crop_model, **clairic_transport)
    if research:
        model_name = model_name or "gpt-6.2-sol"
        table_bindings = si_procedure_quantities = si_text_fallback = scan_page_fallback = True
    if implicit_si_workers < 1:
        raise ValueError("implicit_si_workers must be positive")
    if implicit_si_batch_size not in (8, 16):
        raise ValueError("implicit_si_batch_size must be 8 or 16")
    review_labels = None
    clef_reports = []
    if clef_si_review:
        if not implicit_si_yields:
            raise ValueError("Clef SI review requires implicit SI yields")
        from pdf_clef import ClefClient, review_implicit_labels

        clef_reader = ClefClient(clef_si_review)

        def review_labels(doc, anchors, rows):
            clef_reports.append(review_implicit_labels(doc, anchors, rows, clef_reader))

    si_text_fallback = si_text_fallback or implicit_si_yields
    targeted = figure_route != "hybrid"
    if reviewed_si_drawings is not None and not (targeted and use_figure_roles and opsin_command):
        raise ValueError("Reviewed SI drawings require targeted extraction, figure roles and local OPSIN")
    if localized_structure_review and not targeted:
        raise ValueError("Localized structure review requires a targeted crop route")
    if localized_structure_model and not localized_structure_review:
        raise ValueError("A localized structure model requires localized structure review")
    if localized_structure_review_all_products and not localized_structure_review:
        raise ValueError("Reviewing all products requires localized structure review")
    if localized_structure_full_figure_fallback and not localized_structure_review:
        raise ValueError("Full figure fallback requires localized structure review")
    if localized_structure_full_figure_compare and not localized_structure_review:
        raise ValueError("Full figure comparison requires localized structure review")
    if localized_structure_biaryl_risk and not localized_structure_review:
        raise ValueError("Biaryl risk selection requires localized structure review")
    if localized_structure_biaryl_external_only and not localized_structure_biaryl_risk:
        raise ValueError("External-only biaryl selection requires biaryl risk selection")
    if targeted_cache_dir is not None and not targeted:
        raise ValueError("targeted_cache_dir requires a targeted crop route")
    if adaptive_figure_reasoning and not targeted:
        raise ValueError("adaptive_figure_reasoning requires a targeted Sol figure route")
    if propose_missing_product_graphs and not targeted:
        raise ValueError("propose_missing_product_graphs requires a targeted figure route")
    if dense_figure_output and not targeted:
        raise ValueError("dense_figure_output requires a targeted Sol figure route")
    if table_graph_review_model and not targeted:
        raise ValueError("table_graph_review_model requires a targeted figure route")
    if compact_table_review_model and not targeted:
        raise ValueError("compact_table_review_model requires a targeted figure route")
    if compact_table_review_figures and not compact_table_review_model:
        raise ValueError("Compact table review figures require a review model")
    if native_product_review_model and (not targeted or not rxnim_native_only):
        raise ValueError("native_product_review_model requires targeted extraction and native RxnIM mode")
    if scaffold_legend_model and not targeted:
        raise ValueError("scaffold_legend_model requires a targeted figure route")
    compact_scope_specs = None
    if compact_scope_spec is not None:
        if not targeted:
            raise ValueError("Compact scope reading requires targeted extraction")
        from pdf_compact_scope import load_scope_specs

        compact_scope_specs = load_scope_specs(compact_scope_spec)
    optimization_specs = {}
    if compact_optimization_spec is not None:
        if not targeted:
            raise ValueError("Compact optimization requires targeted extraction")
        from pdf_compact_optimization import load_optimization_specs, verify_optimization_sources

        optimization_specs = load_optimization_specs(compact_optimization_spec)
        if optimization_specs.keys() & (compact_scope_specs or {}).keys():
            raise ValueError("A crop cannot use both compact extraction formats")
    contracted_crops = optimization_specs.keys() | (compact_scope_specs or {}).keys()
    cascade = research or figure_route == "cascade"
    if figure_workers is None:
        figure_workers = 4 if cascade else 1
    if text_workers is None:
        text_workers = 4 if research else 1
    if not isinstance(figure_workers, int) or figure_workers < 1 or (not targeted and figure_workers != 1):
        raise ValueError("figure_workers must be positive and the hybrid route requires one worker")
    if not isinstance(text_workers, int) or text_workers < 1:
        raise ValueError("text_workers must be positive")
    if table_bindings and not targeted:
        raise ValueError("table_bindings requires a targeted crop route")
    if scan_page_fallback and not targeted:
        raise ValueError("scan_page_fallback requires a targeted crop route")
    layout_settings = _layout_settings(
        figure_route, dpi=dpi, large_detector=large_detector, render_batch_pages=render_batch_pages,
        screen_si_spectra=screen_si_spectra, link_caption_labels=link_caption_labels,
        extract_si_yield_evidence=extract_si_yield_evidence, use_figure_roles=use_figure_roles, skip_spectra=skip_spectra,
        si_procedure_quantities=si_procedure_quantities,
        scan_page_fallback=scan_page_fallback,
    )
    screen_si_spectra = layout_settings["screen_si_spectra"]
    link_caption_labels = layout_settings["link_caption_labels"]
    extract_si_yield_evidence = (layout_settings["extract_si_yield_evidence"] or si_text_fallback
                                 or scan_characterization_ocr)
    out_dir = os.path.abspath(out_dir or os.path.splitext(pdf_path)[0] + "_chemeagle")
    os.makedirs(out_dir, exist_ok=True)
    files = _pdf_files(pdf_path, si_paths or [])
    layout_bundle = Path(layout_bundle).resolve() if layout_bundle is not None else None
    chemeagle_kwargs = dict(model_name=image_agent_model or model_name, base_url=base_url, api_key=api_key,
                            use_plan_observer=use_plan_observer, use_action_observer=use_action_observer,
                            use_network=use_network, use_confidence=use_confidence,
                            confidence_llm=confidence_llm, confidence_checker=confidence_checker)
    t0 = time.time()
    notes = []
    with _in_repo(), contextlib.ExitStack() as tasks:
        import llm_client as llm
        if use_network is not None:
            from chemietoolkit.helper import set_network_enabled
            set_network_enabled(use_network)
        if targeted:
            from pdf_targeted import targeted_crop_results
            figure_model = llm.resolve_model(model_name)
            if table_graph_review_model:
                table_graph_review_model = llm.resolve_model(table_graph_review_model)
            if native_product_review_model:
                native_product_review_model = llm.resolve_model(native_product_review_model)
            if scaffold_legend_model:
                scaffold_legend_model = llm.resolve_model(scaffold_legend_model)
            if adaptive_figure_reasoning and figure_model != "gpt-6.2-sol":
                raise ValueError("adaptive_figure_reasoning requires gpt-6.2-sol")
            if dense_figure_output and figure_model not in ("gpt-6.1-sol", "gpt-6.2-sol"):
                raise ValueError("dense_figure_output requires gpt-6.1-sol or gpt-6.2-sol")
            figure_client = llm.get_client(api_key=api_key, base_url=base_url)
            figure_options = llm.model_kwargs(figure_model, max_tokens=14000)
        print("[pdf] reading %d file(s): pages, text layer, figure boxes" % len(files), flush=True)
        refreshed_native_si = False
        with pdf_stage("parse_document"):
            if layout_bundle is None:
                doc = parse_document(files, out_dir, **layout_settings)
            else:
                from pdf_layout_bundle import load_layout_bundle
                screening_options = {"allow_screened": True} if accept_screened_layout else {}
                doc = load_layout_bundle(layout_bundle, files, layout_settings, **screening_options)
                if recover_si_spectrum_drawings:
                    from pdf_spectrum_review import require_screened_drawing_crops

                    require_screened_drawing_crops(doc)
                if extract_si_yield_evidence:
                    with pdf_stage("refresh_layout_si_yields"):
                        refreshed_native_si = _refresh_layout_si_yields(
                            doc, files[1:], extended_quantities=si_procedure_quantities,
                        )
            if link_caption_labels and (_recover_printed_table_captions(doc) or layout_bundle is not None):
                _link_document_figures(doc)
            if use_text_reactions:
                doc["peer_review_supplements"] = _peer_review_supplements(files)
                _recover_cropped_si_procedures(doc)
        screened_spectra = doc.get("layout_screened_spectra", {})
        if screened_spectra:
            procedure_figures = {paragraph.get("source_figure_id") for paragraph in doc["paragraphs"]}
            if (not si_spectrum_ocr or not targeted or screened_spectra.keys() & (contracted_crops | procedure_figures)
                    or any((reviewed_si_drawings, reviewed_crystals, localized_structure_review,
                            si_crystallography_tables, si_chromatography_tables, native_ee_routing, native_rxnim_results))):
                raise ValueError("Screened layout conflicts with crop processing options")
        reviewed_text = ()
        if reviewed_text_reactions is not None:
            from pdf_reviewed_text import load_reviewed_text

            with pdf_stage("load_reviewed_text"):
                reviewed_text = load_reviewed_text(reviewed_text_reactions, doc["paragraphs"], dict(files),
                                                   norm_text, _label_in)
        if optimization_specs:
            with pdf_stage("validate_compact_optimization"):
                verify_optimization_sources(optimization_specs, doc["figures"], dict(files))
        native_imports = {}
        if native_rxnim_results is not None:
            from pdf_native_rxnim_results import load_native_rxnim_results

            with pdf_stage("validate_native_rxnim_import"):
                native_imports = load_native_rxnim_results(native_rxnim_results, doc["figures"], dict(files))
        compact_si_headings = None
        named = None
        if compact_scope_specs:
            missing_scopes = compact_scope_specs.keys() - {fig["figure_id"] for fig in doc["figures"]}
            if missing_scopes:
                raise ValueError(f"Compact scope crops are absent from this layout: {', '.join(sorted(missing_scopes))}")
            if opsin_command is not None and files[1:]:
                from subprocess import SubprocessError

                from pdf_compact_scope import (with_localized_scope_references, with_native_graph_sources,
                                               with_native_scope_measurements, with_reviewed_scope_names)

                if any("source_scope" not in spec for spec in compact_scope_specs.values()):
                    try:
                        with pdf_stage("compact_scope_native_graph_sources"):
                            compact_si_headings = list(_native_si_names(files[1:], include_following_line=True))
                            compact_scope_specs = with_native_graph_sources(compact_scope_specs, compact_si_headings,
                                                                           opsin_command)
                            compact_scope_specs = with_native_scope_measurements(compact_scope_specs, doc["figures"],
                                                                                 dict(files))
                            if any("local_stereo_review" in spec for spec in compact_scope_specs.values()):
                                from pdf_compact_stereo import with_compact_stereo_sources

                                compact_scope_specs = with_compact_stereo_sources(compact_scope_specs, compact_si_headings, dict(files))
                            if any("native_scope_grid" in spec for spec in compact_scope_specs.values()):
                                from pdf_scope_native_grid import with_native_grid_evidence

                                compact_scope_specs = with_native_grid_evidence(compact_scope_specs, doc["figures"], dict(files))
                    except (OSError, ValueError, SubprocessError) as exc:
                        notes.append(f"Compact scope native graph evidence unavailable: {type(exc).__name__}")
                if use_label_registry and use_text_names and any(
                        {"source_scope", "localized_graph_review"} & spec.keys() for spec in compact_scope_specs.values()):
                    with pdf_stage("named_compounds"):
                        named = named_compounds(doc, out_dir, opsin_command=opsin_command, supplements=files[1:])
                    try:
                        with pdf_stage("compact_scope_named_sources"):
                            compact_scope_specs = with_reviewed_scope_names(compact_scope_specs, named, dict(files))
                            compact_scope_specs = with_localized_scope_references(compact_scope_specs, named, dict(files))
                    except OSError as exc:
                        notes.append(f"Reviewed compact scope source unavailable: {type(exc).__name__}")
        if native_table_yields:
            from pdf_native_table import native_table_cells

            try:
                with pdf_stage("native_table_geometry"):
                    native_table_cells(files, doc["figures"], attach_footnotes=native_table_yields in ("bind", "bind-ee"))
            except (OSError, ValueError) as exc:
                notes.append(f"Native table evidence unavailable: {type(exc).__name__}")
        print("[pdf] %d figures, %d paragraphs" % (len(doc["figures"]), len(doc["paragraphs"])), flush=True)

        reviewed_records = {}
        if reviewed_si_drawings is not None:
            from pdf_si_structure_route import reviewed_si_structure_records

            with pdf_stage("reviewed_si_drawings"):
                reviewed_records = reviewed_si_structure_records(reviewed_si_drawings, doc["figures"], files[1:], opsin_command)
            if compact_scope_specs and reviewed_records.keys() & compact_scope_specs.keys():
                raise ValueError("A reviewed SI drawing cannot also be a compact substrate scope")
            if reviewed_records.keys() & optimization_specs.keys():
                raise ValueError("A reviewed SI drawing cannot also be a compact optimization")

        client = tm = mk = None
        if use_figure_roles or use_text_context or use_text_reactions or si_text_fallback:
            tm = text_model or llm.resolve_model(model_name)
            client = llm.get_client(api_key=llm.resolve_key(api_key), base_url=llm.resolve_base_url(base_url))
            mk = llm.model_kwargs(tm)
        si_future = None
        si_checkpoint_stats = None
        if si_text_fallback:
            args = (files[1:], doc.setdefault("reported_si_yields", []), client, tm, mk, bind_yields,
                    implicit_si_yields, implicit_si_workers, implicit_si_batch_size)
            si_checkpoint = {}
            if text_checkpoint_dir is not None:
                si_checkpoint_stats = {}
                si_checkpoint = {"checkpoint_dir": Path(text_checkpoint_dir) / "supplement",
                                 "checkpoint_stats": si_checkpoint_stats}
            if review_labels is not None:
                si_checkpoint["review_labels"] = review_labels
            if (parallel_si_text or bind_yields is not None) and files[1:]:
                from concurrent.futures import ThreadPoolExecutor
                from contextvars import copy_context

                executor = tasks.enter_context(ThreadPoolExecutor(max_workers=1))
                si_future = executor.submit(copy_context().run, _collect_document_si_yields, *args, **si_checkpoint)
            else:
                notes += _collect_document_si_yields(*args, **si_checkpoint)
        crystal_tables = {}
        chromatography_tables = {}
        spectrum_checkpoints = []
        if si_crystallography_tables:
            from pdf_crystallography import crystallography_tables

            crystal_tables = crystallography_tables([fig for fig in doc["figures"] if not _has_table_outcomes(fig)])
        if si_chromatography_tables:
            from pdf_chromatography import chromatography_tables as read_chromatography_tables

            chromatography_tables = read_chromatography_tables(
                [fig for fig in doc["figures"] if not _has_table_outcomes(fig)])
        if use_figure_roles and targeted:
            ee_covers = {crop_id: figure["native_ee_time_series"]["caption"]
                         for figure in doc["figures"] if native_ee_routing and "native_ee_time_series" in figure
                         for crop_id in figure["native_ee_time_series"]["fully_read_crops"]}
            for fig in doc["figures"]:
                if caption := ee_covers.get(fig["figure_id"]):
                    fig["role"] = {"role": "spectra_or_data", "reactions_are": "none", "verified": True,
                                   "by": "native SI ee time series", "evidence": {"quote": caption}}
                elif evidence := crystal_tables.get(fig["figure_id"]):
                    quote = evidence["nearby_caption"] or evidence["native_text"][:120]
                    fig["role"] = {"role": "spectra_or_data", "reactions_are": "none", "verified": True,
                                   "by": "SI crystallography", "evidence": {"quote": quote}}
                elif evidence := chromatography_tables.get(fig["figure_id"]):
                    fig["role"] = {"role": "spectra_or_data", "reactions_are": "none", "verified": True,
                                   "by": "native SI chromatography", "evidence": {"quote": evidence["native_text"][:120]}}
                elif heading := fig.get("nmr_spectrum_heading"):
                    fig["role"] = {"role": "spectra_or_data", "reactions_are": "none", "verified": True,
                                   "by": "SI spectrum heading", "evidence": {"quote": heading}}
                elif (axis := fig.get("nmr_plot_axis")) and fig.get("kind") not in ("Scheme", "Table"):
                    fig["role"] = {"role": "spectra_or_data", "reactions_are": "none", "verified": True,
                                   "by": "SI spectrum axis", "evidence": {"quote": axis}}
                else:
                    fig["role"] = _role_by_rule(fig) or {"role": "other", "verified": False}
            if si_spectrum_ocr:
                from concurrent.futures import ThreadPoolExecutor
                from functools import partial
                from pdf_scan_ocr import cached_spectrum_observation, spectrum_checkpoint_scope

                candidates = [fig for fig in doc["figures"] if not skip_extraction(fig)
                              and fig["figure_id"] not in screened_spectra]
                for fig in doc["figures"]:
                    if (record := screened_spectra.get(fig["figure_id"])) and not skip_extraction(fig):
                        fig["role"] = {"role": "spectra_or_data", "reactions_are": "none", "verified": False,
                                       "by": "SI spectrum OCR", "evidence": record["evidence"]}
                        if not skip_extraction(fig):
                            raise ValueError(f"Screened layout withheld a required crop: {fig['figure_id']}")
                with pdf_stage("si_spectrum_ocr"), ThreadPoolExecutor(max_workers=4) as pool:
                    scope = spectrum_checkpoint_scope() if targeted_cache_dir is not None and candidates else None
                    read_axis = partial(cached_spectrum_observation, directory=targeted_cache_dir, scope=scope)
                    signals = pool.map(read_axis, candidates)
                    for fig, (axis, checkpoint) in zip(candidates, signals, strict=True):
                        if checkpoint != "ineligible":
                            spectrum_checkpoints.append(checkpoint)
                        if axis:
                            fig["role"] = {"role": "spectra_or_data", "reactions_are": "none", "verified": False,
                                           "by": "SI spectrum OCR", "evidence": axis}
        elif use_figure_roles:
            with pdf_stage("figure_roles"):
                notes += classify_figures(doc, client, tm, mk)
            print("[pdf] figure roles: %s" % dict(_count(f["role"]["role"] for f in doc["figures"])), flush=True)

        records = {}
        native_reader = None
        native_reader_scope = None
        native_cache = targeted_cache_dir if (rxnim_native_only or scaffold_legend_model) and use_network is False else None
        from threading import Lock

        native_lock = Lock()

        def predict_native(image, scope=None):
            nonlocal native_reader, native_reader_scope
            with native_lock:
                if native_reader is None or native_reader_scope != scope:
                    weights = {"molnextr_path": str(scope[0])} if scope is not None else {}
                    native_reader = _native_rxnim_reader(rxnim_device, **weights)
                    native_reader_scope = scope
                raw = native_reader.predict_image_file(image, molnextr=True, ocr=True)
                return json.loads(json.dumps(raw, default=lambda value: value.tolist()))

        scaffold_legend_review = None
        if scaffold_legend_model:
            from pdf_rxnim_checkpoint import cached_native_templates, native_checkpoint_scope
            from pdf_scaffold_legend import review_scaffold_scope

            pdf_sources = dict(files)
            legend_cache = Path(targeted_cache_dir) / "responses" if targeted_cache_dir is not None else None

            def scaffold_native(image):
                with pdf_stage("extract_native_scaffold"):
                    if native_cache is None:
                        return predict_native(image)
                    templates, _ = cached_native_templates(native_cache, image, lambda: native_checkpoint_scope(rxnim_device),
                                                           lambda scope: predict_native(image, scope))
                    return templates

            def scaffold_legend_review(figure, result):
                return review_scaffold_scope(figure, result, pdf_sources[figure["doc"]], scaffold_native,
                                             figure_client, scaffold_legend_model, legend_cache,
                                             native_result=native_imports.get(figure["figure_id"]))

        crop_results = contextlib.nullcontext()
        peer_review_tags = set(doc.get("peer_review_supplements", ()))

        def peer_review_figure(fig):
            return fig["doc"] in peer_review_tags and fig["figure_id"] not in contracted_crops

        if targeted:
            def crop_sources(fig):
                sources = list(figure_texts(fig, doc))
                if fig.get("raster_region_view"):
                    sources.append(("view_layout", "The current page image shows a small overview followed by enlarged "
                                    "unmodified procedure regions from the same page. Read the regions once and "
                                    "preserve each measured procedure variant."))
                if raster_ocr_hints and fig.get("detector_label") == "raster_page":
                    from pdf_scan_ocr import yield_excerpts

                    with pdf_stage("raster_ocr"):
                        snippets = yield_excerpts(fig.get("original_raster_image") or fig["image"],
                                                  ocr_text=fig.get("raster_ocr_text"))
                    if snippets:
                        sources.append(("local_ocr", "Unverified OCR of the current page. Verify printed product labels "
                                        "and exact outcomes against the page image and keep individually reported "
                                        "procedure variants.\n" + snippets))
                if clairic_crop_mode != "seed":
                    return sources
                anchors = crop_anchors(fig)
                if anchors and crop_reader.configured:
                    report = read_crop_yields(crop_reader, fig, anchors, batch_size=clairic_crop_batch_size)
                    fig["clairic_crop"] = report
                    hints = [f'{item["label"]}: {item["value"]:g}%' for item in report["fields"]
                             if item["status"] == "read"]
                    if hints:
                        sources.append(("ocr_hints", "Unverified candidate values. Check each against the image "
                                        "and cite the printed image rather than these hints. " + ", ".join(hints)))
                return sources

            def screen_figure(fig):
                return peer_review_figure(fig) or (
                    fig["figure_id"] not in contracted_crops and use_figure_roles and skip_spectra
                    and skip_extraction(fig)
                )

            eligible = (fig for fig in doc["figures"] if fig["figure_id"] not in reviewed_records and not screen_figure(fig))
            if raster_image_scale != 100:
                from tempfile import TemporaryDirectory

                reduced = tasks.enter_context(TemporaryDirectory(prefix="chemeagle-raster-"))
                eligible = _hosted_crop_views(eligible, raster_image_scale, reduced, regions=raster_regions,
                                              ocr_hints=raster_ocr_hints)
            cache_options = {"cache_dir": targeted_cache_dir} if targeted_cache_dir is not None else {}
            if native_table_yields in ("bind", "bind-ee"):
                cache_options["native_tables"] = True
            if native_table_yields == "bind-ee":
                cache_options["native_paired_tables"] = True
            if optimization_specs:
                cache_options["compact_optimization_specs"] = optimization_specs
            crop_results = targeted_crop_results(eligible, crop_sources,
                                                 figure_client, figure_model, figure_options, figure_workers,
                                                 repair=cascade, table_bindings=table_bindings,
                                                 adaptive_reasoning=adaptive_figure_reasoning,
                                                 propose_missing_products=propose_missing_product_graphs,
                                                 dense_figure_output=dense_figure_output,
                                                 table_graph_review_model=table_graph_review_model,
                                                 scaffold_legend_review=scaffold_legend_review,
                                                 compact_scope_specs=compact_scope_specs, **cache_options)
        with crop_results as results:
            for i, fig in enumerate(doc["figures"], start=1):
                label = "%s (%s, %s)" % (fig["figure_id"], fig.get("name") or "unnamed", (fig.get("role") or {}).get("role", "-"))
                if reviewed := reviewed_records.get(fig["figure_id"]):
                    fig["role"] = {"role": "compound_structures", "reactions_are": "none", "verified": True,
                                   "by": "reviewed local SI drawing"}
                    records[fig["figure_id"]] = reviewed
                    print("[pdf] figure %d/%d %s: reviewed local SI drawing" % (i, len(doc["figures"]), fig["figure_id"]), flush=True)
                    continue
                if targeted and peer_review_figure(fig):
                    records[fig["figure_id"]] = {"figure_id": fig["figure_id"], "status": "skipped",
                                                 "reason": "labelled peer-review supplement",
                                                 "output": {"reactions": []}}
                    continue
                if (fig["figure_id"] not in contracted_crops and use_figure_roles and skip_spectra
                        and skip_extraction(fig)):
                    records[fig["figure_id"]] = {"figure_id": fig["figure_id"], "status": "skipped",
                                                 "reason": "spectra or data, no reaction", "output": {"reactions": []},
                                                 "vision_labels": harvest_drawn_labels(fig, out_dir)
                                                 if use_label_registry and not targeted else {}}
                    print("[pdf] figure %d/%d %s: skipped" % (i, len(doc["figures"]), label), flush=True)
                    continue
                print("[pdf] figure %d/%d %s" % (i, len(doc["figures"]), label), flush=True)
                if targeted:
                    pdf_record = next(results) if rxnim_policy == "selective" else None
                    if not rxnim_policy or not _needs_rxnim(fig, pdf_record or {}, rxnim_policy):
                        rec = pdf_record if pdf_record is not None else next(results)
                    elif rxnim_native_only:
                        pdf_record = pdf_record if pdf_record is not None else next(results)
                        checkpoint = None
                        if fig["figure_id"] in native_imports:
                            image_result = native_imports[fig["figure_id"]]
                        else:
                            with pdf_stage("extract_native_rxnim"):
                                try:
                                    image = fig["image"]
                                    if native_cache is None:
                                        templates = predict_native(image)
                                    else:
                                        from pdf_rxnim_checkpoint import cached_native_templates, native_checkpoint_scope

                                        templates, checkpoint = cached_native_templates(
                                            native_cache, image, lambda: native_checkpoint_scope(rxnim_device),
                                            lambda scope: predict_native(image, scope),
                                        )
                                    image_result = {"status": "ok", "native_templates": templates}
                                except Exception as exc:
                                    image_result = {"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:400]}"}
                        rec = {**pdf_record, "pdf_image_review": image_result,
                               "image_extractor": "rxnim_native_review" if image_result.get("native_templates") else "pdf_fallback"}
                        if checkpoint is not None:
                            rec["native_rxnim_checkpoint"] = checkpoint
                    else:
                        try:
                            with pdf_figure(fig), pdf_stage("extract_chemeagle_image"):
                                image_result = run_figure(fig, os.path.join(out_dir, "scheme-images"),
                                                          {**chemeagle_kwargs, "include_rxnim_prediction": True},
                                                          resume=resume)
                        except Exception as exc:
                            image_result = {"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:400]}"}
                        pdf_record = pdf_record if pdf_record is not None else next(results)
                        if figure_route == "clairic":
                            rec = _merge_pdf_image_record(image_result, pdf_record)
                        else:
                            predicted = bool(image_result.get("rxnim_image_agents"))
                            rec = {**pdf_record, "image_extractor": "rxnim_review" if predicted else "pdf_fallback",
                                   "pdf_image_review": {
                                       "status": image_result.get("status"),
                                       "error": image_result.get("error"),
                                       "rxnim_image_agents": image_result.get("rxnim_image_agents") or [],
                                       "native_rows": _reactions(image_result.get("output")) if predicted else [],
                                   }}
                        for metric in ("figure_reasoning", "table_graph_review", "scaffold_legend_review",
                                       "targeted_cache", "targeted_response_cache",
                                       "native_table_binding", "figure_output_budget"):
                            if metric in pdf_record:
                                rec[metric] = pdf_record[metric]
                    records[fig["figure_id"]] = rec
                    role = rec.get("targeted_role")
                    if use_figure_roles and role in FIGURE_ROLES and not fig["role"].get("verified"):
                        fig["role"] = {"role": role, "verified": False, "by": "targeted crop"}
                else:
                    with pdf_figure(fig), pdf_stage("extract_figure"):
                        records[fig["figure_id"]] = run_figure(fig, out_dir, chemeagle_kwargs, resume=resume)
                rec = records[fig["figure_id"]]
                if rec.get("status") != "ok" and use_label_registry and not targeted:
                    # the extraction failed; the compounds the figure draws still reach the label table
                    rec["vision_labels"] = harvest_drawn_labels(fig, out_dir)
                print("[pdf]   %s, %d reactions, %ss%s" % (rec["status"], len(_reactions(rec.get("output"))), rec.get("seconds"),
                                                     ": " + str(rec.get("error"))[:120] if rec.get("status") != "ok" else ""), flush=True)

        crop_audit, ee_crop_audit = [], []
        if clairic_crop_mode == "verify" and crop_reader.configured:
            from concurrent.futures import ThreadPoolExecutor
            from contextvars import copy_context

            crops = [(fig, anchors) for fig in doc["figures"]
                     if (anchors := crop_anchors(fig, _reactions(records[fig["figure_id"]].get("output"))))]
            ee_crops = ([(fig, anchors) for fig in doc["figures"]
                         if (anchors := crop_ee_anchors(fig, _reactions(records[fig["figure_id"]].get("output"))))]
                        if clairic_ee_verify else [])
            if crops or ee_crops:
                verifier = tasks.enter_context(ThreadPoolExecutor(max_workers=min(figure_workers, 2)))
                verify_options = {"batch_size": clairic_crop_batch_size, "raster_scale": clairic_raster_scale}
                if clairic_localize_missing:
                    verify_options["localize_missing"] = True
                crop_audit = [(fig, verifier.submit(copy_context().run, verify_crop_yields, crop_reader, dict(fig), anchors,
                                                    **verify_options)) for fig, anchors in crops]
                ee_crop_audit = [(fig, verifier.submit(copy_context().run, read_crop_yields, crop_reader,
                                                       dict(fig), anchors, batch_size=clairic_crop_batch_size,
                                                       measurement="ee")) for fig, anchors in ee_crops]

        records = copy.deepcopy(records)   # the cached per-figure results stay as main.ChemEagle returned them
        # A detector crop can contain more than one printed table. An otherwise
        # successful figure read may silently omit one of them, so keep focused
        # rereads as source-linked review candidates instead of merging guesses.
        if targeted:
            from pdf_multitable_recovery import recover_missing_tables
            from pdf_targeted import run_targeted_figure

            def read_missing_table(fig, focused, section):
                with pdf_figure(fig), pdf_stage("multi_table_reread"):
                    return run_targeted_figure(focused, [("caption", section["quote"])],
                                               figure_client, figure_model, figure_options)

            recover_missing_tables(doc["figures"], records, files, out_dir, read_missing_table, _reactions)
        if native_table_yields == "bind-ee":
            from pdf_native_table import annotate_numbered_nmr_yields, annotate_printed_isomer_grid_entries

            for fig in doc["figures"]:
                rec = records[fig["figure_id"]]
                if annotate_numbered_nmr_yields(rec, fig.get("native_numbered_nmr_yields")):
                    rec["native_table_binding"] = "printed_nmr_columns"
                if annotate_printed_isomer_grid_entries(rec, fig.get("native_isomer_grid_entries")):
                    rec["native_table_binding"] = "printed_isomer_grid_entries"
        compact_ee = []
        if compact_scope_specs is not None:
            compact_figs = [fig for fig in doc["figures"]
                            if records[fig["figure_id"]].get("compact_scope") == "accepted"
                            and not records[fig["figure_id"]].get("native_scope_grid")]
            if compact_figs and files[1:]:
                from pdf_scope_ee import reconcile_scope_ee

                with pdf_stage("compact_scope_ee_check"):
                    if compact_si_headings is None:
                        compact_si_headings = list(_native_si_names(files[1:], include_following_line=True))
                    headings = [(label, evidence) for label, _, evidence in compact_si_headings]
                    compact_ee = [reconcile_scope_ee(fig, _reactions(records[fig["figure_id"]].get("output")), headings)
                                  for fig in compact_figs]
        if named is None:
            with pdf_stage("named_compounds"):
                named = (named_compounds(doc, out_dir, opsin_command=opsin_command, supplements=files[1:])
                         if use_label_registry and use_text_names else {})
        for fig in doc["figures"]:
            if count := normalize_scope_superscript_footnotes(fig, records[fig["figure_id"]], named):
                records[fig["figure_id"]]["superscript_label_footnotes"] = count
        known = {lab for p in doc["paragraphs"] for lab in p.get("labels") or []} | set(named)
        for rec in records.values():
            known |= {norm_label(lab) for lab in (rec.get("label_structures") or {})}
            for rx in _reactions(rec.get("output")):
                for side in ("reactants", "products", "conditions"):
                    known |= {norm_label(m.get("label")) for m in rx.get(side) or [] if isinstance(m, dict)}
        known.discard(None)
        registry = build_label_registry(doc["figures"], records, named, known) if use_label_registry else {}
        label_stats = {"filled": 0, "replaced_template": 0, "replaced_built": 0,
                       "stereo_from_name": 0, "conflicts": 0, "conditions": 0}
        if use_label_registry:
            for fig in doc["figures"]:
                for k, v in resolve_labels(fig, records[fig["figure_id"]], registry).items():
                    label_stats[k] += v

        text_reports = {}
        if use_text_context and (not targeted or figure_route == "clairic"):
            for fig in doc["figures"]:
                rec = records[fig["figure_id"]]
                rows = _reactions(rec.get("output"))
                if rec.get("status") != "ok" or not rows:
                    continue
                if targeted and not any(row.get("extraction_source") == "chemeagle_rxnim"
                                        and not row.get("pdf_crop_evidence") for row in rows):
                    continue
                try:
                    with pdf_figure(fig), pdf_stage("text_context"):
                        text_reports[fig["figure_id"]] = add_text_context(fig, doc, rec, client, tm, mk,
                                                                          compact_prompt=compact_context_prompt)
                except Exception as exc:
                    text_reports[fig["figure_id"]] = {"error": "%s: %s" % (type(exc).__name__, str(exc)[:300])}
                    print("[pdf] WARNING text context of %s failed: %r" % (fig["figure_id"], exc), flush=True)

        # ---- figure reactions, with their figure's role
        from pdf_structure_review import is_si_structure_observation
        from pdf_label_conflicts import annotate_figure_label_conflicts

        reactions = []
        structure_observations = []
        scan_characterization_observations = []
        for fig in doc["figures"]:
            rec = records[fig["figure_id"]]
            out = rec.get("output") if isinstance(rec.get("output"), dict) else {}
            rxns = _reactions(out)
            if label_conflicts := annotate_figure_label_conflicts(fig, rxns):
                fig["label_source_review_count"] = label_conflicts
            scan_image = Path(fig["image"])
            scan_texts = None
            if (scan_characterization_ocr and str(fig.get("doc") or "").startswith("si")
                    and fig.get("detector_label") == "raster_page"
                    and any(not row.get("reactants") and len(row.get("products") or ()) == 1
                            and any(item.get("role") == "yield" for item in row.get("additional_info") or ())
                            for row in rxns)):
                from pdf_scan_characterization import ocr_characterization_text

                with pdf_stage("scan_characterization_ocr"):
                    scan_texts = ocr_characterization_text(scan_image)
            fig.update(status=rec.get("status"), error=rec.get("error") or rec.get("reason"), agents=rec.get("agents"),
                       n_reactions=len(rxns), confidence_summary=out.get("confidence_summary"),
                       image=os.path.relpath(fig["image"], out_dir))
            if header_image := fig.get("native_yield_header_image"):
                fig["native_yield_header_image"] = os.path.relpath(header_image, out_dir)
            for key in ("image_extractor", "rxnim_image_agents", "original_image_status",
                        "label_structure_error", "pdf_image_review", "figure_reasoning", "table_graph_review",
                        "scaffold_legend_review", "native_table_binding", "superscript_label_footnotes",
                        "targeted_response_cache", "reviewed_si_drawing", "figure_output_budget", "native_rxnim_checkpoint",
                        "compact_scope", "compact_scope_reason", "native_scope_grid",
                        "compact_optimization", "compact_optimization_input", "compact_optimization_reason",
                        "focused_product_review"):
                if key in rec:
                    fig[key] = rec[key]
            # Retain source-pinned evidence even when a crop is not routed to
            # reaction extraction. It remains a review candidate.
            if (native := native_imports.get(fig["figure_id"])) and "native_producer" not in (fig.get("pdf_image_review") or {}):
                fig["native_rxnim_source_review"] = native
            rep = text_reports.get(fig["figure_id"])
            if rep is not None:
                fig["text_context"] = {k: rep.get(k) for k in ("sources", "distinct_added", "added", "dropped", "model", "error") if k in rep}
            else:
                fig["text_context"] = {"sources": [s for s, _ in text_sources(fig, doc, rec)]}
            role = fig.get("role") or {}
            for k, rx in enumerate(rxns):
                entry = dict(rx)
                entry["doc_reaction_id"] = "%s:%s" % (fig["figure_id"], rx.get("reaction_id", k))
                entry["figure_id"], entry["figure"], entry["doc"], entry["page"] = fig["figure_id"], fig.get("name"), fig["doc"], fig["page"]
                if role:
                    entry["figure_role"] = role.get("role")
                    if role.get("reactions_are") == "proposed" or role.get("role") == "mechanism":
                        entry["proposed_step"] = True
                if scan_texts:
                    from pdf_scan_characterization import scan_characterization

                    observation = scan_characterization(entry, fig, scan_image, scan_texts)
                    if observation:
                        scan_characterization_observations.append(observation)
                        if not entry.get("conditions") and len(entry.get("additional_info") or ()) == 1:
                            fig["n_reactions"] -= 1
                            continue
                if is_si_structure_observation(entry):
                    structure_observations.append(entry)
                    fig["n_reactions"] -= 1
                else:
                    reactions.append(entry)

        # ---- reactions stated in the text
        text_report = None
        procedure_graph_report = {}
        if use_text_reactions or reviewed_text:
            try:
                with pdf_stage("text_reactions"):
                    new_rxns, text_report = extract_text_reactions(
                        doc, registry, named, reactions, client, tm, mk, out_dir, workers=text_workers,
                        checkpoint_dir=text_checkpoint_dir,
                        local_context="si-guarded" if local_narrative_context else False,
                        reviewed=reviewed_text, request_model=use_text_reactions,
                    )
                reactions += new_rxns
                print("[pdf] text reactions: %d new, %d mentions of figure reactions (%d calls)"
                      % (text_report["kept"], text_report["mentions"], text_report["calls"]), flush=True)
            except Exception as exc:
                text_report = {"error": "%s: %s" % (type(exc).__name__, str(exc)[:300])}
                print("[pdf] WARNING text reactions failed: %r" % exc, flush=True)
            else:
                if rxnim_native_only and any(p.get("source_figure_id") for p in doc["paragraphs"]):
                    from pdf_rxnim_checkpoint import cached_native_templates, native_checkpoint_scope
                    from pdf_si_procedure_graphs import attach_si_procedure_graphs

                    def read_procedure_graph(image):
                        scope = native_checkpoint_scope(rxnim_device)
                        if scope is None:
                            raise RuntimeError("Local RxnIM weights are unavailable")
                        if native_cache is None:
                            return predict_native(image, scope)
                        templates, _ = cached_native_templates(
                            native_cache, image, lambda: scope, lambda identity: predict_native(image, identity),
                        )
                        return templates

                    images = {fig["figure_id"]: os.path.join(out_dir, fig["image"]) for fig in doc["figures"]}
                    with pdf_stage("si_procedure_graphs"):
                        procedure_graph_report = attach_si_procedure_graphs(
                            new_rxns, doc, dict(files[1:]), images, read_procedure_graph,
                        )
        if si_future is not None:
            notes += si_future.result()
        for fig, readout in crop_audit:
            fig["clairic_crop"] = readout.result()
        for fig, readout in ee_crop_audit:
            fig["clairic_ee_crop"] = readout.result()

    # ---- assemble
    for lab, e in registry.items():
        e["mentioned_in"] = [p["id"] for p in doc["paragraphs"] if lab in (p.get("labels") or [])]
    compounds = sorted(registry.values(), key=lambda e: (len(e["label"]), e["label"]))
    from pdf_structure_review import annotate_qualified_structure_conflicts

    qualified_structure_conflicts = annotate_qualified_structure_conflicts(structure_observations, registry)
    summary = {"figures": len(doc["figures"]),
               "named_figures": sum(1 for f in doc["figures"] if f.get("name")),
               "figure_roles": dict(_count((f.get("role") or {}).get("role", "-") for f in doc["figures"])),
               "figures_skipped": [f["figure_id"] for f in doc["figures"] if f.get("status") == "skipped"],
               "figures_with_reactions": sum(1 for f in doc["figures"] if f.get("n_reactions")),
               "figure_errors": [f["figure_id"] for f in doc["figures"] if f.get("status") not in ("ok", "skipped")],
               "reactions": len(reactions),
               "structure_observations": len(structure_observations),
               "qualified_structure_conflicts": qualified_structure_conflicts,
               "reactions_from_figures": sum(1 for r in reactions if r.get("source") != "text"),
               "reactions_from_text": sum(1 for r in reactions if r.get("source") == "text"),
               "proposed_steps": sum(1 for r in reactions if r.get("proposed_step")),
               "general_procedures": sum(1 for r in reactions if r.get("general_procedure")),
               "paragraphs": len(doc["paragraphs"]),
               "labels": len(registry), "ambiguous_labels": sum(1 for e in registry.values() if e.get("ambiguous")),
               "named_compounds": len(named), "named_with_structure": sum(1 for e in named.values() if e.get("smiles")),
               "labels_from_names": sum(1 for e in registry.values() if e["origin"] == "named"),
               "labels_from_skipped_figures": sum(1 for e in registry.values() if e["origin"] == "vision"),
               "label_resolution": label_stats,
               "text_items_added": sum(r.get("distinct_added", 0) for r in text_reports.values()),
               "text_items_added_to_reactions": sum(r.get("added", 0) for r in text_reports.values()),
               "text_reactions": {k: (len(v) if k == "dropped" else v) for k, v in (text_report or {}).items()},
               "notes": notes,
               "seconds": round(time.time() - t0, 1)}
    if doc.get("peer_review_supplements"):
        summary["peer_review_supplements"] = doc["peer_review_supplements"]
    if procedure_graph_report:
        summary["si_procedure_graphs"] = procedure_graph_report
    if screened_spectra:
        summary["archived_screened_spectra"] = len(screened_spectra)
        summary["layout_crop_files_verified"] = doc["layout_crop_files_verified"]
    result = {"document": {"files": doc["files"], "model": model_name, "text_model": tm, "out_dir": out_dir,
                           "pipeline_name": PDF_PIPELINE_NAMES[figure_route],
                           "created": datetime.datetime.now().isoformat(timespec="seconds"),
                           "options": {"use_label_registry": use_label_registry, "use_text_names": use_text_names,
                                       "use_text_context": use_text_context, "use_figure_roles": use_figure_roles,
                                       "skip_spectra": skip_spectra, "use_text_reactions": use_text_reactions,
                                       "dpi": dpi, "large_detector": large_detector,
                                       "render_batch_pages": render_batch_pages,
                                       "compact_context_prompt": compact_context_prompt,
                           "local_narrative_context": local_narrative_context,
                                       "figure_route": figure_route, "figure_workers": figure_workers,
                                       "text_workers": text_workers,
                                       "table_bindings": table_bindings,
                                       "screen_si_spectra": screen_si_spectra,
                                       "link_caption_labels": link_caption_labels,
                                       "extract_si_yield_evidence": extract_si_yield_evidence,
                                       "si_procedure_quantities": si_procedure_quantities,
                                       "si_text_fallback": si_text_fallback,
                                       "scan_page_fallback": scan_page_fallback}},
              "figures": doc["figures"], "paragraphs": doc["paragraphs"], "compounds": compounds,
              "reactions": reactions, "summary": summary,
              "structure_observations": structure_observations,
              "text_reactions_dropped": (text_report or {}).get("dropped") or []}
    name_reviews = [{"label": label, "name": entry["name"], "source": entry["named_source"],
                     **entry["name_resolution_review"]}
                    for label, entry in named.items()
                    if entry.get("name_resolution_review") and entry.get("named_source")]
    if name_reviews:
        result["name_resolution_reviews"] = name_reviews
        summary["name_resolution_reviews"] = len(name_reviews)
    from pdf_narrative_scale import collect_scale_observations

    scale_observations = collect_scale_observations(doc["paragraphs"])
    if scale_observations:
        result["narrative_scale_observations"] = scale_observations
        summary["narrative_scale_observations"] = len(scale_observations)
    if recover_sparse_scanned_text:
        from pdf_sparse_scan import recover_sparse_scan_text

        with pdf_stage("sparse_scanned_page_ocr"):
            sparse_observations, sparse_report = recover_sparse_scan_text(doc)
        result["document"]["options"]["recover_sparse_scanned_text"] = True
        result["sparse_scanned_page_text"] = sparse_observations
        summary["sparse_scanned_page_text"] = sparse_report
    if extract_si_yield_evidence:
        from pdf_si_yields import link_si_products

        link_si_products(doc["reported_si_yields"], registry)
        if si_text_fallback:
            from pdf_si_text import corroborate_si_shorthand, reconcile_text_si_yields

            observations = corroborate_si_shorthand(doc["reported_si_yields"], reactions)
            doc["reported_si_yields"] = reconcile_text_si_yields(observations, reactions)
        if scan_characterization_observations:
            link_si_products(scan_characterization_observations, registry)
            existing = {(row.get("doc"), row.get("page"), row.get("entry"),
                         tuple((item.get("role"), item.get("text")) for item in row.get("additional_info") or ()))
                        for row in doc["reported_si_yields"]}
            for row in scan_characterization_observations:
                key = (row.get("doc"), row.get("page"), row.get("entry"),
                       tuple((item.get("role"), item.get("text")) for item in row.get("additional_info") or ()))
                if key not in existing:
                    doc["reported_si_yields"].append(row)
                    existing.add(key)
        if scan_characterization_ocr:
            summary["scan_characterization_observations"] = len(scan_characterization_observations)
            result["document"]["options"]["scan_characterization_ocr"] = True
        from pdf_si_experiment_links import link_article_experiments

        link_article_experiments(doc["reported_si_yields"], reactions)
        result["reported_si_yields"] = doc["reported_si_yields"]
    if refreshed_native_si:
        summary["native_si_layout_refreshed"] = True
    if opsin_command is not None:
        result["document"]["options"]["local_opsin_batch"] = True
    if parallel_si_text and si_text_fallback:
        result["document"]["options"]["parallel_si_text"] = True
    if implicit_si_yields:
        result["document"]["options"]["implicit_si_yields"] = True
        result["document"]["options"]["implicit_si_workers"] = implicit_si_workers
        result["document"]["options"]["implicit_si_batch_size"] = implicit_si_batch_size
        summary["implicit_si_bindings"] = _count(
            row["evidence"]["binding"] for row in doc.get("reported_si_yields", ())
            if (row.get("evidence") or {}).get("binding")
        )
    if si_checkpoint_stats is not None:
        summary["si_text_checkpoint"] = si_checkpoint_stats
    if clef_si_review:
        result["document"]["options"]["clef_si_review"] = clef_si_review
        result["clef_si_label_review"] = clef_reports
        summary["clef_si_review"] = {"model": clef_si_review, "configured": clef_reader.configured,
                                     "requests": sum(report["requests"] for report in clef_reports),
                                     "failed_requests": sum(report["failed_requests"] for report in clef_reports),
                                     "input_tokens": sum(report["input_tokens"] for report in clef_reports)}
    if targeted_cache_dir is not None:
        summary["targeted_crop_cache"] = _count(record["targeted_cache"] for record in records.values()
                                               if "targeted_cache" in record)
        response_cache = _count(record["targeted_response_cache"] for record in records.values()
                                if "targeted_response_cache" in record)
        if response_cache:
            summary["targeted_response_cache"] = response_cache
    if rxnim_policy:
        result["document"]["options"]["rxnim_policy"] = rxnim_policy
        summary["diagram_extractors"] = _count(fig["image_extractor"] for fig in doc["figures"]
                                               if "image_extractor" in fig)
    if rxnim_native_only:
        result["document"]["options"]["rxnim_native_only"] = True
        if native_rxnim_results is not None:
            summary["native_rxnim_imported"] = sum("native_producer" in fig.get("pdf_image_review", {})
                                                   for fig in doc["figures"])
            summary["native_rxnim_unrouted"] = sum("native_rxnim_source_review" in fig for fig in doc["figures"])
        if native_cache is not None:
            summary["native_rxnim_checkpoints"] = _count(rec["native_rxnim_checkpoint"] for rec in records.values()
                                                          if "native_rxnim_checkpoint" in rec)
    if rxnim_device is not None:
        result["document"]["options"]["rxnim_device"] = rxnim_device
    if recover_si_spectrum_drawings:
        from pdf_spectrum_review import (compare_registry_label_candidates, is_spectrum_drawing_eligible,
                                         link_registry_candidates, make_spectrum_toolkit,
                                         recover_spectrum_drawings, recover_unresolved_rotations)

        with pdf_stage("si_spectrum_drawings"):
            if bounded_si_drawings:
                if retry_si_drawing_rotations:
                    raise ValueError("Bounded SI drawing recovery does not yet support rotation retries")
                from pdf_bounded_spectrum import recover_bounded
                observations, unresolved, drawing_attempts = recover_bounded(
                    result["figures"], out_dir, detector_device=si_drawing_detector_device,
                    verify_labels=verify_si_drawing_labels, timeout_seconds=si_drawing_timeout)
                result["si_spectrum_drawing_unresolved"] = unresolved
                result["si_spectrum_drawing_attempts"] = drawing_attempts
            else:
                drawing_toolkit = (make_spectrum_toolkit(si_drawing_detector_device)
                                   if retry_si_drawing_rotations and any(map(is_spectrum_drawing_eligible, result["figures"]))
                                   else None)
                observations = recover_spectrum_drawings(result["figures"], out_dir,
                                                          detector_device=si_drawing_detector_device,
                                                          verify_labels=verify_si_drawing_labels, toolkit=drawing_toolkit)
            link_registry_candidates(observations, result["compounds"])
            compare_registry_label_candidates(observations, result["compounds"])
            if retry_si_drawing_rotations:
                observations.extend(recover_unresolved_rotations(
                    result["figures"], out_dir, observations, result["compounds"],
                    detector_device=si_drawing_detector_device, verify_labels=verify_si_drawing_labels,
                    toolkit=drawing_toolkit))
        result["document"]["options"]["recover_si_spectrum_drawings"] = True
        if bounded_si_drawings:
            result["document"]["options"]["bounded_si_drawings"] = True
            result["document"]["options"]["si_drawing_timeout"] = si_drawing_timeout
        result["document"]["options"]["si_spectrum_label_compare_version"] = 1
        if si_drawing_detector_device is not None:
            result["document"]["options"]["si_drawing_detector_device"] = si_drawing_detector_device
        if verify_si_drawing_labels:
            result["document"]["options"]["verify_si_drawing_labels"] = True
        if retry_si_drawing_rotations:
            result["document"]["options"]["retry_si_drawing_rotations"] = True
        result["si_spectrum_drawings"] = observations
        summary["si_spectrum_drawings"] = {
            "figures": len({row["figure_id"] for row in observations}),
            "readings": len(observations),
            "candidates": sum(len(row["candidates"]) for row in observations),
        }
        if bounded_si_drawings:
            summary["si_spectrum_drawings"]["unresolved"] = len(unresolved)
    if clairic_metrics is not None:
        summary["clairic"] = clairic_metrics
    if clairic_local_port is not None:
        result["document"]["options"]["clairic_local_port"] = clairic_local_port
    if clairic_crop_mode:
        result["document"]["options"]["clairic_crop_mode"] = clairic_crop_mode
        result["document"]["options"]["clairic_crop_export_version"] = 1
        if clairic_ee_verify:
            result["document"]["options"]["clairic_ee_verify"] = True
        result["document"]["options"]["clairic_crop_batch_size"] = clairic_crop_batch_size
        result["document"]["options"]["clairic_raster_scale"] = clairic_raster_scale
        if clairic_localize_missing:
            result["document"]["options"]["clairic_localize_missing"] = True
        reports = [fig["clairic_crop"] for fig in doc["figures"] if "clairic_crop" in fig]
        summary["clairic_crops"] = {"model": clairic_crop_model, "configured": crop_reader.configured,
                                   "verification_scope": "numeric_value_only; compound_or_entry_label_not_verified",
                                   "quota_exhausted": any(report.get("quota_exhausted") for report in reports),
                                   "crops": len(reports),
                                   **{key: sum(report[key] for report in reports)
                                      for key in ("requests", "failed_requests", "input_tokens")},
                                   "fields": _count(item["status"] for report in reports for item in report["fields"])}
        for key in ("local_requests", "local_input_tokens", "local_failed_requests"):
            if any(key in report for report in reports):
                summary["clairic_crops"][key] = sum(report.get(key, 0) for report in reports)
        if clairic_ee_verify:
            ee_reports = [fig["clairic_ee_crop"] for fig in doc["figures"] if "clairic_ee_crop" in fig]
            summary["clairic_ee_crops"] = {"model": clairic_crop_model, "configured": crop_reader.configured,
                "quota_exhausted": any(report.get("quota_exhausted") for report in ee_reports),
                "crops": len(ee_reports), **{key: sum(report.get(key, 0) for report in ee_reports)
                                            for key in ("requests", "failed_requests", "input_tokens", "local_failed_requests")},
                "fields": _count(item["status"] for report in ee_reports for item in report["fields"])}
    if image_agent_model:
        result["document"]["options"]["image_agent_model"] = image_agent_model
    if raster_image_scale != 100:
        result["document"]["options"]["raster_image_scale"] = raster_image_scale
        summary["hosted_raster_views"] = _count(figure["hosted_raster_view"] for figure in doc["figures"]
                                                if "hosted_raster_view" in figure)
    if raster_ocr_hints:
        result["document"]["options"]["raster_ocr_hints"] = True
    if si_spectrum_ocr:
        result["document"]["options"]["si_spectrum_ocr"] = True
        summary["si_spectrum_ocr_skipped"] = sum(fig["role"].get("by") == "SI spectrum OCR" for fig in doc["figures"])
        if targeted_cache_dir is not None and spectrum_checkpoints:
            summary["si_spectrum_ocr_checkpoints"] = _count(spectrum_checkpoints)
    if raster_regions:
        result["document"]["options"]["raster_regions"] = True
    if native_table_yields:
        result["document"]["options"]["native_table_yields"] = native_table_yields
        summary["native_table_cells"] = sum(len(fig.get("native_yield_cells", ())) for fig in doc["figures"])
        summary["native_yield_ee_rows"] = sum(len(fig["native_yield_ee"]["rows"]) for fig in doc["figures"]
                                              if "native_yield_ee" in fig)
        summary["native_cross_page_yield_rows"] = sum(
            len(fig["native_cross_page_yields"]["rows"]) for fig in doc["figures"] if "native_cross_page_yields" in fig
        )
        summary["native_ee_time_series_rows"] = sum(
            len(group["rows"]) for fig in doc["figures"] for group in fig.get("native_ee_time_series", {}).get("groups", ())
        )
        summary["native_table_footnotes"] = sum(len(fig.get("native_table_footnotes", ())) for fig in doc["figures"])
        summary["native_table_bindings"] = _count(fig["native_table_binding"] for fig in doc["figures"]
                                                  if "native_table_binding" in fig)
    if native_ee_routing:
        result["document"]["options"]["native_ee_routing"] = True
        summary["native_ee_crops_skipped"] = sum(
            fig.get("status") == "skipped" and fig.get("role", {}).get("by") == "native SI ee time series"
            for fig in doc["figures"]
        )
    if research:
        from pdf_research_details import extract_research_details

        with pdf_stage("research_details"):
            result["research_details"] = extract_research_details(result["paragraphs"])
        result["document"]["options"]["research_details_export_version"] = 1
        summary["research_details"] = result["research_details"]["counts"]
        summary["seconds"] = round(time.time() - t0, 1)
    if reviewed_crystals is not None:
        from pdf_reviewed_crystal import apply_reviewed_crystals

        with pdf_stage("reviewed_crystals"):
            summary["reviewed_crystals"] = apply_reviewed_crystals(reviewed_crystals, result, out_dir)
        result["document"]["options"]["reviewed_crystals"] = True
    if registry:
        from pdf_structure_review import annotate_stereo_disagreements, annotate_stereo_specificity_differences

        with pdf_stage("stereo_disagreements"):
            summary["stereo_disagreements"] = annotate_stereo_disagreements(reactions, registry, norm_label)
            summary["stereo_specificity_differences"] = annotate_stereo_specificity_differences(
                reactions, registry, norm_label)
    from pdf_structure_review import annotate_unassigned_stereo

    with pdf_stage("unassigned_stereo_review"):
        summary["unassigned_stereo_review"] = annotate_unassigned_stereo(reactions)
        summary["stereo_mixture_review"] = sum(
            bool(product.get("stereo_mixture_review")) for row in reactions
            for product in row.get("products") or [] if isinstance(product, dict))
    if reviewed_conditions is not None:
        from pdf_reviewed_conditions import apply_reviewed_conditions

        with pdf_stage("reviewed_conditions"):
            summary["reviewed_conditions"] = apply_reviewed_conditions(reviewed_conditions, result, out_dir)
        result["document"]["options"]["reviewed_conditions"] = True
    if verify_formulas:
        from pdf_formula_qc import annotate_product_formulas

        with pdf_stage("formula_qc"):
            summary["formula_qc"] = annotate_product_formulas(result, norm_label)
        result["document"]["options"]["verify_formulas"] = True
    if adaptive_figure_reasoning:
        result["document"]["options"]["adaptive_figure_reasoning"] = True
    if propose_missing_product_graphs:
        result["document"]["options"]["propose_missing_product_graphs"] = True
        summary["focused_product_review"] = _count(
            rec["focused_product_review"]["status"] for rec in records.values() if "focused_product_review" in rec)
        summary["figure_reasoning"] = _count(
            fig["figure_reasoning"]["path"] for fig in doc["figures"] if "figure_reasoning" in fig
        )
    if dense_figure_output:
        result["document"]["options"]["dense_figure_output"] = True
        summary["dense_figure_output"] = sum("figure_output_budget" in record for record in records.values())
    if table_graph_review_model:
        result["document"]["options"]["table_graph_review_model"] = table_graph_review_model
        summary["table_graph_review"] = _count(record["table_graph_review"]["status"]
                                               for record in records.values() if "table_graph_review" in record)
    if scaffold_legend_model:
        result["document"]["options"]["scaffold_legend_model"] = scaffold_legend_model
        summary["scaffold_legend_products"] = sum(record.get("scaffold_legend_review", {}).get("products_added", 0)
                                                  for record in records.values())
        summary["scaffold_legend_stereo_corrections"] = sum(
            record.get("scaffold_legend_review", {}).get("products_corrected", 0) for record in records.values()
        )
        if native_rxnim_results is not None:
            summary["scaffold_legend_native_imports"] = sum(
                "native_producer" in record.get("scaffold_legend_review", {}) for record in records.values()
            )
    if compact_scope_specs is not None:
        result["document"]["options"]["compact_scope_figures"] = sorted(compact_scope_specs)
        summary["compact_scope"] = _count(rec["compact_scope"] for rec in records.values() if "compact_scope" in rec)
        summary["compact_scope_ee"] = {key: sum(row[key] for row in compact_ee) for key in ("confirmed", "corrected")}
    if optimization_specs:
        result["document"]["options"]["compact_optimization_figures"] = sorted(optimization_specs)
        summary["compact_optimization"] = _count(rec["compact_optimization"] for rec in records.values()
                                                  if "compact_optimization" in rec)
    if reviewed_si_drawings is not None:
        result["document"]["options"]["reviewed_si_drawings"] = sorted(reviewed_records)
        summary["reviewed_si_drawings"] = len(reviewed_records)
    if reviewed_text_reactions is not None:
        from pdf_reviewed_text import audit_reviewed_text
        from pdf_targeted import _file_sha256

        source_hashes = {row["doc"]: _file_sha256(row["path"]) for row in result["document"]["files"]}
        summary["reviewed_text_reactions"] = audit_reviewed_text(reviewed_text_reactions, result, source_hashes)
        result["document"]["options"]["reviewed_text_reactions"] = True
    if si_crystallography_tables:
        result["document"]["options"]["si_crystallography_tables"] = True
        result["si_crystallography_tables"] = list(crystal_tables.values())
        summary["si_crystallography_tables"] = len(crystal_tables)
    if si_chromatography_tables:
        result["document"]["options"]["si_chromatography_tables"] = True
        result["si_chromatography_tables"] = list(chromatography_tables.values())
        summary["si_chromatography_tables"] = len(chromatography_tables)
    from pdf_native_stereo_review import annotate_cross_figure_stereo_conflicts, annotate_native_stereo_conflicts, annotate_related_stereo_review

    summary["cross_figure_stereo_disagreements"] = annotate_cross_figure_stereo_conflicts(reactions)
    summary["related_stereo_review"] = annotate_related_stereo_review(reactions)
    if native_imports:
        summary["native_stereo_disagreements"] = annotate_native_stereo_conflicts(reactions, native_imports)
    if native_product_review_model:
        from pdf_native_product_review import review_native_products

        cache = Path(targeted_cache_dir) / "native-product-review" if targeted_cache_dir is not None else None
        with pdf_stage("native_product_crop_review"):
            reviews, flagged = review_native_products(doc["figures"], reactions, native_imports,
                native_product_review_model, figure_client, cache, image_root=out_dir, flag_abstentions=True)
        result["native_product_crop_reviews"] = reviews
        result["document"]["options"]["native_product_review_model"] = native_product_review_model
        result["document"]["options"]["native_product_review_warn_abstentions"] = True
        summary["native_product_crop_reviews"] = {"figures": len(reviews), "warning_records": flagged,
                                                   "native_source_available": bool(native_imports)}
    if localized_structure_review:
        from pdf_structure_review import annotate_localized_structure_review, review_localized_structures

        with pdf_stage("localized_structure_review"):
            candidates, failures = review_localized_structures(
                result["figures"], reactions, out_dir, set(localized_structure_review),
                norm_label, figure_client, localized_structure_model or figure_model,
                cache_dir=targeted_cache_dir, workers=figure_workers,
                all_products=localized_structure_review_all_products,
                full_figure_fallback=localized_structure_full_figure_fallback,
                full_figure_compare=localized_structure_full_figure_compare,
                biaryl_risk=localized_structure_biaryl_risk,
                biaryl_external_only=localized_structure_biaryl_external_only,
            )
        result["document"]["options"]["localized_structure_review"] = list(localized_structure_review)
        if localized_structure_model:
            result["document"]["options"]["localized_structure_model"] = localized_structure_model
        result["document"]["options"]["localized_structure_review_all_products"] = localized_structure_review_all_products
        result["document"]["options"]["localized_structure_full_figure_fallback"] = localized_structure_full_figure_fallback
        result["document"]["options"]["localized_structure_full_figure_compare"] = localized_structure_full_figure_compare
        result["document"]["options"]["localized_structure_biaryl_risk"] = localized_structure_biaryl_risk
        result["document"]["options"]["localized_structure_biaryl_external_only"] = localized_structure_biaryl_external_only
        result["localized_structure_candidates"] = candidates
        coverage = annotate_localized_structure_review(
            reactions, candidates, set(localized_structure_review), norm_label,
            all_products=localized_structure_review_all_products, biaryl_risk=localized_structure_biaryl_risk,
            biaryl_external_only=localized_structure_biaryl_external_only)
        summary["localized_structure_review"] = {"candidates": len(candidates), "failures": failures, **coverage}
        summary["seconds"] = round(time.time() - t0, 1)
    if compact_table_review_model:
        from pdf_compact_table_review import (annotate_compact_table_reviews, audit_compact_table_reviews,
                                               compact_table_review_summary, review_compact_tables)

        selected_compact_tables = set(compact_table_review_figures or ("all",))
        with pdf_stage("compact_table_structure_review"):
            compact_reviews = review_compact_tables(
                result["figures"], reactions, out_dir, selected_compact_tables, norm_label,
                figure_client, compact_table_review_model, cache_dir=targeted_cache_dir, workers=figure_workers,
                paragraphs=result["paragraphs"])
        audit_compact_table_reviews(result["figures"], reactions, compact_reviews, selected_compact_tables,
                                    norm_label, compact_table_review_model, image_root=out_dir,
                                    paragraphs=result["paragraphs"])
        flagged = annotate_compact_table_reviews(reactions, compact_reviews)
        result["compact_table_structure_reviews"] = compact_reviews
        result["document"]["options"]["compact_table_review_model"] = compact_table_review_model
        result["document"]["options"]["compact_table_linked_names_version"] = 1
        result["document"]["options"]["compact_table_review_figures"] = sorted(selected_compact_tables)
        summary["compact_table_structure_review"] = compact_table_review_summary(compact_reviews, flagged)
        summary["seconds"] = round(time.time() - t0, 1)
    if review_crosspage_si_tables:
        from pdf_crosspage_table_review import review_pdf

        with pdf_stage("crosspage_si_table_review"):
            crosspage = []
            for doc_name, source_path in files:
                if doc_name.startswith("si"):
                    read = review_pdf(source_path, doc=doc_name)
                    crosspage.extend({**table, "source_sha256": read["source_sha256"]} for table in read["tables"])
        result["document"]["options"]["review_crosspage_si_tables"] = True
        result["crosspage_table_reviews"] = crosspage
        summary["crosspage_table_reviews"] = {"tables": len(crosspage), "rows": sum(len(t["rows"]) for t in crosspage)}
    json.dump(result, open(os.path.join(out_dir, "document.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=str)
    print("[pdf] done: %s" % json.dumps(summary, ensure_ascii=False), flush=True)
    return result


def _count(items):
    out = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


def main_cli(argv=None):
    from pdf_clairic import CLAIRIC_MODELS

    ap = argparse.ArgumentParser(description="ChemEagle over a whole PDF (article plus optional SI).")
    ap.add_argument("pdf")
    ap.add_argument("--si", action="append", default=[], help="SI PDF (repeatable)")
    ap.add_argument("--out", default=None, help="output directory (default <pdf>_chemeagle)")
    ap.add_argument("--model", default=None, help="extraction model (default MODEL env, else gemini-3.7-flash)")
    ap.add_argument("--text-model", default=None, help="model of the text-only calls (default: the extraction model)")
    ap.add_argument("--clairic-model", choices=CLAIRIC_MODELS, default=CLAIRIC_MODELS[0],
                    help="Workers AI model for the clairic route (default: clairic)")
    ap.add_argument("--clairic-crop-mode", choices=("seed", "verify"), help="read printed crop yields with Clairic")
    ap.add_argument("--clairic-ee-verify", action="store_true", help="also check plain product ee values for review")
    ap.add_argument("--clairic-crop-model", choices=CLAIRIC_MODELS, default="clairic-flash")
    ap.add_argument("--clairic-crop-batch-size", type=int, choices=(4, 8, 16), default=8)
    ap.add_argument("--clairic-raster-scale", type=int, choices=(45, 60, 100), default=100)
    ap.add_argument("--clairic-localize-missing", action="store_true",
                    help="recheck unresolved verification fields on localized printed rows")
    ap.add_argument("--raster-image-scale", type=int, choices=(45, 60, 75, 100), default=100)
    ap.add_argument("--raster-ocr-hints", action="store_true", help="include unverified local OCR for scanned yields")
    ap.add_argument("--raster-regions", action="store_true", help="pair a small overview with native procedure crops")
    ap.add_argument("--si-spectrum-ocr", action="store_true", help="locally screen SI spectra in targeted extraction")
    ap.add_argument("--accept-screened-layout", action="store_true", help="accept transport receipts from the trusted spectrum screen")
    ap.add_argument("--si-crystallography-tables", action="store_true", help="retain crystallographic SI table text locally")
    ap.add_argument("--si-chromatography-tables", action="store_true", help="retain strictly parsed SI chromatogram peak tables locally")
    ap.add_argument("--scan-characterization-ocr", action="store_true", help="corroborate scanned SI characterization yields with two OCR passes")
    ap.add_argument("--dense-figure-output", action="store_true", help="raise the first Sol output limit on dense article crops")
    ap.add_argument("--table-graph-review-model", help="reread labeled measured tables with missing product graphs")
    ap.add_argument("--compact-table-review-model", help="model for review-only compact cis/trans table reads")
    ap.add_argument("--compact-table-review-figure", action="append", default=[],
                    help="limit compact table review to a figure ID; repeatable, defaults to all")
    ap.add_argument("--native-product-review-model", help="source-pinned RxnIM product crop reread; review only")
    ap.add_argument("--scaffold-legend-model", help="transcribe supported R-group legends for native RxnIM expansion")
    ap.add_argument("--compact-scope-spec", type=Path, help="reviewed crop hashes, product labels and measurement fields")
    ap.add_argument("--compact-optimization-spec", type=Path, help="reviewed source and rows for compact optimization reads")
    ap.add_argument("--reviewed-si-drawings", type=Path, help="source-reviewed single-molecule SI drawing evidence")
    ap.add_argument("--reviewed-crystals", type=Path, help="use pinned crystal structures for matching figure products")
    ap.add_argument("--reviewed-conditions", type=Path, help="use pinned conditions and footnotes for matching products")
    ap.add_argument("--reviewed-text-reactions", type=Path, help="preserve source-reviewed narrative reactions")
    ap.add_argument("--native-rxnim-results", type=Path, help="use source-pinned native scheme results from another worker")
    ap.add_argument("--native-table-yields", choices=("verify", "bind", "bind-ee"),
                    help="record native PDF yield evidence or bind it after a complete targeted row read")
    ap.add_argument("--native-ee-routing", action="store_true",
                    help="use validated native ee tables when the entire crop is accounted for")
    ap.add_argument("--clairic-si-model", choices=CLAIRIC_MODELS, help="independent SI text field reader")
    ap.add_argument("--clef-si-review", choices=("clef", "clef-flash", "clef-omni"),
                    help="review ambiguous printed SI labels without changing extracted rows")
    ap.add_argument("--clairic-local-port", type=int, help="loopback Clairic Flash port for offline or exhausted quota")
    ap.add_argument("--image-agent-model", help="model for the original ChemEagle image agents")
    ap.add_argument("--rxnim-policy", choices=("all", "selective"),
                    help="Run original RxnIM on targeted diagrams. Selective escalates named schemes with incomplete PDF reads.")
    ap.add_argument("--rxnim-native-only", action="store_true",
                    help="Use local RxnIM, MolNexTR and OCR without hosted image orchestration for review")
    ap.add_argument("--rxnim-device", choices=("cpu", "cuda", "mps"),
                    help="override the native RxnIM device; MPS keeps MolNexTR and OCR on CPU")
    ap.add_argument("--localized-structure-review", nargs="?", const="all", action="append", default=[],
                    help="review unresolved products on all figures or a supplied figure ID (repeatable)")
    ap.add_argument("--localized-structure-model", help="model for localized structure review; defaults to the figure model")
    ap.add_argument("--localized-structure-review-all-products", action="store_true",
                    help="also review resolved labeled products on selected figures; candidates remain review-only")
    ap.add_argument("--localized-structure-full-figure-fallback", action="store_true",
                    help="reread unresolved labels against the full figure as review-only candidates")
    ap.add_argument("--localized-structure-full-figure-compare", action="store_true",
                    help="compare all requested labels against the full figure, including localized candidates")
    ap.add_argument("--localized-structure-biaryl-risk", action="store_true",
                    help="also reread biaryl products that may be misread fused rings")
    ap.add_argument("--localized-structure-biaryl-external-only", action="store_true",
                    help="restrict biaryl risk selection to bonds outside rings")
    ap.add_argument("--recover-si-spectrum-drawings", action="store_true",
                    help="Record local compound drawing candidates on supporting figures for review")
    ap.add_argument("--bounded-si-drawings", action="store_true",
                    help="Isolate SI drawing batches and retain timed-out crops for review")
    ap.add_argument("--si-drawing-timeout", type=float, default=60,
                    help="Per-batch SI drawing timeout in seconds (default: 60)")
    ap.add_argument("--review-crosspage-si-tables", action="store_true",
                    help="Record supported cross-page SI table rows for source review")
    ap.add_argument("--si-drawing-detector-device", choices=("cpu", "cuda", "mps"),
                    help="Override the device for the SI drawing detector")
    ap.add_argument("--verify-si-drawing-labels", action="store_true",
                    help="Recheck uncertain SI drawing labels with local Tesseract OCR")
    ap.add_argument("--propose-missing-product-graphs", action="store_true",
                    help="Reread uniquely identified missing measured products as source-review candidates")
    ap.add_argument("--recover-sparse-scanned-text", action="store_true",
                    help="Retain unverified local OCR for image-only pages with only tiny detected regions")
    ap.add_argument("--retry-si-drawing-rotations", action="store_true",
                    help="Try quarter-turn rotations for unresolved SI drawings as review-only candidates")
    ap.add_argument("--verify-formulas", action="store_true",
                    help="flag product formulas that disagree with an explicitly linked SI HRMS formula")
    ap.add_argument("--adaptive-figure-reasoning", action="store_true",
                    help="use low-effort Sol on tables and schemes, then reread missing product structures")
    ap.add_argument("--no-text-context", action="store_true")
    ap.add_argument("--no-figure-roles", action="store_true")
    ap.add_argument("--no-skip-spectra", action="store_true", help="run extraction on spectra and data figures too")
    ap.add_argument("--no-text-reactions", action="store_true")
    ap.add_argument("--no-label-registry", action="store_true")
    ap.add_argument("--no-text-names", action="store_true", help="no label structures from compound names (OPSIN)")
    ap.add_argument("--opsin-jar", type=Path, help="local OPSIN command-line JAR for batched name resolution")
    ap.add_argument("--opsin-java", type=Path, help="Java executable for the supplied local OPSIN JAR")
    ap.add_argument("--no-network", action="store_true")
    ap.add_argument("--confidence-llm", action="store_true")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--base-detector", action="store_true", help="VisualHeist base instead of large")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--render-batch-pages", type=int, default=4)
    ap.add_argument("--compact-context-prompt", action="store_true")
    ap.add_argument("--local-narrative-context", action="store_true",
                    help="limit simple supplement narrative prompts to source-mentioned labels and figures")
    ap.add_argument("--figure-route", choices=FIGURE_ROUTES,
                    help="; ".join(f"{route} = {name}" for route, name in PDF_PIPELINE_NAMES.items())
                    + ". Default: tuned cascade for gpt-6.2-sol, hybrid for other models.")
    ap.add_argument("--figure-workers", type=int, help="concurrent crop requests (cascade and research default to 4)")
    ap.add_argument("--text-workers", type=int, help="concurrent requests for document text")
    ap.add_argument("--table-bindings", action="store_true", help="ask the targeted model to preserve table products, shared yields and row ratios")
    ap.add_argument("--screen-si-spectra", action="store_true", help="locally screen native-text NMR spectra on the targeted PDF route")
    ap.add_argument("--link-caption-labels", action="store_true", help="recover printed labels at the edges of detected crops")
    ap.add_argument("--extract-si-yield-evidence", action="store_true", help="include explicitly reported SI product yields and source quotes")
    ap.add_argument("--si-procedure-quantities", action="store_true", help="include product yields stated with mass and amount in SI procedures")
    ap.add_argument("--si-text-fallback", action="store_true", help="ask the text model to bind remaining SI yield lines to printed product labels")
    ap.add_argument("--parallel-si-text", action="store_true", help="run supplement text extraction alongside figure extraction")
    ap.add_argument("--implicit-si-yields", action="store_true", help="also read SI procedure outcomes printed as mass and percentage")
    ap.add_argument("--implicit-si-workers", type=int, default=1, help="concurrent model batches for implicit SI yields")
    ap.add_argument("--implicit-si-batch-size", type=int, default=8, choices=(8, 16),
                    help="maximum printed excerpts in an implicit SI request")
    ap.add_argument("--scan-page-fallback", action="store_true", help="read whole scanned pages when no layout crop was detected")
    ap.add_argument("--profile", type=Path, help="write PDF runtime and model call metrics to this JSON file")
    ap.add_argument("--targeted-cache-dir", type=Path, help="reuse verified targeted crop responses across attempts")
    ap.add_argument("--text-checkpoint-dir", type=Path, help="reuse article and supporting-information text responses")
    layout = ap.add_mutually_exclusive_group()
    layout.add_argument("--prepare-layout", action="store_true", help="write native text, geometry and crops to a new layout directory without calling a model API")
    layout.add_argument("--layout-bundle", type=Path, help="reuse a layout directory created with --prepare-layout")
    a = ap.parse_args(argv)
    if a.retry_si_drawing_rotations and not a.recover_si_spectrum_drawings:
        ap.error("--retry-si-drawing-rotations requires --recover-si-spectrum-drawings")
    if a.bounded_si_drawings and not a.recover_si_spectrum_drawings:
        ap.error("--bounded-si-drawings requires --recover-si-spectrum-drawings")
    if a.bounded_si_drawings and a.retry_si_drawing_rotations:
        ap.error("--bounded-si-drawings does not yet support rotation retries")
    if a.si_drawing_timeout <= 0:
        ap.error("--si-drawing-timeout must be positive")
    if a.figure_route is None:
        from llm_client import resolve_model

        tuned = resolve_model(a.model) == "gpt-6.2-sol"
        a.figure_route = "cascade" if tuned else "hybrid"
        if tuned:
            a.table_bindings = True
            a.si_procedure_quantities = True
            a.si_text_fallback = True
            a.scan_page_fallback = True
            if a.text_workers is None:
                a.text_workers = 4
    if a.text_workers is None:
        a.text_workers = 4 if a.figure_route in _RESEARCH_ROUTES else 1
    if a.render_batch_pages < 1:
        ap.error("--render-batch-pages must be positive")
    if a.figure_workers is not None and (a.figure_workers < 1 or (a.figure_route == "hybrid" and a.figure_workers != 1)):
        ap.error("--figure-workers must be positive and the hybrid route requires one worker")
    if a.text_workers < 1:
        ap.error("--text-workers must be positive")
    if a.rxnim_device is not None and not a.rxnim_native_only:
        ap.error("--rxnim-device requires --rxnim-native-only")
    if a.table_bindings and a.figure_route == "hybrid":
        ap.error("--table-bindings requires a targeted crop route")
    if a.scan_page_fallback and a.figure_route == "hybrid":
        ap.error("--scan-page-fallback requires a targeted crop route")
    with pdf_profile(a.profile, pipeline={
        "name": PDF_PIPELINE_NAMES[a.figure_route],
        "route": a.figure_route,
        "phase": "layout" if a.prepare_layout else "extraction",
    }):
        if a.prepare_layout:
            from pdf_layout_bundle import prepare_layout_bundle
            settings = _layout_settings(
                a.figure_route, dpi=a.dpi, large_detector=not a.base_detector, render_batch_pages=a.render_batch_pages,
                screen_si_spectra=a.screen_si_spectra, link_caption_labels=a.link_caption_labels,
                extract_si_yield_evidence=a.extract_si_yield_evidence, use_figure_roles=not a.no_figure_roles,
                skip_spectra=not a.no_skip_spectra,
                si_procedure_quantities=a.si_procedure_quantities,
                scan_page_fallback=a.scan_page_fallback,
            )
            directory = a.out or str(Path(a.pdf).with_suffix("")) + "_layout"
            with pdf_stage("parse_document"):
                prepare_layout_bundle(directory, _pdf_files(a.pdf, a.si), settings, parse_document)
            return
        ChemEagle_PDF(a.pdf, si_paths=a.si, out_dir=a.out, model_name=a.model,
                      use_network=False if a.no_network else None,
                      confidence_llm=True if a.confidence_llm else None,
                      use_label_registry=not a.no_label_registry, use_text_names=not a.no_text_names,
                      opsin_jar=a.opsin_jar, opsin_java=a.opsin_java,
                      use_text_context=not a.no_text_context, use_figure_roles=not a.no_figure_roles,
                      skip_spectra=not a.no_skip_spectra, use_text_reactions=not a.no_text_reactions,
                      text_model=a.text_model, dpi=a.dpi, large_detector=not a.base_detector,
                      resume=not a.no_resume, render_batch_pages=a.render_batch_pages,
                      compact_context_prompt=a.compact_context_prompt, local_narrative_context=a.local_narrative_context,
                      figure_route=a.figure_route,
                      figure_workers=a.figure_workers, text_workers=a.text_workers, table_bindings=a.table_bindings,
                      screen_si_spectra=a.screen_si_spectra, link_caption_labels=a.link_caption_labels,
                      extract_si_yield_evidence=a.extract_si_yield_evidence, layout_bundle=a.layout_bundle,
                      accept_screened_layout=a.accept_screened_layout,
                      si_procedure_quantities=a.si_procedure_quantities, si_text_fallback=a.si_text_fallback,
                      parallel_si_text=a.parallel_si_text,
                      implicit_si_yields=a.implicit_si_yields, implicit_si_workers=a.implicit_si_workers,
                      implicit_si_batch_size=a.implicit_si_batch_size,
                      scan_page_fallback=a.scan_page_fallback, clairic_model=a.clairic_model,
                      clairic_crop_mode=a.clairic_crop_mode, clairic_crop_model=a.clairic_crop_model,
                      clairic_ee_verify=a.clairic_ee_verify,
                      clairic_crop_batch_size=a.clairic_crop_batch_size,
                      clairic_raster_scale=a.clairic_raster_scale,
                      clairic_localize_missing=a.clairic_localize_missing,
                      raster_image_scale=a.raster_image_scale,
                      raster_ocr_hints=a.raster_ocr_hints,
                      raster_regions=a.raster_regions,
                      si_spectrum_ocr=a.si_spectrum_ocr,
                      si_crystallography_tables=a.si_crystallography_tables,
                      si_chromatography_tables=a.si_chromatography_tables,
                      scan_characterization_ocr=a.scan_characterization_ocr,
                      recover_sparse_scanned_text=a.recover_sparse_scanned_text,
                      compact_scope_spec=a.compact_scope_spec,
                      compact_optimization_spec=a.compact_optimization_spec,
                      reviewed_si_drawings=a.reviewed_si_drawings,
                      reviewed_crystals=a.reviewed_crystals,
                      reviewed_conditions=a.reviewed_conditions,
                      reviewed_text_reactions=a.reviewed_text_reactions,
                      native_rxnim_results=a.native_rxnim_results,
                      native_table_yields=a.native_table_yields,
                      native_ee_routing=a.native_ee_routing,
                      clairic_si_model=a.clairic_si_model, clairic_local_port=a.clairic_local_port,
                      clef_si_review=a.clef_si_review,
                      image_agent_model=a.image_agent_model,
                      rxnim_policy=a.rxnim_policy, rxnim_native_only=a.rxnim_native_only, rxnim_device=a.rxnim_device,
                      localized_structure_review=a.localized_structure_review,
                      localized_structure_model=a.localized_structure_model,
                      localized_structure_review_all_products=a.localized_structure_review_all_products,
                      localized_structure_full_figure_fallback=a.localized_structure_full_figure_fallback,
                      localized_structure_full_figure_compare=a.localized_structure_full_figure_compare,
                      localized_structure_biaryl_risk=a.localized_structure_biaryl_risk,
                      localized_structure_biaryl_external_only=a.localized_structure_biaryl_external_only,
                      verify_formulas=a.verify_formulas,
                      recover_si_spectrum_drawings=a.recover_si_spectrum_drawings,
                      bounded_si_drawings=a.bounded_si_drawings,
                      si_drawing_timeout=a.si_drawing_timeout,
                      review_crosspage_si_tables=a.review_crosspage_si_tables,
                      si_drawing_detector_device=a.si_drawing_detector_device,
                      verify_si_drawing_labels=a.verify_si_drawing_labels,
                      retry_si_drawing_rotations=a.retry_si_drawing_rotations,
                      adaptive_figure_reasoning=a.adaptive_figure_reasoning, dense_figure_output=a.dense_figure_output,
                      propose_missing_product_graphs=a.propose_missing_product_graphs,
                      table_graph_review_model=a.table_graph_review_model,
                      compact_table_review_model=a.compact_table_review_model,
                      compact_table_review_figures=a.compact_table_review_figure,
                      native_product_review_model=a.native_product_review_model,
                      scaffold_legend_model=a.scaffold_legend_model,
                      targeted_cache_dir=a.targeted_cache_dir,
                      text_checkpoint_dir=a.text_checkpoint_dir)


if __name__ == "__main__":
    main_cli()
