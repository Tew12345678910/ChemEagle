"""Read systematic compound headings from an SI PDF's physical text pages."""

import re
import unicodedata


_LABEL = re.compile(r"\((?P<label>\d{1,3}[a-z]{0,3})\)(?=\.|\s+\(Representative)", re.I)
_CROSSREF_LABEL = re.compile(r"\((?P<label>\d{1,3}[a-z]{1,3})\s*,\s*"
                             r"Table\s+\d+\s*,\s*entry\s+\d+\s*\)(?=\s*\.)", re.I)
_CHARACTERIZED_LABEL = re.compile(r"\((?P<label>\d{1,3}[a-z]{0,3})\)\s*:", re.I)
_STANDALONE_LABEL = re.compile(r"^\((?P<label>\d{1,3}[a-z]{0,3})\)\s*:", re.I)
_BARE_LABEL = re.compile(r"\s+\((?P<label>\d{1,3}[a-z]{0,3})\)$", re.I)
_STEREO_NAME_PREFIX = re.compile(r"^\([\dRSrsEZ,]+\)-")
_STEREO_NAME_INFIX = re.compile(r"^(?:methyl|ethyl|propyl|isopropyl|butyl|tert-butyl|benzyl)\s+"
                                r"\([\dRSrsEZ,]+\)-", re.I)
_LABELED_EZ_HEADING = re.compile(
    r"^(?P<name>\((?P<stereo>[EZ])\)-.+?)\s+\((?P=stereo)-(?P<label>\d{1,3}[a-z]{0,3})\)$", re.I,
)
_STEREO_ESTER_PREFIX = re.compile(r"\([\dRSrsEZ,]+\)-[a-z]{1,15}yl\b", re.I)
_CHARACTERIZATION = re.compile(r"\b(?:NMR|HRMS|yield|mp)\b", re.I)
_CONTEXT = re.compile(r"\b(?:prepared according|to (?:a|an|the) |reaction|procedure|purification|nmr|"
                      r"hrms|yield|solid|oil|charged|afforded)\b", re.I)
_NEXT_SUBSTANCE_PREPARATION = re.compile(
    r"^\.\s+(?P<subject>[^.;:]{1,100}?)\s+(?:was|were)\s+prepared\s+according\s+to\b", re.I,
)
_LOCANT = re.compile(r"\d[-,]")
_SUFFIX = re.compile(r"(?:ane|ene|yne|ol|one|oate|amide|amine|ide|ate|azole|idine|ium)$", re.I)
_NON_NAME = re.compile(r"\b(?:table|scheme|figure|purification|representative|procedure|entry)\b|[%:;]", re.I)
_FUSION_LOCANTS = re.compile(r"\[(?:\d+[a-z']*,)*\d+[a-z']*:(?:\d+[a-z']*,)*\d+[a-z']*\]", re.I)
_ESTER_TAIL = re.compile(r"(?:\d+(?:,\d+)*-[a-z]+)?[a-z]*propanoate", re.I)
_HYPHENS = str.maketrans("‐−–", "---")


def _normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).translate(_HYPHENS).split())


def _systematic_shape(text):
    return (8 <= len(text) <= 220 and _LOCANT.search(text)
            and not _NON_NAME.search(_FUSION_LOCANTS.sub("", text)) and len(re.findall(r"[a-zA-Z]", text)) >= 10)


def _systematic_name(text):
    return _systematic_shape(text) and _SUFFIX.search(text)


def bare_stereo_heading(text):
    """Return a systematic stereochemical name and its unpunctuated label."""
    line = _normalize(text)
    label = _BARE_LABEL.search(line)
    if label:
        name = line[:label.start()].strip()
        if _STEREO_NAME_PREFIX.match(name) and _systematic_shape(name):
            return label["label"].lower(), name
    return None


def _wrapped_stereo_ester(lines, index, match):
    stem = lines[index - 1]
    tail = lines[index][:match.start()]
    if stem.endswith("-") == tail.startswith("-") or not _LOCANT.search(stem):
        return None
    start = index - 1
    if not _STEREO_ESTER_PREFIX.match(stem):
        if not start or not _STEREO_ESTER_PREFIX.fullmatch(lines[start - 1]):
            return None
        start -= 1
        stem = f"{lines[start]} {stem}"
    name = stem + tail
    if _systematic_name(name) and _CHARACTERIZATION.search(" ".join(lines[index + 1:index + 3])):
        return start, name
    return None


def _wrapped_name(prior, tail, *, adjacent):
    if not tail or (prior.endswith(("-", ",")) and _LOCANT.search(prior)):
        return prior + tail
    if not adjacent or not _LOCANT.search(prior) or _NON_NAME.search(_FUSION_LOCANTS.sub("", prior)):
        return None
    grouped = ("()", "[]", "{}")
    if any(prior.count(left) > prior.count(right) for left, right in grouped):
        joined = prior + tail
        if all(joined.count(left) == joined.count(right) for left, right in grouped):
            return joined
    if tail.lower() == "propanoate" and re.search(r"\benamido \d+(?:,\d+)*-[a-z]+$", prior, re.I):
        return prior + tail
    if _ESTER_TAIL.fullmatch(tail) and prior.endswith("enamido"):
        return f"{prior} {tail}"
    return None


def systematic_name_headings(text, doc):
    """Yield an explicit label, systematic name and physical-page quote."""
    for page, block in enumerate(text.split("\f"), 1):
        physical_lines = [(offset, line.strip()) for offset, line in enumerate(block.splitlines()) if line.strip()]
        lines = [line for _, line in physical_lines]
        normalized = [_normalize(line) for line in lines]
        for index, line in enumerate(normalized):
            if stereo := _LABELED_EZ_HEADING.fullmatch(line):
                if _systematic_name(stereo["name"]) and _CONTEXT.search(" ".join(normalized[index + 1:index + 7])):
                    label = f'{stereo["stereo"].lower()}-{stereo["label"].lower()}'
                    yield label, stereo["name"], {"doc": doc, "page": page, "quote": lines[index]}
                continue
            match = _LABEL.search(line)
            if not match:
                match = _CROSSREF_LABEL.search(line)
            if match and (next_substance := _NEXT_SUBSTANCE_PREPARATION.match(line[match.end():])):
                # A reference citation can follow one chemical name immediately
                # before a new sentence about a different reagent. Do not turn
                # that citation number into a compound label for the first name.
                subject = next_substance["subject"].strip()
                if not re.fullmatch(rf"(?:compound|product)\s+{re.escape(match['label'])}", subject, re.I):
                    continue
            if not match and (characterized := _CHARACTERIZED_LABEL.search(line)):
                evidence = " ".join([line[characterized.end():], *normalized[index + 1:index + 3]])
                if _CHARACTERIZATION.search(evidence):
                    match = characterized
            if match:
                context = " ".join([line[match.end():], *normalized[index + 1:index + 3]])
            else:
                match = _STANDALONE_LABEL.match(line)
                context = line[match.end():] if match else ""
            if not match and (bare := _BARE_LABEL.search(line)):
                if index and (wrapped := _wrapped_stereo_ester(normalized, index, bare)):
                    start, name = wrapped
                    quote = "\n".join(lines[start:index + 1])
                    yield bare["label"].lower(), name, {"doc": doc, "page": page, "quote": quote}
                    continue
                name = line[:bare.start()].strip()
                following = " ".join(normalized[index + 1:index + 13])
                explicit_product = re.search(
                    rf"\b(?:afforded|yielded|provided|gave)\s+(?:(?:compound|product)\s+)?"
                    rf"{re.escape(bare['label'])}(?![a-z0-9])", " ".join(normalized[index + 1:index + 6]), re.I)
                source_anchored_name = (_systematic_name(name) or
                                        (_systematic_shape(name) and name.casefold().endswith("indoline")))
                if (((_STEREO_NAME_PREFIX.match(name) or _STEREO_NAME_INFIX.match(name)) and _systematic_name(name)
                     or (explicit_product and source_anchored_name)) and _CHARACTERIZATION.search(following)):
                    yield bare["label"].lower(), name, {"doc": doc, "page": page, "quote": lines[index]}
            if not match or not _CONTEXT.search(context):
                continue
            name = line[:match.start()].strip()
            quote = lines[index]
            if index:
                prior = normalized[index - 1]
                adjacent = physical_lines[index][0] == physical_lines[index - 1][0] + 1
                joined = _wrapped_name(prior, name, adjacent=adjacent)
                if joined and _systematic_name(joined):
                    name = joined
                    quote = lines[index - 1] + "\n" + quote
            if match.re is _CROSSREF_LABEL and not _STEREO_NAME_PREFIX.match(name):
                continue
            if _systematic_name(name):
                # Whitespace in a characterized name can distinguish an ester from an N-alkyl group.
                if match.re is not _CHARACTERIZED_LABEL:
                    name = re.sub(r"\s*([-\[\]{}(),])\s*", r"\1", name)
                yield match["label"].lower(), name, {"doc": doc, "page": page, "quote": quote}
