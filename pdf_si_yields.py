"""Source-backed supporting-information yield evidence without inferring a reaction."""
from hashlib import sha256
from pathlib import Path
import re


_LABEL = r"s?[1-9]\d{0,2}[a-z]?"
_HEADING = re.compile(rf"(?<![\w'-])({_LABEL})(\.?)\s*$", re.I)
_PROSE = re.compile(r"\b(?:NMR|yield|reactions?|spectra|were|was|table|fig(?:ure)?|including)\b", re.I)
_MEASURED_YIELD = re.compile(
    rf"\b\d+(?:[.,]\d+)?\s*(?:mg|g)\s*\(\s*((?:[<>]=?\s*)?\d+(?:\.\d+)?\s*%)\s+"
    rf"(?:isolated\s+)?yield(?:\s+for\s+({_LABEL}(?:\s*/\s*{_LABEL})+))?\s*\)", re.I,
)
_INLINE_YIELD = re.compile(
    rf"^(?P<name>.*?)\s*\((?P<label>{_LABEL})\)\s*:\s*"
    r"(?:\d+(?:[.,]\d+)?\s*(?:mg|g)\s*[,;]\s*)?"
    r"(?P<value>[<>≤≥]?\s*\d{1,3}(?:\.\d+)?\s*%)\s+(?:(?P<basis>isolated)\s+)?yield\b",
    re.I,
)
_QUANTITY_HEADING = re.compile(rf"^(?P<name>.+?)\s*\((?P<label>{_LABEL})\)\s*[:.]?$", re.I)
_HEADING_QUANTITIES = re.compile(
    r"^[a-z][a-z -]{0,50},\s*(?P<mass>\d+(?:[.,]\d+)?\s*(?:mg|g))\s*,\s*"
    r"(?P<amount>\d+(?:[.,]\d+)?\s*(?:[µμu]mol|mmol|mol))\s*,\s*"
    r"(?P<value>[<>≤≥]?\s*\d{1,3}(?:\.\d+)?\s*%)\s*\.?$", re.I,
)
_GIVE_PRODUCT = r"\b(?:afford(?:ed)?|giv(?:e|ing)|gave|furnish(?:ed)?|provid(?:e|ed|es|ing))\s+(?:the\s+)?"
_PROSE_YIELD = re.compile(
    _GIVE_PRODUCT + rf"(?P<label>{_LABEL})(?![\w/-])"
    r"(?:\s+as\s+(?:[a-z]+(?:-[a-z]+)*\s+){1,8})?\s*"
    r"\(\s*(?P<value>[<>≤≥]?\s*\d{1,3}(?:\.\d+)?\s*%)\s+(?:(?P<basis>isolated)\s+)?yield\s*\)",
    re.I,
)
_PROSE_PRODUCT_LABEL = rf"(?P<label>{_LABEL})(?![\w/-])"
_PROSE_QUANTITIES_TAIL = (
    r"\(\s*(?P<mass>\d+(?:[.,]\d+)?\s*(?:mg|g))\s*,\s*"
    r"(?:(?P<amount>\d+(?:[.,]\d+)?\s*(?:[µμu]mol|mmol|mol))\s*,\s*)?"
    r"(?P<value>[<>≤≥]?\s*\d{1,3}(?:\.\d+)?\s*%)"
)
_PROSE_QUANTITIES = re.compile(_GIVE_PRODUCT + _PROSE_PRODUCT_LABEL + r"\s*" + _PROSE_QUANTITIES_TAIL + r"\s*\)", re.I)
_PROSE_PRODUCT_NAME = r"(?:[a-z][a-z'-]*\s+){0,5}" + _PROSE_PRODUCT_LABEL
_PROSE_PRODUCT_FORM = r"\s+as\s+(?:[a-z]+(?:-[a-z]+)*\s+){1,8}(?:solid|oil|powder|crystals?)"
_PROSE_QUANTITIES_END = _PROSE_QUANTITIES_TAIL + r"(?:\s+(?:(?P<basis>isolated)\s+)?yield)?\s*\)"
_NAMED_PROSE_QUANTITIES = re.compile(
    _GIVE_PRODUCT + _PROSE_PRODUCT_NAME + rf"(?:{_PROSE_PRODUCT_FORM})?\s*" + _PROSE_QUANTITIES_END, re.I,
)
_FOLLOWING_ISOLATE = re.compile(
    r"\s*,?\s*(?P<quote>followed\s+by\s+the\s+"
    r"(?!(?:addition|introduction|use|treatment)\s+of\b)"
    + _PROSE_PRODUCT_NAME + _PROSE_PRODUCT_FORM + r"\s*" + _PROSE_QUANTITIES_END + r")", re.I,
)
_UNMEASURED = re.compile(r"\b(?:did\s+not|does\s+not|fail(?:ed|s)?\s+to|expect(?:ed|s)?\s+to|"
                         r"predict(?:ed|s)?\s+to|would|could|should|might)\s*$", re.I)
_ISOLATION = re.compile(r"\b(?:purified|isolated)\b[^.;:]{0,160}$", re.I)
_PROCEDURE_ISOLATION = re.compile(
    r"\b(?:purified|purification|isolated|chromatographed)\b(?:[^.;:()]|\([^()]{1,120}\)){0,160}$", re.I,
)
_DIRECT_COLUMN_ISOLATION = re.compile(r"\b(?:flash\s+)?column\s+chromatography\s+on\s+silica\s+gel\s*$", re.I)
_GENERAL_PROCEDURE = re.compile(
    rf"\b(?:general\s+)?procedure\s+[A-Z]\s+was\s+used\s+with\s+"
    rf"(?P<material>(?:ester|compound)\s+{_LABEL})(?![\w/-])", re.I,
)
_DR = re.compile(r"\bdr\s*(?:[<>≤≥]=?\s*\d+(?:\.\d+)?\s*%|\d+\s*[:/]\s*\d+)", re.I)
_CROSS_REFERENCE = re.compile(
    rf"^(?P<name>.+?)\s*\((?P<label>{_LABEL}),\s*(?:Table|Scheme)\s+S?\d+"
    r",\s*entry\s+\d+[a-z]?\)\s*[:.]", re.I,
)
_REFERENCED_YIELD = re.compile(
    r"\(\s*(?:\d+(?:[.,]\d+)?\s*(?:mg|g)\s*,\s*)?"
    r"(?P<value>[<>≤≥]?\s*\d{1,3}(?:\.\d+)?\s*%)\s+"
    r"(?P<basis>isolated|(?:\d+[A-Z]\s+)?NMR)\s+yield"
    r"(?:\s*(?:,|for)\s*(?P<variant>conditions?\s+[A-Z])\b)?"
    r"(?=\s*[),])", re.I,
)
_CHARACTERIZATION = re.compile(r"\b(?:\d+[A-Z]\s*NMR(?!\s+yield)|HRMS)\b", re.I)
_PRODUCT_LABEL_HEADING = re.compile(r"^Product\s+(?P<label>[1-9]\d{0,2}[a-z]{0,3})\s*$", re.I)
_PRODUCT_CHARACTERIZATION_YIELD = re.compile(
    r"^(?P<mass>\d+(?:\.\d+)?\s*(?:mg|g))\s*,\s*"
    r"(?:[a-z]+(?:-[a-z]+)*\s+){1,5}(?:solid|oil|powder|crystals?)\s*,\s*"
    r"yield\s*:\s*(?P<value>\d{1,3}(?:\.\d+)?\s*%)\s*\.", re.I
)
_PAGE_MARKER = re.compile(r"(?:S\d+|[\d ]+)\Z", re.I)
_SCALE = re.compile(r"\b(?:reaction\s+)?scale\s+(?:was\s+|of\s+)?(\d+(?:\.\d+)?\s*(?:[µμu]mol|mmol|mol))\b", re.I)
_VARIANT = re.compile(r"\bconditions?\s+[A-Z]\b", re.I)
_PRECIPITATION = re.compile(r"\b(?:precipitation|precipitated)\b", re.I)
_PERCENT = r"[<>≤≥]?\s*\d{1,3}(?:\.\d+)?\s*%"
_MASS = r"\d+(?:\.\d+)?\s*(?:[µμm]g|g)"
_COMPOUND_FORM = r"(?:an?\s+)?(?:[a-z]+(?:-[a-z]+)*\s+){0,5}(?:solid|oil|powder|crystals?)"
_PURIFIED_NAMED_CRUDE = re.compile(
    r"\bcrude\s+(?:[\w,′'´\u0300-\u036f-]+\s+){0,3}(?P<label>[A-Z][A-Z0-9]{1,15}[-‐‑–][A-Z][A-Z0-9]{0,4})"
    r"\s*,?\s+which\s+was\s+purified\s+(?:by|via)\s+(?:flash\s+)?(?:column\s+)?chromatography\b"
    rf"[^%;!?]{{0,135}}?\baffording\s+(?P<mass>{_MASS})\s*\(\s*(?P<value>{_PERCENT})\s*\)"
    r"\s+of\s+(?:the\s+)?product\b"
)
_AFFORDED_WITH_YIELD_AND_MASS = re.compile(
    rf"\bafford(?:s|ed|ing)?\s+(?:the\s+)?(?P<label>{_LABEL}[′'’]?)(?![\w′'’/-])"
    rf"\s+as\s+{_COMPOUND_FORM}"
    rf"\s+(?:in|with)\s+(?:an?\s+)?(?P<value>{_PERCENT})\s+(?:isolated\s+)?yield"
    rf"\s*\(\s*(?P<mass>{_MASS})"
    r"(?:\s*,\s*(?P<amount>\d+(?:\.\d+)?\s*(?:[µμu]mol|mmol|mol)))?\s*\)", re.I,
)
_OBTAINED_WITH_MASS = re.compile(
    rf"\b(?:the\s+)?product\s+(?P<label>{_LABEL})\s*\(\s*(?P<mass>{_MASS})\s*\)"
    rf"\s+was\s+obtained(?:\s+as\s+{_COMPOUND_FORM})?\s+in\s+(?:an?\s+)?(?P<value>{_PERCENT})\s+yield\b", re.I,
)
_PROCEDURE_NAMED_ISOLATE = re.compile(
    r"\bBy\s+means\s+of\s+(?:the\s+)?(?:general\s+)?procedure(?:\s+[a-z]+){0,4}\s*,\s*"
    rf"(?:[a-z][a-z-]*\s+){{1,5}}(?P<label>{_LABEL})\s*"
    rf"\(\s*(?P<mass>{_MASS})\s*,\s*(?P<value>{_PERCENT})\s+yield\s*\)"
    rf"\s+was\s+obtained\s+as\s+{_COMPOUND_FORM}\b", re.I,
)
_SUBSTITUENT_TAG = r"[A-Z][A-Za-z0-9+-]{0,11}"
_AFFORDED_SUBSTITUTED_PRODUCT = re.compile(
    rf"\bafford(?:s|ed|ing)?\s+the\s+desired\s+product\s+"
    rf"(?P<label>{_LABEL}\({_SUBSTITUENT_TAG}(?:\s*,\s*{_SUBSTITUENT_TAG}){{0,3}}\)(?:\[{_SUBSTITUENT_TAG}\])?)"
    rf"\s*\(\s*(?P<mass>{_MASS})\s*,\s*(?P<value>{_PERCENT})\s*\)", re.I,
)
_EXPLICIT_PURIFICATION = re.compile(r"\b(?:purified|purification)\s+by\b", re.I)
_SEPARATELY_ISOLATED_ISOMERS = re.compile(
    _GIVE_PRODUCT + rf"pure\s+product\s+(?P<first_isomer>[EZ])[-‐‑–](?P<label>{_LABEL})"
    rf"\s*\(\s*(?P<first_mass>{_MASS})\s*,\s*(?P<first_value>{_PERCENT})\s+yield\s*\)"
    rf"\s+and\s+(?P<second_isomer>[EZ])[-‐‑–](?P=label)"
    rf"\s*\(\s*(?P<second_mass>{_MASS})\s*,\s*(?P<second_value>{_PERCENT})\s+yield\s*\)", re.I,
)
_MASS_FIRST_ISOLATED_ISOMERS = re.compile(
    rf"\bto\s+obtain\s+(?P<first_mass>{_MASS})\s+of\s+\((?P<first_isomer>[EZ])\)[-‐‑–]"
    rf"(?P<label>{_LABEL})\s+as\s+{_COMPOUND_FORM}\s*\(\s*(?P<first_value>{_PERCENT})\s+yield\s*\)"
    rf"\s+and\s+(?P<second_mass>{_MASS})\s+of\s+\((?P<second_isomer>[EZ])\)[-‐‑–]"
    rf"(?P=label)\s+as\s+{_COMPOUND_FORM}\s*\(\s*(?P<second_value>{_PERCENT})\s+yield\s*\)", re.I,
)
_CHARACTERIZATION_HEADING = re.compile(rf"^(?P<name>.*[a-zA-Z].*)\s+\((?P<label>{_LABEL})\)\s*:?$", re.I)
_CHARACTERIZATION_OUTCOME = re.compile(
    rf"^This compound was obtained in\s+(?P<value>{_PERCENT})\s*\(\s*(?P<mass>{_MASS})\s*\)\s+yield\b", re.I,
)
_CHARACTERIZATION_FIELDS = (
    rf"(?P<mass>{_MASS})\s*,\s*(?P<value>{_PERCENT})\s+yield"
    rf"\s*,\s*(?P<ee>{_PERCENT})\s+e\.?\s*e\.?(?![a-z])"
)
_CHARACTERIZATION_FORM_OUTCOME = re.compile(rf"^{_COMPOUND_FORM}\s*,\s*{_CHARACTERIZATION_FIELDS}", re.I)
_LABELED_CHARACTERIZATION = re.compile(
    rf"^(?P<label>{_LABEL})\s*:\s*{_COMPOUND_FORM}\s*[,;]\s*"
    r"(?:m\.?p\.?\s*\d+(?:\.\d+)?\s*[-−–]\s*\d+(?:\.\d+)?\s*°?\s*C\s*;\s*)?"
    rf"{_CHARACTERIZATION_FIELDS}"
    r"\s*;\s*\[α\]\s*D\b", re.I,
)
_TITLE_COMPOUND_MEASUREMENTS = re.compile(
    rf"\bto\s+yield\s+the\s+title\s+compound\s+as\s+{_COMPOUND_FORM}\s*"
    rf"\(\s*(?P<mass>{_MASS})\s*,\s*(?P<value>{_PERCENT})\s*,\s*"
    rf"(?P<amount>\d+(?:\.\d+)?\s*(?:[µμu]mol|mmol|mol))\s*,\s*(?P<ee>{_PERCENT})\s+ee\s*\)", re.I,
)
_CHARACTERIZATION_START = re.compile(r"^(?:(?:\d+)?[A-Z]\s*NMR|HPLC|HRMS)\b", re.I)
_NAMED_HEADING_YIELD = re.compile(rf"^Yield\s*:\s*(?P<value>{_PERCENT})\s*\((?P<mass>{_MASS})\)", re.I)
_MASS_FIRST_YIELD = re.compile(rf"^Yield\s*:\s*(?P<mass>{_MASS})\s*,\s*(?P<value>{_PERCENT})(?=\s*[;.,])", re.I)
_PROCESS_COMPARISON = re.compile(
    rf"\byields\s+of\s+(?P<label>{_LABEL})\s*\(\s*"
    rf"(?P<first>{_PERCENT})\s+in\s+(?P<first_mode>batch|flow)\s+vs\.?\s+"
    rf"(?P<second>{_PERCENT})\s+in\s+(?P<second_mode>batch|flow)\s*\)", re.I,
)
_PROCESS_SPECULATION = re.compile(r"\b(?:predicted|estimated|expected|theoretical|hypothetical|would|could|might)\b", re.I)
_CHEMICAL_LOCANT = re.compile(r"(?<!\d)\d{1,2}(?:,\d{1,2})*-[a-z(]", re.I)
_ENTRY_HEADING = re.compile(r"^(?P<name>.+?)\s*\((?P<table>Table\s+S?\d+),\s*entry\s+(?P<entry>\d+[a-z]?)\)\.?$", re.I)
_TITLE_COMPOUND = re.compile(
    rf"\b(?:afford(?:ed)?|giv(?:e|en)|gave|provid(?:e|ed)|furnish(?:ed)?)\s+the\s+title compound\s+as\s+"
    rf"(?:an?\s+)?[a-z -]{{1,40}}\(\s*(?P<mass>{_MASS})\s*,\s*(?P<value>{_PERCENT})\s*\)", re.I,
)
_LETTERED_HEADING = re.compile(r"^\d+(?:\.\d+)+\.?\s+.+\(([A-Z]\d{1,3})\)\.?$")
_NAMED_YIELD = re.compile(
    rf"\b(?P<label>[a-z]\d{{1,3}})\s+was\s+(?:obtained|isolated)\s+"
    rf"with\s+the\s+yield\s+of\s+(?P<value>{_PERCENT})(?!\w)", re.I,
)
_ISOLATED_COMPOUND = re.compile(
    rf"^Compound\s+(?P<label>s?[1-9]\d{{0,2}}[a-z]{{0,3}}(?:-[a-z]{{1,3}})?)\s+"
    rf"was\s+isolated\s+in\s+(?P<value>{_PERCENT})\s+yield\s*"
    rf"\(\s*(?P<mass>{_MASS})\s*\)", re.I,
)
_PURIFIED_COMPOUND = re.compile(
    rf"\byielded\s+(?P<label>s?[1-9]\d{{0,2}}[a-z]{{0,3}})\s*"
    rf"\(\s*(?P<mass>{_MASS})\s*,\s*(?P<value>{_PERCENT})\s*\)"
    r"(?=\s+as\s+(?:a|an)\s+[a-z -]{1,40}\.)", re.I,
)
_PRODUCT_WITH_EE = re.compile(
    rf"\bto\s+give\s+compound\s+(?P<label>{_LABEL})\s+as\s+[a-z -]{{2,40}}?\s+in\s+"
    rf"(?P<value>{_PERCENT})\s+yield\s*\(\s*(?P<mass>{_MASS})\s*\)\.\s+"
    rf"The\s+enantiomeric\s+excess\s+was\s+determined\s+to\s+be\s+(?P<ee>{_PERCENT})\s+ee\b", re.I,
)
_PURIFICATION_STEP = re.compile(r"\b(?:purification|purified)\s+by\s+(?:flash\s+)?column\s+chromatography\b", re.I)
_SHORTHAND_YIELD = re.compile(
    rf"^(?P<name>.+?)\s*\((?P<label>{_LABEL})\)\s*:\s*H\s*=\s*(?P<value>{_PERCENT})(?=\s*[.;]|\s*$)", re.I,
)
_SCOPE_TABLE_TITLE = re.compile(r"^Table\s+S?\d+[a-z]?\s*[:.]\s*Substrate scopes?\b", re.I)
_EXPLICIT_SCOPE_PAIR = re.compile(
    r"(?<![\w/-])(?P<label>s?[1-9]\d{0,2}[a-z]{1,3})\s*:\s*(?P<yield>\d{1,3}(?:\.\d+)?\s*%)\s+"
    r"yield[a-z]?\s*,\s*(?P<ee>\d{1,3}(?:\.\d+)?\s*%)\s+"
    r"e\.\s*e\.[a-z]?(?!\w)", re.I,
)
_MULTISTEP_LABEL = rf"(?P<printed_label>(?:\(±\)[-‐‑–−])?(?P<label>{_LABEL}[a-z]{{0,2}}))"
_MULTISTEP_MASS_AND_YIELD = (
    rf"\(\s*(?P<mass>{_MASS})\s*,\s*(?P<yield>{_PERCENT})\s+"
    r"(?P<basis>over\s+(?:[2-9]|[1-9]\d)\s+steps)\s*\)"
)
_MULTISTEP_COMPOUND = re.compile(
    rf"\b(?:afford(?:ed|ing)?|yield(?:ed|ing)?|furnish(?:ed|ing)?)\s+compound\s+"
    rf"{_MULTISTEP_LABEL}\s*{_MULTISTEP_MASS_AND_YIELD}", re.I,
)
_MULTISTEP_OBTAINED = re.compile(
    rf"(?<![\w/-]){_MULTISTEP_LABEL}\s+was\s+obtained\s+as\s+{_COMPOUND_FORM}\s*"
    rf"{_MULTISTEP_MASS_AND_YIELD}", re.I,
)
_EZ_MIXTURE = r"(?P<ratio>\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?)\s+mixture\s+of\s+E-\s+and\s+Z[-‐‑–]isomers"
_MULTISTEP_EZ_MIXTURE = re.compile(
    rf"\bobtaining\s+(?P<mass>{_MASS})\s+of\s+product\s+(?P<label>{_LABEL})\s+as\s+a\s+{_EZ_MIXTURE}"
    rf"\s*\(\s*(?P<yield>{_PERCENT})\s+yield\s*,\s*"
    r"(?P<basis>over\s+(?:two|three|four|five|six|seven|eight|nine|[2-9]|[1-9]\d)\s+steps)\s*\)",
    re.I,
)
_CRUDE_EZ_MIXTURE = re.compile(
    rf"\b(?P<mass>{_MASS})\s+of\s+(?P<basis>crude)\s+(?:[a-z0-9,()\-]+\s+){{1,7}}?"
    rf"(?P<label>{_LABEL})\s+were\s+obtained\s+as\s+a\s+{_EZ_MIXTURE}"
    rf"\s*,\s*which\s+were\s+used\s+in\s+the\s+next\s+step\s+without\s+further\s+purification"
    rf"\s*\(\s*(?P<yield>{_PERCENT})\s+yield\s*\)",
    re.I,
)
_DIASTEREOMER_PATTERN = (
    r"(?P<{side}_quote>(?P<{side}_label>[1-9]\d{{0,2}}[a-z]{{1,3}})\s+as\s+the\s+{side}"
    r"(?:\s+isolated)?\s+diastereomer\s*\(\s*(?P<{side}_mass>{mass})\s*,\s*"
    r"(?P<{side}_amount>\d+(?:\.\d+)?\s*(?:[µμu]mol|mmol|mol))\s*,\s*"
    r"(?P<{side}_yield>{percent})\s+yield\s*,\s*(?P<{side}_ee>{percent})\s+ee\s*\))"
)
_DIASTEREOMER_PAIR = re.compile(
    r"\b(?:yield(?:ed|ing)?|afford(?:ed|ing)?|gave|furnish(?:ed|ing)?)\s+"
    + _DIASTEREOMER_PATTERN.format(side="first", mass=_MASS, percent=_PERCENT)
    + r"\s+and\s+(?:the\s+)?"
    + _DIASTEREOMER_PATTERN.format(side="second", mass=_MASS, percent=_PERCENT),
    re.I,
)
_DIASTEREOMER_COMBINED = re.compile(
    rf"(?:\s+both\s+as\s+[a-z -]{{1,40}})?\s*\.\s*(?P<quote>Combined yield:\s*"
    rf"(?P<mass>{_MASS})\s*,\s*(?P<amount>\d+(?:\.\d+)?\s*(?:[µμu]mol|mmol|mol))\s*,\s*"
    rf"(?P<yield>{_PERCENT}))\s*\.",
    re.I,
)


def native_si_rules_sha256():
    """Identify the rules that produced the cached native observations."""
    return sha256(Path(__file__).read_bytes()).hexdigest()


def _read_diastereomer_pair(line, following, previous, doc_tag, page, evidence):
    text = " ".join((line, *following))
    for pair in _DIASTEREOMER_PAIR.finditer(text):
        if pair.start() >= len(line):
            break
        if _UNMEASURED.search(f"{previous} {line[:pair.start()]}"):
            continue
        sides = ("first", "second")
        labels = [pair[f"{side}_label"].lower() for side in sides]
        if labels[0] == labels[1] or any(
                float(pair[f"{side}_{role}"].lstrip("<>≤≥ ").rstrip("%").strip()) > 100
                for side in sides for role in ("yield", "ee")):
            continue
        for side, label in zip(sides, labels, strict=True):
            row = _yield_row([label], pair[f"{side}_yield"], doc_tag, page,
                             {**evidence, "quote": pair[f"{side}_quote"], "source_kind": "procedure"})
            row["additional_info"].append({"role": "ee", "text": pair[f"{side}_ee"]})
            row["conditions"] = [{"role": field, "text": pair[f"{side}_{field}"]} for field in ("mass", "amount")]
            yield row
        combined = _DIASTEREOMER_COMBINED.match(text[pair.end():])
        if combined and float(combined["yield"].lstrip("<>≤≥ ").rstrip("%").strip()) <= 100:
            row = _yield_row(labels, combined["yield"], doc_tag, page,
                             {**evidence, "quote": combined["quote"], "source_kind": "procedure"}, "combined")
            row["conditions"] = [{"role": field, "text": combined[field]} for field in ("mass", "amount")]
            yield row


def _named_product_mass_outcomes(lines, previous, evidence, doc_tag, page):
    text = " ".join(lines)
    for pattern in (_AFFORDED_WITH_YIELD_AND_MASS, _OBTAINED_WITH_MASS, _PROCEDURE_NAMED_ISOLATE,
                    _AFFORDED_SUBSTITUTED_PRODUCT):
        for match in pattern.finditer(text):
            if match.start() >= len(lines[0]):
                break
            prefix = f"{previous} {text[:match.start()]}".rsplit(". ", 1)[-1]
            value = match["value"]
            if (_PROCESS_SPECULATION.search(prefix) or _UNMEASURED.search(prefix)
                    or (pattern is _AFFORDED_SUBSTITUTED_PRODUCT and not _EXPLICIT_PURIFICATION.search(prefix))
                    or float(value.lstrip("<>≤≥ ").rstrip("%").strip()) > 100):
                continue
            label = match["label"].lower()
            row = _yield_row([label], value, doc_tag, page,
                             {**evidence, "quote": match[0], "source_kind": "procedure"}, "isolated")
            fields = match.groupdict()
            row["conditions"] = [{"role": field, "text": fields[field]}
                                 for field in ("mass", "amount") if fields.get(field)]
            yield row


def _title_compound_measurement(lines, index, evidence, doc_tag, page):
    match = _TITLE_COMPOUND_MEASUREMENTS.search(" ".join(lines[index:index + 3]))
    if not match or match.start() >= len(lines[index]):
        return None
    clause_start = f"{lines[index - 1] if index else ''} {lines[index][:match.start()]}".rsplit(". ", 1)[-1]
    if (_PROCESS_SPECULATION.search(clause_start) or _UNMEASURED.search(clause_start)
            or any(float(match[key].lstrip("<>≤≥ ").rstrip("%").strip()) > 100 for key in ("value", "ee"))):
        return None
    for heading_index in range(index - 1, max(-1, index - 13), -1):
        text = lines[heading_index]
        if _CHARACTERIZATION_START.search(text):
            break
        heading = _CHARACTERIZATION_HEADING.fullmatch(text)
        if heading and not _PROSE.search(heading["name"]) and _CHEMICAL_LOCANT.search(heading["name"]):
            row = _yield_row([heading["label"].lower()], match["value"], doc_tag, page,
                             {**evidence, "quote": match[0], "source_kind": "procedure",
                              "product_heading": text, "heading_page": page, "heading_line": heading_index + 1},
                             "isolated")
            row["conditions"] = [{"role": field, "text": match[field]} for field in ("mass", "amount")]
            row["additional_info"].append({"role": "ee", "text": match["ee"]})
            return row
    return None


def _separate_isomer_measurements(lines, previous, evidence, doc_tag, page):
    text = " ".join(lines)
    matches = sorted(
        (match for pattern in (_SEPARATELY_ISOLATED_ISOMERS, _MASS_FIRST_ISOLATED_ISOMERS)
         for match in pattern.finditer(text) if match.start() < len(lines[0])),
        key=lambda match: match.start(),
    )
    for match in matches:
        prefix = f"{previous} {text[:match.start()]}".rsplit(". ", 1)[-1]
        if (_PROCESS_SPECULATION.search(prefix) or _UNMEASURED.search(prefix)
                or not _EXPLICIT_PURIFICATION.search(prefix)
                or match["first_isomer"].casefold() == match["second_isomer"].casefold()
                or any(float(match[f"{side}_value"].lstrip("<>≤≥ ").rstrip("%").strip()) > 100
                       for side in ("first", "second"))):
            continue
        for side in ("first", "second"):
            label = f'{match[f"{side}_isomer"].lower()}-{match["label"].lower()}'
            row = _yield_row([label], match[f"{side}_value"], doc_tag, page,
                             {**evidence, "quote": match[0], "source_kind": "procedure"}, "isolated")
            row["conditions"] = [{"role": "mass", "text": match[f"{side}_mass"]}]
            yield row


def _multistep_measurements(lines, previous, evidence, doc_tag, page):
    text = " ".join(lines)
    for pattern in (_MULTISTEP_COMPOUND, _MULTISTEP_OBTAINED):
        for match in pattern.finditer(text):
            if match.start() >= len(lines[0]):
                break
            prefix = f"{previous} {text[:match.start()]}".rsplit(". ", 1)[-1]
            if (_PROCESS_SPECULATION.search(prefix) or _UNMEASURED.search(prefix)
                    or float(match["yield"].lstrip("<>≤≥ ").rstrip("%").strip()) > 100):
                continue
            row = _yield_row([match["label"].lower()], match["yield"], doc_tag, page,
                             {**evidence, "quote": match[0], "source_kind": "procedure",
                              "printed_label": match["printed_label"]}, match["basis"])
            row["conditions"] = [{"role": "mass", "text": match["mass"]}]
            yield row


def _ez_mixture_measurements(lines, previous, evidence, doc_tag, page):
    text = " ".join(lines)
    for pattern in (_MULTISTEP_EZ_MIXTURE, _CRUDE_EZ_MIXTURE):
        match = pattern.search(text)
        if not match or match.start() >= len(lines[0]):
            continue
        prefix = f"{previous} {text[:match.start()]}".rsplit(". ", 1)[-1]
        if (_PROCESS_SPECULATION.search(prefix) or _UNMEASURED.search(prefix)
                or float(match["yield"].lstrip("<>≤≥ ").rstrip("%").strip()) > 100):
            continue
        row = _yield_row([match["label"].lower()], match["yield"], doc_tag, page,
                         {**evidence, "quote": match[0], "source_kind": "procedure"}, match["basis"])
        row["conditions"] = [{"role": "mass", "text": match["mass"]}]
        e, z = match["ratio"].split(":")
        row["additional_info"].append({"role": "selectivity", "basis": "Z/E", "text": f"{z.strip()}:{e.strip()}"})
        yield row


def collect_contextual_si_yields(pages, doc_tag):
    """Read measurements missed by the line-local rules, with their printed context."""
    for page, lines in enumerate(pages, 1):
        scope_title = next((line for line in lines[:8] if _SCOPE_TABLE_TITLE.match(line)), None)
        heading = None
        for index, line in enumerate(lines):
            evidence = {"line": index + 1, "source": "native PDF text"}
            if scope_title:
                for pair in _EXPLICIT_SCOPE_PAIR.finditer(line):
                    if any(float(pair[role].rstrip("%").strip()) > 100 for role in ("yield", "ee")):
                        continue
                    row = _yield_row([pair["label"].lower()], pair["yield"], doc_tag, page,
                                     {**evidence, "quote": pair[0], "table_caption": scope_title})
                    row["additional_info"].append({"role": "ee", "text": pair["ee"]})
                    yield row
            following = lines[index + 1] if index + 1 < len(lines) else ""
            previous = lines[index - 1] if index else ""
            yield from _named_product_mass_outcomes(lines[index:index + 3], previous, evidence, doc_tag, page)
            yield from _separate_isomer_measurements(lines[index:index + 3], previous, evidence, doc_tag, page)
            if title_measurement := _title_compound_measurement(lines, index, evidence, doc_tag, page):
                yield title_measurement
            characterization_text = f"{line} {following}"
            physical_quote = None
            if (re.search(r"\d\s*%\s*$", line) and re.fullmatch(r"\d{1,3}", following)
                    and index + 2 < len(lines)
                    and re.match(r"^e\.?\s*e\.?\s*;\s*\[α\]\s*D\b", lines[index + 2], re.I)):
                characterization_text = f"{line} {lines[index + 2]}"
                physical_quote = " ".join(lines[index:index + 3])
            labeled = _LABELED_CHARACTERIZATION.match(characterization_text)
            if labeled and all(float(labeled[key].lstrip("<>≤≥ ").rstrip("%").strip()) <= 100 for key in ("value", "ee")):
                row = _yield_row([labeled["label"].lower()], labeled["value"], doc_tag, page,
                                     {**evidence, "quote": physical_quote or labeled[0], "source_kind": "procedure"})
                row["conditions"] = [{"role": "mass", "text": labeled["mass"]}]
                row["additional_info"].append({"role": "ee", "text": labeled["ee"]})
                yield row
            characterization = (_CHARACTERIZATION_OUTCOME.match(characterization_text)
                                or _CHARACTERIZATION_FORM_OUTCOME.match(characterization_text))
            product_heading = _CHARACTERIZATION_HEADING.fullmatch(previous) if characterization else None
            values = characterization.groupdict() if characterization else {}
            if (product_heading and not _PROSE.search(product_heading["name"])
                    and _CHEMICAL_LOCANT.search(product_heading["name"])
                    and all(float(values[field].lstrip("<>≤≥ ").rstrip("%").strip()) <= 100
                            for field in ("value", "ee") if values.get(field))):
                basis = "isolated" if characterization.re is _CHARACTERIZATION_OUTCOME else None
                row = _yield_row([product_heading["label"].lower()], characterization["value"], doc_tag, page,
                                 {**evidence, "quote": f"{previous} {characterization[0]}",
                                  "source_kind": "procedure"}, basis)
                row["conditions"] = [{"role": "mass", "text": characterization["mass"]}]
                if values.get("ee"):
                    row["additional_info"].append({"role": "ee", "text": values["ee"]})
                yield row
            for purified in _PURIFIED_NAMED_CRUDE.finditer(" ".join(lines[index:index + 3])):
                if purified.start() >= len(line):
                    break
                prefix = f"{previous} {line[:purified.start()]}".rsplit(". ", 1)[-1]
                if (_PROCESS_SPECULATION.search(prefix) or _UNMEASURED.search(prefix)
                        or float(purified["value"].lstrip("<>≤≥ ").rstrip("%").strip()) > 100):
                    continue
                row = _yield_row([purified["label"].lower()], purified["value"], doc_tag, page,
                                 {**evidence, "quote": purified[0], "source_kind": "procedure"}, "isolated")
                row["conditions"] = [{"role": "mass", "text": purified["mass"]}]
                yield row
            isolated = _ISOLATED_COMPOUND.match(f"{line} {following}")
            if (isolated and not _PROCESS_SPECULATION.search(previous.rsplit(". ", 1)[-1])
                    and not _UNMEASURED.search(previous)
                    and float(isolated["value"].lstrip("<>≤≥ ").rstrip("%").strip()) <= 100):
                row = _yield_row([isolated["label"].lower()], isolated["value"], doc_tag, page,
                                 {**evidence, "quote": isolated[0], "source_kind": "procedure"}, "isolated")
                row["conditions"] = [{"role": "mass", "text": isolated["mass"]}]
                yield row
            for purified in _PURIFIED_COMPOUND.finditer(f"{line} {following}"):
                if purified.start() >= len(line):
                    break
                before_previous = lines[index - 2] if index > 1 else ""
                prefix = f"{before_previous} {previous} {line[:purified.start()]}".rsplit(". ", 1)[-1]
                if (not _PURIFICATION_STEP.search(prefix) or _PROCESS_SPECULATION.search(prefix)
                        or _UNMEASURED.search(prefix)
                        or float(purified["value"].lstrip("<>≤≥ ").rstrip("%").strip()) > 100):
                    continue
                row = _yield_row([purified["label"].lower()], purified["value"], doc_tag, page,
                                 {**evidence, "quote": purified[0], "source_kind": "procedure"}, "isolated")
                row["conditions"] = [{"role": "mass", "text": purified["mass"]}]
                yield row
            for product in _PRODUCT_WITH_EE.finditer(" ".join(lines[index:index + 3])):
                if product.start() >= len(line):
                    break
                prefix = f"{previous} {line[:product.start()]}".rsplit(". ", 1)[-1]
                if (_PROCESS_SPECULATION.search(prefix) or _UNMEASURED.search(prefix)
                        or any(float(product[key].lstrip("<>≤≥ ").rstrip("%").strip()) > 100 for key in ("value", "ee"))):
                    continue
                row = _yield_row([product["label"].lower()], product["value"], doc_tag, page,
                                 {**evidence, "quote": product[0], "source_kind": "procedure",
                                  "yield_quote": product[0][:product.end("value") - product.start()]})
                row["conditions"] = [{"role": "mass", "text": product["mass"]}]
                row["additional_info"].append({"role": "ee", "text": product["ee"]})
                yield row
            for comparison in _PROCESS_COMPARISON.finditer(f"{line} {following}"):
                if comparison.start() >= len(line):
                    break
                prefix = f"{previous} {line[:comparison.start()]}".rsplit(". ", 1)[-1]
                if (_PROCESS_SPECULATION.search(prefix)
                        or comparison["first_mode"].lower() == comparison["second_mode"].lower()):
                    continue
                if any(float(comparison[side].lstrip("<>≤≥ ").rstrip("%").strip()) > 100
                       for side in ("first", "second")):
                    continue
                for side in ("first", "second"):
                    row = _yield_row([comparison["label"].lower()], comparison[side], doc_tag, page,
                                     {**evidence, "quote": comparison[0], "source_kind": "procedure"})
                    row["conditions"] = [{"role": "procedure", "text": comparison[f"{side}_mode"].lower()}]
                    yield row
            yield from _multistep_measurements(lines[index:index + 3], previous, evidence, doc_tag, page)
            yield from _ez_mixture_measurements(lines[index:index + 3], previous, evidence, doc_tag, page)
            yield from _read_diastereomer_pair(line, lines[index + 1:index + 3],
                                               lines[index - 1] if index else "", doc_tag, page, evidence)
            if match := _ENTRY_HEADING.fullmatch(line) or _LETTERED_HEADING.fullmatch(line):
                heading = (index, line, match)
                continue
            if match := _SHORTHAND_YIELD.match(line):
                yield _yield_row([match["label"].lower()], match["value"], doc_tag, page, {
                    "quote": match[0], "line": index + 1, "source": "native PDF text",
                    "notation": "H",
                })
            if not heading:
                continue
            _, heading_text, header = heading
            if header.re is _ENTRY_HEADING:
                if index - heading[0] > 12:
                    continue
                match = _TITLE_COMPOUND.search(f"{previous} {line}")
                if not match or match.end() <= len(previous):
                    continue
                row = {
                    "entry": header["entry"], "doc": doc_tag, "page": page,
                    "products": [{"name": header["name"], "label": None}],
                    "source_reference": f'{header["table"]}, entry {header["entry"]}',
                    "additional_info": [{"role": "yield", "text": match["value"]}],
                    "conditions": [{"role": "mass", "text": match["mass"]}],
                }
            else:
                match = _NAMED_YIELD.search(line)
                if not match or match["label"].casefold() != header[1].casefold():
                    continue
                row = _yield_row([header[1].lower()], match["value"], doc_tag, page, {})
            row["evidence"] = {"quote": match[0], "line": index + 1, "product_heading": heading_text,
                               "heading_page": page, "source": "native PDF text", "source_kind": "procedure"}
            yield row
            heading = None


def _procedure_fields(prefix, variant):
    """Bind common fields only when a procedure does not name competing variants."""
    fields = []
    scales = {scale[1].casefold(): scale for scale in _SCALE.finditer(prefix)}
    if len(scales) == 1:
        scale = next(iter(scales.values()))
        fields.append({"role": "scale", "text": scale[1], "quote": scale[0]})
    variants = {v[0].casefold(): v[0] for v in _VARIANT.finditer(prefix)}
    if not variant and len(variants) == 1:
        variant = next(iter(variants.values()))
    if variant:
        fields.append({"role": "variant", "text": variant})
    isolation = _PRECIPITATION.search(prefix)
    if isolation and (not variants or variant and set(variants) == {variant.casefold()}):
        fields.append({"role": "isolation", "text": isolation[0], "quote": isolation[0]})
    return fields


def link_si_products(rows, registry):
    """Attach document-level structure provenance to explicitly labeled SI products."""
    for row in rows:
        for product in row["products"]:
            entry = registry.get(product.get("label"))
            if entry and not entry.get("ambiguous") and not entry.get("conflicts"):
                product["smiles"] = entry["smiles"]
                product["smiles_source"] = "label registry"
                product["label_structure_from"] = {
                    key: entry[key] for key in ("origin", "figure_id", "named_in") if entry.get(key)
                }
                if entry["origin"] == "named" and (source := entry.get("named_source")):
                    product["label_structure_from"]["named_source"] = source


def _inline_yield(text, previous, next_text, emphasized):
    """Recognize a printed compound heading with its immediately stated yield."""
    match = _INLINE_YIELD.match(text) or _INLINE_YIELD.match(f"{text}\n{next_text}")
    if match:
        name = match["name"].strip() or previous
        if not re.search(r"[A-Za-z]{4}", name) or _PROSE.search(name):
            return None
        label = match["label"].lower()
        if re.search(rf"(?<!\w){re.escape(label)}(?!\w)", emphasized, re.I):
            quote = match[0] if match["name"].strip() else f"{previous}\n{match[0]}"
            return label, match["value"].strip(), quote, match["basis"]
    return None


def _yield_row(labels, value, doc_tag, page_number, evidence, basis=None):
    measurement = {"role": "yield", "text": value}
    if basis:
        measurement["basis"] = basis
    return {"entry": "/".join(labels), "doc": doc_tag, "page": page_number,
            "products": [{"label": label} for label in labels],
            "additional_info": [measurement], "evidence": evidence}


def _emphasized(line, is_bold):
    return "".join(c["text"] if is_bold(c["fontname"]) else " " for c in line["chars"])


def _adjacent(first, second):
    return (first is not None and second is not None and "bottom" in first and "top" in second
            and 0 <= second["top"] - first["bottom"] <= 1.5 * (first["bottom"] - first["top"]))


def _heading_yield(line, previous_line, is_bold, doc_tag, page_number):
    if not _adjacent(previous_line, line):
        return None
    heading_text = previous_line["text"].strip()
    heading = _QUANTITY_HEADING.fullmatch(heading_text)
    text = line["text"].strip()
    quantities = _HEADING_QUANTITIES.fullmatch(text)
    if not heading or not quantities or not re.search(r"[A-Za-z]{4}", heading["name"]) or _PROSE.search(heading["name"]):
        return None
    label = heading["label"].lower()
    if not re.search(rf"(?<!\w){re.escape(label)}(?!\w)", _emphasized(previous_line, is_bold), re.I):
        return None
    evidence = {"quote": text, "product_heading": heading_text, "heading_page": page_number}
    row = _yield_row([label], quantities["value"], doc_tag, page_number, evidence)
    row["conditions"] = [{"role": field, "text": quantities[field]} for field in ("mass", "amount")]
    return row


def _product_heading_characterization_yield(line, previous_line, doc_tag, page_number):
    """Bind an explicit Product heading to its immediately following characterization."""
    if previous_line is None or not ({"top", "bottom"} <= previous_line.keys() and "top" in line):
        return None
    heading_text = previous_line["text"].strip()
    heading = _PRODUCT_LABEL_HEADING.fullmatch(heading_text)
    text = line["text"].strip()
    measurement = _PRODUCT_CHARACTERIZATION_YIELD.match(text)
    if (not heading or not measurement or not 0 <= line["top"] - previous_line["bottom"] <= 55
            or not _CHARACTERIZATION.search(text[measurement.end():])
            or float(measurement["value"].rstrip("% ")) > 100):
        return None
    row = _yield_row([heading["label"].lower()], measurement["value"], doc_tag, page_number,
                     {"quote": measurement[0], "product_heading": heading_text, "heading_page": page_number,
                      "source": "native PDF text", "source_kind": "characterization"})
    row["conditions"] = [{"role": "mass", "text": measurement["mass"]}]
    return row


def _named_heading_yield(line, previous_line, is_bold, doc_tag, page_number):
    if not _adjacent(previous_line, line):
        return None
    text = line["text"].strip()
    measurement = _NAMED_HEADING_YIELD.match(text)
    if not measurement or not _CHARACTERIZATION.search(text[measurement.end():]):
        return None
    name = previous_line["text"].strip()
    if (_QUANTITY_HEADING.fullmatch(name) or _PROSE.search(name) or not _CHEMICAL_LOCANT.search(name)
            or "".join(name.split()) != "".join(_emphasized(previous_line, is_bold).split())):
        return None
    name_x = previous_line.get("x0")
    yield_x = line.get("x0")
    if name_x is None or yield_x is None or abs(name_x - yield_x) > 5:
        return None
    value = measurement["value"]
    if float(value.lstrip("<>≤≥ ").removesuffix("%")) > 100:
        return None
    return {"entry": None, "doc": doc_tag, "page": page_number, "products": [{"name": name, "label": None}],
            "additional_info": [{"role": "yield", "text": value}],
            "conditions": [{"role": "mass", "text": measurement["mass"]}],
            "evidence": {"quote": measurement[0], "product_heading": name, "heading_page": page_number,
                         "source": "native PDF text", "source_kind": "procedure", "binding": "printed_product_name"}}


def _mass_first_heading_yield(line, previous_line, is_bold, doc_tag, page_number):
    if previous_line is None:
        return None
    heading_text = previous_line["text"].strip()
    heading = _QUANTITY_HEADING.fullmatch(heading_text)
    measurement = _MASS_FIRST_YIELD.match(line["text"].strip())
    if not heading or not heading_text.endswith(":") or not measurement:
        return None
    if not _CHEMICAL_LOCANT.search(heading["name"]) or _PROSE.search(heading["name"]):
        return None
    if not ({"top", "x0"} <= line.keys() and {"bottom", "x0"} <= previous_line.keys()):
        return None
    if not (0 <= line["top"] - previous_line["bottom"] <= 200 and abs(line["x0"] - previous_line["x0"]) <= 5):
        return None
    if "".join(_emphasized(previous_line, is_bold).split()) != "".join(heading_text.split()):
        return None
    if not _emphasized(line, is_bold).lstrip().lower().startswith("yield:"):
        return None
    if float(measurement["value"].lstrip("<>≤≥ ").rstrip("%").strip()) > 100:
        return None
    evidence = {"quote": measurement[0], "product_heading": heading_text, "heading_page": page_number,
                "source": "native PDF text", "source_kind": "procedure"}
    row = _yield_row([heading["label"].lower()], measurement["value"], doc_tag, page_number, evidence)
    row["conditions"] = [{"role": "mass", "text": measurement["mass"]}]
    return row


def _prose_yields(text, line, previous_line, next_line, is_bold, extended=False, before_previous=None):
    """Bind an explicitly identified product to the yield in the same nearby clause."""
    following = next_line["text"].strip() if _adjacent(line, next_line) else ""
    preceding = previous_line["text"].strip() + "\n" if _adjacent(previous_line, line) else ""
    clause = f"{text}\n{following}"
    quantities = _NAMED_PROSE_QUANTITIES if extended else _PROSE_QUANTITIES
    matches = sorted([*_PROSE_YIELD.finditer(clause), *quantities.finditer(clause)], key=lambda m: m.start())
    for match in matches:
        if match.start() >= len(text):
            break
        prefix = preceding + text[:match.start()]
        if _UNMEASURED.search(prefix):
            continue
        label = match["label"].lower()
        label_line = line if match.start("label") < len(text) else next_line
        if re.search(rf"(?<!\w){re.escape(label)}(?!\w)", _emphasized(label_line, is_bold), re.I):
            basis = match.groupdict().get("basis")
            isolation_pattern = _PROCEDURE_ISOLATION if extended else _ISOLATION
            isolation = isolation_pattern.search(prefix) if match.re is quantities else None
            if extended and match.re is quantities and not isolation:
                isolation_context = prefix
                if (previous_line and before_previous and re.fullmatch(r"\d+(?:\s+\d+)*", previous_line["text"].strip())
                        and before_previous["top"] <= previous_line["top"] < before_previous["bottom"]
                        and before_previous.get("x0", 0) < previous_line.get("x0", 0) < before_previous.get("x1", 0)
                        and _adjacent(before_previous, line)):
                    # PDF text extraction can emit formula subscripts on a separate overlapping line.
                    isolation_context = before_previous["text"].strip() + "\n" + text[:match.start()]
                sentence = isolation_context.rsplit(". ", 1)[-1]
                if not _PROCESS_SPECULATION.search(sentence):
                    isolation = _DIRECT_COLUMN_ISOLATION.search(sentence)
            evidence = {"quote": match[0]}
            if isolation:
                basis = "isolated"
                evidence["basis_quote"] = isolation[0].strip()
            fields = []
            if extended and match.re is quantities:
                fields.extend({"role": field, "text": match[field]}
                              for field in ("mass", "amount") if match[field])
                if isolation:
                    fields.append({"role": "purification", "text": evidence["basis_quote"]})
                context = prefix
                if preceding and _adjacent(before_previous, previous_line):
                    context = before_previous["text"].strip() + "\n" + context
                if procedure := _GENERAL_PROCEDURE.search(context):
                    fields.extend([{"role": "procedure", "text": procedure[0]},
                                   {"role": "material", "text": procedure["material"]}])
                if dr := _DR.search(clause[match.end():].split(". ", 1)[0]):
                    fields.append({"role": "diastereomeric_ratio", "text": dr[0]})
            yield label, match["value"].strip(), evidence, basis, fields
            if not (extended and match.re is quantities and isolation):
                continue
            if _PROCESS_SPECULATION.search(prefix.rsplit(". ", 1)[-1]):
                continue
            coproduct = _FOLLOWING_ISOLATE.match(clause, match.end())
            if coproduct is None:
                continue
            other_label = coproduct["label"].lower()
            other_line = line if coproduct.start("label") < len(text) else next_line
            if other_label == label or not re.search(
                rf"(?<!\w){re.escape(other_label)}(?!\w)", _emphasized(other_line, is_bold), re.I,
            ):
                continue
            value = coproduct["value"].strip()
            if float(value.lstrip("<>≤≥ ").rstrip("%").strip()) > 100:
                continue
            other_evidence = {"quote": coproduct["quote"], "basis_quote": evidence["basis_quote"]}
            other_fields = [{"role": field, "text": coproduct[field]}
                            for field in ("mass", "amount") if coproduct[field]]
            other_fields.append({"role": "purification", "text": evidence["basis_quote"]})
            yield other_label, value, other_evidence, "isolated", other_fields


def collect_si_yields(pages, doc_tag, is_bold, *, extended_quantities=False):
    """Read product headings and explicitly associated yields from native page text."""
    rows = []
    pending = None
    referenced = None
    previous_body = ""
    procedure_text = ""
    for page_number, page in enumerate(pages, 1):
        previous = ""
        lines = page.extract_text_lines()
        for index, line in enumerate(lines):
            text = line["text"].strip()
            emphasized = _emphasized(line, is_bold)
            reference = _CROSS_REFERENCE.match(text)
            if (reference and not _PROSE.search(reference["name"])
                    and re.search(rf"(?<!\w){re.escape(reference['label'])}(?!\w)", emphasized, re.I)):
                referenced = (reference["label"].lower(), page_number, line["top"], page.height, reference[0])
                pending = None
                previous_body = ""
                procedure_text = text[reference.end():]
            next_line = lines[index + 1] if index + 1 < len(lines) else None
            next_text = next_line["text"].strip() if next_line else ""
            inline = _inline_yield(text, previous, next_text, emphasized)
            if inline:
                label, value, quote, basis = inline
                rows.append(_yield_row([label], value, doc_tag, page_number, {"quote": quote}, basis))
                pending = None
                referenced = None
                previous = text
                continue
            heading = _HEADING.search(text)
            if heading:
                description = text[:heading.start()].strip()
                if not description and heading[2]:
                    description = previous
                label = heading[1].lower()
                if (re.search(r"[A-Za-z]{4}", description) and not _PROSE.search(description)
                        and re.search(rf"(?<!\w){re.escape(label)}(?!\w)", emphasized, re.I)):
                    pending = (label, page_number, line["top"], page.height, f"{description} {label}")
                    referenced = None

            previous_line = lines[index - 1] if index else None
            if extended_quantities:
                row = _product_heading_characterization_yield(line, previous_line, doc_tag, page_number)
                if row is None:
                    row = _heading_yield(line, previous_line, is_bold, doc_tag, page_number)
                if row is None:
                    row = _named_heading_yield(line, previous_line, is_bold, doc_tag, page_number)
                if row is None:
                    row = _mass_first_heading_yield(line, previous_line, is_bold, doc_tag, page_number)
                if row is not None:
                    rows.append(row)
                    pending = referenced = None
            before_previous = lines[index - 2] if index > 1 else None
            prose = list(_prose_yields(text, line, previous_line, next_line, is_bold,
                                       extended_quantities, before_previous))
            if prose:
                for label, value, evidence, basis, fields in prose:
                    row = _yield_row([label], value, doc_tag, page_number, evidence, basis)
                    if fields:
                        row["conditions"] = fields
                    rows.append(row)
                pending = None
                referenced = None
            if referenced and not _PAGE_MARKER.fullmatch(text):
                label, heading_page, top, height, heading_text = referenced
                nearby = ((heading_page == page_number and line["top"] - top <= 0.39 * height)
                          or (heading_page + 1 == page_number and top >= 0.58 * height
                              and line["top"] <= 0.4 * page.height))
                if nearby:
                    clause = f"{previous_body}\n{text}"
                    for match in _REFERENCED_YIELD.finditer(clause):
                        if match.end() <= len(previous_body):
                            continue
                        basis = "NMR" if match["basis"].upper().endswith("NMR") else "isolated"
                        evidence = {"quote": match[0], "product_heading": heading_text, "heading_page": heading_page}
                        row = _yield_row([label], match["value"].strip(), doc_tag, page_number, evidence, basis)
                        prefix = procedure_text[:-len(previous_body)] if previous_body else procedure_text
                        fields = _procedure_fields(prefix + clause[:match.start()], match["variant"])
                        if fields:
                            row["conditions"] = fields
                        rows.append(row)
                    if not reference:
                        procedure_text += "\n" + text
                if not nearby or _CHARACTERIZATION.search(text):
                    referenced = None
                previous_body = text
            value = _MEASURED_YIELD.search(text)
            if value:
                labels = re.split(r"\s*/\s*", value[2].lower()) if value[2] else []
                heading_evidence = {}
                if pending:
                    label, heading_page, top, height, heading_text = pending
                    nearby = ((heading_page == page_number and line["top"] - top <= 0.39 * height)
                              or (heading_page + 1 == page_number and top >= 0.58 * height
                                  and line["top"] <= 0.4 * page.height))
                    if nearby and (not labels or label in labels):
                        heading_evidence = {"product_heading": heading_text, "heading_page": heading_page}
                        if not labels:
                            labels = [label]
                if labels:
                    evidence = {"quote": value[0], **heading_evidence}
                    rows.append(_yield_row(labels, value[1], doc_tag, page_number, evidence))
                    pending = None
            previous = text
    return rows
