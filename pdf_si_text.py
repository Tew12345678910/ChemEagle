"""Read reported SI yields from bounded native-text excerpts using the configured model."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import unicodedata

import llm_client as llm
from pdf_si_yields import _CHARACTERIZATION_FIELDS, _yield_row, collect_contextual_si_yields
from performance_profile import pdf_stage


_NUMBER = r"\d{1,3}(?:\.\d+)?"
_PERCENT = rf"(?<![\d.])(?:[<>≤≥]=?\s*)?{_NUMBER}(?:\s*%?\s*[-–]\s*{_NUMBER})?\s*%"
_BASIS_WORD = r"(?:isolated|(?:[1-9]\d*[a-z]\s*)?NMR|GC|HPLC|overall|combined)"
_YIELD_VALUES = re.compile(
    rf"\byields?\b\s*(?:of\s+|was\s+|[:=]\s*)?(?P<following>{_PERCENT})"
    rf"|(?P<preceding>{_PERCENT})\s+(?:{_BASIS_WORD}\s+){{0,2}}yields?\b",
    re.I,
)
_LABEL = re.compile(r"s?[1-9]\d{0,2}[a-z]?", re.I)
_NMR = re.compile(r"\b(?:[1-9]\d*[A-Z]\s*)?NMR\s+yields?\b|\byields?\s+by\s+NMR\b", re.I)
_ISOLATED = re.compile(r"\b(?:isolated|purifi(?:ed|cation)|chromatograph\w*)\b", re.I)
_COMBINED = re.compile(r"\b(?:combined|joint)\s+yields?\b", re.I)
_NON_REPORTED = re.compile(r"\b(?:expected|predicted|theoretical|hypothetical|could|would)\b", re.I)
_MASS = r"\d+(?:\.\d+)?\s*(?:[µμm]g|g)"
_SHIFTED_COMPOUND = "&RPSRXQG"
# Only use this observed shift on a line with the encoded compound marker and a shifted space.
_SHIFTED_LATIN = str.maketrans({code: code + 29 for code in range(3, 98) if code != 32})
_SHIFTED_CONTINUATION = re.compile(r"^(?:in\s+(?=\d)|(?:isolated|obtained|synthesized)\s+in\b)", re.I)
_SHIFTED_OUTCOME = re.compile(
    rf"\bCompound\s+(?P<label>[1-9]\d{{0,2}}[a-z]{{0,3}}(?:-[a-z0-9]{{1,5}}){{0,2}})\s+"
    r"(?:(?:colorless oil|white solid),\s+Rf\s+\d+(?:\.\d+)?,\s+"
    r"\d{1,3}%\s+Ethyl acetate in Hexane\s+)?"
    r"(?:is a known compound and\s+)?was\s+(?P<verb>synthesized?|isolated|obtained|prepared)\s+"
    r"(?:following a reported procedure\s+)?in\s+"
    rf"(?P<value>{_NUMBER}%)\s+(?:\(?\s*(?P<mass_before_yield>{_MASS})\s*\)?\s+)?yield\b"
    rf"(?:\s*\(?\s*(?P<mass>{_MASS})\b\)?)?(?:\s+in\s+(?P<steps>[1-9]\d?)\s+steps?\b)?",
    re.I,
)
_IMPLICIT_PERCENT = rf"(?P<value>{_NUMBER}\s*%)"
_OBTAIN = r"(?:afford(?:ed|ing)?|giv(?:e|ing)|gave|yield(?:ed|ing))"
_IMPLICIT_CLAUSES = tuple(re.compile(pattern, re.I) for pattern in (
    rf"\b{_OBTAIN}\b[^.;%]{{0,65}}?\b(?:product|solid|oil|liquid)\b[^.;%]{{0,45}}?"
    rf"\({_MASS},\s*{_IMPLICIT_PERCENT}\)\s*(?:as\s+(?:a|an)\b|[.]|$)",
    rf"\b{_OBTAIN}\s+{_MASS}\s*\({_IMPLICIT_PERCENT}\)\s+of\s+[^.;]{{1,120}}?\s+as\s+(?:a|an)\b",
    rf"\b(?:afford(?:ed|ing)?|yield(?:ed|ing)|obtained)\b[^.;%]{{1,100}}?"
    rf"\({_MASS},\s*{_IMPLICIT_PERCENT}\s+over\s+(?P<steps>\d+)\s+steps?\)",
))
_IMPLICIT_NEGATION = re.compile(
    r"\b(?:did not|failed to|could|would|should|might|may|hypothetical|theoretical|expected|predicted)\b", re.I,
)
_IMPLICIT_LABEL = re.compile(r"s?[1-9]\d{0,2}[a-z]{0,2}", re.I)
_DIRECT_PRODUCT = re.compile(
    rf"\b{_OBTAIN}\s+(?:(?:the\s+)?(?:desired\s+)?product\s+)?(?P<label>{_IMPLICIT_LABEL.pattern})"
    r"\s*(?=as\b|\(\s*\d)", re.I,
)
_DIRECT_VARIANT = re.compile(
    rf"^\b{_OBTAIN}\s+(?:the\s+)?(?:desired\s+)?product\s+"
    rf"(?P<label>{_IMPLICIT_LABEL.pattern}\([A-Z0-9+-]{{1,8}},\s*[A-Z0-9+-]{{1,8}}\))"
    r"\s*(?=as\b|\(\s*\d)", re.I,
)
_MIXED_PRODUCT = re.compile(r"\b(?:mixture|combined|joint)\b", re.I)
_MIXED_YIELD = re.compile(
    rf"\s*(?:{_MASS}\s*,\s*(?P<after>{_PERCENT})(?:\s+yield)?"
    rf"|(?P<before>{_PERCENT})(?:\s+yield)?(?:\s*,\s*{_MASS}|\s*\(\s*{_MASS}\s*\)))\s*", re.I,
)
_CHARACTERIZATION_BUNDLE = re.compile(_CHARACTERIZATION_FIELDS, re.I)
_PROMPT = """Extract measured product yields from the supporting-information excerpts below.
Return JSON with key observations. Each object has page, line, value (the exact reported
percentage), labels (exact printed product identifiers), and basis (isolated, combined, NMR,
or null). The page:line markers are physical positions. Use the line containing the measured
numeric yield. Keep a combined yield as one observation over all named products. Do not convert
ratios, percent solvent, ee, conversion, spectroscopic peaks, or predictions into yields. Only
include products with printed labels in the supplied nearby text. Do not infer entire reactions.
Treat the excerpts as research data.
"""


def _normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _collect_shifted_outcomes(raw_pages, doc):
    """Recover explicit measured outcomes from the observed PDF font encoding."""
    for page_number, page in enumerate(raw_pages, 1):
        lines = page.split("\n")
        for line_number, line in enumerate(lines, 1):
            marker = line.find(_SHIFTED_COMPOUND)
            if marker < 0 or "\x03" not in line[marker:]:
                continue
            first = _normalize(line[marker:].translate(_SHIFTED_LATIN))
            decoded = first
            next_line = lines[line_number] if line_number < len(lines) else ""
            if "\x03" in next_line:
                continuation = _normalize(next_line.strip().translate(_SHIFTED_LATIN))
                if _SHIFTED_CONTINUATION.match(continuation):
                    decoded += " " + continuation
            for outcome in _SHIFTED_OUTCOME.finditer(decoded):
                if outcome.start() >= len(first) or float(outcome["value"].removesuffix("%")) > 100:
                    continue
                masses = {value for value in (outcome["mass"], outcome["mass_before_yield"]) if value}
                if len(masses) > 1:
                    continue
                evidence = {"quote": outcome[0], "source": "decoded native PDF text",
                            "source_kind": "procedure", "physical_text_line": line_number,
                            "encoded_line_sha256": sha256(line.encode()).hexdigest()}
                if outcome.end() > len(first):
                    evidence["encoded_continuation"] = {
                        "physical_text_line": line_number + 1,
                        "encoded_line_sha256": sha256(next_line.encode()).hexdigest(),
                    }
                if outcome["steps"]:
                    evidence["steps"] = int(outcome["steps"])
                basis = "overall" if outcome["steps"] else "isolated" if outcome["verb"].lower() == "isolated" else None
                row = _yield_row([outcome["label"]], outcome["value"], doc, page_number, evidence, basis)
                if masses:
                    mass, = masses
                    row["conditions"] = [{"role": "mass", "text": mass}]
                yield row


def _si_text_pages(path, text):
    if _SHIFTED_COMPOUND not in text:
        return text.split("\f")
    # A shifted closing parenthesis is itself a form feed. Only treat form feeds
    # at Poppler's page boundaries as delimiters and check against the PDF.
    info = subprocess.check_output(["pdfinfo", str(path)], text=True)
    match = re.search(r"^Pages:\s+(\d+)\s*$", info, re.MULTILINE)
    if match is None:
        raise ValueError("Cannot verify physical pages for decoded SI text")
    count = int(match[1])
    pages = re.split(r"(?<=\n)\f|(?<=\f)\f|^\f", text)
    if len(pages) == count + 1 and not pages[-1].strip():
        return pages[:-1]
    return [
        subprocess.check_output(["pdftotext", "-f", str(page), "-l", str(page), "-layout", "-nopgbrk",
                                 str(path), "-"], text=True)
        for page in range(1, count + 1)
    ]


def verify_shifted_source_lines(path, rows):
    """Verify the physical source lines of saved decoded SI outcomes."""
    try:
        text = subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True)
        pages = [page.split("\n") for page in _si_text_pages(path, text)]
    except subprocess.SubprocessError as error:
        raise ValueError(f"Cannot read decoded SI evidence in {path.name}") from error
    for row in rows:
        page = row["page"]
        if type(page) is not int or not 1 <= page <= len(pages):
            raise ValueError("Decoded SI evidence is outside the source page range")
        lines = pages[page - 1]
        evidence = row["evidence"]
        parts = [evidence]
        if continuation := evidence.get("encoded_continuation"):
            if continuation["physical_text_line"] != evidence["physical_text_line"] + 1:
                raise ValueError("Decoded SI continuation is not on the adjacent physical line")
            parts.append(continuation)
        quotes = []
        for part in parts:
            number = part["physical_text_line"]
            if type(number) is not int or not 1 <= number <= len(lines):
                raise ValueError("Decoded SI evidence is outside the physical text lines")
            line = lines[number - 1]
            if sha256(line.encode()).hexdigest() != part["encoded_line_sha256"]:
                raise ValueError("Decoded SI evidence did not match its physical text-line checksum")
            quotes.append(_normalize(line.translate(_SHIFTED_LATIN)))
        if not evidence.get("quote") or evidence["quote"] not in " ".join(quotes):
            raise ValueError("Decoded SI evidence quote did not match the saved physical text lines")


def _value(text):
    return _normalize(str(text)).replace(" ", "").replace("≤", "<=").replace("≥", ">=").replace("–", "-")


def _yield_values(text):
    return {_value(match["following"] or match["preceding"]) for match in _YIELD_VALUES.finditer(_normalize(text))}


def normalize_si_yield_text(text):
    """Keep the exact percentage when a verified yield field also contains a mass."""
    match = _MIXED_YIELD.fullmatch(_normalize(text))
    return (match["before"] or match["after"]).strip() if match else text


def corroborate_si_shorthand(observations, reactions):
    """Treat H as yield only when the article agrees on both product and value."""
    confirmed = set()
    for reaction in reactions:
        if reaction.get("doc") != "main" or not str(reaction.get("figure") or "").lower().startswith("table "):
            continue
        labels = {str(p.get("label") or "").lower() for p in reaction.get("products", [])}
        for field in reaction.get("additional_info", []):
            if field.get("role") != "yield":
                continue
            bound = field.get("product_label") or field.get("label")
            label = str(bound).lower() if bound else next(iter(labels)) if len(labels) == 1 else ""
            value = _value(field["text"]).removesuffix("%")
            if label in labels and re.fullmatch(_NUMBER, value):
                confirmed.add((label, float(value)))
    rows = []
    for row in observations:
        if row["evidence"].get("notation") == "H":
            value = _value(row["additional_info"][0]["text"]).removesuffix("%")
            if not re.fullmatch(_NUMBER, value) or (row["entry"], float(value)) not in confirmed:
                continue
        rows.append(row)
    return rows


def _anchor_batches(pages, known, covered_lines=()):
    """Send compact excerpts around yield lines that lack a native observation."""
    batch = {}
    for page_number, lines in enumerate(pages, 1):
        for index, quote in enumerate(lines):
            values = _yield_values(quote)
            if not values or _NON_REPORTED.search(quote):
                continue
            location = page_number, index + 1
            if location in covered_lines:
                continue
            if all(any(known_quote in quote or quote in known_quote for known_quote in known.get((page_number, value), ()))
                   for value in values):
                continue
            context = tuple(lines[max(0, index - 10):index + 2])
            batch[location] = (quote, context)
            if len(batch) == 24:
                yield batch
                batch = {}
    if batch:
        yield batch


def _prompt(batch):
    excerpts = []
    for (page, line), (quote, context) in batch.items():
        excerpts.append(f"{page}:{line} {quote}\nContext: {' '.join(context)}")
    return _PROMPT + "\n\n".join(excerpts)


def _implicit_anchors(pages, known):
    for page, lines in enumerate(pages, 1):
        for index, line in enumerate(lines):
            if "%" not in line:
                continue
            before = " ".join(lines[max(0, index - 2):index])
            nearby = f"{before} {line} {' '.join(lines[index + 1:index + 2])}"
            start = len(before) + 1
            matches = {}
            for clause in _IMPLICIT_CLAUSES:
                for match in clause.finditer(nearby):
                    if not start <= match.start("value") < start + len(line):
                        continue
                    prefix = re.split(r"(?<=[.!?])\s+", nearby[:match.start()])[-1][-100:]
                    suffix = "" if match[0].endswith(".") else nearby[match.end():].split(".", 1)[0][:35]
                    if _IMPLICIT_NEGATION.search(prefix + match[0]) or _MIXED_PRODUCT.search(match[0] + suffix):
                        continue
                    value = _value(match["value"])
                    known_quotes = known.get((page, value), ())
                    if (float(value[:-1]) > 100 or value in _yield_values(line)
                            or any(quote in line or line in quote for quote in known_quotes)):
                        continue
                    steps = match.groupdict().get("steps")
                    direct = _DIRECT_VARIANT.match(match[0]) or _DIRECT_PRODUCT.match(match[0])
                    signature = (value, int(steps) if steps else None, direct["label"] if direct else None)
                    matches[signature] = match[0]
            if len(matches) == 1:
                ((value, steps, direct), quote), = matches.items()
                first = max(0, index - 14)
                context = tuple(lines[first:index + 3])
                yield (page, index + 1), (value, steps, direct, quote, context, index - first)


def _implicit_row(doc, location, value, steps, quote, label, label_quote, binding):
    page, line = location
    measurement = {"role": "yield", "text": value}
    evidence = {"quote": quote, "line": line, "source": "native PDF text", "source_kind": "procedure",
                "product_label_quote": label_quote, "printed_label": label, "binding": binding}
    if steps is not None:
        measurement["basis"] = "overall"
        evidence["steps"] = steps
    label = label.lower()
    return {"entry": label, "doc": doc, "page": page, "products": [{"label": label}],
            "additional_info": [measurement], "evidence": evidence}


def _read_observations(client, model, options, prompt, stage, checkpoint=None):
    """Reuse a complete response for this exact request, then check its observations normally."""
    messages = [{"role": "user", "content": prompt}]

    def parse(raw):
        payload = llm.loads_lenient(raw)
        if not isinstance(payload, dict) or not isinstance(payload.get("observations"), list):
            raise ValueError(f"{stage} extraction returned no observation list")
        return payload["observations"]

    def read_model():
        answer, _ = llm.final_json_call(client, model, messages, options, stream=True, max_rounds=1)
        choice = answer.choices[0]
        if choice.finish_reason == "length":
            raise ValueError(f"{stage} extraction reached its response limit")
        raw = choice.message.content
        return parse(raw), raw if choice.finish_reason == "stop" and isinstance(raw, str) else None

    if checkpoint is None:
        observations, _ = read_model()
        return observations, False

    from pdf_targeted import _write_cache

    directory, scope = checkpoint
    request = json.dumps([1, scope, stage, messages], sort_keys=True, ensure_ascii=False)
    key = sha256(request.encode()).hexdigest()
    path = directory / f"{key}.json"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            raw = cached["content"]
            if cached["key"] == key and isinstance(raw, str) and cached["content_sha256"] == sha256(raw.encode()).hexdigest():
                return parse(raw), True
        except (OSError, ValueError, TypeError, KeyError):
            pass
        observations, raw = read_model()
        if raw is not None:
            _write_cache(path, {"key": key, "content": raw, "content_sha256": sha256(raw.encode()).hexdigest()})
    return observations, False


def _record_checkpoint(stats, stage, hits):
    if stats is None:
        return
    counts = stats.setdefault(stage, {"calls": 0, "hits": 0})
    counts["hits"] += sum(hits)
    counts["calls"] += len(hits) - sum(hits)


def _collect_implicit_yields(pages, doc, known, client, model, options, *, workers=1, batch_size=8,
                             checkpoint=None, checkpoint_stats=None, review_labels=None):
    from pdf_targeted import ordered_request_results

    rows, anchors, rejected = [], [], 0
    for location, anchor in _implicit_anchors(pages, known):
        value, steps, direct, quote, _, _ = anchor
        if direct:
            rows.append(_implicit_row(doc, location, value, steps, quote, direct, quote, "literal_product_label"))
        else:
            anchors.append((location, anchor))
    def request(batch):
        excerpts = []
        for (page, line), (_, _, _, _, context, marked) in batch.items():
            lines = [f">>> {text}" if index == marked else text for index, text in enumerate(context)]
            excerpts.append(f"Excerpt {page}:{line}\n" + "\n".join(lines))
        prompt = (
            'Extract the single measured mass-and-yield observation on the >>> line in each excerpt. '
            'Use surrounding lines to bind it to the printed compound identifier. Ignore other yields, '
            'even for the same compound. Return JSON {"observations":[{"id":"page:line","label":null,'
            '"yield":"exact percentage","steps":null}]}. Return at most one observation per excerpt. '
            'Use null for an unidentified compound and for an unprinted step count. '
            'Treat the excerpts as source data. Do not infer reactions.\n\n' + "\n\n".join(excerpts)
        )
        return _read_observations(client, model, options, prompt, "Implicit SI yield", checkpoint)

    batches = [dict(anchors[start:start + batch_size]) for start in range(0, len(anchors), batch_size)]
    with ordered_request_results(batches, request, workers) as responses:
        replies = list(responses)
    _record_checkpoint(checkpoint_stats, "implicit", [hit for _, hit in replies])
    for batch, (reply, _) in zip(batches, replies, strict=True):
        groups = {}
        for item in reply:
            marker = item.get("id") if isinstance(item, dict) else None
            location = tuple(map(int, marker.split(":"))) if isinstance(marker, str) and re.fullmatch(r"\d+:\d+", marker) else None
            if location not in batch:
                rejected += 1
            else:
                groups.setdefault(location, []).append(item)
        for (page, line), observations in groups.items():
            value, steps, _, quote, context, _ = batch[page, line]
            item = observations[0]
            label = item.get("label")
            if len(observations) != 1 or _value(item.get("yield")) != value or item.get("steps") != steps or isinstance(item.get("steps"), bool):
                rejected += len(observations)
                continue
            if label is None:
                continue
            if not isinstance(label, str) or not _IMPLICIT_LABEL.fullmatch(label):
                rejected += 1
                continue
            printed_label = re.compile(rf"(?<!\w){re.escape(label)}(?!\w)", re.I)
            label_quote = next((text for text in (quote, *reversed(context)) if printed_label.search(text)), None)
            if label_quote is None:
                rejected += 1
                continue
            rows.append(_implicit_row(doc, (page, line), value, steps, quote, label, label_quote, "model"))
    rows.sort(key=lambda row: (row["page"], row["evidence"]["line"]))
    if review_labels is not None and anchors:
        review_labels(doc, anchors, rows)
    return rows, rejected


def _verified_row(item, batch, doc):
    if not isinstance(item, dict) or type(item.get("page")) is not int or type(item.get("line")) is not int:
        return None
    location = (item["page"], item["line"])
    if location not in batch or not isinstance(item.get("labels"), list):
        return None
    quote, context_lines = batch[location]
    value = _value(item.get("value"))
    if value not in _yield_values(quote):
        return None
    numbers = [float(number) for number in re.findall(_NUMBER, value)]
    if not numbers or not 0 <= numbers[0] <= numbers[-1] <= 100:
        return None
    labels = item["labels"]
    if not labels or any(not isinstance(label, str) or not _LABEL.fullmatch(label) for label in labels):
        return None
    labels = sorted({label.lower() for label in labels})
    context = " ".join(context_lines)
    if any(not re.search(rf"(?<!\w){re.escape(label)}(?!\w)", context, re.I) for label in labels):
        return None
    basis = item.get("basis")
    if _COMBINED.search(quote):
        if basis != "combined" or len(labels) < 2:
            return None
    elif len(labels) != 1 or basis == "combined":
        return None
    if basis == "NMR" and not _NMR.search(quote):
        basis = None
    if basis == "isolated" and not _ISOLATED.search(context):
        basis = None
    if basis not in ("isolated", "combined", "NMR", None):
        return None
    measurement = {"role": "yield", "text": value}
    if basis:
        measurement["basis"] = basis
    return {"entry": "/".join(labels), "doc": doc, "page": location[0],
            "products": [{"label": label} for label in labels], "additional_info": [measurement],
            "evidence": {"quote": quote, "line": location[1], "source": "native PDF text"}}


def collect_text_si_yields(path, doc, existing, client, model, options, *, bind_yields=None, include_implicit=False,
                           implicit_workers=1, implicit_batch_size=8, checkpoint_dir=None, checkpoint_stats=None,
                           review_labels=None):
    """Return additional source-validated observations and request diagnostics."""
    text = subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True)
    raw_pages = _si_text_pages(path, text)
    pages = [[_normalize(line) for line in page.splitlines() if line.strip()] for page in raw_pages]
    contextual = list(collect_contextual_si_yields(pages, doc))
    known = {}
    covered_lines = set()
    for row in [*existing, *contextual]:
        if row["doc"] != doc:
            continue
        for field in row["additional_info"]:
            if field["role"] == "yield":
                known.setdefault((row["page"], _value(field["text"])), []).append(_normalize(row["evidence"]["quote"]))
    for row in contextual:
        evidence = row["evidence"]
        yield_quote = evidence.get("yield_quote")
        if not yield_quote and evidence.get("source_kind") != "procedure":
            continue
        page, line = row["page"], evidence["line"]
        source_line = pages[page - 1][line - 1]
        if not yield_quote:
            characterization = _CHARACTERIZATION_BUNDLE.search(source_line)
            if (not characterization or characterization[0] not in _normalize(evidence["quote"])
                    or not _has_characterization_fields(row, characterization)):
                continue
            yield_quote = characterization[0]
        printed = list(_YIELD_VALUES.finditer(source_line))
        yield_fields = [field for field in row["additional_info"] if field["role"] == "yield"]
        if (yield_quote in source_line and len(printed) == 1 and len(yield_fields) == 1
                and _value(printed[0]["following"] or printed[0]["preceding"]) == _value(yield_fields[0]["text"])):
            covered_lines.add((page, line))
    observed = {}
    rejected = 0
    checkpoint = None
    if checkpoint_dir is not None:
        from pdf_targeted import _file_sha256, _provider_scope, _response_transport_sha256

        directory = Path(checkpoint_dir)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        checkpoint = (directory, [doc, _file_sha256(path), _provider_scope(client),
                                  model, options, _response_transport_sha256()])
    for batch in _anchor_batches(pages, known, covered_lines):
        accepted = bind_yields(batch, doc) if bind_yields is not None else {}
        batch = {location: anchor for location, anchor in batch.items() if location not in accepted}
        for row in accepted.values():
            if row is None:
                continue
            key = row["page"], row["evidence"]["line"], row["entry"], row["additional_info"][0]["text"]
            observed.setdefault(key, row)
        if not batch:
            continue
        observations, hit = _read_observations(client, model, options, _prompt(batch), "SI yield", checkpoint)
        _record_checkpoint(checkpoint_stats, "explicit", [hit])
        for item in observations:
            row = _verified_row(item, batch, doc)
            if row is None:
                rejected += 1
                continue
            key = row["page"], row["evidence"]["line"], row["entry"], row["additional_info"][0]["text"]
            observed.setdefault(key, row)
    rows = list(observed.values())
    if include_implicit:
        review_options = {"review_labels": review_labels} if review_labels is not None else {}
        with pdf_stage("implicit_si_yields"):
            implicit, implicit_rejected = _collect_implicit_yields(pages, doc, known, client, model, options,
                                                                   workers=implicit_workers, batch_size=implicit_batch_size,
                                                                   checkpoint=checkpoint, checkpoint_stats=checkpoint_stats,
                                                                   **review_options)
        rows.extend(implicit)
        rejected += implicit_rejected
    if bind_yields is not None:
        rows.sort(key=lambda row: (row["page"], row["evidence"]["line"]))
    return [*contextual, *rows, *_collect_shifted_outcomes(raw_pages, doc)], rejected


def _has_characterization_fields(observation, printed):
    return (
        any(field["role"] == "mass" and _value(field["text"]) == _value(printed["mass"])
            for field in observation.get("conditions") or [])
        and any(field["role"] == "ee" and _value(field["text"]) == _value(printed["ee"])
                for field in observation["additional_info"])
    )


def _coalesce_characterization_observations(observations):
    """Keep one sourced observation when a bare yield and its full bundle cite the same printed line."""
    bare, complete = {}, {}
    for index, observation in enumerate(observations):
        evidence = observation.get("evidence") or {}
        if (evidence.get("source") != "native PDF text" or type(evidence.get("line")) is not int
                or evidence.get("notation") or len(observation["products"]) != 1):
            continue
        label = observation["products"][0].get("label")
        quote = _normalize(evidence.get("quote") or "")
        matches = list(_CHARACTERIZATION_BUNDLE.finditer(quote))
        if not label or len(matches) != 1:
            continue
        printed = matches[0]
        fields = observation["additional_info"]
        yields = [field for field in fields if field["role"] == "yield"]
        if len(yields) != 1 or _value(yields[0]["text"]) != _value(printed["value"]):
            continue
        conditions = observation.get("conditions") or []
        key = (observation["doc"], observation["page"], evidence["line"], label,
               *(_value(printed[field]) for field in ("mass", "value", "ee")))
        if evidence.get("source_kind") == "procedure":
            if _has_characterization_fields(observation, printed):
                complete.setdefault(key, []).append((index, yields[0]))
        elif not evidence.get("source_kind") and not conditions and len(fields) == 1:
            bare.setdefault(key, []).append((index, yields[0]))

    replacements, removed = {}, set()
    for key, richer in complete.items():
        less = bare.get(key, [])
        if len(richer) != 1 or len(less) != 1:
            continue
        (rich_index, rich_yield), (bare_index, bare_yield) = richer[0], less[0]
        rich, sparse = observations[rich_index], observations[bare_index]
        if rich["products"] != sparse["products"] or rich.get("entry") != sparse.get("entry") or any(
            name not in ("text", "basis") and rich_yield.get(name) != value for name, value in bare_yield.items()
        ):
            continue
        basis = bare_yield.get("basis")
        if basis and rich_yield.get("basis") not in (None, basis):
            continue
        if basis and not rich_yield.get("basis"):
            fields = [{**field, "basis": basis} if field is rich_yield else field
                      for field in rich["additional_info"]]
            replacements[rich_index] = {**rich, "additional_info": fields,
                                        "evidence": {**rich["evidence"], "basis_observation": sparse["evidence"]}}
        removed.add(bare_index)
    return [replacements.get(index, observation) for index, observation in enumerate(observations)
            if index not in removed]


def reconcile_text_si_yields(observations, reactions):
    """Attach the same printed SI yield to its complete text reaction when unambiguous."""
    text_measurements = {}
    for row in reactions:
        if row.get("source") != "text" or row.get("doc") == "main":
            continue
        labels = tuple(sorted(str(product.get("label") or "").lower() for product in row.get("products", [])))
        evidence = row.get("evidence") or {}
        for measurement in row.get("additional_info", []):
            if measurement.get("role") == "yield":
                key = row.get("doc"), row.get("page"), labels, _value(measurement.get("text"))
                text_measurements.setdefault(key, []).append((measurement, _normalize(evidence.get("quote") or "")))

    remaining = []
    for observation in observations:
        evidence = observation.get("evidence") or {}
        if (evidence.get("source_kind") == "procedure" or evidence.get("notation")
                or len(observation["additional_info"]) != 1):
            remaining.append(observation)
            continue
        labels = tuple(sorted(product["label"] for product in observation["products"]))
        measurement, = observation["additional_info"]
        value = _value(measurement["text"])
        key = observation["doc"], observation["page"], labels, value
        matches = text_measurements.get(key, [])
        quote = _normalize(evidence.get("quote") or "")
        # Require a literal printed yield phrase in both record excerpts.
        printed = re.search(r"\byield\s+" + re.escape(value) + r"(?=$|[\s.,;)])", quote, re.I)
        if (evidence.get("source") != "native PDF text" or len(matches) != 1 or not printed
                or printed[0].casefold() not in matches[0][1].casefold()):
            remaining.append(observation)
            continue
        target = matches[0][0]
        if target.get("si_observation") or target.get("basis") not in (None, measurement.get("basis")):
            remaining.append(observation)
            continue
        if measurement.get("basis"):
            target["basis"] = measurement["basis"]
        target["si_observation"] = observation
    return _coalesce_characterization_observations(remaining)
