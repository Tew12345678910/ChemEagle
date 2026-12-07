"""Hosted and local Clairic transport with source-checked PDF bindings."""

import base64
from datetime import datetime, timezone
import json
import os
import re
from http.client import HTTPConnection, HTTPException
from io import BytesIO
from pathlib import Path
from unicodedata import normalize
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from performance_profile import pdf_stage
from pdf_si_text import (
    _COMBINED, _ISOLATED, _LABEL, _MASS, _NMR, _NON_REPORTED, _NUMBER, _YIELD_VALUES, _value, _verified_row,
)


CLAIRIC_MODELS = ("clairic", "clairic-flash")
CLOUDFLARE_ACCOUNT_ID = "7d43cbef04ba1bca1c30c7b804245ba3"
_TOKEN_ENV = "CHEMEAGLE_CLOUDFLARE_API_TOKEN"
QUOTA_MARKER_ENV = "CHEMEAGLE_CLAIRIC_QUOTA_FILE"
QUOTA_DIRECTORY_ENV = "CHEMEAGLE_CLAIRIC_QUOTA_DIR"
_MAX_FIELDS = 8
_PRINTED_AMOUNT = r"\d{1,3}(?:\.\s*\d+)?"
_RECOVERED = re.compile(
    rf"^and recovered\s+{_LABEL.pattern}\s*\(\s*{_MASS}(?:\s*,\s*{_PRINTED_AMOUNT}\s*mmol)?\s*\)"
    rf"\s+in\s+{_NUMBER}\s*%\s+yield\.\s+The yield of\s+{_LABEL.pattern}"
    r"\s+based on recovered starting material(?:\s+is)?$",
    re.I,
)
_NEGATED_PRODUCT = re.compile(r"\b(?:did not|does not|failed to|without|unable to)\s*$", re.I)

# Require a single printed product, its measured mass, and its own yield in the same clause.
# Only plain percentages take this route. Bounds, ranges, joint yields and other formats go to the fallback.
_PRODUCT_YIELD = re.compile(
    rf"\b(?:afford(?:ed)?|giv(?:e|ing)|gave|yielded)\s+(?:compound\s+)?"
    rf"(?P<label>{_LABEL.pattern})\s*\(\s*{_MASS}(?:\s*,\s*{_PRINTED_AMOUNT}\s*(?:[µμm]mol|mol))?\s*\)"
    rf"\s*(?:in\s+)?(?P<yield>{_NUMBER}\s*%)\s+(?:isolated\s+)?yield\b",
    re.I,
)


class ClairicAPIError(RuntimeError):
    """A provider response that cannot be used for extraction."""


class ClairicQuotaError(ClairicAPIError):
    """Workers AI exhausted the current account's daily allocation."""


class ClairicLocalError(ClairicAPIError):
    """The local reader failed, leaving the affected evidence eligible for retry."""


def quota_utc_day():
    return datetime.now(timezone.utc).date()


def dated_quota_marker(directory, day=None):
    return Path(directory) / f"{CLOUDFLARE_ACCOUNT_ID}-{day or quota_utc_day()}.exhausted"


class ClairicClient:
    models = CLAIRIC_MODELS

    def __init__(self, model, *, local_port=None):
        if model not in self.models:
            raise ValueError(f"Workers AI model must be one of {', '.join(self.models)}")
        self.model = model
        self.token = os.getenv(_TOKEN_ENV)
        self.local_port = local_port if model == "clairic-flash" else None
        marker = os.getenv(QUOTA_MARKER_ENV)
        directory = os.getenv(QUOTA_DIRECTORY_ENV)
        self._quota_marker = Path(marker) if marker else None
        self._quota_directory = Path(directory) if directory else None
        self._quota_exhausted_day = None

    @property
    def configured(self):
        return bool(self.token or self.local_port)

    @property
    def quota_exhausted(self):
        return not self.local_port and self._hosted_quota_exhausted

    @property
    def _hosted_quota_exhausted(self):
        day = quota_utc_day()
        return self._exhausted_on(day, self._marker_on(day))

    def _marker_on(self, day):
        if self._quota_marker is not None:
            return self._quota_marker
        if self._quota_directory is not None:
            return dated_quota_marker(self._quota_directory, day)
        return None

    def _exhausted_on(self, day, marker):
        return self._quota_exhausted_day == day or (marker is not None and marker.is_file())

    def extract(self, state, fields, *, images=None):
        payload = {"model": self.model, "state": state, "fields": fields}
        if images:
            payload["images"] = images
        if self.local_port and (not self.token or self._hosted_quota_exhausted):
            return self._extract_local(payload)
        try:
            return self._extract_hosted(payload)
        except ClairicQuotaError:
            if self.local_port:
                return self._extract_local(payload)
            raise

    def _extract_local(self, payload):
        connection = HTTPConnection("127.0.0.1", self.local_port, timeout=240)
        try:
            connection.request("POST", "/predict", body=json.dumps(payload).encode(),
                               headers={"Content-Type": "application/json"})
            with connection.getresponse() as response:
                if response.status != 200:
                    raise ClairicAPIError(f"Local Clairic returned HTTP {response.status}")
                result = self._answers(json.load(response), "Local Clairic")
                return {**result, "backend": "local"}
        except (HTTPException, OSError, ValueError, ClairicAPIError) as exc:
            raise ClairicLocalError("Local Clairic request failed") from exc
        finally:
            connection.close()

    def _extract_hosted(self, payload):
        day = quota_utc_day()
        marker = self._marker_on(day)
        if self._exhausted_on(day, marker):
            raise ClairicQuotaError("Workers AI daily allocation exhausted")
        request = Request(
            f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/@cf/cloudflare/{self.model}",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=10) as response:
                envelope = json.load(response)
        except HTTPError as exc:
            if exc.code == 429:
                try:
                    errors = json.loads(exc.read(8192)).get("errors", [])
                except (ValueError, AttributeError, OSError):
                    errors = []
                if isinstance(errors, list) and any(
                        isinstance(error, dict) and str(error.get("code")) == "4006" for error in errors):
                    self._quota_exhausted_day = day
                    if marker is not None:
                        try:
                            if self._quota_marker is None:
                                marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                            marker.touch(mode=0o600, exist_ok=True)
                        except OSError:
                            pass  # The current client can still fall back.
                    raise ClairicQuotaError("Workers AI daily allocation exhausted") from exc
            raise ClairicAPIError("Workers AI request failed") from exc
        except (URLError, OSError, ValueError) as exc:
            raise ClairicAPIError("Workers AI request failed") from exc
        return self._answers(envelope, "Workers AI")

    @staticmethod
    def _answers(envelope, backend):
        if not isinstance(envelope, dict) or envelope.get("success") is not True:
            raise ClairicAPIError(f"{backend} did not return success")
        result = envelope.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("answers"), dict):
            raise ClairicAPIError(f"{backend} returned no extraction answers")
        return result


_CROP_LABEL = re.compile(r"S?[1-9]\d{0,2}[a-z]{0,2}", re.I)
_CROP_PERCENT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
_SCOPE_OUTCOME = re.compile(r"\b([1-9]\d{0,2}[a-z]{1,2})\s*,\s*\d{1,3}(?:\.\d+)?\s*%", re.I)


def crop_anchors(figure, rows=None):
    """Identify exact table entries or compound labels for a bounded image read."""
    from pdf_table_fields import is_table

    table = is_table(figure)
    if rows is None:
        text = normalize("NFKC", figure.get("box_text") or "")
        if not table:
            return dict.fromkeys(_SCOPE_OUTCOME.findall(text)) if figure.get("kind") == "Scheme" else {}
        lines = text.splitlines()
        if not any(re.match(r"^Entry\b", line, re.I) for line in lines[:8]) or not any(
                re.match(r"^Yield\b", line, re.I) for line in lines[:8]):
            return {}
        # Native PDF grouping puts a row number on its own line before its text columns.
        entries = [line for i, line in enumerate(lines[:-1])
                   if re.fullmatch(r"[1-9]\d{0,2}", line)
                   and re.match(r"[^\d\s]", lines[i + 1])
                   and (i < 2 or lines[i - 1].replace(".", "", 1).isdecimal() or i < 8)]
        entries.extend(match[1] for previous, line in zip(lines, lines[1:])
                       if previous.replace(".", "", 1).isdecimal()
                       and (match := re.match(r"^([1-9]\d{0,2})\s+[a-z]\s+\S", line)))
        return dict.fromkeys(entries) if len(entries) >= 2 else {}
    if not table and figure.get("kind") != "Scheme" and figure.get("detector_label") != "raster_page":
        return {}
    expected = {}
    ambiguous = set()
    for row in rows:
        yields = [item for item in (row.get("additional_info") or ()) if item.get("role") == "yield"]
        values = [match[1] for item in yields
                  if (match := _CROP_PERCENT.fullmatch(str(item.get("text") or "").strip()))]
        products = row.get("products") or []
        label = row.get("entry") if table else products[0].get("label") if len(products) == 1 else None
        label = normalize("NFKC", str(label or "")).strip()
        if yields and _CROP_LABEL.fullmatch(label) and (len(yields) != 1 or len(values) != 1):
            ambiguous.add(label)
        if len(values) == 1 and _CROP_LABEL.fullmatch(label):
            expected.setdefault(label, set()).add(float(values[0]))
    # A source-backed native cell can contradict or qualify the primary read.
    # Do not report agreement on a plain number when the source shows a bound,
    # a different number, or a footnote whose meaning has not been verified here.
    for cell in figure.get("native_yield_cells") or ():
        if not isinstance(cell, dict):
            continue
        label = normalize("NFKC", str(cell.get("entry") or "")).strip()
        if label not in expected:
            continue
        raw = str(cell.get("yield") or "").strip()
        match = _CROP_PERCENT.fullmatch(raw)
        if (not match or cell.get("footnote_marker")
                or float(match[1]) not in expected[label]):
            ambiguous.add(label)
    return {label: next(iter(values)) for label, values in expected.items()
            if len(values) == 1 and label not in ambiguous}


def crop_ee_anchors(figure, rows):
    """Select unambiguous, plain product ee values for review, not correction."""
    from pdf_table_fields import is_table

    table = is_table(figure)
    if not table and figure.get("kind") != "Scheme" and figure.get("detector_label") != "raster_page":
        return {}
    values_by_label, ambiguous = {}, set()
    for row in rows:
        products = [item for item in row.get("products") or [] if isinstance(item, dict)]
        entry = normalize("NFKC", str(row.get("entry") or "")).strip()
        label = (entry if table and _CROP_LABEL.fullmatch(entry) else
                 products[0].get("label") if len(products) == 1 and
                 (not table or row.get("figure_role") == "substrate_scope") else None)
        label = normalize("NFKC", str(label or "")).strip()
        if not _CROP_LABEL.fullmatch(label):
            continue
        fields = [item for item in row.get("additional_info") or [] if isinstance(item, dict)
                  and str(item.get("role") or "").casefold() in {"ee", "enantiomeric_excess", "enantioselectivity"}
                  and not re.search(r"\b(?:starting|reactant|recovered|input|substrate)\b",
                                    str(item.get("basis") or ""), re.I)]
        if not fields:
            continue
        parsed = [re.fullmatch(r"\s*(\d{1,3}(?:\.\d+)?)\s*%\s*(?:e\.?\s*e\.?)?\s*",
                               str(item.get("text") or ""), re.I) for item in fields]
        if len(fields) != 1 or parsed[0] is None or float(parsed[0][1]) > 100:
            ambiguous.add(label)
            continue
        values_by_label.setdefault(label, set()).add(float(parsed[0][1]))
    return {label: next(iter(values)) for label, values in values_by_label.items()
            if len(values) == 1 and label not in ambiguous}


def read_crop_yields(client, figure, anchors, *, batch_size=_MAX_FIELDS, scale_percent=100, image_bytes=None,
                     measurement="yield"):
    """Read specific printed fields. Missing and disagreeing values remain review evidence."""
    from pdf_table_fields import is_table

    if measurement not in {"yield", "ee"}:
        raise ValueError("Unsupported crop measurement")
    report = {"model": client.model, "requests": 0, "failed_requests": 0, "input_tokens": 0, "fields": [],
              "verification_scope": "numeric_value_only; compound_or_entry_label_not_verified"}
    if measurement == "ee":
        report["measurement"] = "ee"
    if not client.configured or not anchors:
        return report
    if getattr(client, "quota_exhausted", False):
        report["quota_exhausted"] = True
        return report
    path = Path(figure["image"])
    try:
        if image_bytes is not None:
            raw = image_bytes
        elif scale_percent == 100:
            raw = path.read_bytes() if path.stat().st_size <= 4 * 1024 * 1024 else b""
        else:
            from PIL import Image

            with Image.open(path) as source, BytesIO() as buffer:
                size = tuple(max(1, round(n * scale_percent / 100)) for n in source.size)
                source.resize(size, Image.Resampling.LANCZOS).save(buffer, format="PNG")
                raw = buffer.getvalue()
        if not raw or len(raw) > 4 * 1024 * 1024:
            return report
        image = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    except OSError:
        return report
    labels = list(anchors)
    target = (("the enantiomeric excess (ee) printed for label") if measurement == "ee" else
              ("the Yield column for table entry" if is_table(figure) else "the yield printed next to compound"))
    for start in range(0, len(labels), batch_size):
        batch = labels[start:start + batch_size]
        specs = {f"row_{i}": {"type": "number", "decimals": 2,
                              "instructions": f"Read {target} {label}. Return the exact printed percentage "
                                              "as a number. Return null for a range, bound or unreadable value."}
                 for i, label in enumerate(batch)}
        report["requests"] += 1
        try:
            with pdf_stage("clairic_crop_yields"):
                state = ("Read only printed enantiomeric excess percentages in this chemistry crop."
                         if measurement == "ee" else "Read only printed yields in this chemistry crop.")
                result = client.extract(state, specs, images=[image])
        except ClairicQuotaError:
            report["failed_requests"] += 1
            report["quota_exhausted"] = True
            break
        except ClairicAPIError as error:
            report["failed_requests"] += 1
            if isinstance(error, ClairicLocalError):
                report["local_failed_requests"] = report.get("local_failed_requests", 0) + 1
            report["fields"].extend({"label": label, "value": None, "expected": anchors[label], "status": "missing"}
                                    for label in batch)
            continue
        usage = result.get("usage")
        if isinstance(usage, dict):
            usage_fields = ("state_tokens", "image_tokens", "schema_tokens", "input_tokens", "output_tokens", "passes")
            recorded = {key: usage[key] for key in usage_fields
                        if type(usage.get(key)) is int and usage[key] >= 0}
            if recorded:
                report.setdefault("usage_records", []).append({"backend": result.get("backend", "hosted"), **recorded})
        tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
        if type(tokens) is int and tokens >= 0:
            report["input_tokens"] += tokens
        else:
            tokens = 0
        if result.get("backend") == "local":
            report["local_requests"] = report.get("local_requests", 0) + 1
            report["local_input_tokens"] = report.get("local_input_tokens", 0) + tokens
        for key, label in zip(specs, batch, strict=True):
            answer = result["answers"].get(key)
            if not isinstance(answer, dict):
                answer = {}
            value = answer.get("value")
            if (result.get("truncated") is not False or answer.get("valid") is not True
                    or answer.get("complete") is not True or type(value) not in (int, float)
                    or not 0 <= value <= 100):
                value = None
            expected = anchors[label]
            status = ("missing" if value is None else "read" if expected is None
                      else "value_agrees" if value == expected else "value_disagrees")
            report["fields"].append({"label": label, "value": value, "expected": expected, "status": status})
    return report


def _merge_crop_usage(primary, retry):
    for key in ("requests", "failed_requests", "input_tokens",
                "local_requests", "local_input_tokens", "local_failed_requests"):
        if key in retry:
            primary[key] = primary.get(key, 0) + retry[key]
    if retry.get("usage_records"):
        primary.setdefault("usage_records", []).extend(retry["usage_records"])
    if retry.get("quota_exhausted"):
        primary["quota_exhausted"] = True


def _recheck_localized_crop_yields(client, figure, anchors, primary):
    from PIL import Image
    from pdf_field_regions import printed_field_regions

    accepted = {item["label"]: item for item in primary["fields"]}
    unresolved = [label for label in anchors if accepted.get(label, {}).get("status") != "value_agrees"]
    if not unresolved:
        return
    regions = printed_field_regions(figure["image"], anchors)
    if any(label not in regions for label in unresolved):
        for label, evidence in printed_field_regions(figure["image"], anchors, scale=1.5).items():
            regions.setdefault(label, evidence)
    candidates = [(label, regions[label]) for label in unresolved if label in regions]
    if not candidates:
        return
    primary["localized_rechecks"] = []
    with Image.open(figure["image"]) as image:
        for label, evidence in candidates[:_MAX_FIELDS]:
            with BytesIO() as output:
                image.crop(evidence["bbox"]).save(output, format="PNG")
                retry = read_crop_yields(client, figure, {label: anchors[label]}, image_bytes=output.getvalue())
            _merge_crop_usage(primary, retry)
            if retry["fields"]:
                result, = retry["fields"]
                previous = accepted.get(label)
                primary["localized_rechecks"].append({**evidence, "before": previous, "result": result})
                if result["status"] == "value_agrees" or not previous or previous["status"] == "missing":
                    accepted[label] = result
            if primary.get("quota_exhausted"):
                break
    primary["fields"] = [accepted[label] for label in anchors if label in accepted]


def verify_crop_yields(client, figure, anchors, *, batch_size, raster_scale, localize_missing=False):
    """Recheck unclear downsampled scan fields at the original resolution."""
    scale = raster_scale if figure.get("detector_label") == "raster_page" else 100
    primary = read_crop_yields(client, figure, anchors, batch_size=batch_size, scale_percent=scale)
    if scale != 100 and not primary.get("quota_exhausted"):
        agreed = {item["label"] for item in primary["fields"] if item["status"] == "value_agrees"}
        retry = {label: value for label, value in anchors.items() if label not in agreed}
        if retry:
            full = read_crop_yields(client, figure, retry, batch_size=batch_size)
            primary["rechecked_fields"] = list(retry)
            primary["first_read"] = [item for item in primary["fields"] if item["label"] in retry]
            accepted = {item["label"]: item for item in [*primary["fields"], *full["fields"]]}
            primary["fields"] = [accepted.get(label, {"label": label, "value": None, "expected": expected, "status": "missing"})
                                 for label, expected in anchors.items()]
            _merge_crop_usage(primary, full)
        primary["first_scale_percent"] = scale
    if localize_missing and not primary.get("quota_exhausted"):
        _recheck_localized_crop_yields(client, figure, anchors, primary)
    return primary


def _candidate(location, quote, context, doc):
    yields = list(_YIELD_VALUES.finditer(quote))
    if len(yields) != 1 or _COMBINED.search(quote) or _NMR.search(quote) or context.count(quote) != 1:
        return None
    quote_at = context.index(quote)
    prefix = " ".join(context[max(0, quote_at - 2):quote_at])
    recent = f"{prefix} {quote}" if prefix else quote
    matches = list(_PRODUCT_YIELD.finditer(recent))
    if len(matches) != 1:
        return None
    match, = matches
    value = _value(match["yield"])
    printed = yields[0]["following"] or yields[0]["preceding"]
    before = recent[:match.start()]
    if (value != _value(printed) or match.start("yield") < len(recent) - len(quote)
            or _NON_REPORTED.search(before) or _NEGATED_PRODUCT.search(before.rstrip())
            or _COMBINED.search(recent[:match.end()]) or _NMR.search(recent[:match.end()])):
        return None
    label = match["label"]
    basis = "isolated" if _ISOLATED.search(recent[:match.end()]) else None
    row = _verified_row({"page": location[0], "line": location[1], "value": value,
                         "labels": [label], "basis": basis}, {location: (quote, context)}, doc)
    if row is None:
        return None
    passage = match[0]
    offset = match.start("label") - match.start()
    return passage, offset, label, row


def _extract_group(client, candidates, metrics):
    fields, checks, parts = {}, {}, []
    position = 0
    for (page, line), (passage, offset, label, row) in candidates:
        field = f"p{page}_l{line}"
        header = f"Source {field}: "
        segment = f"{header}{passage}\n"
        start = position + len(header) + offset
        checks[field] = ((page, line), [start, start + len(label)], label, row)
        fields[field] = {"type": "text", "instructions":
                         f"Read Source {field} only. Return the printed product identifier immediately after "
                         "the verb for obtaining the product. Return null if unreported."}
        parts.append(segment)
        position += len(segment)
    metrics["requests"] += 1
    with pdf_stage("clairic_si_yields"):
        result = client.extract("".join(parts), fields)
    usage = result.get("usage")
    local = result.get("backend") == "local"
    if local:
        metrics["local_requests"] = metrics.get("local_requests", 0) + 1
    if isinstance(usage, dict):
        tokens = usage.get("input_tokens")
        if type(tokens) is int and tokens >= 0:
            metrics["input_tokens"] += tokens
            metrics["requests_with_token_usage"] += 1
            if local:
                metrics["local_input_tokens"] = metrics.get("local_input_tokens", 0) + tokens
    if result.get("truncated") is not False:
        return {}
    accepted = {}
    for field, (location, span, label, row) in checks.items():
        answer = result["answers"].get(field)
        # Repeated numerals can prevent the provider from emitting a unique offset. The
        # source grammar independently fixes the exact span in this field's own excerpt.
        if (isinstance(answer, dict) and answer.get("value") == label and answer.get("span") in (None, span)
                and answer.get("valid") is True and answer.get("complete") is True):
            row["evidence"]["binding_model"] = f"local/{client.model}" if local else f"@cf/cloudflare/{client.model}"
            accepted[location] = row
    return accepted


def bind_clairic_yields(batch, doc, client, metrics):
    """Cover narrow cases, leaving every other anchor with its original fallback context."""
    candidates, accepted = [], {}
    for location, (quote, context) in batch.items():
        if _RECOVERED.fullmatch(quote):
            accepted[location] = None
            metrics["recovery_anchors"] += 1
            continue
        candidate = _candidate(location, quote, context, doc)
        if candidate is not None:
            candidates.append((location, candidate))
    metrics["eligible_anchors"] += len(candidates)
    if client.configured and not metrics["failed_requests"]:
        for start in range(0, len(candidates), _MAX_FIELDS):
            if getattr(client, "quota_exhausted", False):
                metrics["quota_exhausted"] = True
                break
            try:
                accepted.update(_extract_group(client, candidates[start:start + _MAX_FIELDS], metrics))
            except ClairicQuotaError:
                metrics["failed_requests"] += 1
                metrics["quota_exhausted"] = True
                break
            except ClairicAPIError as error:
                metrics["failed_requests"] += 1
                if isinstance(error, ClairicLocalError):
                    metrics["local_failed_requests"] = metrics.get("local_failed_requests", 0) + 1
                break
    metrics["accepted_anchors"] += sum(row is not None for row in accepted.values())
    metrics["fallback_anchors"] += len(batch) - len(accepted)
    return accepted
