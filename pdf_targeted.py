"""Experimental single-request extraction for a PDF region and its source context."""

import base64
import fcntl
import hashlib
import json
import re
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from copy import deepcopy
from functools import lru_cache, partial
from pathlib import Path
from tempfile import NamedTemporaryFile

from openai import APIConnectionError, APIError

import llm_client as llm
from pdf_table_fields import (deduplicate_shared_recovery, is_table, remove_outcome_product_labels,
                              separate_recovered_material, separate_reported_recovery, separate_reported_remaining_substrate)
from performance_profile import pdf_figure, pdf_stage


_NMR_HEADING = re.compile(r"^(?:1\s*H|13\s*C|19\s*F|31\s*P|11\s*B|29\s*Si)\s*NMR\b", re.IGNORECASE)
_REACTION_EVIDENCE = re.compile(r"\b(?:yield(?:s|ed)?|conversion|mmol|product amount|entry|entries)\b", re.IGNORECASE)
_PROCEDURE_EVIDENCE = re.compile(
    r"\b(?:afforded|isolated|purified|stirred|reaction mixture|scope|optimization|procedure)\b"
    r"|\b\d+(?:\.\d+)?\s*(?:mg|mmol|mL)\b", re.IGNORECASE,
)
_NMR_AXIS = re.compile(r"\bf[12]\s*\(\s*ppm\s*\)|\bchemical shift\s*\(\s*ppm\s*\)", re.IGNORECASE)
_INTERRUPTED_STREAM = re.compile(r"stream disconnected before completion|stream closed before response\.completed", re.I)
_NMR_TICKS = re.compile(r"(?:^|\s)(?:[-+−]?\d+(?:\.\d+)?\s+){5,}$")
_REPAIR_INSTRUCTION = "\nThe previous answer could not be read. Return one complete JSON object with no Markdown.\n"


def nmr_spectrum_heading(crop_text, page_text):
    """Read a spectrum heading from native SI text if the page has no reaction evidence."""
    label = _NMR_HEADING.match(unicodedata.normalize("NFKC", crop_text).strip())
    if label and not _REACTION_EVIDENCE.search(unicodedata.normalize("NFKC", page_text)):
        return label.group()
    return None


def nmr_plot_axis(crop_text, page_text):
    """Require an in-crop NMR axis and numeric ticks on a page without reaction evidence."""
    crop = " ".join(unicodedata.normalize("NFKC", crop_text).split())
    page = unicodedata.normalize("NFKC", page_text)
    if _REACTION_EVIDENCE.search(page) or _PROCEDURE_EVIDENCE.search(page):
        return None
    for axis in _NMR_AXIS.finditer(crop):
        if _NMR_TICKS.search(crop[:axis.start()]):
            return axis.group()
    return None


class TargetedResponseError(ValueError):
    """The model returned a response that could not be used as a crop record."""


class TargetedOutputLimitError(TargetedResponseError):
    """The provider stopped before returning the complete crop response."""


PROMPT = """Extract individual reactions and experimental rows reported in this crop. The accompanying text is
context for this region. Do not extract unrelated outcomes that occur only in the context.
Return an empty list for spectra, characterization plots, literature-only comparisons and proposed mechanisms.
Read all entries, series and independently reported products. Preserve the printed entry number or product label.
Keep zero, trace, inequalities and ranges as printed. Separate yield from conversion, selectivity and catalyst loading.
For multi-product rows, return an outcome for each explicitly reported compound and retain the shared entry.
Keep a reported outcome even if its structure or reaction components cannot be resolved. Use null for uncertain SMILES.
Only include measured or explicitly described outcomes. Preserve the yield basis when given and quote short source evidence.
Return JSON with keys role and reactions. Role is one of reaction_scheme, substrate_scope, optimization,
mechanism, control_experiment, synthetic_application, scale_up, compound_structures, spectra_or_data,
toc_graphic, other. Each reaction is an object with keys entry, reactants, products, conditions, additional_info,
and evidence. A molecule has label, name, and smiles. A condition has role and text.
Additional information is a list of objects with role, text and basis. Use role yield for an explicit yield.
Evidence is an object with source_id (image, or a supplied source ID) and quote.
"""

TABLE_BINDINGS_PROMPT = """
For a table, bind each outcome to the printed row and product column. If one numeric cell spans multiple product columns
and reports a combined or mixture yield, return one reaction with all the affected products, each with its individual printed
column label, and one yield with a combined or mixture basis. Never repeat a shared yield as an individual yield.
Preserve explicitly printed row variants such as feed or reactant ratios in the conditions for that individual row.
Use a product label only when the source prints a compound identifier. For an unlabeled product, leave its label null.
Yield, conversion and selectivity headings are measurement fields and never identify a compound.
Report recovered starting material as additional_info with role recovery and its compound identifier in label.
Keep its value and basis and never list it as a product. A product yield based on recovered starting material
remains a yield for that product.
Carry shared substrates from the scheme or table caption into each applicable row. Include the coupling partners
whose atoms enter the product. Put activating agents, bases and process additives in conditions with their roles.
Preserve the printed reactant salt form, disconnected counterions, and absolute stereochemistry when known.
A dash in an additive column means no additive. Omit that condition or give its text as "none".
Apply a scheme's reagents to a table only when the printed table notes or a table-specific passage explicitly link them.
"""


def _expanded_output_options(model, options):
    if model in ("gpt-6.1-sol", "gpt-6.2-sol") and options.get("max_tokens") == 14000:
        return {**options, "max_tokens": 28000}
    return None


def run_targeted_figure(fig, sources, client, model, model_options, *, repair=False, table_bindings=False,
                        native_yields=False, native_yield_ee=None, response_cache_dir=None, replay_expanded=False,
                        first_expanded=False):
    image = base64.b64encode(Path(fig["image"]).read_bytes()).decode("ascii")
    context = "\n".join(f"[{source_id}] {value}" for source_id, value in sources)
    instruction = PROMPT
    table = is_table(fig)
    previous = fig.get("previous_page_image")
    table_header = fig.get("native_yield_header_image")
    if fig.get("detector_label") == "raster_page":
        instruction += (
            "\nThis image is a whole scanned page. For SI procedures, keep a measured yield with its exact "
            "printed product label, basis, and short quote even when the page does not identify all reactants. "
            "Use that product label for entry unless the record is an explicit table row. Keep separate variants "
            "distinct. Do not report product-characterization variants without an explicit outcome.\n"
        )
    if previous:
        instruction += (
            "The first image shows the bottom of the preceding page. Use it only to identify a product "
            "or procedure continued on the current page. Extract outcomes only from the second image.\n"
        )
    if table_header:
        instruction += (
            "The preceding table image is a verified continuation header. Use its column labels, units, "
            "and shared reaction diagram to interpret the current rows. Extract outcomes only from the last image. "
            "The current image's footnotes may define conditions or measurement basis for these rows.\n"
        )
    if table_bindings and table:
        instruction += TABLE_BINDINGS_PROMPT
    if native_yield_ee is not None:
        from pdf_native_table import paired_alternate_conditions

        entries = ", ".join(row["entry"] for row in native_yield_ee["rows"])
        footer = " ".join(f"[{marker}] {note['text']}" for marker, note in native_yield_ee["footnotes"].items())
        alternate_rows = [row["entry"] for row in native_yield_ee["rows"]
                          if paired_alternate_conditions(row, native_yield_ee["footnotes"])]
        instruction += (
            f"\nThe PDF text layer will supply the printed yield and enantiomeric excess for entries {entries}. "
            "Omit both roles from additional_info. Return exactly one optimization row per printed entry, "
            "including trace and no-reaction entries, with the exact entry suffix. Extract structures and all "
            "other outcomes. Use a top-level shared object for common reactants and products only. "
            "Omit a row's reactants or products key to inherit that array from shared. An empty array means "
            "the row explicitly has no molecules on that side. Do not use null or an empty array for inheritance. "
            "Every row must have its complete conditions array, including common conditions and row-specific "
            "overrides. Do not put conditions or outcomes in shared. "
            "Keep every condition override from the printed notes, even if only a measurement has a footnote. "
            f"Printed table notes: {footer}\n"
        )
        if alternate_rows:
            instruction += (
                f"For entries {', '.join(alternate_rows)}, report only the primary (unparenthesized) experiment. "
                "Give its primary temperature and time as individual plain values. The native reader will "
                "create a separate experiment from the parenthetical temperature and time footnote. "
                "Keep the footnotes that apply to the primary conditions.\n"
            )
    elif native_yields:
        cells = fig["native_yield_cells"]
        entries = ", ".join(dict.fromkeys(cell["entry"] for cell in cells))
        labels = list(dict.fromkeys(cell["product_label"] for cell in cells if "product_label" in cell))
        row_shape = "Return exactly one reaction record per printed entry."
        if labels:
            row_shape = ("For each printed entry include every independently measured product under its exact label "
                         f"({', '.join(labels)}). You can group products in one row or return one record per product.")
        if any(cell.get("basis_evidence") for cell in cells):
            row_shape += " Omit yield fields. The native reader will attach every printed yield and its own measurement basis."
        if all("z_to_e" in cell for cell in cells):
            row_shape += " Omit Z/E ratio fields. The native reader will preserve the printed ratio or blank for each entry."
        instruction += (
            f"\nThe PDF text layer will supply the yield values for these entries: {entries}. "
            f"{row_shape} Read the structures and every other printed "
            "condition or outcome. You may leave yield text null. Keep the printed yield basis where it is explicit. "
            "Keep all footnote-specific conditions and verify the exact entry identifiers against the image. "
            "For optimization tables with one printed reaction shared across the entire table, put its reactants "
            "and products in a top-level shared object, then omit those arrays in rows that use the same molecules. "
            "Keep row-specific arrays where they differ. Use supplied printed footnotes to change the relevant row's "
            "conditions. Preserve each footnote-specific loading or temperature.\n"
        )
    if repair:
        instruction += _REPAIR_INSTRUCTION
    region = f"\nRegion: {fig.get('name') or 'unnamed'}\n{context}"
    message = [{"type": "text", "text": instruction + region}]
    if previous:
        continuation = base64.b64encode(Path(previous).read_bytes()).decode("ascii")
        message.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{continuation}"}})
    if table_header:
        header_image = base64.b64encode(Path(table_header).read_bytes()).decode("ascii")
        message.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{header_image}"}})
    message.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}})
    started = time.monotonic()
    messages = [{"role": "user", "content": message}]
    expanded_options = None
    if (first_expanded or replay_expanded) and not repair and not native_yields and native_yield_ee is None:
        expanded_options = _expanded_output_options(model, model_options)
    request_options = (expanded_options if first_expanded else None) or model_options

    def parse(raw):
        return _parse_targeted_reactions(raw, fig["figure_id"], table=table,
                                         native_yields=native_yields or native_yield_ee is not None,
                                         paired_table=native_yield_ee is not None)

    def extract():
        response, _ = llm.final_json_call(client, model, messages, request_options, stream=True, max_rounds=1)
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise TargetedOutputLimitError("targeted extraction reached its output limit")
        raw = choice.message.content
        return parse(raw), raw if choice.finish_reason == "stop" and isinstance(raw, str) else None

    if response_cache_dir is None:
        result, _ = extract()
    else:
        def expanded_checkpoint():
            if expanded_options is None:
                return None
            repaired = [{"role": "user", "content": [
                {"type": "text", "text": instruction + _REPAIR_INSTRUCTION + region}, *message[1:],
            ]}]
            key = _response_cache_key(client, model, expanded_options, repaired)
            return _read_cached_response(response_cache_dir / f"{key}.json", key, parse)

        key = _response_cache_key(client, model, request_options, messages)
        result = _cached_response(response_cache_dir / f"{key}.json", key, parse, extract,
                                  expanded_checkpoint=expanded_checkpoint if replay_expanded else None)
    return {**result, "seconds": round(time.monotonic() - started, 3)}


def _parse_targeted_reactions(raw, figure_id, *, table, native_yields, paired_table=False):
    result = llm.loads_lenient(raw)
    if not isinstance(result, dict) or not isinstance(result.get("reactions"), list):
        raise TargetedResponseError("targeted extraction did not return a reaction list")

    shared = result.get("shared") if native_yields and result.get("role") == "optimization" else None
    if shared is not None and (not isinstance(shared, dict) or any(
            not isinstance(shared.get(key), list) or not all(isinstance(item, dict) for item in shared[key])
            for key in ("reactants", "products"))):
        raise TargetedResponseError("native table extraction returned a malformed shared reaction")
    if paired_table and shared and (shared.get("conditions") or shared.get("additional_info")):
        raise TargetedResponseError("paired table extraction must preserve conditions and outcomes per row")
    defaults = {key: shared[key] for key in ("reactants", "products")} if shared else {}
    reactions = []
    for row in result["reactions"]:
        if not isinstance(row, dict):
            raise TargetedResponseError("targeted extraction returned a malformed reaction")
        record = {key: [dict(item) for item in (row.get(key, defaults.get(key)) or []) if isinstance(item, dict)]
                  for key in ("reactants", "products", "conditions", "additional_info")}
        if table:
            remove_outcome_product_labels(record["products"])
            separate_recovered_material(record)
        record.update(reaction_id=str(len(reactions)), entry=row.get("entry"), evidence=row.get("evidence"),
                      extraction_source="targeted_crop")
        separate_reported_recovery(record)
        separate_reported_remaining_substrate(record)
        reactions.append(record)

    if table:
        deduplicate_shared_recovery(reactions)
    return {"figure_id": figure_id, "status": "ok", "output": {"reactions": reactions},
            "targeted_role": result.get("role")}


PRODUCT_REREAD_PROMPT = """Read only the chemical structures drawn for the requested compound labels in this figure.
Carefully read cyclic substituents and ring-size labels, all ring closures and bond connections.
Use the exact printed compound label. Return a JSON object with one 'products' list.
Each object must have 'label' and 'smiles'. Return a null SMILES when you cannot read the structure.
Use isomeric SMILES when the drawing shows stereochemistry. Ignore all conditions and outcomes.
Keep drawn stereochemistry and ring sizes grounded in the image. Do not infer compounds from common reactions.
"""
_PRODUCT_LABEL = re.compile(r"[1-9][0-9]{0,2}[a-z]{0,2}")


def _product_label(raw):
    value = str(raw or "").strip().casefold().strip("()[]")
    return value if _PRODUCT_LABEL.fullmatch(value) else None


def _readable_graph(smiles):
    from rdkit import Chem, rdBase

    if not isinstance(smiles, str) or not smiles.strip() or "*" in smiles:
        return False
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    return molecule is not None and molecule.GetNumAtoms() > 0


_TABLE_REVIEW_ROLES = {"optimization", "substrate_scope"}
_TABLE_MEASUREMENT_ROLES = {
    "yield", "conversion", "selectivity", "enantioselectivity", "ee", "enantiomeric_ratio",
    "enantiomeric_excess", "diastereomeric_ratio", "recovery",
}
_POSITIVE_PERCENT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
_ENTRY_ID = re.compile(r"(\d{1,3})([a-z](?:,\s*[a-z])*)?")
_ER_VALUE = re.compile(r"([<>≤≥]?\s*\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?)(?:\s+(e\.r\.))?")


def _positive_table_yield(row):
    for item in row["additional_info"] + row["conditions"]:
        if item.get("role") == "yield":
            value = _POSITIVE_PERCENT.fullmatch(str(item.get("text") or "").strip())
            if value and 0 < float(value[1]) <= 100:
                return True
    return False


def _table_needs_graph_review(figure, result):
    if (result.get("status") != "ok"
            or (figure.get("detector_label") != "table"
                and not (figure.get("kind") == "Scheme" and result.get("targeted_role") == "substrate_scope"))
            or result.get("targeted_role") not in _TABLE_REVIEW_ROLES):
        return False
    measured = [row for row in result["output"]["reactions"] if _positive_table_yield(row)]
    return len(measured) >= 3 and all(row["products"] and all(
        _product_label(product.get("label")) and not _readable_graph(product.get("smiles"))
        for product in row["products"]
    ) for row in measured)


def _table_review_rows(result):
    grouped = defaultdict(list)
    for row in result["output"]["reactions"]:
        entry = unicodedata.normalize("NFKC", str(row.get("printed_entry") or row.get("entry") or "")).strip().casefold()
        if result["targeted_role"] == "optimization" and (numbered := _ENTRY_ID.fullmatch(entry)):
            key, suffix = numbered[1], (numbered[2] or "").replace(" ", "")
        else:
            key, suffix = _product_label(entry), ""
        if key:
            grouped[key].append((row, suffix))
    return {key: entries[0] for key, entries in grouped.items() if len(entries) == 1}


def _table_review_measurements(row):
    signature = set()
    products = row["products"]
    sole_product = _product_label(products[0].get("label")) if len(products) == 1 else None
    for field in row["additional_info"] + row["conditions"]:
        role = str(field.get("role") or "").strip().casefold().replace(" ", "_")
        if role not in _TABLE_MEASUREMENT_ROLES:
            continue
        text = " ".join(unicodedata.normalize("NFKC", str(field.get("text") or "")).casefold().split())
        if ratio := _ER_VALUE.fullmatch(text):
            if role in {"enantioselectivity", "enantiomeric_ratio"} or (role == "selectivity" and ratio[2]):
                role, text = "enantiomeric_ratio", re.sub(r"\s+", "", ratio[1])
        label = field.get("label") or field.get("product_label")
        basis = str(field.get("basis") or "")
        if role == "yield" and not label and not re.search(r"\b(?:combined|mixture|sum)\b", basis, re.I):
            label = sole_product
        signature.add((role, text, _product_label(label)))
    return signature


def _table_review_labels(items):
    labels = [_product_label(item.get("label")) for item in items]
    return dict(zip(labels, items, strict=True)) if None not in labels and len(set(labels)) == len(labels) else {}


def _table_review_graph_conflict(first, second):
    from rdkit import Chem

    if not _readable_graph(first) or not _readable_graph(second):
        return False
    left, right = Chem.MolFromSmiles(first), Chem.MolFromSmiles(second)
    if left.GetNumAtoms() != right.GetNumAtoms() or left.GetNumBonds() != right.GetNumBonds():
        return True
    return not (left.HasSubstructMatch(right, useChirality=True) or right.HasSubstructMatch(left, useChirality=True))


def _review_table_graphs(figure, sources, primary, client, model, options, *, read_figure):
    """Fill missing graphs only when a same-image reread agrees on the typed row."""
    if not _table_needs_graph_review(figure, primary):
        return primary
    report = {"model": model, "status": "unmatched", "reactants_added": 0, "products_added": 0,
              "conflicting_rows": 0}
    try:
        with pdf_stage("review_table_graphs"):
            reviewed = read_figure(figure, sources, client, model, options)
    except (json.JSONDecodeError, TargetedResponseError, APIError):
        return {**primary, "table_graph_review": {**report, "status": "unavailable"}}
    if reviewed.get("status") != "ok":
        return {**primary, "table_graph_review": {**report, "status": "unavailable"}}
    if reviewed.get("targeted_role") != primary.get("targeted_role"):
        return {**primary, "table_graph_review": report}
    original = deepcopy(primary)
    proposals = _table_review_rows(reviewed)
    for key, (row, suffix) in _table_review_rows(original).items():
        candidate, proposed_suffix = proposals.get(key, (None, ""))
        measurements = _table_review_measurements(row)
        proposed_measurements = _table_review_measurements(candidate) if candidate is not None else set()
        measured_roles = {role for role, _, _ in measurements}
        if (candidate is None or (suffix and proposed_suffix and suffix != proposed_suffix)
                or not measurements or measurements != {
                    item for item in proposed_measurements if item[0] in measured_roles
                }):
            continue
        matched = []
        for side in ("reactants", "products"):
            current, proposed = (_table_review_labels(record[side]) for record in (row, candidate))
            if current.keys() == proposed.keys():
                matched.extend((side, molecule, proposed[label].get("smiles")) for label, molecule in current.items())
        if any(_table_review_graph_conflict(molecule.get("smiles"), smiles) for _, molecule, smiles in matched):
            report["conflicting_rows"] += 1
            continue
        for side, molecule, smiles in matched:
            if not molecule.get("smiles") and _readable_graph(smiles):
                molecule.update(smiles=smiles, smiles_source="table_graph_review",
                                table_graph_review={"model": model, "figure_id": figure["figure_id"]})
                report[f"{side}_added"] += 1
    if report["reactants_added"] or report["products_added"]:
        report["status"] = "applied"
    return {**original, "table_graph_review": report}


def _missing_measured_products(result):
    """Resolve only unique product labels explicitly associated with a measured image row."""
    observed = defaultdict(list)
    measured_missing = []
    unsupported = False
    for row in result["output"]["reactions"]:
        products = row.get("products") or []
        measured = any(item.get("role") == "yield" and str(item.get("text") or "").strip()
                       for item in row.get("additional_info") or [])
        if measured and not products:
            unsupported = True
        evidence = row.get("evidence")
        quote = str(evidence.get("quote") or "") if isinstance(evidence, dict) and evidence.get("source_id") == "image" else ""
        for product in products:
            label = _product_label(product.get("label"))
            if label:
                observed[label].append(product)
            if measured and not _readable_graph(product.get("smiles")):
                if label and re.search(rf"(?<!\w){re.escape(label)}(?!\w)", quote, re.I):
                    measured_missing.append((label, product))
                else:
                    unsupported = True
    targets = {label: product for label, product in measured_missing if len(observed[label]) == 1}
    return targets, unsupported or len(targets) != len(measured_missing)


def _reread_products(figure, labels, client, model, options):
    image = base64.b64encode(Path(figure["image"]).read_bytes()).decode("ascii")
    message = [{"role": "user", "content": [
        {"type": "text", "text": PRODUCT_REREAD_PROMPT + "\nRequested labels: " + ", ".join(sorted(labels))},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
    ]}]
    reread_options = dict(options)
    token_key = "max_completion_tokens" if "max_completion_tokens" in reread_options else "max_tokens"
    reread_options[token_key] = 5000
    with pdf_stage("repair_product_structures"):
        answer, _ = llm.final_json_call(client, model, message, reread_options, stream=True, max_rounds=1)
    if not answer.choices:
        return {}
    choice = answer.choices[0]
    if choice.finish_reason != "stop":
        return {}
    payload = llm.loads_lenient(choice.message.content)
    if not isinstance(payload, dict) or not isinstance(payload.get("products"), list):
        return {}
    predictions = defaultdict(list)
    for product in payload["products"]:
        if isinstance(product, dict) and (label := _product_label(product.get("label"))) in labels:
            predictions[label].append(product.get("smiles"))
    return {label: values[0] for label, values in predictions.items()
            if len(values) == 1 and _readable_graph(values[0])}


def _propose_missing_product_graphs(figure, result, client, model, options):
    """Attach focused rereads as review candidates without replacing source records."""
    if result.get("status") != "ok" or result.get("targeted_role") == "mechanism":
        return result
    targets, unsupported = _missing_measured_products(result)
    if not targets:
        return result
    started = time.monotonic()
    amended = deepcopy(result)
    candidates, _ = _missing_measured_products(amended)
    try:
        proposals = _reread_products(figure, candidates, client, model, options)
    except Exception as exc:
        amended["focused_product_review"] = {"status": "unavailable", "labels": sorted(candidates),
                                              "error_type": type(exc).__name__}
    else:
        for label, smiles in proposals.items():
            candidates[label]["focused_reread"] = {
                "figure_id": figure.get("figure_id"), "model": model,
                "original_smiles": candidates[label].get("smiles"), "proposed_smiles": smiles,
                "status": "source_review_required",
            }
        missing = sorted(set(candidates) - set(proposals))
        amended["focused_product_review"] = {
            "status": "unresolved" if not proposals else "partial" if missing else "candidates",
            "labels": sorted(candidates), "proposed_labels": sorted(proposals),
            "unresolved_labels": missing, "other_unresolved_rows": unsupported,
        }
    elapsed = round(time.monotonic() - started, 3)
    amended["focused_product_review"]["seconds"] = elapsed
    if isinstance(amended.get("seconds"), (int, float)):
        amended["seconds"] = round(amended["seconds"] + elapsed, 3)
    return amended


def _adaptive_figure(figure, sources, client, model, options, *, read_figure):
    """Keep measured rows intact when an isolated graph reread succeeds."""
    def extract(effort_options):
        return read_figure(figure, sources, client, model, effort_options)

    try:
        result = extract({**options, "reasoning_effort": "low"})
    except (json.JSONDecodeError, TargetedResponseError):
        result = extract(options)
        result["figure_reasoning"] = {"path": "default-fallback", "trigger": "unreadable-low-response"}
        return result
    if result.get("targeted_role") == "mechanism":
        result = extract(options)
        result["figure_reasoning"] = {"path": "default-fallback", "trigger": "mechanism-role"}
        return result
    targets, unsupported = _missing_measured_products(result)
    if not targets and not unsupported:
        result["figure_reasoning"] = {"path": "low"}
        return result
    if not unsupported:
        try:
            replacements = _reread_products(figure, targets, client, model, options)
        except (json.JSONDecodeError, APIConnectionError):
            replacements = {}
        if replacements.keys() == targets.keys():
            for label, smiles in replacements.items():
                original = targets[label].get("smiles")
                targets[label].update(
                    smiles=smiles,
                    smiles_source="focused_figure_reread",
                    focused_reread={"figure_id": figure.get("figure_id"), "model": model,
                                    "original_smiles": original, "proposed_smiles": smiles,
                                    "status": "source_review_required"},
                )
            result["figure_reasoning"] = {"path": "focused", "labels": sorted(targets)}
            return result
    result = extract(options)
    result["figure_reasoning"] = {"path": "default-fallback", "labels": sorted(targets),
                                  "trigger": "ambiguous-low-response" if unsupported else "incomplete-reread"}
    return result


@contextmanager
def ordered_request_results(items, request, workers):
    """Run independent model requests with the caller's profiling context."""
    if workers == 1:
        yield map(request, items)
        return
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(copy_context().run, request, item) for item in items]
        yield (future.result() for future in futures)


def _file_sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def _provider_scope(client):
    token = getattr(client, "api_key", None)
    account = hashlib.sha256(token.encode()).hexdigest() if isinstance(token, str) else None
    return [str(getattr(client, "base_url", "")), account]


@lru_cache(maxsize=1)
def _response_transport_sha256():
    return _file_sha256(Path(__file__).with_name("llm_client.py"))


def _response_cache_key(client, model, options, messages):
    identity = [1, _provider_scope(client), model, options, messages, _response_transport_sha256()]
    return hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _crop_cache_key(figure, sources, extraction):
    paths = ("image", "previous_page_image", "native_yield_header_image")
    images = {field: _file_sha256(figure[field]) for field in paths if figure.get(field)}
    crop = {field: figure.get(field) for field in ("figure_id", "name", "kind", "detector_label", "role")}
    crop["is_table"] = is_table(figure)
    if extraction.get("native_tables_code"):
        crop["native_yield_cells"] = figure.get("native_yield_cells")
    if extraction.get("native_paired_tables"):
        crop["native_yield_ee"] = figure.get("native_yield_ee")
    encoded = json.dumps([extraction, crop, images, sources], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _write_cache(path, payload):
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False)
        temporary.replace(path)
    except OSError:
        return False
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return True


def _read_cached_response(path, key, parse):
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached["cache_key"] == key and isinstance(cached["content"], str):
            return parse(cached["content"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _cached_response(path, key, parse, extract, *, expanded_checkpoint=None):
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (cached := _read_cached_response(path, key, parse)) is not None:
            return {**cached, "targeted_response_cache": "hit"}
        if expanded_checkpoint is not None and (cached := expanded_checkpoint()) is not None:
            return {**cached, "targeted_response_cache": "expanded_hit"}
        result, content = extract()
        saved = content is not None and _write_cache(path, {"cache_key": key, "content": content})
        return {**result, "targeted_response_cache": "miss" if saved else "uncached"}


def _cached_crop(cache_dir, key, figure_id, extract):
    path = cache_dir / f"{key}.json"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if (cached["cache_key"] == key and cached["result"]["status"] == "ok"
                    and cached["result"]["figure_id"] == figure_id
                    and isinstance(cached["result"]["output"]["reactions"], list)):
                result = {**cached["result"], "seconds": 0, "targeted_cache": "hit"}
                result.pop("targeted_response_cache", None)
                return result
        except (OSError, ValueError, KeyError, TypeError):
            pass

        result = extract()
        if result.get("focused_product_review", {}).get("status") in {"unavailable", "unresolved", "partial"}:
            return {**result, "targeted_cache": "uncached"}
        if result.get("status") == "ok" and not _write_cache(path, {"cache_key": key, "result": result}):
            return {**result, "targeted_cache": "uncached"}
        return {**result, "targeted_cache": "miss"}


@contextmanager
def targeted_crop_results(figures, sources_for, client, model, model_options, workers, *, repair=False,
                          table_bindings=False, adaptive_reasoning=False, cache_dir=None, native_tables=False,
                          native_paired_tables=False, compact_scope_specs=None, compact_optimization_specs=None,
                          dense_figure_output=False, table_graph_review_model=None, scaffold_legend_review=None,
                          propose_missing_products=False):
    """Execute independent requests while exposing results in their original order."""
    extraction = None
    dense_budget = _expanded_output_options(model, model_options) if dense_figure_output else None
    if dense_budget:
        from pdf_scan_ocr import dense_figure_percentage_count

    read_options = {"table_bindings": table_bindings}
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        responses = cache_dir / "responses"
        responses.mkdir(mode=0o700, exist_ok=True)
        read_options["response_cache_dir"] = responses
        read_options["replay_expanded"] = repair
        extraction = {
            "provider": _provider_scope(client),
            "model": model,
            "options": model_options,
            "repair": repair,
            "table_bindings": table_bindings,
            "adaptive_reasoning": adaptive_reasoning,
            "propose_missing_products": propose_missing_products,
            "code": [_file_sha256(Path(__file__).with_name(file))
                     for file in ("pdf_targeted.py", "pdf_table_fields.py", "llm_client.py")],
        }
        if native_tables or native_paired_tables:
            extraction["native_tables_code"] = _file_sha256(Path(__file__).with_name("pdf_native_table.py"))
        if native_paired_tables:
            extraction["native_paired_tables"] = True
        if dense_budget:
            extraction["dense_output_code"] = _file_sha256(Path(__file__).with_name("pdf_scan_ocr.py"))
    read_figure = partial(run_targeted_figure, **read_options)
    review_options = (llm.model_kwargs(table_graph_review_model, max_tokens=14000)
                      if table_graph_review_model and table_graph_review_model != model else None)
    compact_scope_specs = compact_scope_specs or {}
    if compact_scope_specs:
        from pdf_compact_scope import CompactScopeError, incomplete_scope_products, read_compact_scope

        compact_signature = [_file_sha256(Path(__file__).with_name(file))
                             for file in ("pdf_compact_scope.py", "pdf_scope_ee.py", "pdf_structure_review.py",
                                          "pdf_compact_stereo.py", "pdf_scope_native_grid.py")]
    compact_optimization_specs = compact_optimization_specs or {}
    if compact_optimization_specs:
        from pdf_compact_optimization import CompactOptimizationError, read_compact_optimization

        optimization_signature = _file_sha256(Path(__file__).with_name("pdf_compact_optimization.py"))

    def request(figure, sources):
        output_budget = {}
        try:
            if native_tables:
                from pdf_native_table import bindable_yield_cells, bind_native_yield_column, check_dual_table_additives
            if native_paired_tables:
                from pdf_native_table import bind_native_yield_ee, paired_optimization_cells

                if paired := paired_optimization_cells(figure):
                    try:
                        with pdf_stage("native_table_read"):
                            result = read_figure(figure, sources, client, model, model_options, native_yield_ee=paired)
                    except (json.JSONDecodeError, TargetedResponseError):
                        pass
                    else:
                        if bind_native_yield_ee(result, paired):
                            return {**result, "native_table_binding": "paired_bound"}
                    result = read_figure(figure, sources, client, model, model_options)
                    return {**result, "native_table_binding": "paired_fallback"}

            if native_tables and bindable_yield_cells(cells := figure.get("native_yield_cells")):
                if all(cell.get("product_label_bbox") for cell in cells):
                    # The chemistry reader keeps its full prompt for separate product-column grids.
                    result = read_figure(figure, sources, client, model, model_options)
                    bound = bind_native_yield_column(result, cells, figure.get("native_table_footnotes", ()))
                    return {**result, "native_table_binding": "bound" if bound else "fallback"}
                try:
                    with pdf_stage("native_table_read"):
                        result = read_figure(figure, sources, client, model, model_options, native_yields=True)
                except (json.JSONDecodeError, TargetedResponseError):
                    pass
                else:
                    if bind_native_yield_column(result, cells, figure.get("native_table_footnotes", ())):
                        check_dual_table_additives(result, figure)
                        return {**result, "native_table_binding": "bound"}
                result = read_figure(figure, sources, client, model, model_options)
                check_dual_table_additives(result, figure)
                return {**result, "native_table_binding": "fallback"}
            if dense_budget and (count := dense_figure_percentage_count(figure)):
                output_budget["figure_output_budget"] = {"max_tokens": dense_budget["max_tokens"],
                                                         "percentage_tokens": count}
                result = read_figure(figure, sources, client, model, model_options, first_expanded=True)
                return {**result, **output_budget}
            if (adaptive_reasoning and model == "gpt-6.2-sol" and figure.get("detector_label") != "raster_page"
                    and not figure.get("previous_page_image")
                    and (figure.get("role") or {}).get("role") != "mechanism"
                    and (is_table(figure) or figure.get("kind") == "Scheme")):
                return _adaptive_figure(figure, sources, client, model, model_options, read_figure=read_figure)
            return read_figure(figure, sources, client, model, model_options)
        except (json.JSONDecodeError, TargetedResponseError, APIError) as exc:
            interrupted = isinstance(exc, APIConnectionError) or (
                type(exc) is APIError and _INTERRUPTED_STREAM.search(str(exc))
            )
            if not repair or (isinstance(exc, APIError) and not interrupted):
                raise
            retry_options = dense_budget if output_budget else model_options
            if isinstance(exc, TargetedOutputLimitError):
                retry_options = _expanded_output_options(model, model_options) or model_options
            result = read_figure(figure, sources, client, model, retry_options, repair=True)
            if native_tables:
                check_dual_table_additives(result, figure)
            return {**result, **output_budget}

    def extract(figure):
        try:
            spec = compact_scope_specs.get(figure["figure_id"])
            optimization = compact_optimization_specs.get(figure["figure_id"])
            if native_paired_tables and spec is None and optimization is None:
                if continuation := figure.get("native_si_table_continuation"):
                    return (_propose_missing_product_graphs(figure, continuation, client, model, model_options)
                            if propose_missing_products else continuation)
            sources = list(sources_for(figure))
            scope_model = spec.get("model", model) if spec is not None and "source_scope" in spec else model
            scope_options = model_options if scope_model == model else llm.model_kwargs(scope_model, max_tokens=2200)
            optimization_model = optimization.get("model", model) if optimization is not None else model
            optimization_options = (model_options if optimization_model == model else
                                    llm.model_kwargs(optimization_model, max_tokens=14000))

            def read_base():
                if optimization is not None:
                    try:
                        return read_compact_optimization(figure, sources, client, optimization_model,
                                                         optimization_options, optimization,
                                                         response_cache_dir=read_options.get("response_cache_dir"))
                    except (CompactOptimizationError, json.JSONDecodeError, APIConnectionError) as exc:
                        fallback = request(figure, sources)
                        return {**fallback, "compact_optimization": "fallback", "compact_optimization_reason": str(exc)}
                if spec is None:
                    return request(figure, sources)
                if spec.get("_native_scope_grid_evidence"):
                    from pdf_scope_native_grid import read_native_scope_grid

                    with pdf_stage("native_scope_grid"):
                        if native := read_native_scope_grid(figure, spec):
                            return native
                try:
                    return read_compact_scope(figure, sources, client, scope_model, scope_options, spec,
                                              response_cache_dir=read_options.get("response_cache_dir"))
                except (CompactScopeError, json.JSONDecodeError) as exc:
                    fallback = request(figure, sources)
                    if incomplete_scope_products(fallback, spec):
                        scope = ("Read every contracted product drawn in this specific image. Preserve the printed "
                                 "label on each product and associate every yield and stereoselectivity with its "
                                 f"own label. Contracted product labels: {', '.join(spec['products'])}.")
                        fallback = request(figure, [*sources, ("scope_coverage", scope)])
                        if missing := incomplete_scope_products(fallback, spec):
                            raise CompactScopeError(f"Full scope reader left {len(missing)} contracted products incomplete "
                                                    f"including {', '.join(missing[:8])}") from exc
                    return {**fallback, "compact_scope": "fallback", "compact_scope_reason": str(exc)}

            def read():
                result = read_base()
                if propose_missing_products:
                    result = _propose_missing_product_graphs(figure, result, client, model, model_options)
                return result

            if cache_dir is None:
                result = read()
            else:
                identity = extraction
                if optimization is not None:
                    identity = {**identity, "compact_optimization": [optimization_signature, optimization,
                                                                    optimization_options]}
                elif spec is not None:
                    identity = {**identity, "compact_scope": [compact_signature, spec, scope_options]}
                key = _crop_cache_key(figure, sources, identity)
                result = _cached_crop(cache_dir, key, figure["figure_id"], read)
            if (scaffold_legend_review or review_options is not None) and spec is None and optimization is None:
                if (scaffold_legend_review and result.get("status") == "ok"
                        and figure.get("detector_label") == "table"
                        and result.get("targeted_role") == "substrate_scope"):
                    if amended := scaffold_legend_review(figure, result):
                        return amended
                if review_options is not None:
                    return _review_table_graphs(figure, sources, result, client, table_graph_review_model,
                                                review_options, read_figure=read_figure)
            return result
        except Exception as exc:
            return {"figure_id": figure["figure_id"], "status": "error",
                    "error": f"{type(exc).__name__}: {str(exc)[:300]}"}

    def profiled_extract(figure):
        with pdf_figure(figure):
            return extract(figure)

    with pdf_stage("extract_figure"), ordered_request_results(figures, profiled_extract, workers) as results:
        yield results
