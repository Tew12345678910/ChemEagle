"""Find unambiguous row/isomer requests for compact table structure review.

These groups are requests for source review, not evidence that any graph or
reaction is correct. In particular, shared printed product labels are not
used as unique identifiers.
"""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from openai import APIError
from PIL import Image

import llm_client as llm
from pdf_structure_review import _concrete_smiles, _image_part, _review_label
from pdf_targeted import _cached_response, _provider_scope, _response_transport_sha256, ordered_request_results


_ISOMER = re.compile(r"^\s*(cis|trans)(?:\s*[-‐–−]|\s+|$)", re.IGNORECASE)


def compact_isomer_groups(reactions, figure_id, normalize_label):
    """Group rows with one labeled reactant and two explicitly named isomers.

    A group represents one model request. Every row keeps its own entry and
    reaction ID; no graph is propagated to another row by this function.
    """
    figure_rows = [row for row in reactions if row.get("figure_id") == figure_id]
    entries = Counter(str(row.get("entry") or "").strip() for row in figure_rows)
    groups = {}
    for row in figure_rows:
        entry = str(row.get("entry") or "").strip()
        reaction_id = row.get("doc_reaction_id")
        reactants = [x for x in row.get("reactants") or [] if isinstance(x, dict)]
        products = [x for x in row.get("products") or [] if isinstance(x, dict)]
        if (not entry or entries[entry] != 1 or not reaction_id or len(reactants) != 1 or len(products) != 2):
            continue
        reactant = normalize_label(reactants[0].get("label"))
        if not reactant or any(product.get("smiles") for product in products):
            continue
        named = {}
        for product in products:
            match = _ISOMER.match(str(product.get("name") or ""))
            label = _review_label(product.get("label"), normalize_label)
            if not match or not label:
                break
            kind = match.group(1).casefold()
            if kind in named:
                break
            named[kind] = {"label": label, "name": str(product["name"]).strip()}
        if set(named) != {"cis", "trans"}:
            continue
        cis_label, trans_label = named["cis"]["label"], named["trans"]["label"]
        if cis_label == trans_label:
            shared_label = cis_label
        elif (cis_label.startswith("cis-") and trans_label.startswith("trans-")
              and cis_label[4:] == trans_label[6:]):
            shared_label = cis_label[4:]
        else:
            continue
        identity = (reactant, cis_label, trans_label, named["cis"]["name"], named["trans"]["name"])
        group = groups.setdefault(identity, {"reactant_label": reactant,
                                              "shared_product_label": shared_label,
                                              "product_labels": {kind: named[kind]["label"] for kind in ("cis", "trans")},
                                              "product_names": {kind: named[kind]["name"] for kind in ("cis", "trans")},
                                              "rows": []})
        group["rows"].append({"entry": entry, "reaction_id": reaction_id})
    return list(groups.values())



def linked_product_names(groups, paragraphs, doc_tag, normalize_label):
    """Locate explicit reactant-to-product links and nearby characterized names."""
    from pdf_si_names import systematic_name_headings

    evidence = []
    for group in groups:
        reactant = group["reactant_label"]
        matches = []
        for index in range(1, len(paragraphs)):
            heading, procedure = paragraphs[index - 1], paragraphs[index]
            if heading.get("doc") != doc_tag or procedure.get("doc") != doc_tag:
                continue
            pages = set(heading.get("pages") or ()) & set(procedure.get("pages") or ())
            if len(pages) != 1 or not heading.get("id") or not procedure.get("id"):
                continue
            text = str(procedure.get("text") or "")
            link = re.search(
                rf"\breaction\s+of\s+(?:\([^)]{{1,12}}\)\s*[-‐–−]?\s*)?"
                rf"{re.escape(reactant)}(?![a-z0-9]).{{0,160}}?"
                r"\b(?:afforded|yielded|provided|gave)\s+(?:(?:product|compound)\s+)?"
                r"(?P<product>\d{1,3}[a-z]{1,3})(?![a-z0-9])", text, re.I | re.S)
            if not link:
                continue
            product = normalize_label(link.group("product"))
            following = paragraphs[index + 1] if index + 1 < len(paragraphs) else {}
            next_text = (following.get("text") or "") if (following.get("doc") == doc_tag
                         and pages & set(following.get("pages") or ())) else ""
            sample = "\n".join((str(heading.get("text") or ""), text, str(next_text)))
            names = [(label, name) for label, name, _ in systematic_name_headings(sample, doc_tag)
                     if label == product]
            if len(names) != 1:
                continue
            matches.append({"reactant_label": reactant, "product_label": product, "name": names[0][1],
                            "doc": doc_tag, "page": next(iter(pages)), "heading_paragraph_id": heading["id"],
                            "procedure_paragraph_id": procedure["id"], "heading_quote": heading.get("text"),
                            "procedure_quote": link.group(0), "structure_source_verified": False,
                            "stereochemistry_source_verified": False})
        if len(matches) == 1:
            evidence.append({"entry": group["rows"][0]["entry"], **matches[0]})
    return evidence


def _read_compact_isomers(image, entries, client, model, cache_dir):
    prompt = ("For each requested entry " + ", ".join(entries) + ", read the drawn cis and trans products, "
              "applying that entry's printed substituent to each structure. Return ONLY JSON "
              '{"rows": {"ENTRY": {"cis": "isomeric SMILES or null", "trans": "isomeric SMILES or null"}}} '
              "with every requested entry key. Keep the two stereocenters, their printed absolute configurations, "
              "and every substituent position. Do not repeat reagents, measurements, yields, text, or conditions; "
              "use null when the structure is uncertain.")
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt},
                                               _image_part(image, (0, 0, image.width, image.height))]}]
    options = llm.model_kwargs(model, max_tokens=4500)

    def parse(content):
        payload = llm.loads_lenient(content)
        rows = payload.get("rows") if isinstance(payload, dict) else None
        if not isinstance(rows, dict):
            raise ValueError("Compact table response did not contain a row map")
        return {"rows": rows}

    def extract():
        response, _ = llm.final_json_call(client, model, messages, options, stream=True, max_rounds=1)
        choice = response.choices[0]
        if choice.finish_reason != "stop":
            raise ValueError("Compact table response was incomplete")
        return parse(choice.message.content), choice.message.content

    if cache_dir is None:
        return extract()[0]
    key = sha256(json.dumps(["compact_table_isomers", _provider_scope(client), model, options, messages,
                             _response_transport_sha256()], sort_keys=True).encode()).hexdigest()
    return _cached_response(cache_dir / f"{key}.json", key, parse, extract)


def review_compact_tables(figures, reactions, image_root, selected, normalize_label, client, model,
                          cache_dir=None, workers=1, paragraphs=None):
    """Return figure-bound review candidates without changing reaction graphs."""
    cache = Path(cache_dir) / "compact-table-structures" if cache_dir is not None else None
    if cache is not None:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    reviews = []
    for figure in figures:
        figure_id = figure.get("figure_id")
        if figure.get("status") != "ok" or ("all" not in selected and figure_id not in selected):
            continue
        groups = compact_isomer_groups(reactions, figure_id, normalize_label)
        if not groups:
            continue
        content = (Path(image_root) / figure["image"]).read_bytes()
        with Image.open(BytesIO(content)) as opened:
            image = opened.convert("RGB")
        batches = [groups[start:start + 7] for start in range(0, len(groups), 7)]

        def read(batch):
            try:
                entries = [group["rows"][0]["entry"] for group in batch]
                return _read_compact_isomers(image, entries, client, model, cache), None
            except (APIError, OSError, ValueError) as error:
                return None, type(error).__name__

        candidates, failures = [], []
        with ordered_request_results(batches, read, workers) as results:
            for batch, (response, error) in zip(batches, results, strict=True):
                entries = [group["rows"][0]["entry"] for group in batch]
                if error:
                    failures.append({"entries": entries, "error_type": error})
                for group in batch:
                    row = group["rows"][0]
                    values = (response or {}).get("rows", {}).get(row["entry"], {})
                    if not isinstance(values, dict):
                        values = {}
                    for isomer in ("cis", "trans"):
                        candidates.append({"entry": row["entry"], "reaction_id": row["reaction_id"],
                                           "isomer": isomer, "smiles": _concrete_smiles(values.get(isomer)),
                                           "structure_source_verified": False,
                                           "stereochemistry_source_verified": False})
        review = {"figure_id": figure_id, "doc": figure["doc"], "page": figure["page"],
                        "figure_bbox": figure["bbox"], "image_sha256": sha256(content).hexdigest(),
                        "image_size": list(image.size), "model": model, "groups": groups,
                        "candidates": candidates, "failures": failures}
        if paragraphs is not None:
            review["linked_product_names"] = linked_product_names(groups, paragraphs, figure["doc"], normalize_label)
        reviews.append(review)
    return reviews


def audit_compact_table_reviews(figures, reactions, reviews, selected, normalize_label, model, image_root=None,
                                paragraphs=None):
    """Recheck coverage, identities and source bindings; never certify chemistry."""
    expected = {figure["figure_id"]: figure for figure in figures if figure.get("status") == "ok"
                and ("all" in selected or figure.get("figure_id") in selected)
                and compact_isomer_groups(reactions, figure["figure_id"], normalize_label)}
    if len(reviews) != len(expected) or {review.get("figure_id") for review in reviews} != set(expected):
        raise ValueError("Compact table review coverage differs from selected figures")
    for review in reviews:
        figure = expected[review["figure_id"]]
        groups = compact_isomer_groups(reactions, review["figure_id"], normalize_label)
        if "linked_product_names" in review and (paragraphs is None or review["linked_product_names"] !=
                linked_product_names(groups, paragraphs, figure["doc"], normalize_label)):
            raise ValueError("Compact table linked product names differ from source paragraphs")
        if ((review.get("doc"), review.get("page"), review.get("figure_bbox"), review.get("model"))
                != (figure.get("doc"), figure.get("page"), figure.get("bbox"), model)
                or review.get("groups") != groups):
            raise ValueError("Compact table review source or row groups differ")
        size = review.get("image_size")
        if (not isinstance(size, list) or len(size) != 2 or any(type(value) is not int or value <= 0 for value in size)
                or not re.fullmatch(r"[0-9a-f]{64}", str(review.get("image_sha256") or ""))):
            raise ValueError("Compact table review image metadata is invalid")
        wanted = [(group["rows"][0]["entry"], group["rows"][0]["reaction_id"], isomer)
                  for group in groups for isomer in ("cis", "trans")]
        candidates = review.get("candidates") or []
        actual = [(x.get("entry"), x.get("reaction_id"), x.get("isomer")) for x in candidates]
        if actual != wanted or any(
                x.get("structure_source_verified") is not False
                or x.get("stereochemistry_source_verified") is not False
                or (x.get("smiles") is not None and _concrete_smiles(x["smiles"]) != x["smiles"])
                for x in candidates):
            raise ValueError("Compact table candidate identities or graphs differ")
        batches = [[group["rows"][0]["entry"] for group in groups[start:start + 7]]
                   for start in range(0, len(groups), 7)]
        failures = review.get("failures")
        if not isinstance(failures, list):
            raise ValueError("Compact table review failure list is missing")
        failed_batches = []
        for failure in failures:
            entries = failure.get("entries")
            if entries not in batches or entries in failed_batches or not failure.get("error_type"):
                raise ValueError("Compact table review failure does not match a batch")
            failed_batches.append(entries)
            if any(candidate.get("smiles") is not None for candidate in candidates if candidate["entry"] in entries):
                raise ValueError("Failed compact table batch contains a candidate")
        if image_root is not None:
            content = (Path(image_root) / figure["image"]).read_bytes()
            with Image.open(BytesIO(content)) as image:
                size = list(image.size)
            if review.get("image_sha256") != sha256(content).hexdigest() or review.get("image_size") != size:
                raise ValueError("Compact table review image differs")


def annotate_compact_table_reviews(reactions, reviews):
    """Mark rows for source review without copying candidate graphs between them."""
    wanted = {}
    for review in reviews:
        for group in review["groups"]:
            representative = group["rows"][0]["entry"]
            for row in group["rows"]:
                for isomer in ("cis", "trans"):
                    wanted[(row["reaction_id"], isomer)] = {
                        "status": "source_review_required", "figure_id": review["figure_id"],
                        "representative_entry": representative, "isomer": isomer,
                        "reason": "representative_candidate" if row["entry"] == representative else "related_row_for_review"}
    count = 0
    for row in reactions:
        for product in row.get("products") or []:
            if not isinstance(product, dict):
                continue
            product.pop("compact_table_structure_review", None)
            match = _ISOMER.match(str(product.get("name") or ""))
            if match and (mark := wanted.get((row.get("doc_reaction_id"), match.group(1).casefold()))):
                product["compact_table_structure_review"] = dict(mark)
                count += 1
    return count


def compact_table_review_summary(reviews, warning_records):
    return {"figures": len(reviews), "groups": sum(len(x["groups"]) for x in reviews),
            "candidates": sum(len(x["candidates"]) for x in reviews),
            "missing_candidates": sum(candidate["smiles"] is None for x in reviews for candidate in x["candidates"]),
            "failed_batches": sum(len(x["failures"]) for x in reviews), "warning_records": warning_records}
