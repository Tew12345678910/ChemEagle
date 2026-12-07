"""Convert a local PDF extraction to the ChemEagle saved-review format."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from unicodedata import normalize


MAX_REVIEW_BYTES = 3 * 1024 * 1024

_ADDITIONAL_INFO_LABELS = {
    "ee": "Enantiomeric excess", "enantiomeric_excess": "Enantiomeric excess",
    "enantioselectivity": "Enantioselectivity", "er": "Enantiomeric ratio",
    "enantiomeric_ratio": "Enantiomeric ratio", "dr": "Diastereomeric ratio",
    "diastereomeric_ratio": "Diastereomeric ratio", "diastereoselectivity": "Diastereoselectivity",
    "conversion": "Conversion", "selectivity": "Selectivity", "observation": "Observation",
    "series_parameter": "Series parameter",
}


def structure_review_status(row):
    """Summarize known structure flags; no flag is not a chemistry verification."""
    fields = ("cross_figure_stereo_review", "native_stereo_review", "related_stereo_review", "native_product_crop_review",
              "localized_structure_review", "compact_table_structure_review",
              "unassigned_stereo_review", "stereo_mixture_review")
    flagged = []
    for side in ("reactants", "products"):
        for index, item in enumerate(row.get(side) or []):
            if not isinstance(item, dict):
                continue
            reasons = [field for field in fields if item.get(field)]
            if (item.get("formula_check") or {}).get("matches") is False:
                reasons.append("formula_disagreement")
            if reasons:
                flagged.append({"side": side, "index": index, "label": item.get("label"), "reasons": reasons})
    return {"status": "review_required" if flagged else "not_assessed", "flagged_structures": flagged}


def _checked_page(sources, doc, page):
    if doc not in sources or type(page) is not int or not 1 <= page <= sources[doc]["pages"]:
        raise ValueError(f"Invalid source page {doc!r}, {page!r}")


def _check_named_structure_sources(sources, row):
    for field in ("products", "reactants", "conditions"):
        for item in row.get(field) or []:
            if not isinstance(item, dict):
                continue
            structure = item.get("label_structure_from") or {}
            if named := structure.get("named_source"):
                _checked_page(sources, named.get("doc"), named.get("page"))


def _check_quote_pages(sources, paragraphs, evidence):
    if not evidence or "pages" not in evidence:
        return None
    paragraph = paragraphs.get(evidence.get("source_id"))
    if paragraph is None:
        raise ValueError("Page-linked quote has no source paragraph")
    from main_pdf import _quote_pages

    pages = _quote_pages(paragraph, evidence.get("quote", ""))
    if not pages or pages != evidence["pages"]:
        raise ValueError(f"Quote page provenance differs for {paragraph['id']}")
    for page in pages:
        _checked_page(sources, paragraph["doc"], page)
    return pages[0]


def _link_table_product_evidence(figure, review):
    """Bind candidate rows to unique RxnIM product boxes inside their table."""
    native = figure.get("native_rxnim_source_review") or figure.get("pdf_image_review") or {}
    producer = native.get("native_producer") or {}
    templates = native.get("native_templates") or []
    if review.get("read_status") != "ok" or not templates or not all(
        producer.get(key) for key in ("image_sha256", "templates_sha256")
    ):
        return []
    bbox = figure.get("bbox") or []
    section = review["section"]
    if len(bbox) != 4 or not all(
        type(y) in (int, float) and math.isfinite(y)
        for y in (bbox[1], bbox[3], section.get("top"), section.get("bottom"))
    ):
        return []
    _, top, _, bottom = bbox
    if not top <= section["top"] < section["bottom"] <= bottom:
        return []

    from rdkit import Chem, rdBase

    def graph(species):
        smiles = species.get("smiles") if isinstance(species, dict) else None
        if not isinstance(smiles, str) or not smiles or "*" in smiles:
            return None
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(molecule, isomericSmiles=True) if molecule else None

    boxes = defaultdict(list)
    for template_index, template in enumerate(templates):
        for product_index, product in enumerate(template.get("products") or []):
            box = product.get("bbox") or []
            if (len(box) != 4 or not all(
                type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in box
            ) or box[0] >= box[2] or box[1] >= box[3]):
                continue
            if (top + box[1] * (bottom - top) < section["top"]
                    or top + box[3] * (bottom - top) > section["bottom"]):
                continue
            if key := graph(product):
                boxes[key].append((template_index, product_index, box))

    links = []
    for row_index, row in enumerate(review["reactions"]):
        if not isinstance(row, dict):
            continue
        for product_index, product in enumerate(row.get("products") or []):
            matches = boxes.get(graph(product), [])
            if len(matches) != 1:
                continue
            template_index, native_product_index, box = matches[0]
            links.append({
                "status": "source_review_required",
                "table": section["table"],
                "row_index": row_index,
                "entry": row.get("entry"),
                "product_index": product_index,
                "product_label": product.get("label"),
                "native_template_index": template_index,
                "native_product_index": native_product_index,
                "native_bbox": box,
                "image_sha256": producer["image_sha256"],
                "templates_sha256": producer["templates_sha256"],
            })
    return links


def build_review(document, source_digest, *, enforce_upload_limit=True):
    sources = {
        item["doc"]: {"doc": item["doc"], "name": Path(item["path"]).name, "pages": item["pages"]}
        for item in document["document"]["files"]
    }
    results = defaultdict(list)
    seen_ids = set()
    paragraphs = {entry["id"]: entry for entry in document.get("paragraphs") or [] if entry.get("page_ends")}
    figure_sources = {figure.get("figure_id"): (figure.get("doc"), figure.get("page"))
                      for figure in document.get("figures") or []}
    figures_by_id = {figure.get("figure_id"): figure for figure in document.get("figures") or []}
    options = document["document"].get("options") or {}
    compact_model = options.get("compact_table_review_model")
    compact_reviews = document.get("compact_table_structure_reviews")
    if compact_model:
        from main_pdf import norm_label
        from pdf_compact_table_review import (annotate_compact_table_reviews, audit_compact_table_reviews,
                                               compact_table_review_summary)

        if not isinstance(compact_reviews, list):
            raise ValueError("Missing compact table structure reviews")
        selected_compact = set(options.get("compact_table_review_figures") or ())
        if not selected_compact:
            raise ValueError("Missing compact table review figure selection")
        if options.get("compact_table_linked_names_version") == 1 and any(
                "linked_product_names" not in review for review in compact_reviews):
            raise ValueError("Missing compact table linked product names")
        audit_compact_table_reviews(document.get("figures") or [], document["reactions"], compact_reviews,
                                    selected_compact, norm_label, compact_model, paragraphs=document.get("paragraphs"))
        checked_rows = deepcopy(document["reactions"])
        flagged = annotate_compact_table_reviews(checked_rows, compact_reviews)
        for actual, expected in zip(document["reactions"], checked_rows, strict=True):
            for product, checked in zip(actual.get("products") or [], expected.get("products") or [], strict=True):
                if isinstance(product, dict) and product.get("compact_table_structure_review") != checked.get("compact_table_structure_review"):
                    raise ValueError("Invalid compact table structure review warning")
        if (document.get("summary") or {}).get("compact_table_structure_review") != compact_table_review_summary(compact_reviews, flagged):
            raise ValueError("Invalid compact table structure review summary")
        for compact_review in compact_reviews:
            _checked_page(sources, compact_review.get("doc"), compact_review.get("page"))
            for linked in compact_review.get("linked_product_names") or []:
                _checked_page(sources, linked.get("doc"), linked.get("page"))
    elif compact_reviews is not None or any(
            isinstance(product, dict) and product.get("compact_table_structure_review")
            for row in document["reactions"] for product in row.get("products") or []):
        raise ValueError("Compact table review has no configured model")
    if selected := options.get("localized_structure_review"):
        from main_pdf import norm_label
        from pdf_structure_review import _ambiguous_review_labels, _review_label, annotate_localized_structure_review

        rows = deepcopy(document["reactions"])
        candidates = document.get("localized_structure_candidates")
        if not isinstance(candidates, list):
            raise ValueError("Missing localized structure review candidates")
        ambiguous = _ambiguous_review_labels(rows, set(selected), norm_label)
        if any((candidate.get("figure_id"), _review_label(candidate.get("label"), norm_label)) in ambiguous
               for candidate in candidates):
            raise ValueError("Localized structure candidate has an ambiguous product label")
        coverage = annotate_localized_structure_review(
            rows, candidates, set(selected), norm_label,
            all_products=bool(options.get("localized_structure_review_all_products")),
            biaryl_risk=bool(options.get("localized_structure_biaryl_risk")),
            biaryl_external_only=bool(options.get("localized_structure_biaryl_external_only")))
        for actual, expected in zip(document["reactions"], rows, strict=True):
            for product, checked in zip(actual.get("products") or [], expected.get("products") or [], strict=True):
                if isinstance(product, dict) and product.get("localized_structure_review") != checked.get("localized_structure_review"):
                    raise ValueError("Invalid localized structure review warning")
        recorded = (document.get("summary") or {}).get("localized_structure_review") or {}
        if any(recorded.get(key) != value for key, value in coverage.items()) or recorded.get("candidates") != len(candidates):
            raise ValueError("Invalid localized structure review coverage")
    product_review_model = (document.get("document", {}).get("options") or {}).get("native_product_review_model")
    crop_reviews = document.get("native_product_crop_reviews")
    if product_review_model or crop_reviews is not None or any(
            isinstance(m, dict) and m.get("native_product_crop_review")
            for row in document["reactions"] for m in row.get("products") or []):
        from pdf_native_product_review import audit_native_product_reviews

        if not product_review_model or not isinstance(crop_reviews, list):
            raise ValueError("Missing native product crop review metadata")
        native_map = {}
        for figure in document.get("figures") or []:
            for field in ("native_rxnim_source_review", "pdf_image_review"):
                native = figure.get(field) or {}
                if native.get("native_producer"):
                    native_map[figure["figure_id"]] = native
                    break
        if any(review.get("model") != product_review_model for review in crop_reviews):
            raise ValueError("Invalid native product crop review model")
        audit_native_product_reviews(document.get("figures") or [], document["reactions"], native_map, crop_reviews,
                                     flag_abstentions=options.get("native_product_review_warn_abstentions") is True)
    formula_sources = None
    if any(isinstance(m, dict) and m.get("formula_check")
           for row in document["reactions"] for m in row.get("products") or []):
        from main_pdf import norm_label
        from pdf_formula_qc import _source_formulas

        formula_sources = _source_formulas(document.get("paragraphs") or [], norm_label)
    stereo_expected = None
    if any(isinstance(m, dict) and (m.get("native_stereo_review") or m.get("cross_figure_stereo_review") or m.get("related_stereo_review"))
           for row in document["reactions"] for side in ("reactants", "products") for m in row.get(side) or []):
        from pdf_native_stereo_review import annotate_cross_figure_stereo_conflicts, annotate_native_stereo_conflicts, annotate_related_stereo_review

        probes = [{"figure_id": row.get("figure_id"), "doc": row.get("doc"), "figure_role": row.get("figure_role"), **{
            side: [{k: v for k, v in molecule.items() if k not in ("native_stereo_review", "cross_figure_stereo_review", "related_stereo_review")}
                   if isinstance(molecule, dict) else molecule for molecule in row.get(side) or []]
            for side in ("reactants", "products")}} for row in document["reactions"]]
        native_map = {}
        for figure in document.get("figures") or []:
            for field in ("native_rxnim_source_review", "pdf_image_review"):
                native = figure.get(field) or {}
                if native.get("native_producer"):
                    native_map[figure["figure_id"]] = native
                    break
        annotate_native_stereo_conflicts(probes, native_map)
        annotate_cross_figure_stereo_conflicts(probes)
        annotate_related_stereo_review(probes)
        stereo_expected = probes
    multi_table_reviews = []
    for figure in document.get("figures") or []:
        for review in figure.get("multi_table_reviews") or []:
            section = review.get("section") or {}
            source_text = (figure.get("caption") or "") + "\n" + (figure.get("box_text") or "")
            _checked_page(sources, figure.get("doc"), figure.get("page"))
            if (review.get("status") != "source_review_required"
                    or section.get("doc") != figure.get("doc") or section.get("page") != figure.get("page")
                    or not section.get("quote") or section["quote"] not in source_text
                    or (review.get("read_status") == "adjacent_crop" and
                        figure_sources.get(review.get("adjacent_figure_id")) != (figure.get("doc"), figure.get("page")))
                    or not isinstance(review.get("reactions"), list)):
                raise ValueError("Invalid multi-table review evidence")
            exported = {**review, "figure_id": figure["figure_id"], "doc": figure["doc"],
                        "page": figure["page"]}
            exported.pop("native_product_links", None)
            if links := _link_table_product_evidence(figure, review):
                exported["native_product_links"] = links
            multi_table_reviews.append(exported)
    for row_index, row in enumerate(document["reactions"]):
        doc, page = row["doc"], row["page"]
        _checked_page(sources, doc, page)
        if conflict := row.get("label_source_review"):
            figure_id = row.get("figure_id")
            figure = figures_by_id.get(figure_id) or {}
            source_text = normalize("NFKC", figure.get("box_text") or "")
            alternatives = conflict.get("alternatives") or []
            if (conflict.get("status") != "source_review_required"
                    or conflict.get("figure_id") != figure_id
                    or figure_sources.get(figure_id) != (doc, page)
                    or not isinstance(alternatives, list) or not alternatives
                    or any(not isinstance(item, dict) or not isinstance(item.get("quote"), str)
                           or not item["quote"] or item["quote"] not in source_text for item in alternatives)):
                raise ValueError("Invalid figure label-conflict source")
        _check_named_structure_sources(sources, row)
        for side in ("reactants", "products"):
            for molecule_index, molecule in enumerate(row.get(side) or []):
                if not isinstance(molecule, dict):
                    continue
                if conflict := molecule.get("related_stereo_review"):
                    if (figure_sources.get(row.get("figure_id")) != (doc, page)
                            or stereo_expected[row_index][side][molecule_index].get("related_stereo_review") != conflict):
                        raise ValueError("Invalid related stereo review source")
                if conflict := molecule.get("cross_figure_stereo_review"):
                    alternatives = conflict.get("alternatives") or []
                    if (conflict.get("status") != "source_review_required"
                            or figure_sources.get(row.get("figure_id")) != (doc, page)
                            or not alternatives
                            or any(figure_sources.get(x.get("figure_id"), (None, None))[0] != doc for x in alternatives)
                            or stereo_expected[row_index][side][molecule_index].get("cross_figure_stereo_review") != conflict):
                        raise ValueError("Invalid cross-figure stereo review source")
                if not (conflict := molecule.get("native_stereo_review")):
                    continue
                figure = figures_by_id.get(row.get("figure_id")) or {}
                native = figure.get("native_rxnim_source_review") or figure.get("pdf_image_review") or {}
                producer = native.get("native_producer") or {}
                if (conflict.get("status") != "source_review_required"
                        or conflict.get("reason") != "same_figure_native_stereo_disagreement"
                        or conflict.get("figure_id") != row.get("figure_id")
                        or figure_sources.get(row.get("figure_id")) != (doc, page)
                        or conflict.get("image_sha256") != producer.get("image_sha256")
                        or conflict.get("templates_sha256") != producer.get("templates_sha256")
                        or not isinstance(conflict.get("native_smiles"), str)):
                    raise ValueError("Invalid native stereo review source")
                if stereo_expected[row_index][side][molecule_index].get("native_stereo_review") != conflict:
                    raise ValueError("Invalid native stereo review comparison")
        if paragraphs:
            if row.get("source") == "text":
                evidence_page = _check_quote_pages(sources, paragraphs, row.get("evidence"))
                if evidence_page is not None and evidence_page != page:
                    raise ValueError("Narrative reaction page differs from its source quote")
                for measurement in row.get("additional_info") or []:
                    _check_quote_pages(sources, paragraphs, measurement.get("evidence"))
            for mention in row.get("text_mentions") or []:
                _check_quote_pages(sources, paragraphs, mention)
                _check_quote_pages(sources, paragraphs, mention.get("yield_evidence"))
        if row.get("extraction_source") == "native_pdf_table_continuation":
            evidence = row.get("evidence") or {}
            header = evidence.get("header") or {}
            if (evidence.get("page") != page or header.get("page") != page - 1
                    or figure_sources.get(row.get("figure_id")) != (doc, page)
                    or figure_sources.get(header.get("figure_id")) != (doc, page - 1)):
                raise ValueError(f"Invalid continuation header for {doc!r} page {page}")
        for product in row.get("products") or ():
            if isinstance(product, dict) and (check := product.get("formula_check")):
                from main_pdf import norm_label
                from pdf_formula_qc import _composition
                from rdkit import Chem, rdBase
                from rdkit.Chem.rdMolDescriptors import CalcMolFormula

                expected = (formula_sources or {}).get(norm_label(product.get("label")))
                with rdBase.BlockLogs():
                    molecule = Chem.MolFromSmiles(product.get("smiles") or "")
                if (not expected or check.get("sources") != expected or molecule is None
                        or Chem.GetFormalCharge(molecule) or "." in (product.get("smiles") or "")
                        or "*" in (product.get("smiles") or "")):
                    raise ValueError("Invalid source-linked formula check")
                formula = CalcMolFormula(molecule)
                atoms = _composition(formula)
                if (atoms is None or check.get("smiles_formula") != formula
                        or check.get("matches") is not (dict(atoms) == expected[0]["neutral_atoms"])):
                    raise ValueError("Invalid source-linked formula comparison")
            if isinstance(product, dict) and (crystal := product.get("crystal_reference")):
                _checked_page(sources, crystal["si_doc"], crystal["si_page"])
        for measurement in row.get("additional_info") or []:
            for source in (measurement.get("scope_confirmation") or {}).get("si_sources") or []:
                _checked_page(sources, source.get("doc"), source.get("page"))
        reaction_id = row.get("doc_reaction_id") or f"{doc}:{page}:{len(results[doc, page]) + 1}"
        if reaction_id in seen_ids:
            raise ValueError(f"Duplicate reaction identifier {reaction_id!r}")
        seen_ids.add(reaction_id)
        record = {**row, "reaction_id": reaction_id, "structure_review": structure_review_status(row)}
        # The web viewer reads conditions and the scalar yield field.
        reported = [item for item in row.get("additional_info", []) if item.get("role") in {"yield", "recovery"}]
        yields = [item for item in reported if item["role"] == "yield"]
        conditions = list(row.get("conditions") or [])
        if len(yields) == 1 and not record.get("yield"):
            record["yield"] = yields[0]["text"]
            if yields[0].get("basis"):
                record["yield_type"] = yields[0]["basis"]
        for measurement in reported:
            if measurement["role"] == "yield" and len(yields) == 1:
                continue
            qualification = " · ".join(filter(None, (measurement["text"], measurement.get("basis"))))
            label = measurement.get("label") or measurement.get("product_label")
            description = "Recovery" if measurement["role"] == "recovery" else "Yield"
            if label:
                description += f" of {label}"
            conditions.append({"role": measurement["role"], "text": f"{description} {qualification}"})
        # Outcome annotations such as "N.R." are not yields. The viewer reads
        # conditions, so surface the reported text there as well as preserving
        # the original additional_info on the record.
        for outcome in row.get("additional_info") or []:
            value = outcome.get("text")
            if outcome.get("role") != "outcome" or not isinstance(value, str) or not value.strip():
                continue
            text = "Outcome " + value.strip()
            if not any(item.get("role") == "outcome" and item.get("text") in {text, value.strip()}
                       for item in conditions):
                conditions.append({"role": "outcome", "text": text})
            if re.fullmatch(r"(?:n\s*\.?\s*[rd]\.?|no\s+reaction|not\s+detected|not\s+determined)",
                            value.strip(), flags=re.IGNORECASE):
                record.setdefault("outcome_review", {
                    "reported_text": value.strip(),
                    "reason": "reported_outcome_requires_source_review",
                    "product_interpretation_requires_review": bool(record.get("products")),
                })
        for measurement in row.get("additional_info") or []:
            value = measurement.get("text")
            if measurement.get("role") != "remaining_substrate" or not isinstance(value, str) or not value.strip():
                continue
            label = measurement.get("label")
            text = "Remaining starting material" + (f" {label}" if label else "") + f": {value.strip()}"
            if not any(item.get("role") == "remaining_substrate" and item.get("text") == text for item in conditions):
                conditions.append({"role": "remaining_substrate", "text": text})
            record.setdefault("remaining_substrate_review", {
                "reason": "model_reported_remaining_substrate_requires_source_review",
                "label": label,
                "product_interpretation_requires_review": bool(record.get("products")),
            })
        for measurement in row.get("additional_info") or []:
            role, value = measurement.get("role"), measurement.get("text")
            if not isinstance(role, str) or role not in _ADDITIONAL_INFO_LABELS or not isinstance(value, str) or not value.strip():
                continue
            basis = measurement.get("basis")
            qualifier = value.strip() + (f" · {basis.strip()}" if isinstance(basis, str) and basis.strip() else "")
            text = f"{_ADDITIONAL_INFO_LABELS[role]} {qualifier}"
            if not any(item.get("role") == role and item.get("text") in {text, value.strip()}
                       for item in conditions):
                conditions.append({"role": role, "text": text})
        record["conditions"] = conditions
        results[doc, page].append(record)

    pages = []
    for (doc, page), records in sorted(results.items()):
        item = {"source_document": doc, "source_page": page, "result": {"reactions": records}}
        if doc == "main":
            item["page_number"] = page
        pages.append(item)
    si_observations = document.get("reported_si_yields", [])
    for observation in si_observations:
        doc = observation["doc"]
        _checked_page(sources, doc, observation["page"])
        evidence = observation.get("evidence") or {}
        if evidence.get("source") == "scan OCR and figure":
            if (figure_sources.get(evidence.get("figure_id")) != (doc, observation["page"])
                    or not isinstance(evidence.get("image_sha256"), str)
                    or not re.fullmatch(r"[0-9a-f]{64}", evidence["image_sha256"])):
                raise ValueError("Invalid scanned characterization source")
        _check_named_structure_sources(sources, observation)
        heading_page = (observation.get("evidence") or {}).get("heading_page")
        if heading_page is not None:
            _checked_page(sources, doc, heading_page)
        if candidate := observation.get("article_experiment_candidate"):
            from pdf_si_experiment_links import suggest_article_experiment

            if (candidate != suggest_article_experiment(observation, document["reactions"])
                    or figure_sources.get(candidate.get("figure_id")) != ("main", candidate.get("page"))):
                raise ValueError("Invalid article experiment candidate")
    snapshot = {
        "results": pages,
        "reported_si_yields": si_observations,
        "provenance": {
            "source_sha256": source_digest,
            "sources": list(sources.values()),
            "model": document["document"].get("model"),
        },
    }
    if options.get("research_details_export_version") == 1:
        from pdf_research_details import extract_research_details

        details = document["research_details"]
        if details != extract_research_details(document.get("paragraphs") or []):
            raise ValueError("Research details differ from source paragraphs")
        for item in details["paragraphs"]:
            for page in item["pages"]:
                _checked_page(sources, item["doc"], page)
        snapshot["research_details"] = deepcopy(details)
    if options.get("clairic_crop_export_version") == 1:
        for figure_field, output_field in (("clairic_crop", "clairic_crop_reviews"),
                                           ("clairic_ee_crop", "clairic_ee_crop_reviews")):
            if figure_field == "clairic_ee_crop" and not options.get("clairic_ee_verify"):
                continue
            crop_reports = []
            for figure in document.get("figures") or []:
                report = figure.get(figure_field)
                if report is None:
                    continue
                _checked_page(sources, figure.get("doc"), figure.get("page"))
                if (not isinstance(report, dict) or not isinstance(report.get("fields"), list)
                        or report.get("verification_scope") != "numeric_value_only; compound_or_entry_label_not_verified"
                        or (figure_field == "clairic_ee_crop" and report.get("measurement") != "ee")):
                    raise ValueError("Invalid Clairic crop report")
                for field in report["fields"]:
                    if not isinstance(field, dict) or not isinstance(field.get("label"), str):
                        raise ValueError("Invalid Clairic crop field")
                    expected, value = field.get("expected"), field.get("value")
                    if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 100)
                           for v in (expected, value)):
                        raise ValueError("Invalid Clairic crop value")
                    status = ("missing" if value is None else "read" if expected is None else
                              "value_agrees" if value == expected else "value_disagrees")
                    if field.get("status") != status:
                        raise ValueError("Invalid Clairic crop comparison")
                crop_reports.append({"figure_id": figure.get("figure_id"), "doc": figure["doc"],
                                     "page": figure["page"], "figure_bbox": figure.get("bbox"),
                                     "report": deepcopy(report)})
            snapshot[output_field] = crop_reports
    table_graph_reviews = []
    for figure in document.get("figures") or []:
        graph_review = figure.get("table_graph_review")
        if not isinstance(graph_review, dict) or graph_review.get("status") not in {"unavailable", "unmatched"}:
            continue
        _checked_page(sources, figure.get("doc"), figure.get("page"))
        table_graph_reviews.append({"figure_id": figure["figure_id"], "doc": figure["doc"],
                                    "page": figure["page"], "status": graph_review["status"],
                                    "model": graph_review.get("model")})
    if table_graph_reviews:
        snapshot["incomplete_table_graph_reviews"] = table_graph_reviews
    if compact_reviews is not None:
        snapshot["compact_table_structure_reviews"] = compact_reviews
        snapshot["compact_table_structure_review_summary"] = document["summary"]["compact_table_structure_review"]
    if crop_reviews is not None:
        snapshot["native_product_crop_reviews"] = crop_reviews
    if multi_table_reviews:
        snapshot["multi_table_reviews"] = multi_table_reviews
    native_reviews, native_review_ids = [], set()
    for figure in document.get("figures") or []:
        for field in ("pdf_image_review", "native_rxnim_source_review"):
            review = figure.get(field) or {}
            producer = review.get("native_producer")
            if not producer:
                continue
            from pdf_rxnim_checkpoint import _content_key, _valid_templates

            templates = review.get("native_templates")
            _checked_page(sources, figure.get("doc"), figure.get("page"))
            if (not figure.get("figure_id") or figure["figure_id"] in native_review_ids
                    or review.get("status") != "ok" or not _valid_templates(templates)
                    or producer.get("templates_sha256") != _content_key(templates)
                    or not re.fullmatch(r"[0-9a-f]{64}", str(producer.get("image_sha256") or ""))):
                raise ValueError("Invalid native RxnIM review evidence")
            native_review_ids.add(figure["figure_id"])
            native_reviews.append({"status": "source_review_required", "doc": figure["doc"],
                                   "page": figure["page"], "figure_id": figure["figure_id"],
                                   "figure_bbox": figure.get("bbox"), "producer": producer,
                                   "native_templates": templates})
    if native_reviews:
        snapshot["native_rxnim_reviews"] = native_reviews
    if scale_observations := document.get("narrative_scale_observations"):
        from pdf_narrative_scale import collect_scale_observations

        valid = collect_scale_observations(document.get("paragraphs") or [])
        if any(item not in valid for item in scale_observations):
            raise ValueError("Invalid narrative scale observation")
        for item in scale_observations:
            for page in item["pages"]:
                _checked_page(sources, item["doc"], page)
        snapshot["narrative_scale_observations"] = scale_observations
    if name_reviews := document.get("name_resolution_reviews"):
        for review in name_reviews:
            source = review.get("source") or {}
            _checked_page(sources, source.get("doc"), source.get("page"))
            if (review.get("status") != "source_review_required" or not review.get("label")
                    or not isinstance(source.get("quote"), str) or not source["quote"].strip()):
                raise ValueError("Invalid name-resolution review source")
        snapshot["name_resolution_reviews"] = name_reviews
    if "sparse_scanned_page_text" in document:
        observations = document["sparse_scanned_page_text"]
        for observation in observations:
            _checked_page(sources, observation.get("doc"), observation.get("page"))
            figure_ids = observation.get("figure_ids")
            readings = observation.get("readings")
            if (observation.get("status") != "unverified_ocr"
                    or not re.fullmatch(r"[0-9a-f]{64}", str(observation.get("source_pdf_sha256") or ""))
                    or not re.fullmatch(r"[0-9a-f]{64}", str(observation.get("rendered_png_sha256") or ""))
                    or not isinstance(figure_ids, list) or not figure_ids
                    or not all(figure_sources.get(fid) == (observation.get("doc"), observation.get("page"))
                               for fid in figure_ids)
                    or not isinstance(readings, list) or len(readings) != 2
                    or {reading.get("psm") for reading in readings if isinstance(reading, dict)} != {3, 6}
                    or any(not isinstance(reading, dict) or reading.get("engine") != "tesseract"
                           or not isinstance(reading.get("text"), str) for reading in readings)):
                raise ValueError("Invalid sparse scanned-page OCR source")
        snapshot["sparse_scanned_page_text"] = observations
    if observations := document.get("structure_observations"):
        for observation in observations:
            doc, page = observation["doc"], observation["page"]
            _checked_page(sources, doc, page)
            _check_named_structure_sources(sources, observation)
            if not doc.startswith("si") or figure_sources.get(observation.get("figure_id")) != (doc, page):
                raise ValueError(f"Invalid structure observation source {observation.get('figure_id')!r}")
        snapshot["structure_observations"] = observations
    if options.get("bounded_si_drawings") and "si_spectrum_drawings" not in document:
        raise ValueError("Missing bounded SI drawing observations")
    if "si_spectrum_drawings" in document:
        if options.get("si_spectrum_label_compare_version") == 1:
            from pdf_spectrum_review import compare_registry_label_candidates

            recomputed = deepcopy(document["si_spectrum_drawings"])
            compare_registry_label_candidates(recomputed, document.get("compounds") or [])
            for actual, expected in zip(document["si_spectrum_drawings"], recomputed, strict=True):
                for candidate, checked in zip(actual.get("candidates") or [], expected.get("candidates") or [], strict=True):
                    if candidate.get("registry_label_comparison") != checked.get("registry_label_comparison"):
                        raise ValueError("Invalid SI drawing label comparison")
        figures = {fig["figure_id"]: fig for fig in document["figures"]}
        for observation in document["si_spectrum_drawings"]:
            doc, page = observation["doc"], observation["page"]
            _checked_page(sources, doc, page)
            fig = figures.get(observation["figure_id"])
            if (not doc.startswith("si") or not fig or (fig["doc"], fig["page"], fig["bbox"])
                    != (doc, page, observation["figure_bbox"])):
                raise ValueError(f"Invalid SI drawing source {observation['figure_id']!r}")
        snapshot["si_spectrum_drawings"] = document["si_spectrum_drawings"]
        if options.get("bounded_si_drawings"):
            unresolved = document.get("si_spectrum_drawing_unresolved")
            attempts = document.get("si_spectrum_drawing_attempts")
            if not isinstance(unresolved, list) or not isinstance(attempts, list):
                raise ValueError("Missing bounded SI drawing recovery status")
            if (document.get("summary") or {}).get("si_spectrum_drawings", {}).get("unresolved") != len(unresolved):
                raise ValueError("Invalid bounded SI drawing unresolved count")
            seen = set()
            for item in unresolved:
                fig = figures.get(item.get("figure_id"))
                if (not fig or item.get("figure_id") in seen or not fig["doc"].startswith("si")
                        or (fig["doc"], fig["page"]) != (item.get("doc"), item.get("page"))
                        or item.get("status") != "source_review_required"
                        or item.get("reason") not in {"timeout", "worker_exited", "startup_timeout", "startup_error", "error", "invalid_response"}
                        or not re.fullmatch(r"[0-9a-f]{64}", item.get("image_sha256") or "")):
                    raise ValueError("Invalid unresolved SI drawing source")
                seen.add(item["figure_id"])
            snapshot["si_spectrum_drawing_unresolved"] = unresolved
            snapshot["si_spectrum_drawing_attempts"] = attempts
    if tables := document.get("si_chromatography_tables"):
        from pdf_chromatography import parse_peak_tables

        figures = {figure["figure_id"]: figure for figure in document["figures"]}
        for table in tables:
            doc, page = table["doc"], table["page"]
            _checked_page(sources, doc, page)
            figure = figures.get(table["figure_id"])
            if (not doc.startswith("si") or not figure or figure.get("detector_label") != "table"
                    or figure.get("kind") or figure.get("caption")
                    or (figure["doc"], figure["page"], figure["bbox"], figure.get("box_text") or "")
                    != (doc, page, table["figure_bbox"], table["native_text"])
                    or not table["peak_tables"]
                    or parse_peak_tables(table["native_text"]) != table["peak_tables"]):
                raise ValueError(f"Invalid SI chromatography source {table['figure_id']!r}")
        snapshot["si_chromatography_tables"] = tables
    if "localized_structure_candidates" in document:
        figures = {fig["figure_id"]: fig for fig in document["figures"]}
        for candidate in document["localized_structure_candidates"]:
            fig = figures.get(candidate["figure_id"])
            doc, page = candidate["doc"], candidate["page"]
            _checked_page(sources, doc, page)
            width, height = candidate["image_size"]
            x1, y1, x2, y2 = candidate["crop_bbox"]
            if (not fig or (options.get("localized_structure_model") and candidate.get("model") != options["localized_structure_model"])
                    or (fig["doc"], fig["page"], fig["bbox"]) != (doc, page, candidate["figure_bbox"])
                    or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)
                    or (candidate.get("method") == "full_figure_fallback" and (x1, y1, x2, y2) != (0, 0, width, height))):
                raise ValueError(f"Invalid localized structure source {candidate['figure_id']!r}")
        snapshot["localized_structure_candidates"] = document["localized_structure_candidates"]
        if selected:
            snapshot["localized_structure_review_summary"] = document["summary"]["localized_structure_review"]
    if tables := document.get("si_crystallography_tables"):
        figures = {fig["figure_id"]: fig for fig in document["figures"]}
        captioned_tables = {table["figure_id"] for table in tables if table["nearby_caption"]}
        for table in tables:
            doc, page = table["doc"], table["page"]
            _checked_page(sources, doc, page)
            figure = figures[table["figure_id"]]
            if (not doc.startswith("si") or (doc, page, table["figure_bbox"], table["native_text"], table["nearby_caption"])
                    != (figure["doc"], figure["page"], figure["bbox"], figure["box_text"], figure["caption"])):
                raise ValueError(f"Invalid crystallography table source {table['figure_id']!r}")
            context = table.get("crystallography_context")
            if not table["nearby_caption"] and not context:
                raise ValueError(f"Missing crystallography context for {table['figure_id']!r}")
            if context:
                anchor = figures.get(context["figure_id"])
                if (table["nearby_caption"] or context["figure_id"] not in captioned_tables or not anchor
                        or (anchor["doc"], anchor["page"], anchor["caption"]) != (doc, context["page"], context["caption"])
                        or abs(context["page"] - page) > 1):
                    raise ValueError(f"Invalid crystallography context for {table['figure_id']!r}")
        snapshot["si_crystallography_tables"] = tables
    reviewed_drawings = []
    for figure in document.get("figures", ()):
        if evidence := figure.get("reviewed_si_drawing"):
            doc, page = evidence["doc"], evidence["page"]
            _checked_page(sources, doc, page)
            if not doc.startswith("si") or (doc, page) != (figure["doc"], figure["page"]):
                raise ValueError(f"Invalid reviewed SI drawing source {figure['figure_id']!r}")
            reviewed_drawings.append({**evidence, "figure_id": figure["figure_id"], "figure_bbox": figure["bbox"]})
    if reviewed_drawings:
        snapshot["reviewed_si_drawings"] = reviewed_drawings
    native_tables, cross_page_tables = [], []
    for figure in document.get("figures", ()):
        if "native_yield_ee" in figure:
            doc, page = figure["doc"], figure["page"]
            _checked_page(sources, doc, page)
            native_tables.append({"doc": doc, "page": page, "figure_id": figure["figure_id"],
                                  "figure_bbox": figure["bbox"], **figure["native_yield_ee"]})
        if table := figure.get("native_cross_page_yields"):
            doc, page = figure["doc"], figure["page"]
            _checked_page(sources, doc, page)
            rows = table["rows"]
            if (not doc.startswith("si") or table["header_page"] != page or len(rows) < 4
                    or rows[0]["page"] != page or any(row["page"] != page + 1 for row in rows[1:])):
                raise ValueError(f"Invalid cross-page yield table source {figure['figure_id']!r}")
            _checked_page(sources, doc, page + 1)
            cross_page_tables.append({**table, "doc": doc, "figure_id": figure["figure_id"],
                                      "figure_bbox": figure["bbox"]})
    if native_tables:
        snapshot["native_yield_ee"] = native_tables
    if cross_page_tables:
        snapshot["native_cross_page_yields"] = cross_page_tables
    figures = {figure["figure_id"]: figure for figure in document.get("figures", ())}
    time_series = []
    for figure in figures.values():
        if series := figure.get("native_ee_time_series"):
            doc, page = figure["doc"], figure["page"]
            _checked_page(sources, doc, page)
            if not doc.startswith("si") or series["header_page"] != page or series["caption"] != figure["caption"]:
                raise ValueError(f"Invalid ee time series header {figure['figure_id']!r}")
            for group in series["groups"]:
                if (note := group.get("footnote")) and note["page"] != group["temperature_page"]:
                    raise ValueError(f"Invalid ee time series footnote {figure['figure_id']!r}")
                anchors = [(group["temperature_figure_id"], group["temperature_page"])]
                anchors.extend((row["figure_id"], row["page"]) for row in group["rows"])
                for crop_id, source_page in anchors:
                    _checked_page(sources, doc, source_page)
                    crop = figures.get(crop_id)
                    if not crop or (crop["doc"], crop["page"]) != (doc, source_page) or source_page < page:
                        raise ValueError(f"Invalid ee time series crop {crop_id!r}")
            time_series.append({**series, "doc": doc, "figure_id": figure["figure_id"]})
    if time_series:
        snapshot["native_ee_time_series"] = time_series
    if options.get("review_crosspage_si_tables") is True:
        from pdf_crosspage_table_review import review_pdf

        expected = []
        for source in document["document"]["files"]:
            if source["doc"].startswith("si"):
                report = review_pdf(source["path"], doc=source["doc"])
                expected.extend({**table, "source_sha256": report["source_sha256"]} for table in report["tables"])
        if document.get("crosspage_table_reviews") != expected:
            raise ValueError("Cross-page SI table evidence does not match the source PDFs")
        for table in expected:
            _checked_page(sources, table["doc"], table["header_page"])
            for row in table["rows"]:
                _checked_page(sources, table["doc"], row["source"]["page"])
        snapshot["crosspage_table_reviews"] = expected
    if enforce_upload_limit and len(json.dumps({"revision": 0, "result": snapshot}).encode()) > MAX_REVIEW_BYTES:
        raise ValueError("Saved review exceeds the 3 MiB limit")
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument("article", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    document = json.loads(args.document.read_text())
    article = next(item for item in document["document"]["files"] if item["doc"] == "main")
    if Path(article["path"]).resolve() != args.article.resolve():
        parser.error("article must match the main file recorded by the extractor")
    digest = hashlib.sha256(args.article.read_bytes()).hexdigest()
    snapshot = build_review(document, digest)
    args.output.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
