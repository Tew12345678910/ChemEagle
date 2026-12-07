"""Run the PDF workflow for a hash-pinned corpus and stage saved reviews."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
import fcntl
import hashlib
from heapq import heappop, heappush
from itertools import count
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic, sleep

if __package__:
    from .export_library_review import build_review
else:
    from export_library_review import build_review


REPO = Path(__file__).resolve().parents[2]
SOURCE_FILES = ("main_pdf.py", "pdf_targeted.py", "pdf_table_fields.py", "pdf_label_conflicts.py", "pdf_native_table.py", "pdf_multitable_recovery.py", "pdf_native_stereo_review.py", "pdf_native_product_review.py", "pdf_compact_table_review.py", "pdf_research_details.py", "pdf_si_yields.py", "pdf_si_experiment_links.py", "pdf_narrative_scale.py",
                "pdf_si_text.py", "pdf_layout_bundle.py", "pdf_structure_review.py", "pdf_scan_ocr.py",
                "performance_profile.py", "llm_client.py", "chemietoolkit/helper.py")
CLAIRIC_QUOTA_ENV = "CHEMEAGLE_CLAIRIC_QUOTA_FILE"
CLAIRIC_QUOTA_DIR_ENV = "CHEMEAGLE_CLAIRIC_QUOTA_DIR"
HOSTED_GATE_ENV = "CHEMEAGLE_HOSTED_REQUEST_GATE"
REVIEWED_SI_SPEC = "reviewed-si-drawings.json"
REVIEWED_CRYSTAL_SPEC = "reviewed-crystals.json"
REVIEWED_CONDITIONS_SPEC = "reviewed-conditions.json"
REVIEWED_TEXT_SPEC = "reviewed-text-reactions.json"
NATIVE_RXNIM_SPEC = "native-rxnim-results.json"
COMPACT_OPTIMIZATION_SPEC = "compact-optimization.json"
COMPACT_SCOPE_SPEC = "compact-scope.json"
PINNED_REVIEW_SPECS = {
    "reviewed_si_drawing_spec": (REVIEWED_SI_SPEC, "--reviewed-si-drawings", "pdf_si_structure_route.py"),
    "reviewed_crystal_spec": (REVIEWED_CRYSTAL_SPEC, "--reviewed-crystals", "pdf_reviewed_crystal.py"),
    "reviewed_conditions_spec": (REVIEWED_CONDITIONS_SPEC, "--reviewed-conditions", "pdf_reviewed_conditions.py"),
    "reviewed_text_spec": (REVIEWED_TEXT_SPEC, "--reviewed-text-reactions", "pdf_reviewed_text.py"),
    "native_rxnim_spec": (NATIVE_RXNIM_SPEC, "--native-rxnim-results", "pdf_native_rxnim_results.py"),
    "compact_optimization_spec": (COMPACT_OPTIMIZATION_SPEC, "--compact-optimization-spec", "pdf_compact_optimization.py"),
    "compact_scope_spec": (COMPACT_SCOPE_SPEC, "--compact-scope-spec", "pdf_compact_scope.py"),
}


def digest(file):
    sha = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pin_review_spec(settings, key, spec):
    module = PINNED_REVIEW_SPECS[key][2]
    spec = spec.resolve()
    return {**settings, key: {"path": str(spec), "sha256": digest(spec)},
            "pipeline": {**settings["pipeline"], module: digest(REPO / module)}}


def write_json(path, value):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    scratch.replace(path)


def shared_hosted_gate(directory, slots, requests_per_minute):
    """Pin one dispatcher host's request caps across independently launched batches."""
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    limits = {"slots": slots, "requests_per_minute": requests_per_minute}
    config = directory / "limits.json"
    with (directory / ".limits.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if config.exists():
            if read_json(config) != limits:
                raise ValueError("Hosted gate directory is already configured with different request limits")
        else:
            write_json(config, limits)
    return {"directory": str(directory), **limits}


def checked_source(entry, source_root, *, max_bytes=None):
    path = (source_root / entry["archive_path"]).resolve()
    if not path.is_relative_to(source_root) or path.suffix.lower() != ".pdf":
        raise ValueError(f"Source outside the PDF corpus: {entry['archive_path']}")
    size = path.stat().st_size
    if size != entry["bytes"] or size <= 0 or (max_bytes is not None and size > max_bytes):
        raise ValueError(f"Incorrect or unsupported source size: {entry['archive_path']}")
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Source hash changed: {entry['archive_path']}")
    return path


def supporting_sources(paper, source_root):
    supplements = paper.get("supporting_information", [])
    if not isinstance(supplements, list):
        raise ValueError("supporting_information must be an ordered list of PDFs")
    if supplements and source_root is None:
        raise ValueError("source_root is required for supporting PDFs")
    sources = []
    seen = {paper["sha256"]}
    for entry in supplements:
        if not isinstance(entry, dict) or type(entry.get("pages")) is not int or entry["pages"] < 1:
            raise ValueError("Supporting PDF page count must be positive")
        if entry["sha256"] in seen:
            raise ValueError("A paper family contains duplicate PDF content")
        path = checked_source(entry, source_root)
        sources.append((entry, path))
        seen.add(entry["sha256"])
    return sources


def verified_papers(manifest, source_root, *, numbers=None):
    rows = read_json(manifest)
    seen_numbers = set()
    seen_sources = set()
    for row in rows:
        number = row["number"]
        if type(number) is not int or number <= 0 or number in seen_numbers:
            raise ValueError(f"Invalid or duplicate paper number {number!r}")
        if row["sha256"] in seen_sources:
            raise ValueError(f"Duplicated article for paper {number}")
        seen_numbers.add(number)
        seen_sources.add(row["sha256"])
        if numbers is not None and number not in numbers:
            continue
        path = checked_source(row, source_root)
        supporting_sources(row, source_root)
        yield row, path


def verified_review(attempt, inputs):
    document = read_json(attempt / "document.json")
    profile = read_json(attempt / "profile.json")
    observed = document["document"]["files"]
    expected = [(path, entry["pages"]) for entry, path in inputs]
    actual = [(Path(item["path"]).resolve(), item["pages"]) for item in observed]
    source_tags = [item["doc"] for item in observed]
    if (actual != expected or source_tags[0] != "main" or len(set(source_tags)) != len(inputs)
            or any(not isinstance(tag, str) or not tag.startswith("si") for tag in source_tags[1:])
            or profile["status"] != "returned"):
        raise ValueError("Extraction did not match its recorded source and profile")
    if document["summary"].get("figure_errors"):
        raise ValueError("An extraction stage failed")
    if any(figure.get("multi_table_review_error") or any(
            review.get("read_status") not in ("ok", "adjacent_crop") for review in figure.get("multi_table_reviews") or [])
            for figure in document.get("figures") or []):
        raise ValueError("Multi-table recovery failed for one or more crops")
    if any(str(row.get("reason", "")).startswith("call failed:")
           for row in document.get("text_reactions_dropped", ()) if isinstance(row, dict)):
        raise ValueError("Text extraction failed for one or more source chunks")
    candidates = document.get("localized_structure_candidates") or []
    crystal_tables = document.get("si_crystallography_tables") or []
    chromatography_tables = document.get("si_chromatography_tables") or []
    if candidates or crystal_tables or chromatography_tables:
        figures = {figure["figure_id"]: figure for figure in document["figures"]}
        for candidate in candidates:
            image = attempt / figures[candidate["figure_id"]]["image"]
            if digest(image) != candidate["image_sha256"]:
                raise ValueError("Localized structure candidate did not match its source crop")
        for table in crystal_tables:
            image = attempt / figures[table["figure_id"]]["image"]
            if digest(image) != table["image_sha256"]:
                raise ValueError("Crystallography evidence did not match its source crop")
        for table in chromatography_tables:
            image = attempt / figures[table["figure_id"]]["image"]
            if digest(image) != table["image_sha256"]:
                raise ValueError("Chromatography evidence did not match its source crop")
    compact_model = (document.get("document", {}).get("options") or {}).get("compact_table_review_model")
    if compact_model:
        from main_pdf import norm_label
        from pdf_compact_table_review import audit_compact_table_reviews

        options = document["document"]["options"]
        if options.get("compact_table_linked_names_version") == 1 and any(
                "linked_product_names" not in review
                for review in document.get("compact_table_structure_reviews") or []):
            raise ValueError("Missing compact table linked product names")
        audit_compact_table_reviews(document["figures"], document["reactions"],
                                    document.get("compact_table_structure_reviews") or [],
                                    set(options.get("compact_table_review_figures") or ()), norm_label,
                                    compact_model, image_root=attempt, paragraphs=document.get("paragraphs"))
    scan_observations = [row for row in document.get("reported_si_yields", ())
                         if (row.get("evidence") or {}).get("source") == "scan OCR and figure"]
    if scan_observations:
        from pdf_scan_characterization import scan_characterization

        figures = {figure["figure_id"]: figure for figure in document["figures"]}
        for observation in scan_observations:
            evidence = observation["evidence"]
            figure = figures[evidence["figure_id"]]
            if (figure.get("doc"), figure.get("page")) != (observation.get("doc"), observation.get("page")):
                raise ValueError("Scanned characterization source does not match its figure")
            row = {"products": observation["products"], "additional_info": observation["additional_info"],
                   "doc_reaction_id": evidence.get("source_reaction_id"),
                   "evidence": {"source_id": "image", "quote": evidence["model_quote"]}}
            rebuilt = scan_characterization(row, figure, attempt / figure["image"], evidence["ocr_quotes"])
            if rebuilt != observation:
                raise ValueError("Scanned characterization evidence did not match its source crop")
    source_hashes = {tag: entry["sha256"] for tag, (entry, _) in zip(source_tags, inputs, strict=True)}
    sparse_report = document["summary"].get("sparse_scanned_page_text") or {}
    if sparse_report.get("errors"):
        raise ValueError("Sparse scanned-page OCR failed; extraction requires retry")
    if (document["document"].get("options", {}).get("recover_sparse_scanned_text")
            and ("sparse_scanned_page_text" not in document
                 or sparse_report.get("observations") != len(document["sparse_scanned_page_text"]))):
        raise ValueError("Sparse scanned-page OCR output is missing or incomplete")
    for observation in document.get("sparse_scanned_page_text") or []:
        if observation.get("source_pdf_sha256") != source_hashes.get(observation.get("doc")):
            raise ValueError("Sparse scanned-page OCR source hash does not match its PDF")
    decoded_sources = {}
    for row in document.get("reported_si_yields", ()):
        if (row.get("evidence") or {}).get("source") == "decoded native PDF text":
            decoded_sources.setdefault(row["doc"], []).append(row)
    if decoded_sources:
        from pdf_si_text import verify_shifted_source_lines

        supplements = dict(zip(source_tags[1:], (path for _, path in inputs[1:]), strict=True))
        for tag, rows in decoded_sources.items():
            if tag not in supplements:
                raise ValueError("Decoded SI evidence named an unknown supplement")
            verify_shifted_source_lines(supplements[tag], rows)
    for figure in document.get("figures", ()):
        if drawing := figure.get("reviewed_si_drawing"):
            if (drawing["pdf_sha256"] != source_hashes[figure["doc"]]
                    or drawing["image_sha256"] != digest(attempt / figure["image"])):
                raise ValueError("Reviewed SI drawing did not match its source PDF and crop")
    crystal_spec = attempt / REVIEWED_CRYSTAL_SPEC
    if crystal_spec.is_file():
        from pdf_reviewed_crystal import apply_reviewed_crystals

        count = apply_reviewed_crystals(crystal_spec, document, attempt, verify=True)
        if document["summary"].get("reviewed_crystals") != count:
            raise ValueError("Reviewed crystal summary differs from its pinned spec")
    elif document["summary"].get("reviewed_crystals") or any(
        isinstance(product, dict) and ("crystal_reference" in product
                                       or product.get("smiles_source") == "publisher crystallography")
        for row in document["reactions"] for product in row.get("products") or ()
    ):
        raise ValueError("Reviewed crystal results are missing their pinned spec")
    condition_spec = attempt / REVIEWED_CONDITIONS_SPEC
    if condition_spec.is_file():
        from pdf_reviewed_conditions import apply_reviewed_conditions

        count = apply_reviewed_conditions(condition_spec, document, attempt, verify=True)
        if document["summary"].get("reviewed_conditions") != count:
            raise ValueError("Reviewed conditions summary differs from its pinned spec")
    elif document["summary"].get("reviewed_conditions") or any(
        "reviewed_condition_evidence" in reaction for reaction in document["reactions"]
    ):
        raise ValueError("Reviewed condition results are missing their pinned spec")
    text_spec = attempt / REVIEWED_TEXT_SPEC
    if text_spec.is_file():
        from pdf_reviewed_text import audit_reviewed_text

        count = audit_reviewed_text(text_spec, document, source_hashes)
        if document["summary"].get("reviewed_text_reactions") != count:
            raise ValueError("Reviewed text summary differs from its pinned spec")
    elif document["summary"].get("reviewed_text_reactions"):
        raise ValueError("Reviewed narrative results are missing their pinned spec")
    native_spec = attempt / NATIVE_RXNIM_SPEC
    if native_spec.is_file():
        from pdf_native_rxnim_results import audit_native_rxnim_results

        source_paths = dict(zip(source_tags, (path for _, path in inputs), strict=True))
        audit_native_rxnim_results(native_spec, document, source_paths, attempt)
        if (document.get("document", {}).get("options") or {}).get("native_product_review_model"):
            from pdf_native_product_review import audit_native_product_reviews
            from pdf_native_rxnim_results import load_native_rxnim_results

            pinned = load_native_rxnim_results(native_spec, document["figures"], source_paths, attempt)
            crop_reviews = document.get("native_product_crop_reviews") or []
            audit_native_product_reviews(document["figures"], document["reactions"], pinned,
                                         crop_reviews, image_root=attempt,
                                         flag_abstentions=(document.get("document", {}).get("options") or {}).get(
                                             "native_product_review_warn_abstentions") is True)
            warning_count = sum(bool(m.get("native_product_crop_review")) for row in document["reactions"]
                                for m in row.get("products") or [] if isinstance(m, dict))
            if document["summary"].get("native_product_crop_reviews") != {
                    "figures": len(crop_reviews), "warning_records": warning_count, "native_source_available": True}:
                raise ValueError("Native product crop review summary differs from its evidence")
    elif "native_rxnim_imported" in document["summary"] or any(
        "native_producer" in (figure.get("pdf_image_review") or {}) or figure.get("native_rxnim_source_review")
        for figure in document.get("figures", ())
    ):
        raise ValueError("Native RxnIM results are missing their pinned spec")
    if not native_spec.is_file() and (document.get("document", {}).get("options") or {}).get("native_product_review_model"):
        if document.get("native_product_crop_reviews") != [] or document["summary"].get("native_product_crop_reviews") != {
                "figures": 0, "warning_records": 0, "native_source_available": False}:
            raise ValueError("Missing native product crop review source was not recorded")
    optimization_spec = attempt / COMPACT_OPTIMIZATION_SPEC
    if optimization_spec.is_file():
        from pdf_compact_optimization import audit_optimization_results

        source_paths = dict(zip(source_tags, (path for _, path in inputs), strict=True))
        audit_optimization_results(optimization_spec, document, source_paths, attempt)
    elif "compact_optimization" in document["summary"] or any(
        "compact_optimization" in figure or "compact_optimization_input" in figure
        for figure in document.get("figures", ())
    ):
        raise ValueError("Compact optimization results are missing their pinned spec")
    scope_spec = attempt / COMPACT_SCOPE_SPEC
    if scope_spec.is_file():
        from pdf_compact_scope import audit_localized_scopes, audit_named_scopes, load_scope_specs
        from pdf_compact_stereo import audit_compact_stereo
        from pdf_scope_native_grid import audit_native_scope_grids

        scopes = load_scope_specs(scope_spec)
        audit_named_scopes(scopes, document, source_hashes, attempt)
        audit_localized_scopes(scopes, document, source_hashes, attempt)
        audit_compact_stereo(scopes, document, source_hashes, attempt)
        source_paths = dict(zip(source_tags, (path for _, path in inputs), strict=True))
        audit_native_scope_grids(scopes, document, source_paths, attempt)
    elif document["summary"].get("compact_scope", {}).get("named_source_accepted"):
        raise ValueError("Named compact scope results are missing their pinned spec")
    elif any(figure.get("native_scope_grid") for figure in document.get("figures", ())):
        raise ValueError("Native scope grid results are missing their pinned spec")
    if document["summary"].get("si_procedure_graphs") or any(
        product.get("si_procedure_graph")
        for row in document["reactions"] for product in row.get("products") or []
    ):
        from pdf_si_procedure_graphs import audit_si_procedure_graphs

        source_paths = dict(zip(source_tags, (path for _, path in inputs), strict=True))
        audit_si_procedure_graphs(document, source_paths, attempt)
    metrics = {
        "seconds": profile["wall_seconds"],
        "reactions": len(document["reactions"]),
        "failed_calls": sum(call["status"] == "failed" for call in profile["calls"]),
    }
    if any(document["summary"].get(stage, {}).get("quota_exhausted") for stage in ("clairic", "clairic_crops", "clairic_ee_crops")):
        metrics["clairic_quota_exhausted"] = True
    if any(document["summary"].get(stage, {}).get("local_failed_requests") for stage in ("clairic", "clairic_crops", "clairic_ee_crops")):
        metrics["clairic_local_deferred"] = True
    if document["summary"].get("localized_structure_review", {}).get("failures"):
        metrics["localized_structure_deferred"] = True
    compact_summary = document["summary"].get("compact_table_structure_review") or {}
    if compact_summary.get("failed_batches") or compact_summary.get("missing_candidates"):
        metrics["compact_table_review_deferred"] = True
    table_statuses = [(figure.get("table_graph_review") or {}).get("status") for figure in document.get("figures", [])]
    for status in ("unavailable", "unmatched"):
        count = table_statuses.count(status)
        if count:
            metrics[f"table_graph_review_{status}"] = count
    return build_review(document, inputs[0][0]["sha256"], enforce_upload_limit=False), metrics


def receipt_attempt(folder, receipt):
    attempt = (folder / receipt["attempt"]).resolve()
    if attempt.parent != folder.resolve() or not attempt.name.startswith("attempt-"):
        raise ValueError("Invalid extraction attempt path")
    return attempt


def checked_staged_review(folder, receipt, inputs):
    attempt = receipt_attempt(folder, receipt)
    for key, (filename, _, _) in PINNED_REVIEW_SPECS.items():
        pinned = attempt / filename
        if spec := receipt.get(key):
            if digest(pinned) != spec["sha256"]:
                raise ValueError(f"Pinned spec {filename} checksum differs from its receipt")
            if key == "native_rxnim_spec" and (read_json(pinned)["producer"]["checkpoint_sha256"]
                                               != receipt["pipeline"]["rxn.ckpt"]):
                raise ValueError("Native RxnIM spec used a different original checkpoint")
        elif pinned.exists():
            raise ValueError(f"Pinned spec {filename} is missing from its receipt")
    review = attempt / "review.json"
    if digest(review) != receipt["review_sha256"]:
        raise ValueError("Saved review checksum differs from its receipt")
    rebuilt, metrics = verified_review(attempt, inputs)
    if read_json(review) != rebuilt or any(receipt.get(key) != value for key, value in metrics.items()):
        raise ValueError("Saved review or receipt metrics differ from the extraction artifacts")
    for key in ("clairic_quota_exhausted", "clairic_local_deferred", "localized_structure_deferred",
                "table_graph_review_unavailable", "table_graph_review_unmatched", "compact_table_review_deferred"):
        if receipt.get(key, 0) != metrics.get(key, 0):
            raise ValueError("Receipt does not match the recorded review verification status")
    return metrics


def audit_staged_batch(papers, source_root, output, layout_root):
    """Verify staged reviews against their own extraction artifacts and the input manifest."""
    from pdf_layout_bundle import BUNDLE_NAME, audit_layout_crops

    audit = {"verified": 0, "failed": [], "pdfs": 0, "pages": 0, "reactions": 0,
             "saved_library_ineligible": [],
             "failed_calls": 0, "clairic_deferred": 0, "verified_crop_files": 0}
    for paper, source in papers:
        number = paper["number"]
        folder = output / f"{number:03d}"
        try:
            receipt = read_json(folder / "receipt.json")
            if receipt["status"] != "staged" or receipt["returncode"] != 0:
                raise ValueError("Latest receipt is not staged")
            inputs = [(paper, source), *supporting_sources(paper, source_root)]
            if (receipt["number"] != number or receipt["source_sha256"] != paper["sha256"]
                    or receipt.get("supporting_source_sha256", []) != [entry["sha256"] for entry, _ in inputs[1:]]):
                raise ValueError("Receipt does not match the source manifest")
            layout = layout_root / folder.name if layout_root is not None else None
            layout_hash = digest(layout / BUNDLE_NAME) if layout is not None else None
            if receipt["layout_sha256"] != layout_hash:
                raise ValueError("Receipt does not match the layout manifest")
            metrics = checked_staged_review(folder, receipt, inputs)
            crop_options = {"allow_screened": True} if "--accept-screened-layout" in receipt.get("flags", []) else {}
            crop_files = audit_layout_crops(layout, **crop_options) if layout is not None else 0
        except (OSError, ValueError, KeyError, TypeError) as error:
            audit["failed"].append({"number": number, "error": str(error)})
            continue
        audit["verified"] += 1
        snapshot = read_json(receipt_attempt(folder, receipt) / "review.json")
        payload_bytes = len(json.dumps({"revision": 0, "result": snapshot}, ensure_ascii=False).encode())
        limits = []
        if source.stat().st_size > 20 * 1024 * 1024:
            limits.append("pdf_exceeds_20_mib")
        if payload_bytes > 3 * 1024 * 1024:
            limits.append("review_exceeds_3_mib")
        if limits:
            audit["saved_library_ineligible"].append({"number": number, "reasons": limits})
        audit["pdfs"] += len(inputs)
        audit["pages"] += sum(entry["pages"] for entry, _ in inputs)
        audit["reactions"] += metrics["reactions"]
        audit["verified_crop_files"] += crop_files
        audit["failed_calls"] += metrics["failed_calls"]
        for key in ("table_graph_review_unavailable", "table_graph_review_unmatched"):
            if metrics.get(key):
                audit[key] = audit.get(key, 0) + metrics[key]
        if metrics.get("compact_table_review_deferred"):
            audit["compact_table_review_deferred"] = audit.get("compact_table_review_deferred", 0) + 1
        audit["clairic_deferred"] += bool(metrics.get("clairic_quota_exhausted"))
        if metrics.get("clairic_local_deferred"):
            audit["clairic_local_deferred"] = audit.get("clairic_local_deferred", 0) + 1
    return audit


def wait_for_layout_bundle(bundle, timeout):
    """Wait for the layout producer to publish its complete bundle atomically."""
    deadline = monotonic() + timeout
    while not bundle.is_file():
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Layout bundle did not arrive within {timeout} seconds: {bundle}")
        sleep(min(1, remaining))


def read_dispatch_estimates(path, manifest, papers):
    plan = read_json(path)
    estimates = plan.get("requests") if isinstance(plan, dict) else None
    numbers = {str(paper["number"]) for paper, _ in papers}
    if (not isinstance(estimates, dict) or plan.get("manifest_sha256") != digest(manifest)
            or estimates.keys() != numbers or any(type(value) is not int or value < 0 for value in estimates.values())):
        raise ValueError("Dispatch estimates must match the manifest and give one nonnegative request count per paper")
    return {int(number): value for number, value in estimates.items()}


def ready_layout_directories(layout_root, pending, order):
    """Avoid probing missing directories during intake and scanning old ones at the tail."""
    from pdf_layout_bundle import BUNDLE_NAME

    if len(pending) <= max(100, len(order) // 5):
        return [name for name in pending if (layout_root / name / BUNDLE_NAME).is_file()]
    try:
        with os.scandir(layout_root) as entries:
            candidates = [entry.name for entry in entries if entry.name in pending]
    except (FileNotFoundError, NotADirectoryError):
        return []
    return [name for name in sorted(candidates, key=order.__getitem__)
            if (layout_root / name / BUNDLE_NAME).is_file()]


def stage_batch_papers(pool, papers, stage, layout_root, wait_seconds, workers, estimates):
    """Bound in-flight work and isolate individual failures while staging a batch."""
    pending = {f"{paper['number']:03d}": (paper, source) for paper, source in papers} if wait_seconds else {}
    order = {name: position for position, name in enumerate(pending)}
    ready = []
    ticket = count()

    def enqueue(item):
        heappush(ready, (-estimates.get(item[0]["number"], 0), next(ticket), item))

    if wait_seconds:
        print(f"Waiting up to {wait_seconds} seconds for ready layout bundles.", flush=True)
    else:
        for item in papers:
            enqueue(item)
    active = {}
    deadline = monotonic() + wait_seconds
    while pending or ready or active:
        if pending:
            for name in ready_layout_directories(layout_root, pending, order):
                enqueue(pending.pop(name))
        remaining = deadline - monotonic()
        if pending and remaining <= 0:
            for paper, _ in pending.values():
                yield {"number": paper["number"], "status": "layout_pending",
                       "error": f"Layout bundle did not arrive within {wait_seconds} seconds"}
            pending.clear()
        while ready and len(active) < workers:
            _, _, item = heappop(ready)
            number = item[0]["number"]
            if wait_seconds:
                print(f"Paper {number:03d} starting from its ready layout", flush=True)
            active[pool.submit(stage, item)] = number
        poll = min(1, remaining) if pending else None
        if active:
            complete, _ = wait(active, timeout=poll, return_when=FIRST_COMPLETED)
            for future in sorted(complete, key=active.get):
                number = active.pop(future)
                try:
                    receipt = future.result()
                except (OSError, ValueError, KeyError, TypeError) as error:
                    receipt = {"number": number, "status": "failed", "error": str(error)}
                yield receipt
        elif pending:
            sleep(poll)


def stage_paper(paper, source, output, settings, layout_root, *, source_root=None, quota_marker=None,
                quota_directory=None, hosted_gate=None, layout_wait_seconds=0):
    from pdf_layout_bundle import BUNDLE_NAME, audit_layout_crops

    number = paper["number"]
    folder = output / f"{number:03d}"
    folder.mkdir(exist_ok=True)
    receipt_path = folder / "receipt.json"
    layout = layout_root / folder.name if layout_root is not None else None
    if layout is not None and layout_wait_seconds and not (layout / BUNDLE_NAME).is_file():
        print(f"Paper {number:03d} waiting for its layout bundle", flush=True)
        wait_for_layout_bundle(layout / BUNDLE_NAME, layout_wait_seconds)
        print(f"Paper {number:03d} received its layout bundle", flush=True)
    layout_hash = digest(layout / BUNDLE_NAME) if layout is not None else None
    if digest(source) != paper["sha256"]:
        raise ValueError(f"Source hash changed: {source}")
    inputs = [(paper, source), *supporting_sources(paper, source_root)]
    identity = {"number": number, "source_sha256": paper["sha256"], "layout_sha256": layout_hash, **settings}
    if len(inputs) > 1:
        identity["supporting_source_sha256"] = [entry["sha256"] for entry, _ in inputs[1:]]
    if receipt_path.is_file():
        try:
            receipt = read_json(receipt_path)
            same_supplements = receipt.get("supporting_source_sha256", []) == identity.get("supporting_source_sha256", [])
            current_marker = quota_marker
            if current_marker is None and quota_directory is not None:
                from pdf_clairic import dated_quota_marker

                current_marker = dated_quota_marker(quota_directory)
            retry_clairic = receipt.get("clairic_local_deferred") or (
                receipt.get("clairic_quota_exhausted") and current_marker is not None and not current_marker.is_file()
            )
            if (same_supplements and all(receipt.get(key) == value for key, value in identity.items())
                    and receipt["status"] == "staged" and receipt["returncode"] == 0 and not retry_clairic
                    and not receipt.get("localized_structure_deferred")):
                checked_staged_review(folder, receipt, inputs)
                if layout is not None:
                    crop_options = {"allow_screened": True} if "--accept-screened-layout" in settings["flags"] else {}
                    audit_layout_crops(layout, **crop_options)
                return receipt
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            # Rebuild an unreadable receipt or inconsistent review from the verified inputs.
            pass

    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=folder))
    command = [sys.executable, "-u", str(REPO / "main_pdf.py"), str(source), "--out", str(attempt),
               "--profile", str(attempt / "profile.json"), *settings["flags"]]
    for key, (filename, flag, _) in PINNED_REVIEW_SPECS.items():
        if not (spec := settings.get(key)):
            continue
        spec_data = Path(spec["path"]).read_bytes()
        if hashlib.sha256(spec_data).hexdigest() != spec["sha256"]:
            raise ValueError(f"Pinned spec {filename} changed during staging")
        if key == "native_rxnim_spec" and (json.loads(spec_data)["producer"]["checkpoint_sha256"]
                                           != settings["pipeline"]["rxn.ckpt"]):
            raise ValueError("Native RxnIM spec used a different original checkpoint")
        pinned_spec = attempt / filename
        pinned_spec.write_bytes(spec_data)
        command.extend((flag, str(pinned_spec)))
    if settings.get("resume_crops"):
        command.extend(("--targeted-cache-dir", str(folder / "targeted-crops")))
    if settings.get("resume_text"):
        command.extend(("--text-checkpoint-dir", str(folder / "narrative-checkpoints")))
    for _, supplement in inputs[1:]:
        command.extend(("--si", str(supplement)))
    if layout_root is not None:
        command.extend(("--layout-bundle", str(layout_root / folder.name)))
    child_env = None
    if quota_marker is not None or quota_directory is not None or hosted_gate is not None:
        child_env = os.environ.copy()
        if quota_marker is not None:
            child_env[CLAIRIC_QUOTA_ENV] = str(quota_marker)
        elif quota_directory is not None:
            child_env.pop(CLAIRIC_QUOTA_ENV, None)
            child_env[CLAIRIC_QUOTA_DIR_ENV] = str(quota_directory)
        if hosted_gate is not None:
            child_env[HOSTED_GATE_ENV] = json.dumps(hosted_gate)
    with (attempt / "run.log").open("w", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=child_env)
    receipt = {**identity, "attempt": attempt.name, "status": "failed", "returncode": process.returncode}
    if process.returncode == 0:
        try:
            if any(digest(path) != entry["sha256"] for entry, path in inputs):
                raise ValueError("Source changed during extraction")
            snapshot, metrics = verified_review(attempt, inputs)
            review = attempt / "review.json"
            write_json(review, snapshot)
            receipt.update(status="staged", review_sha256=digest(review), **metrics)
        except (OSError, ValueError, KeyError, TypeError) as error:
            receipt["error"] = str(error)
    write_json(receipt_path, receipt)
    return receipt


def verify_dispatch_layouts(papers, source_root, layout_root, route, render_batch_pages, native_results=None, *,
                            allow_screened=False):
    from main_pdf import _pdf_files
    from pdf_native_rxnim_results import load_native_rxnim_results
    if __package__:
        from .prepare_batch_layouts import verified_layout, verified_layout_settings
    else:
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        from benchmarks.full_pipeline.prepare_batch_layouts import verified_layout, verified_layout_settings

    settings = verified_layout_settings(route, render_batch_pages=render_batch_pages)
    crop_count = checked_crops = native_count = 0
    checkpoint_hash = None
    for paper, source in papers:
        label = f"{paper['number']:03d}"
        supplements = supporting_sources(paper, source_root)
        files = _pdf_files(source, [path for _, path in supplements])
        entries = [paper, *(entry for entry, _ in supplements)]
        try:
            crop_options = {"allow_screened": True} if allow_screened else {}
            layout = verified_layout(layout_root / label, files, settings, entries, **crop_options)
            crop_count += len(layout["figures"])
            checked_crops += layout["layout_crop_files_verified"]
            if native_results is not None:
                result = native_results / f"{label}.json"
                if result.is_file():
                    if checkpoint_hash is None:
                        checkpoint_hash = digest(REPO / "rxn.ckpt")
                    received = load_native_rxnim_results(result, layout["figures"], dict(files))
                    if any(row["native_producer"]["checkpoint_sha256"] != checkpoint_hash for row in received.values()):
                        raise ValueError("Native RxnIM results used a different original checkpoint")
                    native_count += len(received)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(f"Paper {label}: {error}") from error
    return crop_count, checked_crops, native_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight-only", action="store_true", help="verify source files without extracting them")
    modes.add_argument("--audit-only", action="store_true", help="verify previously staged reviews without model calls")
    parser.add_argument("--layout-root", type=Path, help="optional precomputed bundles by paper number")
    parser.add_argument("--preflight-layouts", action="store_true",
                        help="also check prepared layouts and supplied native RxnIM results during preflight")
    parser.add_argument("--layout-wait-seconds", type=int, default=0,
                        help="stage ready papers while waiting up to this long for remaining layouts")
    parser.add_argument("--dispatch-estimates", type=Path, help="prioritize ready papers by manifest-pinned request estimates")
    parser.add_argument("--reviewed-si-drawing-dir", type=Path,
                        help="optional directory of reviewed SI drawing specs named by three-digit paper number")
    parser.add_argument("--reviewed-crystal-dir", type=Path,
                        help="optional directory of reviewed crystal specs named by three-digit paper number")
    parser.add_argument("--reviewed-condition-dir", type=Path,
                        help="optional directory of reviewed condition specs named by three-digit paper number")
    parser.add_argument("--reviewed-text-dir", type=Path,
                        help="optional directory of source-reviewed narrative specs by paper number")
    parser.add_argument("--native-rxnim-result-dir", type=Path,
                        help="source-pinned native RxnIM results named by three-digit paper number")
    parser.add_argument("--figure-route", choices=("cascade", "research"), default="cascade")
    parser.add_argument("--render-batch-pages", type=int, default=4, help="match the prepared layout's Poppler batch size")
    parser.add_argument("--text-model", help="override the model for text-only extraction")
    parser.add_argument("--compact-scope-spec", type=Path, help="reviewed compact scope contract for a single paper")
    parser.add_argument("--compact-scope-dir", type=Path, help="directory of reviewed compact scope contracts by paper number")
    parser.add_argument("--compact-optimization-spec", type=Path, help="reviewed compact optimization contract for a single paper")
    parser.add_argument("--compact-optimization-dir", type=Path, help="directory of finalized per-paper optimization contracts")
    parser.add_argument("--opsin-jar", type=Path, help="local OPSIN command-line JAR for batched compound-name resolution")
    parser.add_argument("--opsin-java", type=Path, help="Java executable for the supplied local OPSIN JAR")
    parser.add_argument("--figure-model", default="gpt-6.2-sol")
    parser.add_argument("--image-agent-model")
    parser.add_argument("--clairic-crop-mode", choices=("seed", "verify"))
    parser.add_argument("--clairic-ee-verify", action="store_true")
    parser.add_argument("--clairic-crop-model", choices=("clairic", "clairic-flash"), default="clairic-flash")
    parser.add_argument("--clairic-crop-batch-size", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--clairic-raster-scale", type=int, choices=(45, 60, 100), default=100)
    parser.add_argument("--clairic-localize-missing", action="store_true")
    parser.add_argument("--raster-image-scale", type=int, choices=(45, 60, 75, 100), default=100)
    parser.add_argument("--raster-ocr-hints", action="store_true")
    parser.add_argument("--raster-regions", action="store_true")
    parser.add_argument("--si-spectrum-ocr", action="store_true")
    parser.add_argument("--review-crosspage-si-tables", action="store_true")
    parser.add_argument("--accept-screened-layout", action="store_true", help="accept trusted spectrum transport receipts")
    parser.add_argument("--si-crystallography-tables", action="store_true")
    parser.add_argument("--si-chromatography-tables", action="store_true")
    parser.add_argument("--scan-characterization-ocr", action="store_true")
    parser.add_argument("--dense-figure-output", action="store_true")
    parser.add_argument("--table-graph-review-model", help="model for rereading labeled measured tables with missing graphs")
    parser.add_argument("--compact-table-review-model", help="model for review-only compact cis/trans table reads")
    parser.add_argument("--compact-table-review-figure", action="append", default=[], help="limit to selected figure IDs")
    parser.add_argument("--native-product-review-model", help="reread pinned RxnIM product boxes for review")
    parser.add_argument("--scaffold-legend-model", help="model for transcribing legends on supported native RxnIM scopes")
    parser.add_argument("--verify-formulas", action="store_true", help="attach source-linked SI formula checks")
    parser.add_argument("--native-table-yields", choices=("verify", "bind", "bind-ee"))
    parser.add_argument("--native-ee-routing", action="store_true")
    parser.add_argument("--clairic-si-model", choices=("clairic", "clairic-flash"))
    parser.add_argument("--clef-si-review", choices=("clef", "clef-flash", "clef-omni"))
    parser.add_argument("--clairic-local-port", type=int, help="loopback Clairic Flash port for offline or exhausted quota")
    parser.add_argument("--adaptive-figure-reasoning", action="store_true")
    parser.add_argument("--propose-missing-product-graphs", action="store_true")
    parser.add_argument("--recover-sparse-scanned-text", action="store_true")
    parser.add_argument("--implicit-si-yields", action="store_true")
    parser.add_argument("--parallel-si-text", action="store_true", help="run supplement text alongside figure extraction")
    parser.add_argument("--implicit-si-workers", type=int, default=1)
    parser.add_argument("--implicit-si-batch-size", type=int, default=8, choices=(8, 16))
    parser.add_argument("--rxnim-policy", choices=("all", "selective"))
    parser.add_argument("--rxnim-native-only", action="store_true")
    parser.add_argument("--rxnim-device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--localized-structure-review", nargs="?", const="all", action="append", default=[],
                        help="review unresolved products on all figures or a supplied figure ID (repeatable)")
    parser.add_argument("--localized-structure-model", help="model for localized structure review")
    parser.add_argument("--localized-structure-review-all-products", action="store_true",
                        help="also review resolved products on selected figures")
    parser.add_argument("--localized-structure-full-figure-fallback", action="store_true",
                        help="reread unresolved labels against the full figure")
    parser.add_argument("--localized-structure-full-figure-compare", action="store_true",
                        help="compare localized candidates to full-figure reads")
    parser.add_argument("--localized-structure-biaryl-risk", action="store_true",
                        help="also reread biaryl products that may be misread fused rings")
    parser.add_argument("--localized-structure-biaryl-external-only", action="store_true",
                        help="restrict biaryl risk selection to bonds outside rings")
    parser.add_argument("--recover-si-spectrum-drawings", action="store_true")
    parser.add_argument("--bounded-si-drawings", action="store_true")
    parser.add_argument("--si-drawing-timeout", type=float, default=60)
    parser.add_argument("--si-drawing-detector-device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--verify-si-drawing-labels", action="store_true")
    parser.add_argument("--retry-si-drawing-rotations", action="store_true")
    parser.add_argument("--resume-crops", action="store_true")
    parser.add_argument("--resume-text", action="store_true", help="checkpoint article and supporting-information text responses")
    parser.add_argument("--local-narrative-context", action="store_true",
                        help="limit simple supplement narrative prompts to source-mentioned labels and figures")
    parser.add_argument("--paper-workers", type=int, default=2)
    parser.add_argument("--figure-workers", type=int, default=4, help="concurrent figure requests per paper")
    parser.add_argument("--text-workers", type=int, default=4, help="concurrent narrative requests per paper")
    parser.add_argument("--max-hosted-in-flight", type=int, default=0, help="shared GPT request cap for this batch")
    parser.add_argument("--max-hosted-rpm", type=int, default=0, help="shared GPT request starts per minute for this batch")
    parser.add_argument("--hosted-gate-dir", type=Path, help="reuse fixed hosted limits across batches on this host")
    args = parser.parse_args()
    if args.compact_table_review_figure and not args.compact_table_review_model:
        parser.error("--compact-table-review-figure requires --compact-table-review-model")
    if args.localized_structure_review_all_products and not args.localized_structure_review:
        parser.error("--localized-structure-review-all-products requires --localized-structure-review")
    if args.localized_structure_model and not args.localized_structure_review:
        parser.error("--localized-structure-model requires --localized-structure-review")
    if args.localized_structure_full_figure_fallback and not args.localized_structure_review:
        parser.error("--localized-structure-full-figure-fallback requires --localized-structure-review")
    if args.localized_structure_full_figure_compare and not args.localized_structure_review:
        parser.error("--localized-structure-full-figure-compare requires --localized-structure-review")
    if args.localized_structure_biaryl_risk and not args.localized_structure_review:
        parser.error("--localized-structure-biaryl-risk requires --localized-structure-review")
    if args.localized_structure_biaryl_external_only and not args.localized_structure_biaryl_risk:
        parser.error("--localized-structure-biaryl-external-only requires --localized-structure-biaryl-risk")
    if args.retry_si_drawing_rotations and not args.recover_si_spectrum_drawings:
        parser.error("--retry-si-drawing-rotations requires --recover-si-spectrum-drawings")
    if args.bounded_si_drawings and not args.recover_si_spectrum_drawings:
        parser.error("--bounded-si-drawings requires --recover-si-spectrum-drawings")
    if args.bounded_si_drawings and args.retry_si_drawing_rotations:
        parser.error("--bounded-si-drawings does not yet support rotation retries")
    if args.si_drawing_timeout <= 0:
        parser.error("--si-drawing-timeout must be positive")
    if min(args.paper_workers, args.figure_workers, args.text_workers) < 1:
        parser.error("paper, figure, and text worker counts must be positive")
    if args.render_batch_pages < 1:
        parser.error("--render-batch-pages must be positive")
    if args.layout_wait_seconds < 0 or (args.layout_wait_seconds and args.layout_root is None):
        parser.error("--layout-wait-seconds must be nonnegative and requires --layout-root when enabled")
    if args.preflight_layouts and (not args.preflight_only or args.layout_root is None):
        parser.error("--preflight-layouts requires --preflight-only and --layout-root")
    if args.clairic_local_port is not None and not 1 <= args.clairic_local_port <= 65535:
        parser.error("--clairic-local-port must be in 1–65535")
    if args.max_hosted_in_flight < 0 or args.max_hosted_rpm < 0:
        parser.error("hosted request limits must be nonnegative")
    if args.hosted_gate_dir is not None and not (args.max_hosted_in_flight or args.max_hosted_rpm):
        parser.error("--hosted-gate-dir requires a positive hosted request limit")
    if args.implicit_si_workers < 1:
        parser.error("--implicit-si-workers must be positive")
    if args.rxnim_native_only and args.rxnim_policy is None:
        parser.error("--rxnim-native-only requires --rxnim-policy")
    if args.native_rxnim_result_dir and (not args.rxnim_native_only or not args.native_rxnim_result_dir.is_dir()):
        parser.error("--native-rxnim-result-dir requires an existing directory and --rxnim-native-only")
    if args.native_product_review_model and not args.native_rxnim_result_dir:
        parser.error("--native-product-review-model requires --native-rxnim-result-dir")
    if args.rxnim_device is not None and not args.rxnim_native_only:
        parser.error("--rxnim-device requires --rxnim-native-only")
    if (args.opsin_jar is None) != (args.opsin_java is None):
        parser.error("--opsin-jar and --opsin-java must be supplied together")
    if args.opsin_jar and not (args.opsin_jar.is_file() and args.opsin_java.is_file() and os.access(args.opsin_java, os.X_OK)):
        parser.error("Local OPSIN needs an existing JAR and executable Java")
    if args.clairic_localize_missing and args.clairic_crop_mode != "verify":
        parser.error("--clairic-localize-missing requires --clairic-crop-mode verify")
    if args.clairic_ee_verify and args.clairic_crop_mode != "verify":
        parser.error("--clairic-ee-verify requires --clairic-crop-mode verify")
    if args.accept_screened_layout and not (args.si_spectrum_ocr and args.layout_root):
        parser.error("--accept-screened-layout requires --si-spectrum-ocr and --layout-root")
    if args.clef_si_review and not args.implicit_si_yields:
        parser.error("--clef-si-review requires --implicit-si-yields")
    source_root = args.source_root.resolve()
    papers = list(verified_papers(args.manifest, source_root))
    if not papers:
        parser.error("the source manifest is empty")
    if args.compact_scope_spec and (len(papers) != 1 or not args.compact_scope_spec.is_file()):
        parser.error("--compact-scope-spec requires an existing spec and a single-paper manifest")
    if args.compact_scope_dir and (args.compact_scope_spec or not args.compact_scope_dir.is_dir()):
        parser.error("--compact-scope-dir requires an existing directory and is exclusive with --compact-scope-spec")
    if args.compact_optimization_spec and (len(papers) != 1 or not args.compact_optimization_spec.is_file()):
        parser.error("--compact-optimization-spec requires an existing spec and a single-paper manifest")
    if args.compact_optimization_dir and (args.compact_optimization_spec or not args.compact_optimization_dir.is_dir()):
        parser.error("--compact-optimization-dir requires an existing directory and is exclusive with --compact-optimization-spec")
    if args.reviewed_si_drawing_dir and not (args.reviewed_si_drawing_dir.is_dir() and args.opsin_jar and args.opsin_java):
        parser.error("--reviewed-si-drawing-dir requires an existing directory and local OPSIN")
    if args.reviewed_crystal_dir and not args.reviewed_crystal_dir.is_dir():
        parser.error("--reviewed-crystal-dir requires an existing directory")
    if args.reviewed_condition_dir and not args.reviewed_condition_dir.is_dir():
        parser.error("--reviewed-condition-dir requires an existing directory")
    if args.reviewed_text_dir and not args.reviewed_text_dir.is_dir():
        parser.error("--reviewed-text-dir requires an existing directory")
    estimates = {}
    if args.dispatch_estimates:
        try:
            estimates = read_dispatch_estimates(args.dispatch_estimates, args.manifest, papers)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    inputs = [entry for row, _ in papers for entry in (row, *row.get("supporting_information", []))]
    print(f"Verified {len(papers)} papers, {len(inputs)} PDFs and {sum(row['pages'] for row in inputs)} pages.", flush=True)
    if args.preflight_only:
        if args.preflight_layouts:
            try:
                crops, checked, native = verify_dispatch_layouts(
                    papers, source_root, args.layout_root.resolve(), args.figure_route, args.render_batch_pages,
                    native_results=args.native_rxnim_result_dir, allow_screened=args.accept_screened_layout,
                )
            except ValueError as error:
                parser.error(str(error))
            print(f"Verified {len(papers)} layouts, {crops} figures and {checked} checksummed crop files. "
                  f"Validated {native} supplied native RxnIM results.", flush=True)
        return
    output = args.output.resolve()
    layout_root = args.layout_root.resolve() if args.layout_root else None
    if args.audit_only:
        if not output.is_dir():
            parser.error("staging directory does not exist")
        with (output / ".batch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            audit = audit_staged_batch(papers, source_root, output, layout_root)
        print(json.dumps(audit, indent=2), flush=True)
        if audit["failed"]:
            raise SystemExit(1)
        return

    settings = {
        "flags": ["--model", args.figure_model, "--figure-route", args.figure_route, "--table-bindings",
                  "--si-procedure-quantities", "--si-text-fallback", "--scan-page-fallback",
                  "--figure-workers", str(args.figure_workers), "--text-workers", str(args.text_workers),
                  "--no-network", "--no-resume"],
        "pipeline": {file: digest(REPO / file) for file in SOURCE_FILES},
        "review_exporter": digest(Path(__file__).with_name("export_library_review.py")),
    }
    if args.render_batch_pages != 4:
        settings["flags"].extend(("--render-batch-pages", str(args.render_batch_pages)))
    if args.text_model is not None:
        settings["flags"].extend(("--text-model", args.text_model))
    if args.compact_scope_spec:
        spec = args.compact_scope_spec.resolve()
        settings["compact_scope_spec"] = {"path": str(spec), "sha256": digest(spec)}
        settings["pipeline"]["pdf_compact_scope.py"] = digest(REPO / "pdf_compact_scope.py")
    if args.compact_scope_spec or args.compact_scope_dir:
        settings["pipeline"]["pdf_scope_ee.py"] = digest(REPO / "pdf_scope_ee.py")
        settings["pipeline"]["pdf_structure_review.py"] = digest(REPO / "pdf_structure_review.py")
        settings["pipeline"]["pdf_compact_stereo.py"] = digest(REPO / "pdf_compact_stereo.py")
        settings["pipeline"]["pdf_scope_native_grid.py"] = digest(REPO / "pdf_scope_native_grid.py")
    if args.compact_optimization_spec:
        spec = args.compact_optimization_spec.resolve()
        settings["compact_optimization_spec"] = {"path": str(spec), "sha256": digest(spec)}
        settings["pipeline"]["pdf_compact_optimization.py"] = digest(REPO / "pdf_compact_optimization.py")
    if args.opsin_jar:
        opsin_jar, opsin_java = args.opsin_jar.resolve(), args.opsin_java.resolve()
        settings["flags"].extend(("--opsin-jar", str(opsin_jar), "--opsin-java", str(opsin_java)))
        settings["pipeline"].update({"opsin_jar": digest(opsin_jar), "opsin_java": digest(opsin_java),
                                     "pdf_si_names.py": digest(REPO / "pdf_si_names.py"),
                                     "pdf_scope_ee.py": digest(REPO / "pdf_scope_ee.py"),
                                     "chemietoolkit/helper.py": digest(REPO / "chemietoolkit/helper.py")})
    if args.image_agent_model:
        settings["flags"].extend(("--image-agent-model", args.image_agent_model))
    if args.raster_image_scale != 100:
        settings["flags"].extend(("--raster-image-scale", str(args.raster_image_scale)))
    ocr_flags = [flag for enabled, flag in ((args.raster_ocr_hints, "--raster-ocr-hints"),
                                            (args.raster_regions, "--raster-regions"),
                                            (args.si_spectrum_ocr, "--si-spectrum-ocr"),
                                            (args.dense_figure_output, "--dense-figure-output")) if enabled]
    if ocr_flags:
        settings["flags"].extend(ocr_flags)
        settings["pipeline"]["pdf_scan_ocr.py"] = digest(REPO / "pdf_scan_ocr.py")
    if args.accept_screened_layout:
        settings["flags"].append("--accept-screened-layout")
    if args.table_graph_review_model:
        settings["flags"].extend(("--table-graph-review-model", args.table_graph_review_model))
    if args.compact_table_review_model:
        settings["flags"].extend(("--compact-table-review-model", args.compact_table_review_model))
        for figure_id in args.compact_table_review_figure:
            settings["flags"].extend(("--compact-table-review-figure", figure_id))
    if args.native_product_review_model:
        settings["flags"].extend(("--native-product-review-model", args.native_product_review_model))
    if args.scaffold_legend_model:
        settings["flags"].extend(("--scaffold-legend-model", args.scaffold_legend_model))
        settings["pipeline"].update({name: digest(REPO / name)
                                     for name in ("pdf_scaffold_legend.py", "pdf_rxnim_checkpoint.py",
                                                  "rxnim/interface.py", "rxnim/data.py", "molnextr/interface.py", "rxn.ckpt")})
    if args.si_crystallography_tables:
        settings["flags"].append("--si-crystallography-tables")
        settings["pipeline"]["pdf_crystallography.py"] = digest(REPO / "pdf_crystallography.py")
    if args.si_chromatography_tables:
        settings["flags"].append("--si-chromatography-tables")
        settings["pipeline"]["pdf_chromatography.py"] = digest(REPO / "pdf_chromatography.py")
    if args.scan_characterization_ocr:
        settings["flags"].append("--scan-characterization-ocr")
        settings["pipeline"]["pdf_scan_characterization.py"] = digest(REPO / "pdf_scan_characterization.py")
    if args.verify_formulas:
        settings["flags"].append("--verify-formulas")
        settings["pipeline"]["pdf_formula_qc.py"] = digest(REPO / "pdf_formula_qc.py")
    if args.native_table_yields:
        settings["flags"].extend(("--native-table-yields", args.native_table_yields))
    if args.native_ee_routing:
        settings["flags"].append("--native-ee-routing")
    if args.native_table_yields or args.native_ee_routing:
        settings["pipeline"]["pdf_native_table.py"] = digest(REPO / "pdf_native_table.py")
        settings["pipeline"]["pdf_ee_time_series.py"] = digest(REPO / "pdf_ee_time_series.py")
    if args.native_table_yields in ("bind", "bind-ee"):
        settings["pipeline"]["pdf_si_table_continuation.py"] = digest(REPO / "pdf_si_table_continuation.py")
    if args.local_narrative_context:
        settings["flags"].append("--local-narrative-context")
    if args.clairic_crop_mode:
        settings["flags"].extend(("--clairic-crop-mode", args.clairic_crop_mode,
                                  "--clairic-crop-model", args.clairic_crop_model,
                                  "--clairic-crop-batch-size", str(args.clairic_crop_batch_size),
                                  "--clairic-raster-scale", str(args.clairic_raster_scale)))
        if args.clairic_ee_verify:
            settings["flags"].append("--clairic-ee-verify")
    if args.clairic_si_model:
        settings["flags"].extend(("--clairic-si-model", args.clairic_si_model))
    if args.clairic_local_port is not None:
        settings["flags"].extend(("--clairic-local-port", str(args.clairic_local_port)))
    uses_clairic = args.figure_route == "clairic" or args.clairic_crop_mode or args.clairic_si_model
    if uses_clairic:
        settings["pipeline"]["pdf_clairic.py"] = digest(REPO / "pdf_clairic.py")
    if args.clef_si_review:
        settings["flags"].extend(("--clef-si-review", args.clef_si_review))
        for name in ("pdf_clef.py", "pdf_clairic.py"):
            settings["pipeline"][name] = digest(REPO / name)
    if args.clairic_localize_missing:
        settings["flags"].append("--clairic-localize-missing")
        settings["pipeline"]["pdf_field_regions.py"] = digest(REPO / "pdf_field_regions.py")
    if args.adaptive_figure_reasoning:
        settings["flags"].append("--adaptive-figure-reasoning")
    if args.propose_missing_product_graphs:
        settings["flags"].append("--propose-missing-product-graphs")
    if args.recover_sparse_scanned_text:
        settings["flags"].append("--recover-sparse-scanned-text")
        settings["pipeline"]["pdf_sparse_scan.py"] = digest(REPO / "pdf_sparse_scan.py")
    if args.parallel_si_text:
        settings["flags"].append("--parallel-si-text")
    if args.implicit_si_yields:
        settings["flags"].append("--implicit-si-yields")
        if args.implicit_si_workers > 1:
            settings["flags"].extend(("--implicit-si-workers", str(args.implicit_si_workers)))
        if args.implicit_si_batch_size != 8:
            settings["flags"].extend(("--implicit-si-batch-size", str(args.implicit_si_batch_size)))
    if args.resume_crops:
        settings["resume_crops"] = True
    if args.resume_text:
        settings["resume_text"] = True
    if args.localized_structure_review:
        for figure_id in args.localized_structure_review:
            settings["flags"].extend(("--localized-structure-review", figure_id))
        if args.localized_structure_model:
            settings["flags"].extend(("--localized-structure-model", args.localized_structure_model))
        if args.localized_structure_review_all_products:
            settings["flags"].append("--localized-structure-review-all-products")
        if args.localized_structure_full_figure_fallback:
            settings["flags"].append("--localized-structure-full-figure-fallback")
        if args.localized_structure_full_figure_compare:
            settings["flags"].append("--localized-structure-full-figure-compare")
        if args.localized_structure_biaryl_risk:
            settings["flags"].append("--localized-structure-biaryl-risk")
        if args.localized_structure_biaryl_external_only:
            settings["flags"].append("--localized-structure-biaryl-external-only")
        settings["pipeline"].update(
            {name: digest(REPO / name) for name in ("chemietoolkit/interface.py", "rxnim/interface.py", "rxnim/data.py")}
        )
    if args.review_crosspage_si_tables:
        settings["flags"].append("--review-crosspage-si-tables")
        settings["pipeline"]["pdf_crosspage_table_review.py"] = digest(REPO / "pdf_crosspage_table_review.py")
    if args.recover_si_spectrum_drawings:
        settings["flags"].append("--recover-si-spectrum-drawings")
        if args.bounded_si_drawings:
            settings["flags"].extend(("--bounded-si-drawings", "--si-drawing-timeout", str(args.si_drawing_timeout)))
            settings["pipeline"]["pdf_bounded_spectrum.py"] = digest(REPO / "pdf_bounded_spectrum.py")
        if args.si_drawing_detector_device:
            settings["flags"].extend(("--si-drawing-detector-device", args.si_drawing_detector_device))
        if args.verify_si_drawing_labels:
            settings["flags"].append("--verify-si-drawing-labels")
            settings["pipeline"]["pdf_spectrum_label_ocr.py"] = digest(REPO / "pdf_spectrum_label_ocr.py")
        if args.retry_si_drawing_rotations:
            settings["flags"].append("--retry-si-drawing-rotations")
        settings["pipeline"].update(
            {name: digest(REPO / name) for name in ("pdf_spectrum_review.py", "chemietoolkit/interface.py",
                                                    "chemietoolkit/helper.py", "rxnim/interface.py",
                                                    "rxnim/data.py", "molnextr/interface.py")}
        )
    if args.rxnim_policy:
        settings["flags"].extend(("--rxnim-policy", args.rxnim_policy))
        settings["pipeline"].update(
            {name: digest(REPO / name)
             for name in ("rxnim/interface.py", "rxnim/data.py", "molnextr/interface.py", "rxn.ckpt")}
        )
        if args.rxnim_native_only:
            settings["flags"].append("--rxnim-native-only")
            settings["pipeline"]["pdf_rxnim_checkpoint.py"] = digest(REPO / "pdf_rxnim_checkpoint.py")
            if args.rxnim_device is not None:
                settings["flags"].extend(("--rxnim-device", args.rxnim_device))
        else:
            settings["pipeline"].update({name: digest(REPO / name)
                                         for name in ("main.py", "get_R_group_sub_agent.py", "get_molecular_agent.py")})
    output.mkdir(parents=True, exist_ok=True)
    paper_settings = {}
    for key, directory in (("reviewed_si_drawing_spec", args.reviewed_si_drawing_dir),
                           ("reviewed_crystal_spec", args.reviewed_crystal_dir),
                           ("reviewed_conditions_spec", args.reviewed_condition_dir),
                           ("reviewed_text_spec", args.reviewed_text_dir),
                           ("native_rxnim_spec", args.native_rxnim_result_dir),
                           ("compact_scope_spec", args.compact_scope_dir),
                           ("compact_optimization_spec", args.compact_optimization_dir)):
        if directory is None:
            continue
        for paper, _ in papers:
            spec = directory / f"{paper['number']:03d}.json"
            if spec.is_file():
                current = paper_settings.get(paper["number"], settings)
                paper_settings[paper["number"]] = pin_review_spec(current, key, spec)
    receipts = []
    with (output / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ExitStack() as stack:
            quota_marker = None
            quota_directory = None
            hosted_gate = None
            if args.hosted_gate_dir is not None:
                hosted_gate = shared_hosted_gate(args.hosted_gate_dir, args.max_hosted_in_flight, args.max_hosted_rpm)
            elif args.max_hosted_in_flight or args.max_hosted_rpm:
                directory = stack.enter_context(tempfile.TemporaryDirectory(prefix="chemeagle-hosted-"))
                hosted_gate = {"directory": directory, "slots": args.max_hosted_in_flight,
                               "requests_per_minute": args.max_hosted_rpm}
            if uses_clairic and os.getenv("CHEMEAGLE_CLOUDFLARE_API_TOKEN"):
                if marker := os.getenv(CLAIRIC_QUOTA_ENV):
                    quota_marker = Path(marker).expanduser().resolve()
                elif directory := os.getenv(CLAIRIC_QUOTA_DIR_ENV):
                    quota_directory = Path(directory).expanduser().resolve()
                else:
                    quota_directory = (args.hosted_gate_dir or output).resolve() / ".clairic-quota"

            def stage(item):
                number = item[0]["number"]
                current = paper_settings.get(number, settings)
                # A streaming producer can publish a native result just before exposing its layout.
                if args.layout_wait_seconds and args.native_rxnim_result_dir and "native_rxnim_spec" not in current:
                    spec = args.native_rxnim_result_dir / f"{number:03d}.json"
                    if spec.is_file():
                        current = pin_review_spec(current, "native_rxnim_spec", spec)
                return stage_paper(*item, output, current, layout_root,
                                   source_root=source_root, quota_marker=quota_marker, quota_directory=quota_directory,
                                   hosted_gate=hosted_gate)

            pool = stack.enter_context(ThreadPoolExecutor(max_workers=args.paper_workers))
            results = stage_batch_papers(pool, papers, stage, layout_root, args.layout_wait_seconds,
                                         args.paper_workers, estimates)
            for receipt in results:
                receipts.append(receipt)
                print(f"Paper {receipt['number']:03d} {receipt['status']}", flush=True)
        deferred = sum(bool(receipt.get("clairic_quota_exhausted")) for receipt in receipts)
        if deferred:
            print(f"Workers AI daily allocation deferred Clairic fields for {deferred} staged papers.", flush=True)
        local_deferred = sum(bool(receipt.get("clairic_local_deferred")) for receipt in receipts)
        if local_deferred:
            print(f"The local Clairic reader deferred fields for {local_deferred} staged papers.", flush=True)
        manifest_order = {paper["number"]: index for index, (paper, _) in enumerate(papers)}
        write_json(output / "batch-receipts.json", sorted(receipts, key=lambda receipt: manifest_order[receipt["number"]]))
    if any(receipt["status"] != "staged" for receipt in receipts):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
