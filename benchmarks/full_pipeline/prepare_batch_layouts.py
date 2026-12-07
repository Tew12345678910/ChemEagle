"""Prepare verified article and SI layouts with one warmed detector per shard."""

import argparse
from functools import partial
import fcntl
import heapq
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

from main_pdf import _detector, _layout_settings, _pdf_files, parse_document
from pdf_layout_bundle import BUNDLE_NAME, LayoutCropIntegrityError, load_layout_bundle, prepare_layout_bundle

from .run_verified_batch import digest, read_json, supporting_sources, verified_papers, write_json


def shard_assignments(rows, shard_count, *, existing=()):
    """Balance estimated work in whole families, counting existing bundles as warm."""
    existing = set(existing)

    def weight(paper):
        pages = paper["pages"] + sum(item["pages"] for item in paper.get("supporting_information", []))
        # Crop verification still takes time, even when no detector is needed.
        return pages if paper["number"] in existing else 1000 * pages

    queue = [(0, index) for index in range(shard_count)]
    selected = [[] for _ in queue]
    for paper in sorted(rows, key=lambda row: (-weight(row), row["number"])):
        pages, index = heapq.heappop(queue)
        selected[index].append(paper["number"])
        heapq.heappush(queue, (pages + weight(paper), index))
    return selected


def shard_numbers(rows, shard_index, shard_count):
    return set(shard_assignments(rows, shard_count)[shard_index])


def read_shard_plan(plan_path, manifest, shard_count):
    plan = read_json(plan_path)
    if plan["manifest_sha256"] != digest(manifest) or len(plan["shards"]) != shard_count:
        raise ValueError("Shard plan does not match the manifest or shard count")
    expected = sorted(row["number"] for row in read_json(manifest))
    assigned = [number for shard in plan["shards"] for number in shard]
    if any(type(number) is not int for number in assigned) or sorted(assigned) != expected:
        raise ValueError("Shard plan must assign every manifest family exactly once")
    return plan["shards"]


def verified_layout(layout, files, settings, entries, *, allow_screened=False):
    bundle = read_json(layout / BUNDLE_NAME)
    expected_sources = [{"doc": tag, "sha256": entry["sha256"]}
                        for (tag, _), entry in zip(files, entries, strict=True)]
    if bundle["sources"] != expected_sources:
        raise ValueError(f"Layout inputs differ from the manifest for {layout.name}")
    expected_pages = [entry["pages"] for entry in entries]
    if [item["pages"] for item in bundle["document"]["files"]] != expected_pages:
        raise ValueError(f"Layout page counts differ from the manifest for {layout.name}")
    options = {"allow_screened": True} if allow_screened else {}
    return load_layout_bundle(layout, files, settings, **options)


def verified_layout_settings(route, *, render_batch_pages=4):
    return _layout_settings(
        route, dpi=200, large_detector=True, render_batch_pages=render_batch_pages, screen_si_spectra=False,
        link_caption_labels=False, extract_si_yield_evidence=False, use_figure_roles=True, skip_spectra=True,
        si_procedure_quantities=True, scan_page_fallback=True,
    )


def prepare_verified_shard(papers, source_root, output, route, *, device=None, render_batch_pages=4,
                           repair_invalid_layouts=False):
    settings = verified_layout_settings(route, render_batch_pages=render_batch_pages)
    receipts = []
    parse = None
    for paper, article in papers:
        label = f"{paper['number']:03d}"
        layout = output / label
        si = supporting_sources(paper, source_root)
        files = _pdf_files(article, [path for _, path in si])
        entries = [paper, *(entry for entry, _ in si)]
        began = perf_counter()
        with (output / f".{label}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            reused = layout.exists()
            quarantined = None
            if reused:
                try:
                    doc = verified_layout(layout, files, settings, entries)
                except LayoutCropIntegrityError:
                    if not repair_invalid_layouts or layout.is_symlink():
                        raise
                    quarantined = Path(mkdtemp(prefix=f".{label}-invalid-", dir=output)) / "bundle"
                    layout.rename(quarantined)
                    reused = False
            if not reused:
                if parse is None:
                    options = {"device": device} if device is not None else {}
                    parse = partial(parse_document, detector=_detector(settings["large_detector"], **options))
                with TemporaryDirectory(prefix=f".{label}-", dir=output) as work:
                    provisional = Path(work) / "bundle"
                    prepare_layout_bundle(provisional, files, settings, parse)
                    doc = verified_layout(provisional, files, settings, entries)
                    provisional.rename(layout)
            receipt = {"number": paper["number"], "layout_sha256": digest(layout / BUNDLE_NAME),
                       "pages": sum(item["pages"] for item in doc["files"]), "crops": len(doc["figures"]),
                       "reused": reused, "seconds": perf_counter() - began}
            if doc["layout_crop_files_verified"]:
                receipt["verified_crop_files"] = doc["layout_crop_files_verified"]
            if device is not None and not reused:
                receipt["device"] = device
            if quarantined is not None:
                receipt["replaced_invalid_layout"] = str(quarantined.relative_to(output))
            receipts.append(receipt)
            print(f"Paper {label} {'reused' if reused else 'prepared'} "
                  f"({receipt['pages']} pages, {receipt['crops']} crops)", flush=True)
    return receipts


def verify_existing_layouts(manifest, source_root, output, existing, settings):
    """Count only verified bundles as warm and identify recoverable crop corruption."""
    invalid = set()
    for paper, article in verified_papers(manifest, source_root, numbers=existing):
        number = paper["number"]
        si = supporting_sources(paper, source_root)
        files = _pdf_files(article, [path for _, path in si])
        try:
            doc = verified_layout(output / f"{number:03d}", files, settings, [paper, *(entry for entry, _ in si)])
        except LayoutCropIntegrityError:
            invalid.add(number)
        else:
            if doc["figures"] and not doc["layout_crop_files_verified"]:
                raise ValueError(f"Paper {number:03d} layout has no crop checksums to verify")
    return existing - invalid, invalid


def audit_layout_shards(manifest, source_root, output, route, shard_count, *, render_batch_pages=4,
                        assignments=None):
    """Read back the exact full manifest and each completed shard's receipt."""
    rows = {paper["number"]: (paper, path) for paper, path in verified_papers(manifest, source_root)}
    settings = verified_layout_settings(route, render_batch_pages=render_batch_pages)
    if assignments is None:
        assignments = shard_assignments((paper for paper, _ in rows.values()), shard_count)
    totals = {"papers": 0, "pdfs": 0, "pages": 0, "crops": 0, "reused": 0, "verified_crop_files": 0}
    for index, shard in enumerate(assignments):
        receipts = read_json(output / f"shard-{index:04d}-receipt.json")
        numbers = {item["number"] for item in receipts}
        if numbers != set(shard) or len(numbers) != len(receipts):
            raise ValueError(f"Shard {index} receipt does not match its manifest assignment")
        for item in receipts:
            number = item["number"]
            paper, path = rows[number]
            si = supporting_sources(paper, source_root)
            files = _pdf_files(path, [part for _, part in si])
            layout = output / f"{number:03d}"
            doc = verified_layout(layout, files, settings, [paper, *(entry for entry, _ in si)])
            pages = sum(part["pages"] for part in doc["files"])
            crops = len(doc["figures"])
            if ((item["pages"], item["crops"]) != (pages, crops)
                    or item["layout_sha256"] != digest(layout / BUNDLE_NAME)):
                raise ValueError(f"Paper {number:03d} layout receipt does not match its verified bundle")
            totals["papers"] += 1
            totals["pdfs"] += len(files)
            totals["pages"] += pages
            totals["crops"] += crops
            totals["reused"] += int(item["reused"])
            totals["verified_crop_files"] += doc["layout_crop_files_verified"]
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("layout_root", type=Path)
    parser.add_argument("--figure-route", choices=("cascade", "research"), default="cascade")
    parser.add_argument("--shard-index", type=int, default=0, help="zero-based shard index")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), help="override the detector device for new layouts")
    parser.add_argument("--render-batch-pages", type=int, default=4, help="pages rendered per Poppler call")
    parser.add_argument("--shard-plan", type=Path, help="read the same frozen assignment for preparation and audit")
    parser.add_argument("--verify-existing-layouts", action="store_true",
                        help="check sources and crop integrity before counting a layout as warm in a new plan")
    parser.add_argument("--repair-invalid-layouts", action="store_true",
                        help="quarantine and rebuild a source-matched layout with invalid crops")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-only", action="store_true", help="verify all layouts and shard receipts without inference")
    mode.add_argument("--write-shard-plan", type=Path, help="freeze an assignment balanced around existing layouts")
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("shard index must be smaller than a positive shard count")
    if args.render_batch_pages < 1:
        parser.error("--render-batch-pages must be positive")
    if args.write_shard_plan and args.shard_plan:
        parser.error("--write-shard-plan cannot be combined with --shard-plan")
    if args.verify_existing_layouts and not args.write_shard_plan:
        parser.error("--verify-existing-layouts requires --write-shard-plan")
    if args.repair_invalid_layouts and (args.audit_only or args.write_shard_plan):
        parser.error("--repair-invalid-layouts applies to layout preparation")
    corpus = args.source_root.resolve()
    output = args.layout_root.resolve()
    if args.write_shard_plan:
        rows = read_json(args.manifest)
        existing = {row["number"] for row in rows
                    if (output / f"{row['number']:03d}" / BUNDLE_NAME).is_file()}
        invalid = set()
        if args.verify_existing_layouts:
            settings = verified_layout_settings(args.figure_route, render_batch_pages=args.render_batch_pages)
            existing, invalid = verify_existing_layouts(args.manifest, corpus, output, existing, settings)
        assignments = shard_assignments(rows, args.shard_count, existing=existing)
        plan = {"manifest_sha256": digest(args.manifest), "shards": assignments}
        if args.verify_existing_layouts:
            plan.update(verified_existing_layouts=sorted(existing), layouts_with_invalid_crops=sorted(invalid))
        write_json(args.write_shard_plan, plan)
        print(f"Planned {len(rows)} families in {len(assignments)} shards with {len(existing)} existing layouts.",
              flush=True)
        if invalid:
            print(f"{len(invalid)} layouts have invalid crops. Use --repair-invalid-layouts to rebuild them.", flush=True)
        return
    assignments = read_shard_plan(args.shard_plan, args.manifest, args.shard_count) if args.shard_plan else None
    if args.audit_only:
        totals = audit_layout_shards(args.manifest, corpus, output, args.figure_route, args.shard_count,
                                     render_batch_pages=args.render_batch_pages, assignments=assignments)
        print("Verified {papers} families, {pdfs} PDFs, {pages} pages, and {crops} crops "
              "({reused} layouts reused, {verified_crop_files} crop files verified against checksums).".format(**totals),
              flush=True)
        return
    selected = (set(assignments[args.shard_index]) if assignments is not None else
                shard_numbers(read_json(args.manifest), args.shard_index, args.shard_count))
    output.mkdir(parents=True, exist_ok=True)
    papers = verified_papers(args.manifest, corpus, numbers=selected)
    receipts = prepare_verified_shard(papers, corpus, output, args.figure_route, device=args.device,
                                      render_batch_pages=args.render_batch_pages,
                                      repair_invalid_layouts=args.repair_invalid_layouts)
    write_json(output / f"shard-{args.shard_index:04d}-receipt.json", receipts)


if __name__ == "__main__":
    main()
