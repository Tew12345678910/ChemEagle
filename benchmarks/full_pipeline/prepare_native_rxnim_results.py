"""Produce source-pinned native RxnIM reviews from verified PDF layouts."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from benchmarks.full_pipeline.run_verified_batch import supporting_sources, verified_papers
from pdf_layout_bundle import BUNDLE_NAME, _pixel_hash, load_layout_bundle
from pdf_rxnim_checkpoint import _content_key, _valid_templates, cached_native_templates, native_checkpoint_scope
from pdf_targeted import _file_sha256, _write_cache


def read_paper_layout(paper, source, source_root, layout_root):
    supplements = supporting_sources(paper, source_root)
    files = [("main", source)] + [
        (f"si{i}" if len(supplements) > 1 else "si", path)
        for i, (_, path) in enumerate(supplements, 1)
    ]
    directory = layout_root / f"{paper['number']:03d}"
    settings = json.loads((directory / BUNDLE_NAME).read_text(encoding="utf-8"))["settings"]
    return load_layout_bundle(directory, files, settings), files, supplements


def _source_hashes(paper, files, supplements):
    return {"main": paper["sha256"], **{
        tag: entry["sha256"] for (tag, _), (entry, _) in zip(files[1:], supplements, strict=True)
    }}


def _scheme_crops(paper, document, files, supplements):
    sources = _source_hashes(paper, files, supplements)
    return [{**figure, "pdf_sha256": sources[figure["doc"]]} for figure in document["figures"]
            if figure.get("kind") == "Scheme" and figure.get("name") and figure.get("detector_label") != "raster_page"]


def _all_figure_crops(paper, document, files, supplements):
    """Produce evidence for every detected crop, including unclassified figures."""
    sources = _source_hashes(paper, files, supplements)
    return [{**figure, "pdf_sha256": sources[figure["doc"]]} for figure in document["figures"]
            if figure.get("image")]


def candidate_schemes(paper, source, source_root, layout_root):
    """Read already-verified crop geometry for the selective scheme route."""
    return _scheme_crops(paper, *read_paper_layout(paper, source, source_root, layout_root))


def _scaffold_crops(document, files):
    """Find tables with the native grid needed by scaffold legend review."""
    import pdfplumber

    from pdf_scaffold_legend import read_scope_legend_table

    sources = dict(files)
    with ExitStack() as stack:
        opened = {}
        for figure in document["figures"]:
            if figure.get("detector_label") != "table":
                continue
            doc = figure["doc"]
            if doc not in opened:
                opened[doc] = stack.enter_context(pdfplumber.open(sources[doc]))
            page = opened[doc].pages[figure["page"] - 1]
            try:
                table = read_scope_legend_table(page.crop(figure["bbox"]))
            except ValueError:
                continue
            if table:
                yield figure


def prepare_optimization_specs(paper, document, files, directory):
    from pdf_compact_optimization import crop_native_header, load_optimization_specs, verify_optimization_sources

    path = directory / f"{paper['number']:03d}.json"
    if not path.is_file():
        return {}, {}
    specs = load_optimization_specs(path, draft=True)
    verify_optimization_sources(specs, document["figures"], dict(files), check_footnotes=False)
    images = {f["figure_id"]: f["image"] for f in document["figures"] if f["figure_id"] in specs}
    for figure, spec in specs.items():
        if header := spec.get("native_header"):
            crop_native_header(images[figure], header.get("box"))
    return specs, images


def populate_optimization_headers(specs, images, producer, read_templates):
    from pdf_compact_optimization import crop_native_header, optimization_header_product, optimization_header_reactants

    confirmed = 0
    with TemporaryDirectory(prefix="chemeagle-native-headers-") as scratch:
        for figure, spec in specs.items():
            header = spec.pop("native_header", None)
            if header is None:
                continue
            started = monotonic()
            image = images[figure]
            if _file_sha256(image) != spec["image_sha256"]:
                raise ValueError(f"Optimization crop changed during native preparation: {figure}")
            box = header["box"]
            path = Path(scratch) / "header.png"
            crop_native_header(image, box).save(path)
            pixels = _pixel_hash(path)
            templates = read_templates(path)
            product = optimization_header_product(templates, spec, header["product_label"])
            if product is None:
                spec.pop("model", None)
                print(f"Optimization {figure}: native product abstained; use the configured figure model", flush=True)
                continue
            spec["native_product"] = {
                "kind": "original RxnIM optimization header", "source_crop_sha256": spec["image_sha256"],
                "header_box": box, "header_pixel_sha256": pixels, "product": product,
                "checkpoint_sha256": producer["checkpoint_sha256"], "producer": dict(producer),
                "processing_seconds": monotonic() - started,
            }
            if spec.get("native_numbered_table"):
                reactants = optimization_header_reactants(templates, spec)
                if reactants:
                    spec["native_product"]["reactants"] = reactants
            confirmed += 1
    return confirmed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("sources", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--preflight-only", action="store_true", help="verify PDFs and crop paths without running a model")
    parser.add_argument("--optimization-spec-dir", type=Path, help="reviewed per-paper optimization contracts with header boxes")
    parser.add_argument("--scaffold-legends", action="store_true", help="also prepare templates for supported scope table grids")
    parser.add_argument("--all-figure-crops", action="store_true",
                        help="produce review evidence for every detected crop, including tables and unclassified images")
    args = parser.parse_args()

    os.environ["CHEMEAGLE_NETWORK"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    papers = list(verified_papers(args.manifest, args.sources.resolve()))
    if args.optimization_spec_dir is not None and not args.optimization_spec_dir.is_dir():
        parser.error("--optimization-spec-dir requires an existing directory")
    inputs = []
    for paper, source in papers:
        document, files, supplements = read_paper_layout(paper, source, args.sources.resolve(), args.layouts)
        schemes = (_all_figure_crops(paper, document, files, supplements) if args.all_figure_crops
                   else _scheme_crops(paper, document, files, supplements))
        scheme_ids = {figure["figure_id"] for figure in schemes}
        scaffolds = []
        if args.scaffold_legends:
            sources = _source_hashes(paper, files, supplements)
            scaffolds = [{**figure, "pdf_sha256": sources[figure["doc"]]}
                         for figure in _scaffold_crops(document, files) if figure["figure_id"] not in scheme_ids]
        specs, images = (prepare_optimization_specs(paper, document, files, args.optimization_spec_dir)
                         if args.optimization_spec_dir else ({}, {}))
        inputs.append((paper["number"], schemes, scaffolds, specs, images))
    label = "detected figure crops" if args.all_figure_crops else "named schemes"
    print(f"Verified {len(inputs)} paper layouts with {sum(len(schemes) for _, schemes, _, _, _ in inputs)} {label} "
          f"and {sum(len(specs) for _, _, _, specs, _ in inputs)} optimization contracts", flush=True)
    if args.scaffold_legends:
        print(f"Found {sum(len(scaffolds) for _, _, scaffolds, _, _ in inputs)} scaffold legend table crops", flush=True)
    if args.preflight_only:
        return

    import torch
    from main_pdf import _native_rxnim_reader

    args.output.mkdir(parents=True, exist_ok=True)
    initial_scope = native_checkpoint_scope(args.device)
    if initial_scope is None:
        raise ValueError("Native RxnIM producer needs locally cached RxnIM, MolNexTR and EasyOCR weights")
    producer = {
        "job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else args.device,
        "checkpoint_sha256": _file_sha256("rxn.ckpt"),
        "runtime_sha256": _content_key(initial_scope[1]),
        "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
        "crop_selection": "all_detected_figures" if args.all_figure_crops else "named_schemes_and_selected_scaffolds",
    }
    reader = None
    reader_scope = None

    def predict(image, scope):
        nonlocal reader, reader_scope
        if scope is None:
            raise ValueError("Local RxnIM weights became unavailable during production")
        if reader is None or reader_scope != scope:
            reader = _native_rxnim_reader(args.device, molnextr_path=str(scope[0]))
            reader_scope = scope
        raw = reader.predict_image_file(image, molnextr=True, ocr=True)
        return json.loads(json.dumps(raw, default=lambda value: value.tolist()))

    def read_templates(image):
        scope = native_checkpoint_scope(args.device)
        if scope is None or _content_key(scope[1]) != producer["runtime_sha256"]:
            raise ValueError("Native RxnIM runtime changed during production")
        templates, _ = cached_native_templates(args.output / ".checkpoints", image,
                                                lambda: native_checkpoint_scope(args.device),
                                                lambda scope: predict(image, scope))
        scope = native_checkpoint_scope(args.device)
        if scope is None or _content_key(scope[1]) != producer["runtime_sha256"]:
            raise ValueError("Native RxnIM runtime changed during production")
        if not _valid_templates(templates):
            raise ValueError(f"Inconsistent native result for {image}")
        return templates

    for number, schemes, scaffolds, specs, images in inputs:
        started = monotonic()
        results = []
        for figure in (*schemes, *scaffolds):
            image = figure["image"]
            image_sha = _file_sha256(image)
            pixels_sha = _pixel_hash(image)
            templates = read_templates(image)
            if _file_sha256(image) != image_sha:
                raise ValueError(f"Inconsistent native scheme result: {figure['figure_id']}")
            results.append({"figure_id": figure["figure_id"], "pdf_sha256": figure["pdf_sha256"],
                            "image_sha256": image_sha, "image_pixel_sha256": pixels_sha,
                            "templates_sha256": _content_key(templates),
                            "templates": templates})
        elapsed = monotonic() - started
        if results:
            payload = {"version": 1, "producer": {**producer, "processing_seconds": elapsed}, "figures": results}
            if not _write_cache(args.output / f"{number:03d}.json", payload):
                raise OSError(f"Could not publish native RxnIM results for paper {number:03d}")
            print(f"Paper {number:03d}: published {len(results)} native reviews in {elapsed:.2f} seconds", flush=True)
        if specs:
            confirmed = populate_optimization_headers(specs, images, producer, read_templates)
            destination = args.output / "optimization"
            destination.mkdir(exist_ok=True)
            if not _write_cache(destination / f"{number:03d}.json", specs):
                raise OSError(f"Could not publish optimization results for paper {number:03d}")
            print(f"Paper {number:03d}: published {len(specs)} optimization contracts with {confirmed} native products", flush=True)


if __name__ == "__main__":
    main()
