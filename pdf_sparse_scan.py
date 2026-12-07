"""Preserve unverified OCR for sparsely cropped scanned PDF pages."""

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import which
import subprocess
import time


def _file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def recover_sparse_scan_text(document, *, dpi=120, max_crop_fraction=0.05):
    """OCR image-only pages where all saved figure crops cover very little area.

    This narrowly scoped fallback retains raw, unverified readings for review; it
    does not create reaction rows, infer measurements, or mutate the document.
    Pages without detector figures and pages with substantial crops are outside
    this fallback and remain the responsibility of the normal layout route.
    """
    import pdfplumber
    from pdf2image import convert_from_path

    if not which("tesseract"):
        raise ValueError("Tesseract is required for sparse scanned-page OCR")
    by_page = defaultdict(list)
    for fig in document.get("figures") or []:
        if fig.get("doc") and isinstance(fig.get("page"), int) and len(fig.get("bbox") or []) == 4:
            by_page[(fig["doc"], fig["page"])].append(fig)
    observations, errors = [], []
    checked = 0
    for source in document.get("files") or []:
        doc_tag, path = source["doc"], Path(source["path"])
        selected = {page: figures for (doc, page), figures in by_page.items() if doc == doc_tag}
        if not selected:
            continue
        try:
            with pdfplumber.open(path) as pdf:
                source_digest = None
                for page_no, figures in sorted(selected.items()):
                    if not 1 <= page_no <= len(pdf.pages):
                        errors.append({"doc": doc_tag, "page": page_no, "error_type": "InvalidPage"})
                        continue
                    page = pdf.pages[page_no - 1]
                    area = float(page.width) * float(page.height)
                    if area <= 0:
                        continue
                    def fraction(box):
                        x0, y0, x1, y1 = map(float, box)
                        return max(0, min(page.width, x1) - max(0, x0)) * max(0, min(page.height, y1) - max(0, y0)) / area
                    max_fraction = max((fraction(fig["bbox"]) for fig in figures), default=0)
                    if max_fraction >= max_crop_fraction:
                        continue
                    checked += 1
                    if page.extract_words(x_tolerance=1.5, y_tolerance=2):
                        continue
                    raster_fraction = max((fraction((im["x0"], im["top"], im["x1"], im["bottom"]))
                                           for im in page.images), default=0)
                    if raster_fraction < 0.5:
                        continue
                    try:
                        image, = convert_from_path(str(path), dpi=dpi, first_page=page_no, last_page=page_no,
                                                   thread_count=1)
                        buffer = BytesIO()
                        image.save(buffer, format="PNG")
                        png = buffer.getvalue()
                        readings = []
                        for psm in (3, 6):
                            started = time.monotonic()
                            completed = subprocess.run(["tesseract", "stdin", "stdout", "--psm", str(psm)],
                                                       input=png, capture_output=True, timeout=60, check=True)
                            text = completed.stdout.decode("utf-8", errors="replace")
                            readings.append({"engine": "tesseract", "psm": psm, "text": text,
                                             "seconds": round(time.monotonic() - started, 3)})
                        source_digest = source_digest or _file_sha256(path)
                        observations.append({"doc": doc_tag, "page": page_no, "status": "unverified_ocr",
                                             "source_pdf_sha256": source_digest, "rendered_png_sha256": sha256(png).hexdigest(),
                                             "dpi": dpi, "max_crop_fraction": round(max_fraction, 6),
                                             "text_signal": "substantial" if any(
                                                 len(reading["text"].strip()) >= 80 for reading in readings)
                                             else "short_or_empty",
                                             "figure_ids": [fig["figure_id"] for fig in figures], "readings": readings})
                    except Exception as exc:
                        errors.append({"doc": doc_tag, "page": page_no, "error_type": type(exc).__name__})
        except Exception as exc:
            errors.append({"doc": doc_tag, "error_type": type(exc).__name__})
    return observations, {"candidate_pages_checked": checked, "observations": len(observations), "errors": errors}
