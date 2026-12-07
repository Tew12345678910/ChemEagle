"""Local OCR excerpts for scanned reaction pages."""

from collections import defaultdict
import csv
from decimal import Decimal
import fcntl
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import io
import json
import os
from pathlib import Path
import platform
import re
from shutil import which
import subprocess
from tempfile import TemporaryDirectory

from pdf_table_fields import is_table


_OUTCOME_LINE = re.compile(r"(?:\d{1,3}(?:\.\d+)?\s*%|\b(?:isolated|yield|afforded|obtained)\b)", re.I)
_PERCENTAGE = re.compile(r"(?<![\d.])(?:100|[0-9]{1,2})(?:\.\d+)?\s*%")
_DENSE_OUTCOME_COUNT = 100
_REACTION_SCOPE_ROLES = {"substrate_scope", "synthetic_application", "optimization", "screening"}
_MASS_YIELD = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|g)\s*,\s*[<>]?\s*\d+(?:\.\d+)?%")
_LABELED_YIELD = re.compile(r"\([a-z0-9]{1,5}\).{0,72}\byield\b.{0,24}\d+(?:\.\d+)?\s*%", re.I)
_SPECTRAL_AXIS = re.compile(r"\b(?:chemical shift|ppm)\b", re.I)
_AXIS_TICK = re.compile(r"(?<![\w.])-?\d{1,3}(?:[.,]\d{1,4})?(?![\w.])")
_KINETIC_ISOTOPE_RATIO = re.compile(
    r"\bk\s*_?\s*(?:h|ₕ)\s*[/⁄∕:]\s*k\s*_?\s*d\s*[:=<>≤≥≈∼~]\s*\d"
    r"|\bk\s*[/⁄∕]\s*k\s*=\s*\d+(?:[.,]\d+)?\s+h\s+d\b", re.I,
)
_OCR_ISOTOPE_RATIO = re.compile(
    r"\bk\s*_?\s*[hynu]\s*[/⁄∕:!|l]?\s*k\s*_?\s*[dpb]\s*[:=<>≤≥≈∼~–-]\s*\d", re.I,
)
_REACTION_TERMS = (
    r"\b(?:yield|conversion|optimization|entry|entries|afforded|prepared|procedure|substrate scope|reaction scope)\b"
    r"|\b\d+(?:[.,]\d+)?\s*(?:eq|equiv|equivalents?)\b"
    r"|\bk\s*(?:[_-]?\s*h)?\s*/\s*k\s*(?:[_-]?\s*d)?\s*=\s*\d"
    rf"|{_KINETIC_ISOTOPE_RATIO.pattern}"
)
_REACTION_WORDS = re.compile(_REACTION_TERMS, re.I)
_REACTION_TEXT = re.compile(rf"{_REACTION_TERMS}|\d\s*%", re.I)
_AXIS_NUMBER = re.compile(r"-?\d{1,3}(?:\.\d{1,3})?")
_STRIP_NUMBER = re.compile(r"[+−-]?\d{1,3}(?:[.,]\d{1,2})?")
_AXIS_STEPS = {Decimal(value) for value in ("0.1", "0.2", "0.25", "0.5", "1", "2", "5", "10", "20")}
_BROAD_AXIS_STEPS = {1, 2, 5, 10, 20, 25, 40, 50, 100}
_STRIP_STEPS = _AXIS_STEPS | _BROAD_AXIS_STEPS
_SI_FIGURE_CAPTION = re.compile(r"^fig(?:ure)?\.?\s*S\d+[a-z]?\b", re.I)
_OPTICAL_SPECTRUM = re.compile(r"\b(?:(?:optical )?absorption|UV[\s–-]*vis|fluorescence)\s+spectr(?:um|a)\b", re.I)


def has_printed_kinetic_isotope_ratio(figure):
    """Recognize a printed H/D rate comparison without interpreting its operand or value."""
    return any(_KINETIC_ISOTOPE_RATIO.search(figure.get(field) or "") for field in ("caption", "box_text"))


def _descending_spectrum_axis(words, width, height):
    ticks = []
    for word in words:
        if (_AXIS_NUMBER.fullmatch(word["text"]) and int(word["top"]) >= height * .78
                and float(word["conf"]) >= 65):
            ticks.append((int(word["left"]) + int(word["width"]) / 2, int(word["top"]), Decimal(word["text"])))
    ticks.sort()
    for start in range(len(ticks) - 9):
        x, y, value = ticks[start]
        x_next, _, next_value = ticks[start + 1]
        step, pitch = value - next_value, x_next - x
        if step not in _AXIS_STEPS or not width * .015 <= pitch <= width * .10:
            continue
        last = start
        for index in range(start + 1, len(ticks)):
            px, py, current = ticks[index]
            count = index - start
            if (abs(px - x - count * pitch) > pitch * .28 or abs(py - y) > max(5, height * .004)
                    or value - current != count * step):
                break
            last = index
        if last - start >= 9 and ticks[last][0] - x >= width * .42:
            return f"descending {value} to {ticks[last][2]} at {step} intervals"
    return None


def _broad_ppm_axis(words, width, height):
    tokens = [(int(word["left"]) + int(word["width"]) / 2, int(word["top"]),
               word["text"].strip("()[]"), float(word["conf"])) for word in words if word["text"]]
    for unit_x, unit_y, unit, confidence in tokens:
        if unit.casefold() != "ppm" or confidence < 45:
            continue
        ticks = sorted((x, int(text), conf) for x, y, text, conf in tokens
                       if conf >= 55 and re.fullmatch(r"-?\d{1,3}", text) and abs(y - unit_y) <= height * .075)
        for index in range(len(ticks) - 3):
            quartet = ticks[index:index + 4]
            x_start, start, _ = quartet[0]
            x_end, end, _ = quartet[-1]
            step = start - quartet[1][1]
            pitch = (x_end - x_start) / 3
            if (step not in _BROAD_AXIS_STEPS or x_end - x_start < width * .35
                    or not -250 <= end < start <= 350
                    or (confidence < 65 and sum(conf >= 80 for _, _, conf in quartet) < 3)
                    or not (x_start - width * .20 <= unit_x < x_start or x_end < unit_x <= x_end + width * .20)):
                continue
            if all(value == start - i * step and abs(x - x_start - i * pitch) <= pitch * .14
                   for i, (x, value, _) in enumerate(quartet)):
                return f"ppm axis descending {start} to {end} at {step} intervals"
    return None


class _SpectrumOCR:
    def __init__(self):
        self.complete = True

    def read(self, image, *options, timeout=20, payload=None):
        try:
            return subprocess.run(["tesseract", str(image), "stdout", *options],
                                  env={**os.environ, "OMP_THREAD_LIMIT": "1"}, input=payload,
                                  check=True, capture_output=True, text=payload is None, timeout=timeout).stdout
        except (OSError, subprocess.SubprocessError):
            self.complete = False
            return None


def _axis_strip_observation(image, *, reader=None):
    import numpy as np

    if image.width < 500 or image.height < 400:
        return None
    strip = image.crop((0, int(image.height * .73), image.width, image.height)).convert("L")
    overview = np.asarray(strip.resize((min(1024, strip.width), min(300, strip.height))))
    if not np.any((overview < 135).mean(axis=1) >= .45):
        return None
    with io.BytesIO() as png:
        strip.save(png, format="PNG")
        raw = (reader or _SpectrumOCR()).read("stdin", "--psm", "6", "tsv", timeout=12, payload=png.getvalue())
        if raw is None:
            return None
    words = list(csv.DictReader(raw.decode().splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))
    if _REACTION_TEXT.search(" ".join(word["text"] for word in words)):
        return None
    return _broad_ppm_axis(words, strip.width, strip.height)


def _rotated_spectrum_axis(image_path, *, axis_strip_only=False, reader=None):
    from PIL import Image

    reader = reader or _SpectrumOCR()
    try:
        with Image.open(image_path) as source:
            if source.height <= source.width:
                return None
            image = source.convert("RGB")
    except OSError:
        reader.complete = False
        return None
    strip_candidates = []
    for angle in (90, 270):
        rotated = image.rotate(angle, expand=True)
        with io.BytesIO() as png:
            rotated.save(png, format="PNG")
            raw = reader.read("stdin", "--psm", "11", "tsv", payload=png.getvalue())
            if raw is None:
                continue
        words = list(csv.DictReader(raw.decode().splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))
        text = " ".join(word["text"] for word in words)
        if (_REACTION_WORDS.search(text) or _OCR_ISOTOPE_RATIO.search(text)
                or any(float(word["conf"]) >= 85 and re.search(r"\d\s*%", word["text"]) for word in words)):
            continue
        if not axis_strip_only and not _REACTION_TEXT.search(text):
            if (axis := _SPECTRAL_AXIS.search(text)) and len(_AXIS_TICK.findall(text)) >= 5:
                return {"quote": f"{axis.group()} after {angle}° rotation", "rotation_degrees": angle}
            if axis := _descending_spectrum_axis(words, rotated.width, rotated.height):
                return {"quote": f"{axis} after {angle}° rotation", "rotation_degrees": angle}
        strip_candidates.append(angle)
    for angle in strip_candidates:
        if axis := _axis_strip_observation(image.rotate(angle, expand=True), reader=reader):
            return {"quote": f"{axis} after {angle}° rotation", "rotation_degrees": angle}
    return None


def _isolated_ppm_axis(words, width, height):
    tokens = [(float(word["left"]) + float(word["width"]) / 2,
               float(word["top"]) + float(word["height"]) / 2, word["text"], float(word["conf"]))
              for word in words if word["text"]]
    units = [(x, y) for x, y, text, conf in tokens if conf >= 40 and re.search(r"\bppm\b", text, re.I)]
    if not units:
        return None
    ticks = sorted((x, y, Decimal(text.replace("−", "-").replace(",", "."))) for x, y, text, conf in tokens
                   if conf >= 63 and _STRIP_NUMBER.fullmatch(text))
    for i, (x0, y0, value) in enumerate(ticks[:-5]):
        for x1, y1, next_value in ticks[i + 1:i + 3]:
            step, pitch = value - next_value, x1 - x0
            if step not in _STRIP_STEPS or not width * .016 <= pitch <= width * .29 or abs(y1 - y0) > height * .22:
                continue
            sequence = [(x0, 0)]
            for x, y, current in ticks[i + 1:]:
                index = (value - current) / step
                if (index == int(index) and index > sequence[-1][1] and abs(y - y0) <= height * .22
                        and abs(x - x0 - float(index) * pitch) <= pitch * .16):
                    sequence.append((x, int(index)))
            last_x, last_index = sequence[-1]
            if (len(sequence) >= 6 and last_x - x0 >= width * .37 and last_index + 1 - len(sequence) <= 2
                    and any(x0 - width * .19 <= x <= last_x + width * .19 and y >= y0 - height * .25
                            for x, y in units)):
                return f"ppm axis descending from {value} at {step} intervals ({len(sequence)} aligned labels)"
    return None


def _axis_baselines(image):
    import numpy as np

    if image.width < 550 or image.height < 350:
        return []
    overview = image.resize((min(1024, image.width), image.height))
    density = (np.asarray(overview) < 142).mean(axis=1)
    runs = []
    for y in np.flatnonzero(density >= .49):
        if not image.height * .66 <= y <= image.height * .985:
            continue
        if runs and y <= runs[-1][-1] + 3:
            runs[-1].append(y)
        else:
            runs.append([y])
    candidates = [int(max(run, key=lambda y: density[y])) for run in runs]
    return sorted(candidates, key=lambda y: density[y], reverse=True)[:3]


def _isolated_axis_observation(path, reader):
    from PIL import Image

    try:
        with Image.open(path) as original:
            image = original.convert("L")
    except OSError:
        reader.complete = False
        return None
    angles = (0, 90, 270) if image.height > image.width else (0,)
    for angle in angles:
        oriented = image.rotate(angle, expand=True) if angle else image
        for y in _axis_baselines(oriented):
            strip = oriented.crop((0, max(0, y - 4), oriented.width,
                                    min(oriented.height, y + max(41, round(oriented.width * .034)))))
            zoomed = strip.resize((2 * strip.width, 2 * strip.height), Image.Resampling.LANCZOS)
            with io.BytesIO() as png:
                zoomed.save(png, format="PNG")
                raw = reader.read("stdin", "--psm", "6", "tsv", timeout=12, payload=png.getvalue())
            if raw is None:
                continue
            words = list(csv.DictReader(raw.decode().splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))
            if quote := _isolated_ppm_axis(words, zoomed.width, zoomed.height):
                return {"quote": quote, **({"rotation_degrees": angle} if angle else {})}
    return None


def _credible_ocr_percentage(path, reader):
    raw = reader.read(path, "--psm", "11", "tsv")
    if raw is None:
        return True
    rows = csv.DictReader(raw.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE)
    pending = None
    for row in rows:
        word = row["text"]
        if not word or float(row["conf"]) < 85:
            pending = None
            continue
        line = (row["block_num"], row["par_num"], row["line_num"])
        if _PERCENTAGE.fullmatch(word) or (word == "%" and pending == line):
            return True
        pending = line if _AXIS_NUMBER.fullmatch(word) else None
    return False


def spectrum_axis_from_crop(figure):
    """Return the text of a recognized SI spectrum axis."""
    observation = spectrum_axis_observation(figure)
    return observation["quote"] if observation else None


def optical_spectrum_caption(figure):
    """Read an optical plot caption included in the crop's PDF text."""
    if (not figure.get("doc", "").startswith("si") or figure.get("caption")
            or figure.get("detector_label") != "figure" or figure.get("kind") == "Scheme" or is_table(figure)):
        return None
    text = " ".join((figure.get("box_text") or "").split())
    if _SI_FIGURE_CAPTION.match(text) and _OPTICAL_SPECTRUM.search(text[:220]) and not _REACTION_TEXT.search(text):
        return text[:220]
    return None


def _spectrum_axis_eligible(figure):
    if (not figure["doc"].startswith("si") or figure.get("detector_label") == "raster_page"
            or figure.get("kind") == "Scheme" or is_table(figure)):
        return False
    source_text = " ".join((figure.get("caption") or "", figure.get("box_text") or ""))
    return not _REACTION_TEXT.search(source_text)


def _read_spectrum_axis(figure, reader):
    image = figure["image"]
    text = reader.read(image, "--psm", "11")
    if text is None:
        return None
    match = _SPECTRAL_AXIS.search(text)
    if _REACTION_WORDS.search(text) or _OCR_ISOTOPE_RATIO.search(text):
        return None
    has_percent = bool(_REACTION_TEXT.search(text))
    if not has_percent and match and len(_AXIS_TICK.findall(text)) >= 5:
        return {"quote": match.group()}
    if observation := _isolated_axis_observation(image, reader):
        return None if has_percent and _credible_ocr_percentage(image, reader) else observation
    return _rotated_spectrum_axis(image, axis_strip_only=has_percent, reader=reader)


def spectrum_axis_observation(figure):
    """Read a spectral axis and record the orientation used for drawing review."""
    return _read_spectrum_axis(figure, _SpectrumOCR()) if _spectrum_axis_eligible(figure) else None


def spectrum_checkpoint_scope():
    """Fingerprint the rules, image dependencies and English OCR model once per batch."""
    from pdf_targeted import _file_sha256

    binary = which("tesseract")
    if binary is None:
        return None
    try:
        details = subprocess.check_output([binary, "--version"], text=True, timeout=5)
        languages = subprocess.check_output([binary, "--list-langs"], text=True, timeout=5)
        model_dir = re.search(r'List of available languages in "([^"]+)"', languages)
        if not model_dir or "eng" not in languages.splitlines():
            return None
        return {"code": _file_sha256(Path(__file__)), "platform": platform.platform(), "ocr": details,
                "binary": _file_sha256(Path(binary).resolve()),
                "model": _file_sha256(Path(model_dir[1]) / "eng.traineddata"),
                "image_packages": {name: version(name) for name in ("Pillow", "numpy")}}
    except (OSError, subprocess.SubprocessError, PackageNotFoundError):
        return None


def _valid_spectrum_observation(value):
    return value is None or (isinstance(value, dict) and set(value) <= {"quote", "rotation_degrees"}
                             and isinstance(value.get("quote"), str) and bool(value["quote"].strip())
                             and value.get("rotation_degrees") in (None, 90, 270))


def _spectrum_digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def cached_spectrum_observation(figure, directory, scope):
    """Checkpoint complete image observations, including successful negative reads."""
    from pdf_targeted import _file_sha256, _write_cache

    if not _spectrum_axis_eligible(figure):
        return None, "ineligible"
    reader = _SpectrumOCR()
    if not scope or directory is None:
        return _read_spectrum_axis(figure, reader), "uncached"
    image = Path(figure["image"])
    try:
        directory = Path(directory) / "spectrum-ocr"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        image_digest = _file_sha256(image)
        key = _spectrum_digest([image_digest, scope])
        lock = (directory / f"{key}.lock").open("a")
    except OSError:
        return _read_spectrum_axis(figure, reader), "uncached"
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
        except OSError:
            return _read_spectrum_axis(figure, reader), "uncached"
        path = directory / f"{key}.json"
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            observation = entry["observation"]
            if (entry["key"] == key and _valid_spectrum_observation(observation)
                    and entry["digest"] == _spectrum_digest(observation)):
                return observation, "hit"
        except (OSError, ValueError, KeyError, TypeError):
            pass
        observation = _read_spectrum_axis(figure, reader)
        try:
            if reader.complete and _file_sha256(image) == image_digest:
                saved = {"key": key, "observation": observation, "digest": _spectrum_digest(observation)}
                if _write_cache(path, saved):
                    return observation, "miss"
        except OSError:
            pass
        return observation, "uncached"


def dense_figure_percentage_count(figure):
    """Flag unusually dense article crops using percentages only as a budget signal."""
    if figure.get("doc") != "main" or figure.get("detector_label") == "raster_page":
        return 0
    role = figure.get("role") or {}
    if not is_table(figure) and not (role.get("verified") and role.get("role") in _REACTION_SCOPE_ROLES):
        return 0
    count = len(_PERCENTAGE.findall(figure.get("box_text") or ""))
    if count < _DENSE_OUTCOME_COUNT:
        try:
            text = subprocess.run(
                ["tesseract", str(figure["image"]), "stdout", "--psm", "11"],
                env={**os.environ, "OMP_THREAD_LIMIT": "1"}, check=True, capture_output=True, text=True, timeout=15,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return 0
        count = len(_PERCENTAGE.findall(text))
    return count if count >= _DENSE_OUTCOME_COUNT else 0


def read_raster_ocr(image):
    """Produce text and word boxes from the same page recognition pass."""
    try:
        with TemporaryDirectory(prefix="chemeagle-ocr-") as directory:
            output = Path(directory) / "page"
            subprocess.run(
                ["tesseract", str(image), str(output), "--psm", "3", "txt", "tsv"],
                check=True, capture_output=True, timeout=20,
            )
            return output.with_suffix(".txt").read_text(), output.with_suffix(".tsv").read_text()
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return None, None


def yield_excerpts(image, *, max_chars=3200, ocr_text=None):
    """Find source neighborhoods without treating OCR output as a verified measurement."""
    if ocr_text is None:
        try:
            ocr_text = subprocess.run(
                ["tesseract", str(image), "stdout", "--psm", "3"],
                check=True, capture_output=True, text=True, timeout=20,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return ""
    lines = [" ".join(line.split()) for line in ocr_text.splitlines() if line.strip()]
    anchors = {index for index,line in enumerate(lines) if _OUTCOME_LINE.search(line)}
    selected = set()
    for index in anchors:
        excerpt = lines[max(0, index - 5):index + 2]
        if re.search(r"\b(?:mg|mmol|afforded|obtained|product|yield|gave)\b", " ".join(excerpt), re.I):
            selected.update(range(max(0, index - 5), min(len(lines), index + 2)))
    output = []
    size = 0
    for index in sorted(selected):
        line = lines[index]
        if size + len(line) + 1 > max_chars:
            break
        output.append(line)
        size += len(line) + 1
    return "\n".join(output)


def procedure_regions(image_path, *, width, height, ocr_tsv=None):
    """Find original-resolution bands around mass-and-percentage statements."""
    if ocr_tsv is None:
        try:
            ocr_tsv = subprocess.run(["tesseract", str(image_path), "stdout", "--psm", "3", "tsv"],
                                     check=True, capture_output=True, text=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            return []
    rows = defaultdict(list)
    for word in csv.DictReader(io.StringIO(ocr_tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        if word.get("text", "").strip() and word.get("level") == "5":
            rows[tuple(word[field] for field in ("block_num", "par_num", "line_num"))].append(word)
    lines = sorted((min(int(word["top"]) for word in row),
                    max(int(word["top"]) + int(word["height"]) for word in row),
                    " ".join(word["text"] for word in row)) for row in rows.values())
    bands = []
    for i, (top, bottom, text) in enumerate(lines):
        if _LABELED_YIELD.search(text):
            start = max(0, top - 12)
            end = min(height, bottom + 12)
        elif _MASS_YIELD.search(text):
            start = max(0, lines[max(0, i - 5)][0] - 12)
            end = min(height, lines[min(len(lines) - 1, i + 2)][1] + 12)
        else:
            continue
        if bands and start <= bands[-1][1]:
            bands[-1] = bands[-1][0], max(end, bands[-1][1])
        else:
            bands.append((start, end))
    # Preserve the full page when the candidate view cannot cover every detected band.
    return [(0, start, width, end) for start, end in bands] if len(bands) <= 8 else []


def write_region_view(image_path, output, scale, *, ocr_tsv=None):
    """Write a smaller overview and native-size bands when the combined view is smaller."""
    from PIL import Image

    with Image.open(image_path) as image:
        regions = procedure_regions(image_path, width=image.width, height=image.height, ocr_tsv=ocr_tsv)
        if not regions:
            return False
        overview = image.resize(tuple(max(1, round(side * scale / 100)) for side in image.size),
                               Image.Resampling.LANCZOS)
        parts = [overview, *(image.crop(box) for box in regions)]
        bounds = max(part.width for part in parts), sum(part.height + 16 for part in parts)
        if bounds[0] * bounds[1] >= image.width * image.height:
            return False
        view = Image.new("RGB", bounds, "white")
        offset = 0
        for part in parts:
            view.paste(part, (0, offset))
            offset += part.height + 16
        view.save(output)
    return True
