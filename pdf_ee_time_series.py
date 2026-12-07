"""Read temperature-grouped enantiomeric-excess observations from ruled SI tables."""

from collections import Counter
from decimal import Decimal
import re


_CAPTION = re.compile(r"Table\s+S\d+\s*[.:].*\bracemi[sz]ation summary\b", re.I)
_HEADER = ("temperature", "timepointhrs", "ee")
_TEMPERATURE = re.compile(r"(\d{2,3})(?:\.\d+)?\s*K", re.I)
_NUMBER = re.compile(r"[+−-]?\d+(?:\.\d+)?")
_MATRIX_TEMPERATURE = re.compile(r"(?P<temperature>\d{2,3}(?:\.\d+)?\s*K)\s*(?P<marker>[#¶†‡*§]?)", re.I)
_MATRIX_STATISTIC = re.compile(r"%\s*ee\s+mean\s*\(n\s*=\s*(\d+)\)", re.I)
_MATRIX_FOOTNOTE = re.compile(r"([#¶†‡*§])\s*(\S.*)")


def _header(values):
    return tuple(re.sub(r"[^a-z]", "", (value or "").lower()) for value in values)


def _columns(page, figure):
    crop = page.crop(figure["bbox"])
    candidates = [table.rows[0].cells for table in crop.find_tables() if _header(table.extract()[0]) == _HEADER]
    if len(candidates) != 1 or any(cell is None for cell in candidates[0]):
        return None
    first, time, ee = candidates[0]
    return first[0], time[0], ee[0], ee[2]


def _region_bands(page, figure, columns, *, start_at_first_rule=False):
    left, time, ee, right = columns
    _, top, _, bottom = figure["bbox"]
    rules = sorted({edge["top"] for edge in page.horizontal_edges
                    if abs(edge["x0"] - left) <= 5 and abs(edge["x1"] - right) <= 12
                    and top < edge["top"] < bottom + 3})
    if not rules:
        return []
    if start_at_first_rule:
        top = rules.pop(0)
    words = page.crop((left - 4, top, min(right + 12, page.width), min(bottom + 3, page.height))).extract_words(
        x_tolerance=2, y_tolerance=2
    )
    # A page-spanning merged temperature cell can leave the first band without a top rule.
    bands = []
    for start, end in zip([top, *rules[:-1]], rules, strict=True):
        if end - start < 8:
            continue
        within = [word for word in words if start <= word["top"] < end]
        if not within:
            continue
        by_column = [
            [word for word in within if lo <= (word["x0"] + word["x1"]) / 2 < hi]
            for lo, hi in ((left - 4, time), (time, ee), (ee, right + 12))
        ]
        if _header([" ".join(word["text"] for word in column) for column in by_column]) == _HEADER:
            bands.append((end, None, []))
            continue
        temperature, times, results = by_column
        if len(temperature) > 1 or len(times) < 3 or len(times) != len(results):
            return None
        if temperature and not _TEMPERATURE.fullmatch(temperature[0]["text"]):
            return None
        measurements = []
        for elapsed, excess in zip(times, results, strict=True):
            if (abs(elapsed["top"] - excess["top"]) > 2.5
                    or not all(_NUMBER.fullmatch(word["text"]) for word in (elapsed, excess))
                    or Decimal(elapsed["text"].replace("−", "-")) < 0
                    or abs(Decimal(excess["text"].replace("−", "-"))) > 100):
                return None
            measurements.append({
                "time_hours": elapsed["text"], "ee_percent": excess["text"],
                "page": figure["page"], "figure_id": figure["figure_id"],
                "bbox": [elapsed["x0"], min(elapsed["top"], excess["top"]),
                         excess["x1"], max(elapsed["bottom"], excess["bottom"])],
            })
        bands.append((end, temperature[0] if temperature else None, measurements))
    return bands


def read_ee_time_series(pdf, tables, anchor):
    """Read one captioned time series and consecutive physical parts with the same columns."""
    page_number = anchor["page"]
    columns = _columns(pdf.pages[page_number - 1], anchor)
    if columns is None:
        return None
    groups = []
    previous_end = 0
    previous_page = None
    header_seen = False
    header_pending = False
    end_of_series = False
    for number in range(page_number, len(pdf.pages) + 1):
        if number not in tables:
            break
        page = pdf.pages[number - 1]
        regions = sorted(tables[number], key=lambda figure: figure["bbox"][1])
        if number == page_number:
            regions = regions[regions.index(anchor):]
        page_matched = False
        for figure in regions:
            if (figure is not anchor and figure.get("caption")) or figure["bbox"][0] > columns[0] + 4:
                end_of_series = True
                break
            bands = _region_bands(page, figure, columns, start_at_first_rule=figure is anchor)
            if bands is None:
                return None
            if not bands:
                end_of_series = True
                break
            if figure is anchor and bands[0][2]:
                return None
            for end, temperature, measurements in bands:
                if not measurements:
                    header_seen = True
                    header_pending = True
                    continue
                if temperature and header_seen:
                    # The same header can govern several printed, separately ruled temperature blocks.
                    groups.append({
                        "temperature": temperature["text"], "temperature_page": number,
                        "temperature_figure_id": figure["figure_id"],
                        "temperature_bbox": [temperature[key] for key in ("x0", "top", "x1", "bottom")],
                        "rows": [],
                    })
                elif (temperature or header_pending or not groups or previous_page != number - 1
                      or previous_end < .84 * pdf.pages[number - 2].height):
                    return None
                rows = groups[-1]["rows"]
                times = [Decimal(row["time_hours"].replace("−", "-")) for row in [*rows, *measurements]]
                if any(a >= b for a, b in zip(times, times[1:])):
                    return None
                rows.extend(measurements)
                header_pending = False
                page_matched = True
                previous_page, previous_end = number, end
        if end_of_series or not page_matched:
            break
    if not groups:
        return None
    return {"caption": anchor["caption"], "header_page": page_number, "time_unit": "h", "groups": groups}


def read_ee_temperature_matrix(page, figure):
    """Read day-by-temperature ee matrices with a printed mean and separate marker columns."""
    crop = page.crop(figure["bbox"])
    candidates = []
    for table in crop.find_tables():
        data = table.extract()
        if len(data) < 5 or len(data[0]) < 3:
            continue
        duration, statistic, *empty = data[0]
        if (_header([duration]) == ("timeheateddays",) and not any(cell is not None for cell in empty)
                and (mean := _MATRIX_STATISTIC.fullmatch(statistic or "")) and int(mean[1]) > 0):
            candidates.append((table, data, mean))
    if len(candidates) != 1:
        return None
    table, data, mean = candidates[0]
    _, header, *values = data
    labels = [_MATRIX_TEMPERATURE.fullmatch(cell or "") for cell in header[1:]]
    if header[0] is not None or not all(labels):
        return None
    temperatures = [Decimal(label["temperature"][:-1].strip()) for label in labels]
    markers = [label["marker"] for label in labels]
    if len(set(zip(temperatures, markers, strict=True))) != len(labels):
        return None
    counts = Counter(temperatures)
    if any(counts[temperature] > 1 and not marker for temperature, marker in zip(temperatures, markers, strict=True)):
        return None
    if any(len(row) != len(header) or any(value is None for value in row) for row in values):
        return None
    times = [row[0] for row in values]
    if (not all(re.fullmatch(r"\d+(?:\.\d+)?", time) for time in times)
            or any(Decimal(a) >= Decimal(b) for a, b in zip(times, times[1:]))):
        return None
    required_notes = set(markers) - {""}
    notes = {}
    for line in crop.extract_text_lines():
        if line["top"] >= table.bbox[3] and (note := _MATRIX_FOOTNOTE.fullmatch(line["text"])):
            if note[1] in notes:
                return None
            notes[note[1]] = {"marker": note[1], "quote": line["text"], "page": figure["page"],
                              "bbox": [line[key] for key in ("x0", "top", "x1", "bottom")]}
    if not required_notes.issubset(notes):
        return None
    groups = []
    for index, (text, label) in enumerate(zip(header[1:], labels, strict=True), start=1):
        marker = label["marker"]
        rows = []
        for cells, (time, *excesses) in zip(table.rows[2:], values, strict=True):
            excess = excesses[index - 1]
            if excess != "N/A" and (not _NUMBER.fullmatch(excess) or abs(Decimal(excess.replace("−", "-"))) > 100):
                return None
            time_bbox, value_bbox = cells.cells[0], cells.cells[index]
            if time_bbox is None or value_bbox is None:
                return None
            rows.append({"time_days": time, "ee_percent": None if excess == "N/A" else excess,
                         "printed_ee": excess, "time_bbox": list(time_bbox), "ee_bbox": list(value_bbox),
                         "page": figure["page"], "figure_id": figure["figure_id"]})
        temperature_bbox = table.rows[1].cells[index]
        if temperature_bbox is None:
            return None
        group = {"temperature": label["temperature"], "temperature_label": text,
                 "temperature_page": figure["page"], "temperature_figure_id": figure["figure_id"],
                 "temperature_bbox": list(temperature_bbox), "rows": rows}
        if marker:
            group["footnote"] = notes[marker]
        groups.append(group)
    return {"caption": figure["caption"], "header_page": figure["page"], "time_unit": "d",
            "aggregation": {"statistic": "mean", "replicates": int(mean[1]), "printed": mean[0]}, "groups": groups}


def _fully_read_crops(pdf, tables, anchor, series):
    """Keep crops with only the source text accounted for by the native observations."""
    expected = {anchor["figure_id"]: Counter(series["caption"].split())}
    rows_by_crop = set()
    matrix = series["time_unit"] == "d"
    if matrix:
        expected[anchor["figure_id"]].update(("time", "heated,", "days", *series["aggregation"]["printed"].split()))
        expected[anchor["figure_id"]].update(row["time_days"] for row in series["groups"][0]["rows"])
    for group in series["groups"]:
        header = expected.setdefault(group["temperature_figure_id"], Counter())
        header.update((group.get("temperature_label") or group["temperature"]).split())
        if note := group.get("footnote"):
            header.update(note["quote"].split())
        for row in group["rows"]:
            crop_id = row["figure_id"]
            rows_by_crop.add(crop_id)
            words = expected.setdefault(crop_id, Counter())
            words.update([row["printed_ee"]] if matrix else [row["time_hours"], row["ee_percent"]])

    covered = []
    header = Counter("Temperature Time point, hrs % ee".split())
    for figures in tables.values():
        for figure in figures:
            crop_id = figure["figure_id"]
            if crop_id not in rows_by_crop:
                continue
            crop = pdf.pages[figure["page"] - 1].crop(figure["bbox"])
            if (crop.images or crop.curves or crop.rects
                    or any(line["width"] > 1 and line["height"] > 1 for line in crop.lines)):
                continue
            words = Counter(word["text"] for word in crop.extract_words(x_tolerance=2, y_tolerance=2))
            required = expected[crop_id]
            if required - words:
                continue
            remainder = words - required
            repetitions = remainder["Temperature"]
            header_words = Counter(word for _ in range(repetitions) for word in header.elements())
            if not remainder or (not matrix and remainder == header_words):
                covered.append(crop_id)
    return covered


def attach_ee_time_series(pdf, tables):
    for figures in tables.values():
        for figure in figures:
            if not _CAPTION.match(figure.get("caption") or ""):
                continue
            page = pdf.pages[figure["page"] - 1]
            series = read_ee_time_series(pdf, tables, figure) or read_ee_temperature_matrix(page, figure)
            if series:
                series["fully_read_crops"] = _fully_read_crops(pdf, tables, figure, series)
                figure["native_ee_time_series"] = series
