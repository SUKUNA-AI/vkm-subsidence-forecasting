"""Профили и точечные карты по готовым таблицам расчёта."""

import csv
import math
from pathlib import Path
from xml.etree import ElementTree as ET


# Название, цвет, штрих. Общая и пространственная поправки не являются прогнозами.
_METHODS = {
    "mechanical": ("Механика", "#8764a8", "3 5"),
    "baseline": ("Базовый расчёт", "#177867", "12 4"),
    "rate": ("По скорости", "#b55413", "8 4 2 4"),
    "forecast": ("Прогноз", "#155db2", "none"),
}
_INK = "#18364b"
_LEFT, _TOP, _BOTTOM = 135, 125, 515


def _element(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def _label(svg, x, y, text, size=16, anchor="middle", color=_INK, **attrs):
    el = _element(svg, "text", x=x, y=y, font_size=size, text_anchor=anchor, fill=color, **attrs)
    el.text = text


def _number(value):
    return str(value).removesuffix(".0").replace(".", ",")


def _canvas(title, years):
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1120", height="620",
                     viewBox="0 0 1120 620", attrib={"font-family": "Arial, sans-serif"})
    unit = "года"
    if years.is_integer():
        n = int(years)
        unit = "лет" if 11 <= n % 100 <= 14 else {1: "год", 2: "года", 3: "года", 4: "года"}.get(n % 10, "лет")
    heading = f"{title}  ·  Через {_number(years)} {unit}"
    _element(svg, "title").text = heading
    _element(svg, "rect", width=1120, height=620, fill="white")
    _label(svg, 36, 44, heading, 26, "start", font_weight="bold")
    return svg


def _min_span(values):
    # Не растягиваем на всю ось шум округления. Для больших координат
    # ограничиваем также число значащих цифр в подписях делений.
    return max(0.001, max(map(abs, values)) * 1e-8)


def _bounds(values, padding=0.07):
    lo, hi = min(values), max(values)
    margin = max((hi - lo) * padding, (_min_span(values) - (hi - lo)) / 2)
    return lo - margin, hi + margin


def _ticks(lo, hi, count):
    """Шаг 1, 2 или 5, умноженный на степень десяти."""
    step = (hi - lo) / count
    power = math.floor(math.log10(step))
    unit = 10.0 ** power
    step = next(m * unit for m in (1, 2, 5, 10) if m * unit >= step)
    for i in range(math.ceil(lo / step), math.floor(hi / step) + 1):
        value = i * step
        yield value, _number(round(value, max(0, -power)))


def _axes(svg, xlim, ylim, xlabel, ylabel, right):
    x0, x1 = xlim
    y0, y1 = ylim

    def x(v):
        return round(_LEFT + (v - x0) * (right - _LEFT) / (x1 - x0), 3)

    def y(v):
        return round(_BOTTOM - (v - y0) * (_BOTTOM - _TOP) / (y1 - y0), 3)

    _element(svg, "rect", x=_LEFT, y=_TOP, width=right - _LEFT, height=_BOTTOM - _TOP,
             fill="#f7fafc", stroke="#adc2ce")
    for value, label in _ticks(x0, x1, 7):
        _element(svg, "line", x1=x(value), x2=x(value), y1=_TOP, y2=_BOTTOM, stroke="#d8e4ed")
        _label(svg, x(value), _BOTTOM + 26, label)
    for value, label in _ticks(y0, y1, 6):
        _element(svg, "line", x1=_LEFT, x2=right, y1=y(value), y2=y(value),
                 stroke="#d8e4ed" if value else "#718ca0")
        _label(svg, _LEFT - 12, y(value) + 5, label, anchor="end")
    _label(svg, (_LEFT + right) / 2, 579, xlabel, 18)
    center = (_TOP + _BOTTOM) / 2
    _label(svg, 26, center, ylabel, 18, transform=f"rotate(-90 26 {center})")
    return x, y


def _profile(rows, series, title, quantity):
    svg = _canvas(title, rows[0]["years"])
    xlim = _bounds([r["distance_m"] for r in rows], 0.03)
    values = [r[key] for r in rows for key in series]
    if "forecast_error_mm" in series:
        values.append(0)
    x, y = _axes(svg, xlim, _bounds(values), "Расстояние вдоль линии, м", quantity, 1080)
    for index, (key, (name, color, dash)) in enumerate(series.items()):
        left = 62 + index * 213
        style = dict(stroke=color, stroke_width=2.5, stroke_dasharray=dash, fill="none")
        _element(svg, "line", x1=left, x2=left + 35, y1=85, y2=85, **style)
        _label(svg, left + 44, 91, name, 16, "start", color)
        points = [(x(r["distance_m"]), y(r[key])) for r in rows]
        _element(svg, "polyline", points=" ".join(f"{a},{b}" for a, b in points), **style)
        for row, (a, b) in zip(rows, points):
            dot = _element(svg, "circle", cx=a, cy=b, r=4, fill=color, stroke="white")
            _element(dot, "title").text = (
                f'{row["marker"]} · {_number(row["distance_m"])} м · {name} {_number(row[key])} мм'
            )
    return svg


def _color(ratio):
    neutral = (243, 244, 241)
    end = (22, 89, 169) if ratio < 0 else (192, 59, 12)
    return "#" + "".join(f"{round(a + abs(ratio) * (b - a)):02x}" for a, b in zip(neutral, end))


def _map(rows, key, title, limit):
    svg = _canvas(title, rows[0]["years"])
    _label(svg, 36, 86, "Показаны только реперы. Масштаб по обеим осям одинаковый.", anchor="start")
    right = 915
    xs, ys = [r["x_m"] for r in rows], [r["y_m"] for r in rows]
    scale = 1.12 * max(max(max(xs) - min(xs), _min_span(xs)) / (right - _LEFT),
                       max(max(ys) - min(ys), _min_span(ys)) / (_BOTTOM - _TOP))

    def extent(coords, pixels):
        mid = (max(coords) + min(coords)) / 2
        return mid - pixels * scale / 2, mid + pixels * scale / 2

    x, y = _axes(svg, extent(xs, right - _LEFT), extent(ys, _BOTTOM - _TOP), "X, м", "Y, м", right)
    _label(svg, 1000, 130, "мм", 18)
    for i, ratio in enumerate((1, 0.75, 0.5, 0.25, 0, -0.25, -0.5, -0.75, -1)):
        cy = 165 + i * 40
        if limit or not ratio:
            _element(svg, "rect", x=957, y=cy - 9, width=18, height=18, fill=_color(ratio), stroke=_INK)
            _label(svg, 985, cy + 5, f"{ratio * limit:.4g}".replace(".", ","), anchor="start")
    # Подписи выводим только на разреженном плане. Подсказка есть у каждой точки.
    labels = []
    for row in rows:
        a, b = x(row["x_m"]), y(row["y_m"])
        width = 10 * len(row["marker"])
        if len(rows) <= 35 and width <= 120:
            left = a + 12 if a + 12 + width < right else a - 12 - width
            if all(left > end or left + width < start or abs(b - cy) > 20 for start, end, cy in labels):
                if not any(left - 9 < x(r["x_m"]) < left + width + 9 and abs(b - y(r["y_m"])) < 18 for r in rows):
                    labels.append((left, left + width, b))
                    _label(svg, left, b + 5, row["marker"], 14, "start")
        dot = _element(svg, "circle", cx=a, cy=b, r=7, stroke=_INK,
                       fill=_color(row[key] / limit if limit else 0))
        _element(dot, "title").text = (
            f'{row["marker"]} · X {_number(row["x_m"])} м · Y {_number(row["y_m"])} м'
            f' · {_number(row[key])} мм'
        )
    return svg


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = set(reader.fieldnames or [])
        if len(fields) != len(reader.fieldnames or []):
            raise ValueError("Повтор заголовков в CSV")
        if not {"marker", "distance_m", "years"} <= fields or not fields & {"forecast_mm", "forecast_error_mm"}:
            raise ValueError("Ожидается таблица forecast.csv или errors.csv")
        if ("x_m" in fields) != ("y_m" in fields):
            raise ValueError("Нужны обе координаты x_m и y_m")
        numeric = {"distance_m", "years", "x_m", "y_m", "observed_mm", "common_mm", "spatial_mm"}
        numeric.update(name + suffix for name in _METHODS for suffix in ("_mm", "_error_mm"))
        groups = {}
        for record in reader:
            if None in record or None in record.values() or not record["marker"].strip():
                raise ValueError(f"Неполная или неверная строка CSV {reader.line_num}")
            if any(ord(c) < 32 or c in "\ufffe\uffff" for c in record["marker"]):
                raise ValueError(f"Строка {reader.line_num}, недопустимый символ в имени репера")
            row = {"marker": record["marker"]}
            for key in fields & numeric:
                try:
                    value = float(record[key])
                except ValueError:
                    raise ValueError(f"Строка {reader.line_num}, нет числа в {key}") from None
                if not math.isfinite(value) or (key == "years" and value <= 0):
                    raise ValueError(f"Строка {reader.line_num}, неверное значение в {key}")
                row[key] = value
            groups.setdefault(row["years"], []).append(row)
    if not groups:
        raise ValueError("В таблице нет реперов")
    geometry = None
    for years, rows in groups.items():
        rows.sort(key=lambda r: r["distance_m"])
        for key in ("marker", "distance_m"):
            if len({r[key] for r in rows}) != len(rows):
                raise ValueError(f"Повтор {key} на одном сроке")
        if "x_m" in fields and len({(r["x_m"], r["y_m"]) for r in rows}) != len(rows):
            raise ValueError("У разных реперов совпадают обе координаты на плане")
        current = {r["marker"]: (r["distance_m"], r.get("x_m"), r.get("y_m")) for r in rows}
        if geometry is not None and current != geometry:
            raise ValueError(f"На сроке {_number(years)} изменился состав или положение реперов")
        geometry = current
    return fields, groups


def plot(input_path: Path, output: Path) -> list[Path]:
    """Построить SVG по одной линии и вернуть пути в порядке возрастания срока."""
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Для графиков нужна новая или пустая папка")
    fields, groups = _read(input_path)
    output.mkdir(parents=True, exist_ok=True)
    files = []

    def save(name, svg):
        path = output / name
        with path.open("xb") as stream:
            ET.ElementTree(svg).write(stream, encoding="utf-8", xml_declaration=True)
        files.append(path)

    limits = {
        key: max(abs(r[key]) for group in groups.values() for r in group)
        for key in ("forecast_mm", "forecast_error_mm") if key in fields and "x_m" in fields
    }
    for years, rows in sorted(groups.items()):
        suffix = "_" + str(years).removesuffix(".0") + "y.svg"
        for col, stem, title, quantity, map_stem in (
            ("_mm", "profile", "Приращение оседания", "Приращение, мм", "map"),
            ("_error_mm", "errors", "Ошибка расчёта", "Расчёт минус наблюдение, мм", "errors_map"),
        ):
            key = "forecast" + col
            if key not in fields:
                continue
            series = {m + col: style for m, style in _METHODS.items() if m + col in fields}
            if col == "_mm" and "observed_mm" in fields:
                series["observed_mm"] = ("Наблюдение", "#162a3d", "5 4")
            save(stem + suffix, _profile(rows, series, title, quantity))
            if key in limits:
                heading = "Прогноз приращения оседания" if col == "_mm" else "Ошибка (прогноз минус наблюдение)"
                save(map_stem + suffix, _map(rows, key, heading, limits[key]))
        if {"common_mm", "spatial_mm"} <= fields:
            parts = {
                "common_mm": ("Общая", "#155db2", "7 4"),
                "spatial_mm": ("Пространственная", "#177867", "none"),
            }
            save("corrections" + suffix, _profile(rows, parts, "Поправки к базовому расчёту", "Поправка, мм"))
    return files
