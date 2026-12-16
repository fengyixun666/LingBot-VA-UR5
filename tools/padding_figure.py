"""Regenerate the paired first-chunk comparison using the two padding tables."""

import csv
from math import isclose, isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

from .figure import table

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "assets" / "padding.svg"
CURVE = ROOT / "data" / "padding_curve.csv"
INK, MUTED, GRID = "#f5faf4", "#acc6c5", "#446062"
ORANGE, MINT, BACK = "#ffca6f", "#85e4c5", "#102c30"
FONT = "Arial, Liberation Sans, sans-serif"


def read_curve(path: Path = CURVE) -> list[tuple[float, float]]:
    """The fixed horizontal domain is the 12 scored targets in chunk one."""
    with path.open(encoding="ascii", newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, []) != ["target", "mean_a_mm", "mean_b_mm"]:
            raise ValueError("unexpected padding curve columns")
        rows = []
        for i, row in enumerate(reader, 1):
            if len(row) != 3 or row[0] != str(i):
                raise ValueError(f"expected target {i} and two paired means")
            a, b = map(float, row[1:])
            if not all(isfinite(x) and 0 <= x <= 40 for x in (a, b)):
                raise ValueError("error outside the plotted 0 to 40 mm range")
            rows.append((a, b))
    if len(rows) != 12:
        raise ValueError("expected 12 scored targets")
    return rows


def cohort(first: tuple[float, float]) -> tuple[int, int]:
    """Verify the endpoint against independently rounded per-scene summaries."""
    scenes = table("padding.csv")
    if [int(s["scene"]) for s in scenes] != list(range(1, 6)):
        raise ValueError("expected five validation scenes")
    if any(int(s["pairs"]) != 5 for s in scenes):
        raise ValueError("expected five paired seeds per scene")
    for value, key in zip(first, ("first_a_mm", "first_b_mm")):
        mean = sum(float(s[key]) for s in scenes) / len(scenes)
        if not isclose(value, mean, abs_tol=1e-5):
            raise ValueError(f"first point disagrees with {key}")
    return len(scenes), int(scenes[0]["pairs"])


def node(parent, tag, **properties):
    attrs = {k.replace("_", "-"): str(v) for k, v in properties.items()}
    return ET.SubElement(parent, tag, attrs)


def label(parent, x, y, text, size=18, color=INK, bold=False, anchor="start"):
    node(
        parent,
        "text",
        x=x,
        y=y,
        fill=color,
        font_size=size,
        font_weight=700 if bold else 400,
        text_anchor=anchor,
    ).text = str(text)


def line(parent, x1, y1, x2, y2, color=GRID, width=1):
    node(parent, "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width)


def diagram(svg):
    label(svg, 42, 154, "First action block", 23, bold=True)
    label(svg, 42, 193, "4 conditions", 17, MUTED, True)
    label(svg, 164, 193, "12 scored targets", 17, MUTED, True)
    # C marks conditions in both arms. Target numbers match the chart.
    for kind, start, n in (("conditions", 42, 4), ("targets", 164, 12)):
        group = node(svg, "g", id=kind)
        for i in range(n):
            x = start + i * 27
            is_condition = kind == "conditions"
            node(
                group,
                "rect",
                x=x,
                y=205,
                width=24,
                height=35,
                rx=4,
                fill=MUTED if is_condition else "#2a5053",
            )
            label(
                group,
                x + 12,
                229,
                "C" if is_condition else i + 1,
                17,
                BACK if is_condition else INK,
                True,
                "middle",
            )
    label(svg, 42, 274, "The model can attend to all four conditions.", 18)
    label(svg, 42, 301, "Only targets 1–12 enter the error curve.", 18)
    line(svg, 42, 322, 484, 322)
    for key, y, color, name, value in (
        ("A", 355, ORANGE, "Original model-space value", "0"),
        ("B", 395, MINT, "Training-aligned input", "normalize(0)"),
    ):
        label(svg, 42, y, key, 20, color, True)
        label(svg, 74, y, name, 19, INK, True)
        label(svg, 483, y, value, 21, color, True, "end")
    label(svg, 42, 431, "B normalizes raw zero, then clips and masks.", 17, MUTED)


def chart(svg, rows):
    label(svg, 545, 154, "Mean 3D distance to demonstration (mm)", 22, bold=True)
    # Shared linear scales, zero baseline, no smoothing between measured targets.
    x0, bottom, stride, scale = 581, 376, 36.5, 4.8
    end = x0 + stride * (len(rows) - 1)
    for mm in range(0, 41, 10):
        y = bottom - scale * mm
        line(svg, x0, y, end, y, MUTED if mm == 0 else GRID)
        label(svg, x0 - 15, y + 6, mm, 17, MUTED, anchor="end")
    for j in range(len(rows)):
        label(svg, x0 + stride * j, 402, j + 1, 17, INK, anchor="middle")
    label(svg, (x0 + end) / 2, 431, "Target index within first block", 17, MUTED, anchor="middle")

    for column, (key, color) in enumerate((("A", ORANGE), ("B", MINT))):
        group = node(svg, "g", id="curve-" + key)
        points = [(x0 + stride * i, bottom - scale * r[column]) for i, r in enumerate(rows)]
        coords = " ".join(f"{x:.1f},{y:.3f}" for x, y in points)
        node(
            group,
            "polyline",
            points=coords,
            fill="none",
            stroke=color,
            stroke_width=3,
            stroke_linejoin="round",
            stroke_dasharray="8 5" if key == "A" else "none",
        )
        for x, y in points:
            if key == "A":
                node(group, "circle", cx=x, cy=f"{y:.3f}", r=4.8, fill=color)
            else:
                node(
                    group,
                    "rect",
                    x=x - 4.5,
                    y=f"{y - 4.5:.3f}",
                    width=9,
                    height=9,
                    rx=1,
                    fill=color,
                )
        label(
            group,
            1000,
            round(points[-1][1] + 6, 3),
            f"{key}  {rows[-1][column]:.2f}",
            18,
            color,
            True,
        )


def render() -> str:
    rows = read_curve()
    scenes, seeds = cohort(rows[0])
    a, b = rows[0]
    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "viewBox": "0 0 1120 510",
            "width": "1120",
            "height": "510",
            "role": "img",
            "font-family": FONT,
            "aria-labelledby": "title description",
        },
    )
    node(svg, "title", id="title").text = "First-chunk padding and offline target error"
    node(svg, "desc", id="description").text = (
        f"Four conditions precede twelve scored targets. Across {scenes * seeds} paired replays, "
        f"the first target's mean Euclidean error was {a:.2f} mm with normalized-space zero "
        f"and {b:.2f} mm with the training transform of raw zero. "
        "A uses a dashed line with circles. B uses a solid line with squares."
    )
    node(svg, "rect", width=1120, height=510, fill=BACK)
    label(svg, 42, 42, "LINGBOT-VA   /   OFFLINE REPLAY", 17, MINT, True)
    label(
        svg,
        1076,
        42,
        f"{scenes} scenes × {seeds} seeds   /   {scenes * seeds} matched pairs",
        18,
        MUTED,
        True,
        "end",
    )
    label(svg, 40, 91, "First-chunk padding", 34, bold=True)
    label(svg, 545, 88, "Target 1 error", 23, bold=True)
    label(svg, 815, 92, f"{a:.2f}", 35, ORANGE, True, "end")
    line(svg, 837, 80, 880, 80, MUTED, 3)
    node(svg, "path", d="M870 70 L880 80 L870 90", stroke=MUTED, stroke_width=3, fill="none")
    label(svg, 902, 92, f"{b:.2f} mm", 35, MINT, True)
    line(svg, 42, 115, 1076, 115)
    line(svg, 513, 140, 513, 434)
    diagram(svg)
    chart(svg, rows)
    line(svg, 42, 456, 1076, 456)
    label(
        svg,
        42,
        489,
        "Each pair shares video context and action noise. Each point averages Euclidean error across all pairs.",
        18,
        MUTED,
    )
    ET.indent(svg, space="  ")
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    TARGET.write_bytes(render().encode("utf-8"))
