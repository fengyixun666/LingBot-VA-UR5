"""Generate the README figure using only the data bundled in this repository."""
import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "assets" / "overview.svg"


def table(name):
    with (ROOT / "data" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class Figure:
    def __init__(self, background, title, description):
        self.parts = [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 466" width="1120" height="466" role="img">',
            f'<title>{escape(title)}</title>', f'<desc>{escape(description)}</desc>'
        ]
        self.box(0, 0, 1120, 466, background)

    def box(self, x, y, w, h, color, radius=0):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>')

    def text(self, x, y, s, size, color, weight=400, align="start"):
        self.parts.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
            f'font-family="Arial, Liberation Sans, sans-serif" text-anchor="{align}">{escape(str(s))}</text>'
        )

    def svg(self):
        return "\n".join([*self.parts, "</svg>", ""])


def render():
    records = sorted(table("trials.csv"), key=lambda t: int(t["trial"]))
    stops = sum(r["stop"] == "black_release" for r in records)
    completed = sum(int(r["stages"]) == 4 for r in records)
    ink, muted, accent, wrong = "#f5faf4", "#acc6c5", "#85e4c5", "#ffca6f"
    fig = Figure("#102c30", "Ordered sorting on a UR5", "Four object-level milestones for each of 20 physical trials.")
    fig.text(42, 45, "LINGBOT-VA    /    REAL ROBOT", 16, accent, 700)
    fig.text(1076, 45, "UR5 CB3     •     TWO RGB VIEWS", 15, muted, 700, "end")
    fig.text(40, 98, f"{stops} releases near the black box. {completed} correct placements.", 34, ink, 700)
    fig.box(42, 122, 1035, 1, "#446062")
    fig.text(42, 159, "Observed milestone", 17, muted, 700)
    fig.text(1076, 159, "Reached", 17, muted, 700, "end")
    labels = ("Lift red cylinder", "Place in brown box", "Lift green cylinder", "Place in black box")
    for index, label in enumerate(labels, 1):
        y = 172 + (index-1)*43
        fig.text(42, y+23, label, 18, ink, 700 if index == 4 else 400)
        n = sum(int(t["stages"]) >= index for t in records)
        fig.text(1076, y+23, f"{n} / {len(records)}", 20, accent if index == 4 else ink, 700, "end")
        for j, r in enumerate(records):
            x = 248 + j*37
            miss = r["stop"] == "black_release" and int(r["stages"]) < 4
            if index == 1:
                fig.text(x+15, 159, f'{int(r["trial"]):02}', 15, wrong if miss else muted, 700, "middle")
            hit = int(r["stages"]) >= index
            fig.box(x, y, 30, 30, accent if hit else wrong if miss else "#3b555b", 4)
            if not hit:
                fig.text(x+15, y+21, "×" if miss else "–", 20, "#102c30" if miss else muted, 700, "middle")
    fig.box(42, 367, 14, 14, accent, 3)
    fig.text(65, 380, "Reached", 16, ink)
    fig.box(170, 367, 14, 14, "#526d71", 3)
    fig.text(193, 380, "Unreached", 16, ink)
    fig.box(324, 367, 14, 14, wrong, 3)
    fig.text(347, 380, "Trial 10 carried the yellow star. The green cylinder stayed on the table.", 17, wrong, 700)
    fig.box(42, 402, 1035, 1, "#446062")
    fig.text(42, 438, "One column per trial. Trial 13 included a disturbance. The other 19 trials yielded 12 completions.", 17, muted)
    return fig.svg()


if __name__ == "__main__":
    TARGET.write_bytes(render().encode("utf-8"))
