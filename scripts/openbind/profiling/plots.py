"""Dependency-free horizontal bars and rank timelines."""
# ruff: noqa: E501

from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/h100-20261223"
BLUE = "#1864ab"
TEAL = "#087f72"
ORANGE = "#c15315"
NAVY = "#152f49"
GRAY = "#68788b"


def label(x, y, value, size=16, color=NAVY, weight=400):
    return f'<text x="{x}" y="{y}" font-family="DejaVu Sans,sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(str(value))}</text>'


def box(x, y, w, h, color):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>'


def save(name, h, body):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="980" height="{h}" viewBox="0 0 980 {h}">'
        + box(0, 0, 980, h, "white")
        + body
        + "</svg>\n"
    )
    (ROOT / "figures" / f"{name}.svg").write_text(svg)


def bar(name, title, subtitle, items, unit="", digits=2):
    limit = max(v for _, v, _ in items) or 1
    h = 98 + len(items) * 37
    body = label(22, 34, title, 22, NAVY, 700) + label(22, 60, subtitle, 15, GRAY)
    for i, (desc, value, color) in enumerate(items):
        y = 80 + 37 * i
        body += (
            label(22, y + 16, desc)
            + box(305, y, 500, 19, "#eef2f6")
            + box(305, y, round(500 * value / limit, 2), 19, color)
            + label(824, y + 16, f"{value:,.{digits}f} {unit}", 16, color, 700)
        )
    save(name, h, body)


def plot_ranks(data):
    phases = [
        ("wait", "Input wait", ORANGE),
        ("train", "Transfer to reduction", TEAL),
        ("sync", "Sync and average", BLUE),
        ("other", "After averaging", GRAY),
    ]
    body = label(21, 34, "Why the other seven ranks waited", 25, NAVY, 700) + label(
        21,
        63,
        "M01   /   cuEq 384   /   each panel starts at the earliest preceding batch-end callback",
        15,
        GRAY,
    )
    for i, (_, text, color) in enumerate(phases):
        x = 22 + i * 235
        body += box(x, 82, 15, 15, color) + label(x + 22, 96, text, 15)
    for j, u in enumerate(("236", "237")):
        top = 150 + j * 282
        body += label(21, top - 15, "Update " + u, 18, NAVY, 700)
        for i in range(0, 15, 2):
            x = 105 + 60 * i
            body += box(x, top, 1, 206, "#dee6ed") + label(
                x - 6, top + 224, str(i) + "s", 13, GRAY
            )
        for r in data[u]["ranks"]:
            y = top + 4 + 25 * r["rank"]
            a, b = r["wait"]
            c, d = r["_sync_and_average_grads"]
            e = r["end"]
            body += label(22, y + 15, "Rank " + str(r["rank"]), 14)
            for (start, end), (_, _, color) in zip(
                ((a, b), (b, c), (c, d), (d, e)), phases, strict=True
            ):
                body += box(
                    round(105 + 0.06 * start, 2),
                    y,
                    round(0.06 * (end - start), 2),
                    17,
                    color,
                )
    body += label(
        22,
        697,
        "Blank lead-in includes EMA. Blue includes waiting for peers. These are CPU intervals on one host.",
        15,
        GRAY,
    )
    save("ranks", 716, body)
