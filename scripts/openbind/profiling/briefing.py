"""Export a one-page visual briefing and high-resolution PNG per GitHub topic."""

# ruff: noqa: E501
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pymupdf as pdf
from plots import ROOT

data = json.loads((ROOT / "exports/briefing.json").read_text())
out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
book = pdf.open()
colors = ["175CA9", "08796D", "C54D1E", "7252AC", "217F9A", "B18024"]
ink = "162D45"
muted = "48627A"


def rgb(s):
    return tuple(bytes.fromhex(s)[j] / 255 for j in range(3))


def clean(s):
    return s.replace("–", "-").replace("’", "'").replace("−", "-").replace("‑", "-")


def rect(x, y, w, h, c):
    page.draw_rect((x, y, x + w, y + h), fill=rgb(c), color=None)


def text(x, y, t, size=14, color=ink, bold=False, end=None):
    name = "hebo" if bold else "helv"
    width = pdf.get_text_length(clean(t), fontname=name, fontsize=size)
    if end:
        x = end - width
    assert x + width <= 785, (t, width)
    page.insert_text((x, y), clean(t), fontsize=size, fontname=name, color=rgb(color))


def block(x, y, t, size=15, width=710, color=ink, bold=False):
    current = ""
    for word in t.split():
        candidate = (current + " " + word).strip()
        if (
            pdf.get_text_length(
                clean(candidate), fontname="hebo" if bold else "helv", fontsize=size
            )
            > width
        ):
            text(x, y, current, size, color, bold)
            current = word
            y += size * 1.36
        else:
            current = candidate
    text(x, y, current, size, color, bold)
    return y + size * 1.36


with ZipFile(out / "H100-plots.zip", "w", ZIP_DEFLATED) as images:
    for i, d in enumerate(data, 1):
        page = book.new_page(width=810, height=1080)
        rect(0, 0, 810, 8, colors[1])
        text(
            48,
            48,
            "OPENFOLD3    /    H100 PROFILING                                     23 DEC 2026",
            12,
            colors[1],
            True,
        )
        text(0, 48, f"{i:02}   /   {len(data)}", 12, muted, True, 760)
        text(48, 103, d["title"], 36, ink, True)
        y = block(48, 148, d["lead"], 20, 710, ink, True)
        y = block(48, y + 7, d["why"], 16, 710, muted) + 32
        for j, (heading, unit, digits, limit, rows, explain) in enumerate(d["charts"]):
            text(48, y, heading, 18, ink, True)
            y += 39
            for label, v, k in rows:
                text(48, y, label, 15, ink, True)
                rect(203, y - 15, 440, 19, "EDF2F7")
                if i == 1 and j == 0:
                    wait = [7.59, 0.15][rows.index([label, v, k])]
                    rect(203, y - 15, 440 * wait / limit, 19, colors[2])
                    rect(
                        203 + 440 * wait / limit,
                        y - 15,
                        440 * (v - wait) / limit,
                        19,
                        colors[0],
                    )
                else:
                    rect(203, y - 15, 440 * v / limit, 19, colors[k])
                text(
                    0,
                    y,
                    f"{v:.{digits}f}" + ("" if unit == "%" else " ") + unit,
                    16,
                    ink,
                    True,
                    760,
                )
                y += 38
            if i == 1 and j == 0:
                for x, k, lab in [(203, 2, "Input wait"), (350, 0, "Rest of update")]:
                    rect(x, y - 9, 10, 10, colors[k])
                    text(x + 16, y, lab, 13, muted)
                y += 30
            y = block(48, y, explain, 15, 710, muted) + 28
        assert y < 837, (i, y)
        y = max(y, 721)
        rect(48, y - 10, 714, 107, "E3F5F1")
        bottom = block(66, y + 19, d["next"], 15, 674, "09574E", True)
        assert bottom <= y + 109, (i, bottom - y)
        block(48, 974, d["source"], 13, 704, muted)
        text(48, 1042, "Open this report in GitHub", 14, colors[0], True)
        page.insert_link(
            {
                "kind": pdf.LINK_URI,
                "from": pdf.Rect(48, 1020, 330, 1050),
                "uri": d["url"],
            }
        )
        images.writestr(
            f"{i:02}-{d['key']}.png",
            page.get_pixmap(matrix=pdf.Matrix(2, 2)).tobytes("png"),
        )
    book.set_toc([[1, d["title"], i] for i, d in enumerate(data, 1)])
    book.save(out / "H100-profiling.pdf", deflate=True, garbage=4, no_new_id=True)
