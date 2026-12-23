# ruff: noqa: E501
"""Overview of the common five-update GPU windows."""

import matplotlib.pyplot as plt
import numpy as np
from gpu_views import NAMES, aggregate, load_gpu
from plots import BLUE, NAVY, ORANGE, ROOT, TEAL

d = load_gpu()
cases = ["S02", "S03", "S01", "S04", "S05"]
f = plt.figure(figsize=(13, 7))


def label(x, y, s, size=13, color=NAVY):
    f.text(x, y, s, fontsize=size, color=color, weight="bold")


label(
    0.048,
    0.935,
    "OPENFOLD3    /    RANK 0    •    EIGHT H100s    /    UPDATES 233–237",
    12,
    TEAL,
)
label(0.048, 0.85, "Less GPU work can leave more time waiting for input", 23)
f.text(
    0.05,
    0.79,
    "Each row follows one GPU for five updates. Numbers above the cuEq 384 row mark update starts.",
    fontsize=14,
    color=NAVY,
)
a = f.add_axes([0.17, 0.37, 0.765, 0.345])
a.set(
    xlim=(0, 70),
    ylim=(-0.68, 4.9),
    yticks=range(5),
    yticklabels=[NAMES[k] for k in cases[::-1]],
    xlabel="Elapsed seconds from the first captured update",
)
a.tick_params(labelsize=12, colors=NAVY, length=0, pad=9)
a.spines[:].set_visible(False)
a.grid(axis="x", color="#dce6ed", zorder=-1)
a.set_axisbelow(True)
for i, k in enumerate(cases[::-1]):
    start = 0
    for u, w in d[k].items():
        bins = np.array(w["bins"])
        if k == "S01":
            a.text(start, i + 0.39, u, fontsize=10, ha="left", color=NAVY)
        for j, y, c in [(1, 0.17, BLUE), (2, 0.17, ORANGE), (4, -0.17, TEAL)]:
            mask = bins[:, j] > 0
            idx = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
            a.broken_barh(
                [(start + b * 0.01, (e - b) * 0.01) for b, e in idx],
                (i + y - 0.14, 0.28),
                color=c,
            )
        a.plot([start, start], [i - 0.35, i + 0.35], color=NAVY, lw=0.7)
        start += w["wall"] / 1e9
    a.text(start + 0.32, i, f"{start:.1f} s", va="center", fontsize=11, color=NAVY)
label(0.095, 0.238, "■  Compute kernel", 12, BLUE)
label(0.34, 0.238, "■  NCCL communication", 12, ORANGE)
label(0.62, 0.238, "■  CPU waiting for input", 12, TEAL)
f.text(
    0.05,
    0.17,
    "Bands mark activity in 10 ms bins. Copies and memory sets appear in the interactive view. Thin vertical lines mark updates.",
    color=NAVY,
    fontsize=12,
)
native, cueq = [sum(aggregate(k, d[k]).values()) / 5e9 for k in ("S02", "S01")]
label(
    0.05,
    0.095,
    f"At 384 tokens, cuEq cut summed GPU work from {native:.2f} to {cueq:.2f} s per update. The full step sped up less.",
    14,
)
f.savefig(ROOT / "visuals/gpu-timeline.png", dpi=150)
