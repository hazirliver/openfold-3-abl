# ruff: noqa: E501
"""Draw the visual guide from sanitized control, timeline and launch exports."""

import csv
import io
import json
import textwrap
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from plots import BLUE, GRAY, NAVY, ORANGE, ROOT, TEAL

out = ROOT / "visuals"
src = ROOT / "exports"
base = "https://github.com/hazirliver/openfold-3-abl/blob/profiling/h100-20261223/docs/research/profiling/h100-20261223/"
mpl.rcParams.update(
    {
        "font.size": 13,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bbccd8",
    }
)
pdf = PdfPages(
    out / "H100-profiling.pdf",
    metadata={"CreationDate": None, "Title": "Training OpenFold3 on eight H100s"},
)
bundle = ZipFile(out / "H100-plots.zip", "w")
story = []


def page(topic, title, context):
    f = plt.figure(figsize=(13, 8))
    f.text(
        0.055,
        0.93,
        f"OPENFOLD3    /    EIGHT H100s      •      {topic.upper()}",
        color=TEAL,
        weight="bold",
    )
    f.text(0.947, 0.93, f"{len(story) + 1:02d}   /   08", ha="right", color=GRAY)
    f.text(0.055, 0.845, title, fontsize=24, weight="bold")
    f.text(
        0.055,
        0.796,
        textwrap.fill(context, 108),
        va="top",
        fontsize=14,
        linespacing=1.35,
    )
    return f


def finish(f, name, caption, link):
    f.add_artist(
        plt.Rectangle(
            (0.045, 0.075),
            0.91,
            0.12,
            color="#e7f5f2",
            transform=f.transFigure,
            zorder=-1,
        )
    )
    f.text(
        0.06,
        0.134,
        textwrap.fill(caption, 104),
        va="center",
        fontsize=14,
        linespacing=1.32,
    )
    f.text(
        0.055,
        0.035,
        "Open evidence  /  " + link,
        color=BLUE,
        url=base + link,
        fontsize=11,
    )
    f.text(
        0.94,
        0.035,
        "OpenBind-0    •    23 Dec 2026",
        ha="right",
        fontsize=11,
        color=GRAY,
    )
    pdf.savefig(f)
    buf = io.BytesIO()
    f.savefig(buf, dpi=155)
    file = f"{len(story) + 1:02d}-{name}.png"
    bundle.writestr(ZipInfo(file), buf.getvalue(), ZIP_DEFLATED)
    (out / file).write_bytes(buf.getvalue())
    story.append(
        dict(
            file=file,
            title=f.texts[2].get_text(),
            context=f.texts[3].get_text().replace("\n", " "),
            caption=caption,
            url=base + link,
        )
    )
    plt.close(f)


def axis(f, rect, title):
    a = f.add_axes(rect)
    a.set_title(title, loc="left", weight="bold", fontsize=14, pad=12)
    a.grid(axis="y", color="#dce6ed")
    a.set_axisbelow(True)
    return a


def line(a, x, y, c, label=None, marker="o"):
    a.plot(x, y, color=c, marker=marker, lw=3, ms=8, label=label)


def read(path):
    return json.loads((src / path).read_text())


runs = {p.stem: read(p) for p in sorted(src.glob("panel/??.json"))}
assert len(runs) == 15
f = page(
    "The experiment",
    "What makes a training update slow?",
    "OpenFold3 learns to predict 3D molecular structures. Each GPU gets one cropped example. All eight combine their gradients to change the model weights once. That is one update.",
)
for i, (label, detail, c) in enumerate(
    [
        (
            "1    Prepare inputs",
            "CPU workers turn molecular data and related sequences into model inputs.",
            TEAL,
        ),
        (
            "2    Run the model",
            "Each GPU predicts a structure, measures error and computes gradients.",
            BLUE,
        ),
        (
            "3    Combine gradients",
            "Everyone needs the last GPU’s result before the next weight update.",
            ORANGE,
        ),
    ]
):
    y = 0.61 - i * 0.095
    f.text(0.058, y, label, weight="bold", color=c, fontsize=15)
    f.text(0.33, y, detail, fontsize=13)
a = f.add_axes([0.06, 0.245, 0.88, 0.11])
a.barh(0, 20, color="#cfdce5")
a.barh(0, 180, left=20, color=TEAL)
a.text(10, 0, "20", ha="center", va="center", weight="bold")
a.text(
    110,
    0,
    "180 timed updates   /   221–400",
    ha="center",
    va="center",
    color="white",
    weight="bold",
)
a.set(xlim=(0, 200), ylim=(-0.7, 0.7))
a.axis("off")
a.set_title(
    "Each restart resumes after update 200, then warms up for 20 updates",
    loc="left",
    fontsize=14,
)
finish(
    f,
    "experiment",
    "We timed 15 restarts. First we changed the GPU code at a fixed input size. Then we kept the code fixed and changed the input size. Separate profiling runs help explain the differences.",
    "reports/controls.md",
)

f = page(
    "GPU code   /   fixed input size",
    "Faster GPU code helps most on repeated passes",
    "Each crop holds up to 384 molecular units called tokens, such as amino acid residues or ligand atoms. A recycle feeds a prediction back through the model for one extra pass within the same update.",
)
x = np.arange(4)
a = axis(f, [0.09, 0.315, 0.36, 0.29], "Mean seconds per update  ↓")
b = axis(f, [0.57, 0.315, 0.36, 0.29], "Speed relative to native  ↑")
means = {}
for backend, label, c, m in [
    ("native", "Native", GRAY, "s"),
    ("triton", "Triton", BLUE, "^"),
    ("cueq", "cuEq", TEAL, "o"),
]:
    vals = []
    for r in runs.values():
        if r["backend"] == backend and r["crop"] == 384:
            y = np.diff([0] + r["cumulative"])
            vals.append([y[np.array(r["recycles"]) == i].mean() for i in x])
    means[backend] = np.array(vals)
    ratio = means["native"] / means[backend]
    line(a, x, means[backend].mean(0), c, label, m)
    line(b, x, np.median(ratio, 0), c, label, m)
    b.fill_between(x, ratio.min(0), ratio.max(0), color=c, alpha=0.14)
for ax in a, b:
    ax.set_xticks(x, [f"{i}  ({n})" for i, n in enumerate([49, 48, 43, 40])])
    ax.set_xlabel("Extra passes  (updates in group)")
    ax.set_xlim(-0.22, 3.22)
b.yaxis.set_major_formatter("{x:.2f}×")
a.legend(loc="upper left", fontsize=11, frameon=False)
f.text(
    0.06,
    0.218,
    "Three paired restarts per method. Bands span the paired ratios. Host timing can shift across update boundaries.",
    fontsize=11,
    color=GRAY,
)
finish(
    f,
    "speed",
    "Native is the default. Triton changes triangle attention. cuEq also changes triangle multiplication. Across all 180 updates, cuEq delivered 11.6% more updates/s than native and 2.9% more than Triton.",
    "reports/controls.md",
)

x = [384, 640, 768]
groups = [
    sorted(
        [r for r in runs.values() if r["backend"] == "cueq" and r["crop"] == n],
        key=lambda r: r["timed_seconds"],
    )
    for n in x
]
f = page(
    "Input size   /   fixed cuEq code",
    "Larger crops cost more. How much more gets through?",
    "A 768-token crop gives each GPU twice the space of a 384-token crop. Short examples leave padding. We count only real tokens when measuring how much molecular input the eight GPUs process per second.",
)
for i, (key, title, lim, c) in enumerate(
    [
        ("seconds_per_update", "Seconds per update  ↓", (0, 16), BLUE),
        ("tokens_per_second", "Real tokens per second  ↑", (300, 432), TEAL),
        ("peak", "Peak GiB per GPU", (0, 75), ORANGE),
    ]
):
    a = axis(f, [0.078 + 0.309 * i, 0.318, 0.226, 0.296], title)
    y = [g[1][key] for g in groups]
    line(a, x, y, c)
    a.set(xticks=x, xlim=(310, 842), ylim=lim, xlabel="Token limit per crop")
    for n, v in zip(x, y):
        a.annotate(
            f"{v:.1f}" if i else f"{v:.2f}",
            (n, v),
            xytext=(0, -20 if i == 1 and n == 768 else 10),
            textcoords="offset points",
            ha="center",
            weight="bold",
            color=c,
        )
f.text(
    0.06,
    0.218,
    "Median-duration run of three at each size. Peak shows memory allocated by PyTorch. Padding rose from 10.6% to 26.7%.",
    fontsize=11,
    color=GRAY,
)
finish(
    f,
    "crops",
    "640 and 384 processed about 398 real tokens/s. Moving from 640 to 768 took 29.3% longer per update and delivered 13% fewer real tokens/s. These timings say nothing about prediction quality.",
    "reports/controls.md",
)

t = read("panel/M01-timeline.json")
r = read("first/M01.json")
steps = np.arange(221, 401)
wait = np.array(
    [[(q["wait"][1] - q["wait"][0]) / 1000 for q in t[str(i)]["ranks"]] for i in steps]
).T
assert wait.shape == (8, 180)
f = page(
    "CPU input   /   384 tokens",
    "The slowest input moves between GPUs",
    "One CPU loader feeds each GPU process, called a rank. Read down a column to compare eight ranks in one update. Dark cells mark long waits for input. The line above shows how long that update took.",
)
a = axis(
    f,
    [0.103, 0.515, 0.815, 0.125],
    "Seconds between training updates  •  all eight ranks",
)
a.plot(steps, np.diff([0] + r["cumulative"]), color=BLUE, lw=1.65)
a.set(xlim=(220.5, 400.5), xticks=[], ylim=(0, 18), yticks=[0, 8, 16])
b = f.add_axes([0.103, 0.30, 0.815, 0.20])
im = b.imshow(
    wait,
    cmap="YlOrRd",
    vmin=0,
    vmax=10,
    aspect="auto",
    interpolation="nearest",
    extent=(220.5, 400.5, 7.5, -0.5),
)
b.set(
    xticks=[221, 236, 260, 280, 300, 320, 340, 360, 380, 400],
    yticks=range(8),
    ylabel="Rank",
    xlabel="Training update",
)
f.colorbar(
    im, cax=f.add_axes([0.93, 0.30, 0.012, 0.2]), ticks=[0, 5, 10], format="{x:g}s"
)
for ax in a, b:
    ax.axvline(236.5, color=NAVY, ls=":", lw=1)
finish(
    f,
    "waits",
    "In 117 of 180 updates, the rank with the longest input wait also arrived last to combine gradients. The dotted line separates two adjacent updates with very different waits. Let’s zoom in.",
    "results/M01.md",
)

f = page(
    "One example   /   384 tokens",
    "Why did two neighboring updates take 12.63 and 5.12 s?",
    "The pilot flagged a slow update beside a fast one. We replayed them with timing markers. Both ran two extra passes on different examples. Their numbers count from the start of training, including the checkpoint.",
)
for i, u in enumerate([236, 237]):
    a = axis(
        f,
        [0.083 + i * 0.465, 0.322, 0.382, 0.275],
        f"Update {u}   /   timed update {u - 220} of 180",
    )
    for q in t[str(u)]["ranks"]:
        s, e = np.array(q["wait"]) / 1000
        h = q["arrival"] / 1000
        for start, end, c in [(s, e, ORANGE), (e, h, TEAL), (h, q["end"] / 1000, BLUE)]:
            a.barh(q["rank"], end - start, left=start, color=c, height=0.7)
    a.set(
        xlim=(0, 13),
        yticks=range(8),
        ylabel="Rank",
        xlabel="Seconds since update boundary",
        ylim=(7.6, -0.6),
    )
for left, label, c in [
    (0.08, "Input wait", ORANGE),
    (0.31, "Batch received to gradient exchange", TEAL),
    (0.69, "Exchange through finish", BLUE),
]:
    f.text(left, 0.223, "■  " + label, color=c, weight="bold", fontsize=12)
finish(
    f,
    "neighbors",
    "Rank 0 waited 7.59 s while its loader prepared inputs, mostly processing an alignment of related sequences. Peers waited at gradient exchange. Next time the batch was ready early and rank 0 waited just 0.15 s.",
    "results/M01.md",
)

f = page(
    "GPU activity   /   two ways to increase it",
    "A busier GPU can mean slower training",
    "The left panel holds crop size at 384. The right holds the GPU code fixed. Each point covers the same five updates on rank 0 in a separate profiling run. Higher means the GPU was active more often.",
)
for i, (cases, labels, title) in enumerate(
    [
        (
            ["S01", "S03", "S02"],
            ["cuEq", "Triton", "Native"],
            "Different implementations",
        ),
        (
            ["S01", "S04", "S05"],
            ["384", "640", "768"],
            "Different crop sizes with cuEq",
        ),
    ]
):
    a = axis(f, [0.105 + i * 0.462, 0.32, 0.335, 0.304], title)
    a.set(
        xlim=(6.7, 15),
        ylim=(20, 100),
        xticks=[7, 9, 11, 13, 15],
        xlabel="Seconds per update in trace",
        ylabel="GPU busy (%)",
    )
    for case, label, c in zip(cases, labels, [TEAL, BLUE, ORANGE]):
        w = read(case + ".json")["windows"].values()
        duration = sum(v["wall_ms"] for v in w)
        busy = 100 * sum(v["gpu_busy_ms"] for v in w) / duration
        sec = duration / len(w) / 1000
        a.scatter(sec, busy, s=120, color=c)
        a.annotate(
            f"{label}   {busy:.1f}%",
            (sec, busy),
            xytext=(
                (-8 if sec > 12 else 9),
                9 if case == "S05" else -15 if case == "S04" else -4,
            ),
            ha="right" if sec > 12 else "left",
            textcoords="offset points",
            color=c,
            weight="bold",
        )
f.text(
    0.06,
    0.218,
    "Busy counts time with any recorded GPU activity, including memory copies and communication. Tracing adds overhead.",
    fontsize=11,
    color=GRAY,
)
finish(
    f,
    "activity",
    "Native kept the GPU busy longer than cuEq while completing fewer updates per second. Larger crops also raised activity. Use full training runs to judge speed and short traces to explain where time went.",
    "reports/utilization.md",
)

with (src / "counters.csv").open() as stream:
    rows = list(csv.DictReader(stream))


def launches(case, op, direction):
    return [
        v
        for v in rows
        if (v["case"], v["operation"], v["direction"]) == (case, op, direction)
    ]


f = page(
    "GPU kernels   /   isolated cuEq calls",
    "Doubling crop size makes attention nearly 7× as costly",
    "The model updates relationships between pairs of tokens using a third token. Two operations do this work. Forward computes predictions and backward computes gradients. We replayed each operation separately.",
)
for i, direction in enumerate(["forward", "backward"]):
    a = axis(
        f,
        [0.092 + 0.468 * i, 0.317, 0.36, 0.296],
        direction.capitalize() + "   /   milliseconds per call",
    )
    for op, label, c, m in [
        ("attention", "Triangle attention", BLUE, "o"),
        ("multiply", "Triangle multiplication", TEAL, "s"),
    ]:
        y = [
            sum(float(v["ordinary_us"]) for v in launches(case, op, direction)) / 1000
            for case in ["N01", "N06", "N02"]
        ]
        line(a, x, y, c, label, m)
        a.annotate(
            f"{y[-1]:.2f}",
            (768, y[-1]),
            xytext=(10, -4),
            textcoords="offset points",
            weight="bold",
            color=c,
        )
    a.set(
        xticks=x, xlim=(350, 865), xlabel="Token limit per crop", ylim=(0, [4, 16][i])
    )
    a.legend(loc="upper left", frameon=False, fontsize=11)
f.text(
    0.06,
    0.218,
    "Each point sums GPU kernel durations from an ordinary replay. The two vertical scales differ. Training includes many such calls.",
    color=GRAY,
    fontsize=11,
)
finish(
    f,
    "kernels",
    "From 384 to 768 tokens, attention backward grew from 2.04 to 14.08 ms. Multiplication backward grew from 1.12 to 4.15 ms. Attention backward is the first GPU operation to investigate at 768.",
    "reports/ncu.md",
)

f = page(
    "GPU counters   /   768 tokens",
    "Which kernels put pressure on memory bandwidth?",
    "A kernel is one GPU function. For each operation we selected the longest kernel by ordinary runtime. The heatmap shows separate replay measurements. Darker cells indicate higher utilization.",
)
labels = []
values = []
for case, op, label in [
    ("N02", "attention", "Attention"),
    ("N02", "multiply", "Multiplication"),
    ("N05", "norm", "Normalization"),
]:
    for d in ["forward", "backward"]:
        v = max(launches(case, op, d), key=lambda v: float(v["ordinary_us"]))
        labels.append(f"{label}  /  {d}")
        values.append(
            [float(v[k]) for k in ["HBM_pct", "SM_pct", "tensor_pct", "occupancy_pct"]]
        )
a = f.add_axes([0.27, 0.305, 0.66, 0.305])
a.imshow(values, cmap="BuPu", vmin=0, vmax=100, aspect="auto")
a.set_yticks(range(6), labels)
a.set_xticks(
    range(4), ["HBM bandwidth", "SM throughput", "Tensor activity", "Occupancy"]
)
a.xaxis.tick_top()
for (i, j), v in np.ndenumerate(values):
    a.text(
        j,
        i,
        f"{v:.1f}%",
        color="white" if v > 54 else NAVY,
        weight="bold",
        va="center",
        ha="center",
    )
f.text(
    0.055,
    0.233,
    "HBM moves data. SMs execute instructions. Tensor cores handle matrix math. Occupancy tracks how many warps are resident.",
    fontsize=11,
    color=GRAY,
)
finish(
    f,
    "pressure",
    "Multiplication forward used 75.8% of peak memory bandwidth. Attention backward used 3.8% with low occupancy. Check scheduling next. Low memory traffic alone cannot establish a compute bottleneck.",
    "reports/utilization.md",
)
pdf.close()
bundle.close()
(src / "guide.json").write_text(json.dumps(story, indent=2) + "\n")
