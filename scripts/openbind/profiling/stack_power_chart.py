"""Print a self-contained H100 heatmap from the validated six-run power receipt."""

import json
from html import escape
from pathlib import Path
from typing import NamedTuple

from scripts.openbind.profiling import stack_power_repeat as repeat
from scripts.openbind.profiling.hopper_checks import unique

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
RECEIPT = "stack-compile-768-power-repeat.json"
LABELS = {
    9358: "Standard optimizer",
    9390: "Batched optimizer",
    9490: "Standard optimizer",
    9491: "Batched optimizer",
    9518: "Standard repeat",
    9519: "Fused additions",
}


class Metric(NamedTuple):
    name: str
    key: str
    unit: str
    digits: int
    start: int
    step: float
    note: str
    denominator: str = ""


METRICS = (
    Metric(
        "100% active and ≥630 W",
        "full_near_limit",
        "%",
        2,
        0,
        6,
        "Share of readings at 100% GPU activity and ≥630 W on the same board. "
        "630 W is 90% of the 700 W limit.",
        "samples",
    ),
    Metric(
        "100% active",
        "full_gpu",
        "%",
        1,
        72,
        1,
        "Share of readings with kernels active for the full GPU utilization window. "
        "This gauge cannot measure Tensor Core efficiency.",
        "samples",
    ),
    Metric(
        "≥630 W",
        "near_limit",
        "%",
        2,
        0,
        6,
        "Share of all board readings at or above 630 W, across all activity levels.",
        "samples",
    ),
    Metric(
        "Intervals ≥630 W",
        "intervals_near",
        "%",
        2,
        0,
        4,
        "Share of complete intervals averaging at least 630 W. Each interval uses the "
        "change in board energy between adjacent readings about two seconds apart.",
        "intervals",
    ),
    Metric(
        "Mean power",
        "counter_w",
        " W",
        1,
        480,
        12,
        "Mean board power from cumulative energy divided by elapsed time. "
        "The eight-board figure averages the individual means.",
    ),
    Metric(
        "P95 power",
        "p95_w",
        " W",
        1,
        610,
        12,
        "95th percentile of direct power readings. The total pools all readings.",
    ),
    Metric(
        "GPU active time",
        "gpu",
        "%",
        1,
        90,
        0.5,
        "Time-weighted mean of GPU activity readings. A kernel can be active while "
        "using only part of the GPU.",
    ),
    Metric(
        "Memory active time",
        "memory",
        "%",
        1,
        53,
        1,
        "Time-weighted share of time with memory reads or writes. "
        "Measuring bandwidth requires byte counts.",
    ),
    Metric(
        "Temperature",
        "temp",
        "°C",
        1,
        48,
        4,
        "Time-weighted mean GPU temperature. Cooling and board power can affect it.",
    ),
    Metric(
        "Power cap flags",
        "power_cap_samples",
        "",
        0,
        0,
        1,
        "Count of readings with the software power cap flag set. The eight-board "
        "figure sums the counts. One flag can cover multiple readings.",
    ),
)


def _value(m, row, aggregate=False):
    if aggregate:
        if m.key in repeat.GAUGES:
            return row["telemetry"][m.key]
        row = row["power"]
        if m.key == "counter_w":
            return row["mean_counter_w"]
    if m.denominator:
        return 100 * row[m.key] / row[m.denominator]
    return row[m.key]


def _cell(row, label, aggregate=False):
    spans = []
    for i, m in enumerate(METRICS):
        val = round(_value(m, row, aggregate), m.digits)
        band = min(5, max(0, int((val - m.start) // m.step)))
        shade = "" if aggregate else f" c{band}"
        spans.append(f'<span class="m{i}{shade}">{val:.{m.digits}f}{m.unit}</span>')
    return f'<td data-label="{label}">' + "".join(spans) + "</td>"


def _controls():
    switches, legends, rules = [], [], []
    for i, m in enumerate(METRICS):
        checked = "" if i else " checked"
        switches.append(
            f'<input type="radio" name="metric" id="v{i}" aria-controls="matrix"'
            f' aria-describedby="note{i}"{checked}>'
            f'<label for="v{i}">{escape(m.name)}</label>'
        )
        scale = "".join(
            f'<span class="c{n}">{"≥" if n else "&lt;"}'
            f"{m.start + max(1, n) * m.step:g}{m.unit}</span>"
            for n in range(6)
        )
        legends.append(
            f'<div class="m{i}"><p id="note{i}">{escape(m.note)}</p>'
            f'<div class="key" aria-hidden="true">{scale}</div></div>'
        )
        rules.append(f"#v{i}:checked~.chart .m{i}{{display:block}}")
    return "".join(switches), "".join(legends), "".join(rules)


def _group(name, runs):
    parts = [
        '<tbody><tr class="group"><th scope="rowgroup" colspan="11">'
        f"Placement {name}</th></tr>"
    ]
    for r in runs:
        label = LABELS[r["job"]]
        parts.append(
            f'<tr><th scope="row">{label}<small>Job {r["job"]}</small></th>'
            '<td class="rate" data-label="Valid tokens/s">'
            f"{r['valid_tokens_per_second']:.1f}"
            f"<small>{r['seconds_per_update']:.3f} s/update</small></td>"
        )
        parts.append(_cell(r, "All eight", True))
        parts.extend(_cell(board, f"GPU {i}") for i, board in enumerate(r["boards"], 1))
        parts.append("</tr>")
    return "".join(parts) + "</tbody>"


def _findings(a, b):
    # The first two rows of each placement are the matched optimizer variants.
    def low(rows):
        return " and ".join(
            f"{r['spread']['lowest_six_mean_full_near_pct']:.2f}%" for r in rows[:2]
        )

    def high(r):
        return sorted(
            range(8), key=lambda i: _value(METRICS[0], r["boards"][i]), reverse=True
        )[:4]

    order = high(a[0])
    if not all(high(r) == order for r in a):
        raise ValueError("Recheck ordering before publishing")
    winners = ", ".join(str(i + 1) for i in order[:3]) + f" and {order[3] + 1}"
    powers = [r["power"] for r in a + b]

    def count(key):
        return sum(p[key] for p in powers)

    return f"""<section aria-label="Findings for the 100% active and ≥630 W measure">
<div><h2>The same four GPUs led</h2>
<p>On placement A, GPUs {winners} led all four runs in that order
for the share of readings at 100% activity and ≥630 W.</p></div>
<div><h2>Remove the top two</h2>
<p>Excluding each run’s two highest shares, the other six boards
averaged <b>{low(a)}</b> on A and <b>{low(b)}</b> on B
for the standard and batched optimizers, respectively.</p></div>
<div><h2>Did high power persist?</h2>
<p><b>{count("updates_near"):,} of {count("updates"):,}</b> timed GPU updates
averaged ≥630 W. The power cap flag appeared in
{count("power_cap_samples"):,} of {count("samples"):,} readings.</p></div>
</section>"""


CSS = """
*{box-sizing:border-box}
body{margin:auto;padding:24px;max-width:1200px;background:#f6f9fa;color:#163245;
font:15px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
nav,nav div{display:flex;align-items:center;flex-wrap:wrap;gap:6px 16px}
nav{justify-content:space-between;font-size:14px}
nav b{letter-spacing:.09em;color:#096560;font-size:13px}
a{color:#18588b;text-underline-offset:3px}
h1{font-size:clamp(26px,4vw,36px);letter-spacing:-.04em;
line-height:1.15;margin:16px 0 8px}
h2{font-size:17px;margin:0}
p{margin:5px 0}
header p{max-width:92ch;font-size:16px}
fieldset{min-width:0;margin:18px 0 0;padding:0;border:0}
legend{padding:0;margin-bottom:4px;font-weight:700}
input,caption{position:absolute;clip-path:inset(50%);width:1px;height:1px;
overflow:hidden}
label{display:inline-block;cursor:pointer;border-radius:5px;border:1px solid #adbec6;
padding:5px 9px;margin:0 5px 5px 0;background:white;font-size:13px;font-weight:600}
label:hover{background:#e3efed}
input:checked+label{background:#095b57;color:white;border-color:#095b57}
input:focus-visible+label,a:focus-visible{outline:3px solid #b46414;outline-offset:2px}
.notes>div,td>span{display:none}
.notes>div{margin:6px 0 12px;font-size:14px;color:#355365}
.key{display:grid;grid-template-columns:repeat(6,1fr);max-width:540px;gap:2px;
text-align:center;color:#163245;font-size:12px;font-weight:600;margin-top:8px}
.key span{padding:4px 1px}
.c0{background:#edf5f4}.c1{background:#ceebe5}.c2{background:#a1d8cf}
.c3{background:#72bfb3}.c4{background:#217571;color:white}
.c5{background:#074e50;color:white}
table{width:100%;table-layout:fixed;border-collapse:collapse;font-size:14px;
background:white}
thead{background:#e6eef2;color:#395465;font-size:13px}
th,td{text-align:center;border-bottom:1px solid #d8e3e8}
th:first-child{width:18%;text-align:left;padding:7px 10px}
thead th:nth-child(2){width:13%}
thead th:nth-child(3){width:9%}
.group th{background:#d7e6eb;padding:4px 10px;font-size:13px;color:#25485d}
small{display:block;color:#466273;font-size:12px;font-weight:400}
td{padding:0;font-weight:600}
td:nth-child(3){color:#095b57}
.rate{font-size:16px}
td span{padding:14px 1px;margin:0 1px;border-radius:3px}
footer,.hint{font-size:14px;color:#415b6b}
section{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:16px 0 12px}
section div{background:white;border-top:3px solid #86bcb6;padding:12px 14px 8px}
section p{font-size:14px}
@media(max-width:1000px){body{padding:15px}table{font-size:13px}
td span{margin:0}small{font-size:11px}}
@media(max-width:880px){
thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
section{grid-template-columns:1fr;gap:8px}
table,tbody{display:block;background:transparent}
tr{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));align-items:center;
background:white;gap:2px;margin-bottom:10px}
th,td{border:0}
th:first-child{grid-column:span 2;width:auto}
.group th{grid-column:1/-1}
td:before{content:attr(data-label);font-size:11px;color:#466273;
font-weight:500;display:block}
td span{padding:6px 1px}.rate,td:nth-child(3){font-size:14px}
.rate{padding-top:5px}.rate small{line-height:1.15}
}
@media(max-width:475px){body{padding:10px}label{font-size:12px;padding:6px}
.key{grid-template-columns:repeat(3,1fr)}header p{font-size:14px}
th:first-child{padding-left:5px}}
@media print{body{background:white;padding:0}
nav div,input:not(:checked)+label{display:none}
tr,section{break-inside:avoid}td span,.key span{print-color-adjust:exact}}
@media(forced-colors:active){input:checked+label{outline:3px solid SelectedItem}}
"""


def report(root=ROOT):
    receipt = json.loads((root / RECEIPT).read_bytes(), object_pairs_hook=unique)
    runs = repeat.validate(receipt, root)["runs"]
    a, b = ([r for r in runs if r["group"] == group] for group in (1, 2))
    ra, rb = a[0], b[0]
    switches, legends, rules = _controls()
    columns = "".join(f'<th scope="col">GPU {n}</th>' for n in range(1, 9))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OpenFold3 · H100 power and throughput</title><style>{CSS}{rules}</style></head>
<body><main>
<nav aria-label="Related evidence"><b>OPENFOLD3 · H100 · 768 TOKENS</b><div>
<a href="scorecard.html">Training scorecard</a>
<a href="../../hopper-plan.md">Hopper plan</a>
<a href="{RECEIPT}">Numeric receipt</a></div></nav>
<header><h1>Similar throughput, different power peaks</h1>
<p>The first standard runs on A and B delivered <b>{ra["valid_tokens_per_second"]:.1f}
and {rb["valid_tokens_per_second"]:.1f} valid tokens/s</b>.
Readings with both 100% activity
and ≥630 W accounted for <b>{_value(METRICS[0], ra, True):.2f}% and
{_value(METRICS[0], rb, True):.2f}%</b> of their samples.</p></header>
<fieldset><legend>Compare boards by metric</legend>
{switches}
<div class="chart">
<div class="notes" aria-live="polite">{legends}</div>
<table id="matrix"><caption>Per-GPU readings and job throughput by placement</caption>
<thead><tr><th scope="col">Training run</th><th scope="col">Valid tokens/s</th>
<th scope="col">All eight</th>{columns}</tr></thead>
{_group("A", a)}{_group("B", b)}</table>
<p class="hint">A GPU number tracks the same board across runs within one placement.
A and B used separate hosts with eight H100s each. GPU numbers start over on B.</p>
</div></fieldset>
{_findings(a, b)}
<footer><p>Each run used the same 1,600 draws with background delivery.
Rates cover 180 updates after 20 warmups. NVML readings are asynchronous across GPUs.
Pooled shares count readings or intervals across all eight boards.</p>
<p>The placements ran at different times. This comparison cannot isolate the effects of
hardware, cooling or software on power or throughput.</p></footer>
</main></body></html>"""


if __name__ == "__main__":
    print(report())
