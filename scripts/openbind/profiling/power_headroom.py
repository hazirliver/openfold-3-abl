"""Render the 768-token H100 phase and board power comparison offline."""

import json
import math
from html import escape

from scripts.openbind.profiling import phase_report
from scripts.openbind.profiling.hopper_checks import unique

ROOT = phase_report.shape_report.ROOT
PROBES = (
    (9349, "-receiver", "1×8 · background receipt"),
    (9333, "", "1×8 · original receipt"),
    (9334, "-2x4", "2×4 · original receipt"),
)
GROUPS = {
    "Backward": ("backward",),
    "Pairformer": ("pairformer_stack",),
    "Gradient sync": ("_sync_and_average_grads",),
    "Rollout": ("sample_diffusion", "_rollout"),
    "Training diffusion": ("_train_diffusion",),
    "Inputs and transfer": ("wait", "transfer"),
    "Optimizer and EMA": ("adam", "clip_and_accumulate", "reset_accumulator", "ema"),
    "Other forward and loss": (
        "template",
        "msa_module",
        "run_trunk",
        "aux_heads",
        "loss",
    ),
    "Outside spans": ("unassigned",),
}


def require(ok):
    if not ok:
        raise ValueError("Inconsistent hardware accounting")


def metrics(records, limit, count):
    seconds = math.fsum(x["seconds"] for x in records)
    joules = math.fsum(x["joules"] for x in records)
    quiet = math.fsum(x["seconds"] * (1 - x["activity_pct"] / 100) for x in records)
    require(seconds > 0 and 0 <= quiet <= seconds and 0 < joules <= limit * seconds)
    return dict(
        seconds=seconds / count,
        quiet=quiet / count,
        watts=joules / seconds,
        joules=joules / count,
        gap=(limit * seconds - joules) / count,
        activity=100 * (1 - quiet / seconds),
    )


def budget(q):
    phase_report.validate(q)
    names = [phase for phases in GROUPS.values() for phase in phases]
    require(len(names) == len(set(names)) and set(names) == q["phases"].keys())
    limit, count = q["limit_w"], q["rank_updates"]
    total = metrics([q["total"]], limit, count)
    groups = {
        name: metrics([q["phases"][k] for k in phases], limit, count)
        for name, phases in GROUPS.items()
    }
    for key in ("seconds", "quiet", "joules", "gap"):
        require(math.isclose(total[key], math.fsum(g[key] for g in groups.values())))
    require(0 < total["quiet"] < total["seconds"] and total["gap"] > 0)
    return total, sorted(groups.items(), key=lambda item: -item[1]["gap"])


def panel(q, suffix, title):
    total, groups = budget(q)
    t = q["total"]
    limit = q["limit_w"]
    source = f"stack-compile-768-phases{suffix}.md"
    group_rows = []
    for name, g in groups:
        share = g["gap"] / total["gap"]
        group_rows.append(f"""
<tr><th scope="row">{escape(name)}</th>
<td>{g["seconds"] * 1000:,.0f}</td><td>{g["activity"]:.1f}%</td>
<td>{g["watts"]:.0f}</td><td>{g["quiet"] * 1000:.0f}</td>
<td>{g["gap"]:,.0f}</td>
<td><span class="bar" style="--width:{share:.4%}"></span>{share:.1%}</td></tr>""")
    return f"""
<section id="job{q["job"]}" aria-label="{escape(title)}"
 data-time="{total["seconds"]}" data-quiet="{total["quiet"]}"
 data-joules="{total["joules"]}">
<p>Job <a href="{source}">{q["job"]}</a> · {escape(title)}
· Steps 221–244 · 192 rank-updates</p>
<div class="strip">
<div>Mean stream time<b>{total["seconds"]:.3f} s</b></div>
<div>GPU activity<b>{total["activity"]:.1f}%</b></div>
<div>Power per GPU<b>{total["watts"]:.0f} W</b></div>
<div>Power limit used<b>{total["watts"] / limit:.1%}</b></div>
</div>
<p>Full activity and ≥630 W on {t["full_and_90pct"]:,} of {t["samples"]:,} readings.
Both power measures averaged ≥630 W in {t["sustained_both_at_90pct"]:,} of
{t["sustained_intervals"]:,} disjoint intervals lasting at least one second.</p>
<h2>Where does the gap to 700 W occur?</h2>
<div class="scroll">
<table><thead><tr><th scope="col">Phase</th><th>Time ms</th><th>Active</th>
<th>Mean W</th><th>Inactive ms</th><th>Gap J</th><th>Share of gap</th></tr></thead>
<tbody>{"".join(group_rows)}</tbody>
<tfoot><tr><th>All phases</th><td>{total["seconds"] * 1000:,.0f}</td>
<td>{total["activity"]:.1f}%</td><td>{total["watts"]:.0f}</td>
<td>{total["quiet"] * 1000:.0f}</td><td>{total["gap"]:,.0f}</td>
<td>100%</td></tr></tfoot></table>
</div>
<p class="note">Each row pools time across ranks. Inactive ms estimates phase duration
times the unoccupied fraction of the activity gauge. Gap J is 700 W times duration
minus counter energy, per rank-update. These describe recorded windows and include
waits on other ranks. Sensor lag can shift energy across phases.
<a href="stack-compile-768-followup{suffix}.md">Arrival times and sensor checks</a>.</p>
<div class="whatif">
<h2>What if we could remove inactive time?</h2>
<label>Fraction removed <output>100%</output>
<input type="range" min="0" max="100" value="100"
 aria-label="Fraction of inactive time removed">
</label>
<div class="strip" aria-live="polite">
<div>Time<b class="elapsed"></b></div><div>Rate change<b class="speed"></b></div>
<div>Activity<b class="active"></b></div><div>Power<b class="power"></b></div></div>
<p>Hold {total["joules"]:,.0f} J and active time per rank-update fixed.
With that energy,
630 W would require {total["joules"] / 630:.2f} s and 700 W would require
{total["joules"] / limit:.2f} s. This scenario assumes every selected gap is removable
and ignores changes in energy, overlap and synchronization.
It is a sensitivity test.</p>
</div></section>"""


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>H100 activity and power | 768 tokens</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:28px 22px 48px;max-width:1000px;
font:16px/1.5 system-ui,sans-serif;color:#173246;background:#fbfcfc}
small{font-weight:700;letter-spacing:.11em;color:#14635d}
h1{font-size:clamp(26px,4vw,38px);
letter-spacing:-.025em;margin:5px 0 18px}h2{margin:20px 0 10px;font-size:21px}
nav{display:flex;gap:7px;flex-wrap:wrap}button{cursor:pointer;border:1px solid #a1afbe;
border-radius:7px;padding:9px 13px;background:white;color:#173246;font:inherit}
button[aria-pressed=true]{background:#15364e;color:white;border-color:#15364e}
a{color:#006a69}p{margin:14px 0;max-width:88ch}.note{font-size:14px;color:#455a69}
.strip{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;padding:14px 18px;
background:#e7f2f3;border-radius:9px;font-size:14px}
b{display:block;font-size:26px;line-height:1.3;font-variant-numeric:tabular-nums}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;
font-variant-numeric:tabular-nums;white-space:nowrap}th,td{padding:7px;text-align:right;
border-bottom:1px solid #d6dfe2}th:first-child{text-align:left}thead{color:#48586b}
tfoot{font-weight:700;background:#ebeff1}td:last-child{width:24%}
.bar{float:left;width:calc(100% - 55px);background:#dde7eb;height:9px;margin-top:6px}
.bar:before{content:"";display:block;width:var(--width);height:100%;background:#007972}
.whatif{padding:18px;border:1px solid #b1c9c9;border-radius:9px;background:white}
.whatif h2{margin:0 0 12px}.whatif .strip{background:#eef2f6}
input{display:block;accent-color:#007972;width:100%;margin:10px 0 18px}
output{font-weight:700}footer{margin-top:22px}
@media(max-width:665px){body{padding:16px}.strip{grid-template-columns:1fr 1fr}
b{font-size:22px}button{padding:7px;font-size:14px}}
</style>
<main><small>OPENFOLD3 · H100 · 768 TOKENS</small>
<h1>GPU activity and board power</h1>
<nav aria-label="Profile">BUTTONS</nav>
PANELS
<footer>These instrumented prefixes diagnose bottlenecks.
Compare throughput on clean runs.
<a href="shape-power.md">Sustained matrix calibration</a> ·
<a href="dashboard.html">Hopper dashboard</a></footer></main>
<script>
const buttons = [...document.querySelectorAll('button')];
function select(selected) {
  for (const b of buttons) {
    const active = b === selected;
    b.setAttribute('aria-pressed', String(active));
    document.getElementById(b.getAttribute('aria-controls')).hidden = !active;
  }
}
for (const b of buttons) b.onclick = () => select(b);
for (const s of document.querySelectorAll('section')) {
  const slider = s.querySelector('input');
  const update = () => {
    const {time, quiet, joules} = s.dataset;
    const remaining = time - quiet * slider.value / 100;
    s.querySelector('output').textContent = slider.value + '%';
    s.querySelector('.elapsed').textContent = remaining.toFixed(3) + ' s';
    const change = 100*(time/remaining-1);
    const active = 100*(time-quiet)/remaining;
    s.querySelector('.speed').textContent = '+' + change.toFixed(1) + '%';
    s.querySelector('.active').textContent = active.toFixed(1) + '%';
    s.querySelector('.power').textContent = (joules/remaining).toFixed(0) + ' W';
  };
  slider.oninput = update;
  update();
}
select(buttons[0]);
</script></html>"""


def report(folder=ROOT):
    buttons, panels = [], []
    for job, suffix, title in PROBES:
        path = folder / f"stack-compile-768-phases{suffix}.json"
        q = json.loads(path.read_bytes(), object_pairs_hook=unique)
        require(q["job"] == job and q["nodes"] == (2 if suffix == "-2x4" else 1))
        require(("receiver" in q) == (suffix == "-receiver"))
        buttons.append(f'<button aria-controls="job{job}">{escape(title)}</button>')
        panels.append(panel(q, suffix, title))
    return PAGE.replace("BUTTONS", "".join(buttons)).replace("PANELS", "".join(panels))


if __name__ == "__main__":
    print(report())
