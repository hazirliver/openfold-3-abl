"""Render the receiver comparison from audited summaries without network access.

Run python3 -B -m scripts.openbind.profiling.receiver_report [--include-768]
[--include-reverse] [--include-loop].
Redirect stdout to an HTML file. No raw telemetry or model imports are needed.
"""

import argparse
import json
import math
from pathlib import Path

from scripts.openbind.profiling.hopper_checks import unique

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
PAIRS = {
    384: ("zip-receive-12.json", 12, [9360, 9361]),
    768: ("stack-compile-768-receiver-pair.json", 8, [9357, 9358]),
}
FOLLOWUPS = {
    384: ("zip-receive-12-reverse.json", 12, [9412, 9411]),
    768: ("stack-loop-768-receiver-pair.json", 8, [9389, 9390]),
}
ARMS = ("sync", "receive")
ADDITIVE = ("seconds", "active_s", "inactive_s", "joules")
STEPS = range(221, 401)


def require(condition):
    if not condition:
        raise ValueError("Inconsistent receiver time or energy evidence")


def number(x):
    require(type(x) in (int, float) and math.isfinite(x))
    return x


def integer(x):
    require(type(x) is int)
    return x


def close(x, y):
    require(math.isclose(number(x), number(y), rel_tol=1e-8, abs_tol=1e-7))


def measurement(row):
    seconds, active, inactive, joules = (number(row[k]) for k in ADDITIVE)
    require(seconds > 0 and min(active, inactive) >= 0 and joules > 0)
    close(seconds, active + inactive)
    close(row["activity_pct"], 100 * active / seconds)
    close(row["watts"], joules / seconds)


def group(g):
    require(0 < integer(g["updates"]) <= len(STEPS))
    require(0 <= number(g["mean_max_wait_ms"]) <= number(g["max_wait_ms"]))
    for arm in ARMS:
        measurement(g[arm])
    for dest, src in zip(
        ("saved_ms", "active_saved_ms", "inactive_saved_ms"), ADDITIVE[:3], strict=True
    ):
        close(g[dest], 1000 * (g["sync"][src] - g["receive"][src]))


def partition(total, parts):
    """Rebuild means with update counts. Never average percentages or watts."""
    groups = [g for g in parts if g is not None]
    for g in groups:
        group(g)
    n = total["updates"]
    require(sum(g["updates"] for g in groups) == n)
    for arm in ARMS:
        for key in ADDITIVE:
            close(
                total[arm][key],
                math.fsum(g[arm][key] * g["updates"] for g in groups) / n,
            )
    close(total["max_wait_ms"], max(g["max_wait_ms"] for g in groups))
    close(
        total["mean_max_wait_ms"],
        math.fsum(g["mean_max_wait_ms"] * g["updates"] for g in groups) / n,
    )


def check_events(activity, timed):
    late, events = activity["late"], activity["late_events"]
    n = late["updates"] if late is not None else 0
    require(len(events) == n)
    steps = [integer(e["step"]) for e in events]
    require(steps == sorted(set(steps)) and set(steps) <= set(STEPS))
    require(integer(timed["deliveries"]) == 1440)
    require(
        sum(integer(e["late_ranks"]) for e in events) == 1440 - integer(timed["ready"])
    )
    close(timed["max_wait_ms"], activity["all"]["max_wait_ms"])
    require(
        0
        <= number(timed["wait_ms"])
        <= activity["all"]["mean_max_wait_ms"]
        <= 8 * timed["wait_ms"] + 1e-7
    )
    if not n:
        return
    by_step = {e["step"]: e for e in events}
    for event in events:
        require(0 <= integer(event["rank"]) < 8 and 1 <= event["late_ranks"] <= 8)
        require(integer(event["recycles"]) in range(4))
        subgroup = activity["by_recycles"][event["recycles"]]
        require(subgroup is not None)
        require(
            0
            <= number(event["wait_ms"])
            <= min(late["max_wait_ms"], subgroup["max_wait_ms"])
        )
        for arm in (*ARMS, "waiting", "peers"):
            measurement(event[arm])
        for key in ADDITIVE:
            close(
                event["receive"][key],
                (event["waiting"][key] + 7 * event["peers"][key]) / 8,
            )
        t = event["step"]
        neighbors = event["neighbors"]
        require(
            [integer(v["step"]) for v in neighbors]
            == [s for s in (t - 1, t + 1) if s in STEPS]
        )
        for neighbor in neighbors:
            other = by_step.get(neighbor["step"])
            late_here = number(neighbor["ready_minus_request_ms"]) > 0
            for key in ("waiting", "peers"):
                measurement(neighbor[key])
                if other and other["rank"] == event["rank"]:
                    require(late_here and neighbor[key] == other[key])
            if late_here:
                require(other is not None)
    for arm in ARMS:
        for key in ADDITIVE:
            close(late[arm][key], math.fsum(e[arm][key] for e in events) / n)


def validate(activity, pair, *, followup=False):
    crop = integer(activity["crop"])
    require(crop in PAIRS)
    _, depth, jobs = (FOLLOWUPS if followup else PAIRS)[crop]
    if followup and crop == 768:
        require(pair.get("receiver_loop") is True)
    else:
        require("receiver_loop" not in pair)
    require(
        [integer(j) for j in activity["jobs"]]
        == jobs
        == [integer(pair[arm]["job"]) for arm in ARMS]
    )
    require(integer(pair["crop"]) == crop and integer(pair["depth"]) == depth)
    require(
        integer(pair["world_size"]) == 8
        and integer(pair["updates"]) == 200
        and integer(pair["timed_updates"]) == len(STEPS)
    )
    total, cycles = activity["all"], activity["by_recycles"]
    group(total)
    require(total["updates"] == len(STEPS) and len(cycles) == 4)
    partition(total, [activity["ready"], activity["late"]])
    partition(total, cycles)
    check_events(activity, pair["receive"]["receiver"]["timed"])
    tokens = integer(pair["sync"]["timed_valid_tokens"])
    require(0 < tokens <= crop * 1440)
    for arm in ARMS:
        src, rank = pair[arm], total[arm]
        telemetry, power = src["telemetry"], src["power"]
        elapsed = number(src["timed_seconds"])
        pooled = len(STEPS) * rank["seconds"]
        require(pooled <= elapsed + 1e-5 and 0 < elapsed <= 8 * pooled + 1e-5)
        close(src["seconds_per_update"], elapsed / len(STEPS))
        require(integer(src["timed_valid_tokens"]) == tokens)
        close(src["valid_tokens_per_second"], tokens / elapsed)
        close(telemetry["joules"], rank["joules"] * 1440)
        close(telemetry["j_update"], rank["joules"] * 8)
        require(number(telemetry["watts"]) > 0 and number(power["limit_w"]) == 700)
        # Summary gauges average ranks equally. Pooled activity weights each
        # by its duration. The spread and longest rank bound the difference.
        slack = (elapsed + 1e-5) / pooled - 1
        spread = number(telemetry["gpu_spread"])
        require(0 <= spread <= 100 and 0 <= number(telemetry["gpu"]) <= 100)
        require(abs(telemetry["gpu"] - rank["activity_pct"]) <= spread * slack + 1e-7)
        if crop == 768:
            require(integer(power["updates"]) == 1440)
            require(
                abs(number(power["mean_counter_w"]) - rank["watts"])
                <= number(power["max_update_w"]) * slack + 1e-7
            )
    summary = pair["comparison"]
    require(
        integer(summary["matched_samples"]) == 1600
        and integer(summary["lr_updates"]) == 200
    )
    a, b = (pair[k]["seconds_per_update"] for k in ARMS)
    close(summary["seconds_saved_per_update"], a - b)
    close(activity["trainer_saved_ms"], 1000 * (a - b))
    close(summary["speedup"], a / b)
    close(summary["throughput_pct"], 100 * (a / b - 1))


def table(title, labels, rows):
    head = "".join(f'<th scope="col">{label}</th>' for label in labels)
    # A native caption inherits the width of the entire scrollable table.
    # Keep its accessible name and wrap the mobile copy at the page width.
    return f"""<div class="mobile-heading">
<div aria-hidden="true">{title}</div>
<span aria-hidden="true">↔</span> Scroll sideways to see all columns
</div>
<div class="scroll" tabindex="0" role="region" aria-label="{title}">
<table><caption>{title}</caption><thead><tr>{head}</tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>"""


def row(label, *cells):
    return (
        f'<tr><th scope="row">{label}</th>'
        + "".join(f"<td>{v}</td>" for v in cells)
        + "</tr>"
    )


def delays(activity):
    events = activity["late_events"]
    if not events:
        return "<p>All 1,440 deliveries were ready when requested.</p>"
    longest = max(events, key=lambda e: e["wait_ms"])
    a, b = (longest[k] for k in ARMS)
    highlight = f"""<p class="highlight">The longest wait shown occurred on update
<strong>{longest["step"]}</strong>. Mean rank time went from {a["seconds"]:.3f} s to
{b["seconds"]:.3f} s. GPU activity went from {a["activity_pct"]:.1f}% to
{b["activity_pct"]:.1f}%.</p>"""
    rows = []
    for e in events:
        a, b = e["waiting"], e["peers"]
        rows.append(
            row(
                e["step"],
                e["rank"],
                f"{e['wait_ms']:,.1f}",
                f"{a['activity_pct']:.1f}%",
                f"{b['activity_pct']:.1f}%",
                f"{a['watts']:.0f}",
                f"{b['watts']:.0f}",
                f"{e['sync']['seconds']:.3f} → {e['receive']['seconds']:.3f}",
            )
        )
    grid = table(
        "Late deliveries and GPU activity",
        (
            "Update",
            "Rank",
            "Wait ms",
            "Rank active",
            "Peers active",
            "Rank W",
            "Peers W",
            "Mean s · sync → receiver",
        ),
        rows,
    )
    return (
        grid
        + highlight
        + """<p class="note">The rank whose batch
became ready latest relative to its request is compared with the other seven on the
background run. Watts come from energy counters. Delivery order identifies the update
that consumed the batch. A wait can begin in an earlier update.</p>"""
    )


def panel(activity, pair, *, followup=False):
    validate(activity, pair, followup=followup)
    total, crop = activity["all"], pair["crop"]
    sync, receive = (total[k] for k in ARMS)
    scale = max(sync["seconds"], receive["seconds"])
    rows = []
    for arm, label in zip(ARMS, ("Synchronous", "Background"), strict=True):
        src, rank = pair[arm], total[arm]
        segments = "".join(
            f'<span style="width:{rank[key] / scale:.5%}"></span>'
            for key in ("active_s", "inactive_s")
        )
        rows.append(
            row(
                f"{label} · {src['job']}",
                f"{src['seconds_per_update']:.4f}",
                f"{src['valid_tokens_per_second']:.1f}",
                f"{rank['seconds']:.4f}"
                f'<div class="bar" aria-hidden="true">{segments}</div>',
                f"{rank['active_s']:.3f}",
                f"{rank['inactive_s']:.3f}",
                f"{rank['activity_pct']:.2f}%",
                f"{rank['watts']:.2f}",
                f"{src['telemetry']['watts']:.2f}",
            )
        )
    times = table(
        "Measured throughput and estimated GPU time per update",
        (
            "Delivery · job",
            "Trainer s",
            "Valid tokens/s",
            "Mean rank s",
            "Active s",
            "Inactive s",
            "Activity",
            "Counter W",
            "Gauge W",
        ),
        rows,
    )
    groups = []
    for key, label in (
        ("ready", "All ready"),
        ("late", "Any late"),
        ("all", "All updates"),
    ):
        if (g := activity[key]) is not None:
            groups.append(
                row(
                    label,
                    g["updates"],
                    f"{g['sync']['seconds']:.3f}",
                    f"{g['receive']['seconds']:.3f}",
                    f"{g['active_saved_ms']:+,.2f}",
                    f"{g['inactive_saved_ms']:+,.2f}",
                    f"{g['saved_ms']:+,.2f}",
                )
            )
    savings = table(
        "Mean rank time saved per update by background delivery",
        (
            "Batch readiness",
            "Updates",
            "Sync s",
            "Background s",
            "Active ms",
            "Inactive ms",
            "Total ms",
        ),
        groups,
    )
    activity_delta = receive["activity_pct"] - sync["activity_pct"]
    tag, label = str(crop), ""
    if followup:
        tag += "-repeat"
        label = " · Background first" if crop == 384 else " · Batched optimizer"
    return f"""
<section aria-labelledby="crop{tag}">
<h2 id="crop{tag}">{crop} tokens · Prefetch depth {pair["depth"]}{label}</h2>
<div class="strip">
<div>Throughput change<b>{pair["comparison"]["throughput_pct"]:+.2f}%</b></div>
<div>Trainer time saved<b>{activity["trainer_saved_ms"]:+.2f} ms</b></div>
<div>Activity change<b>{activity_delta:+.2f} pp</b></div>
<div>Counter power change<b>{receive["watts"] - sync["watts"]:+.2f} W</b></div>
</div>{times}
<p class="note"><span class="key active">Active</span>
<span class="key inactive">Inactive</span>
Both bars use the same time scale. Activity changes are in percentage points.</p>
{savings}
<p class="note">Readiness groups use the background run’s requests and the matching
updates on the synchronous run. Negative savings mean more time with the receiver.</p>
{delays(activity)}</section>"""


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Background delivery and GPU activity | OpenFold3</title>
<style>
*{box-sizing:border-box}body{max-width:1080px;margin:auto;padding:30px 24px;
font:16px/1.5 system-ui,sans-serif;color:#173246;background:#fbfcfc}
small{font-weight:700;letter-spacing:.1em;color:#14635d}
h1{font-size:clamp(26px,4vw,38px);letter-spacing:-.025em;margin:5px 0}
h2{font-size:21px;margin:18px 0 10px}p{margin:9px 0 14px;max-width:96ch}
.note{color:#455a69;font-size:14px}.strip{display:grid;grid-template-columns:repeat(4,1fr);
gap:12px;background:#e7f2f3;padding:14px 18px;border-radius:9px;font-size:14px}
.highlight{background:#fff4e8;border-left:4px solid #a84b0a;padding:8px 12px}
b{display:block;font-size:25px;line-height:1.3;font-variant-numeric:tabular-nums}
.mobile-heading{display:none}
.scroll{overflow-x:auto;margin-top:16px}.scroll:focus{outline:2px solid #007972}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
caption{font-size:16px;text-align:left;font-weight:700}td,th{white-space:nowrap;
border-bottom:1px solid #d6dfe2;padding:7px;text-align:right}
th:first-child{text-align:left}
thead{color:#48586b}.bar{display:flex;min-width:114px;height:12px;background:#e2eaee}
.key{margin-right:10px}.key:before{content:"";display:inline-block;width:14px;height:10px;
margin-right:5px}.active:before,.bar span:first-child{background:#00736d}
.inactive:before,.bar span:last-child{background:repeating-linear-gradient(120deg,
#a84b0a 0 3px,#ffd5a8 3px 5px)}section{padding:0 0 8px;border-bottom:1px solid #9eb5bf}
@media(max-width:680px){body{padding:16px}.strip{grid-template-columns:1fr 1fr}
b{font-size:20px}}
@media(max-width:600px){
.mobile-heading{display:block;margin-top:16px;color:#14635d;font-size:14px}
.mobile-heading div{color:#173246;font-size:16px;font-weight:700}
.mobile-heading span{font-weight:700;margin-right:4px}
.scroll{margin-top:4px}
caption{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
th:first-child{position:sticky;left:0;max-width:125px;white-space:normal;
background:#fbfcfc;box-shadow:1px 0 #d6dfe2}}
</style></head>
<body><main><small>OPENFOLD3 · ONE NODE · EIGHT H100 GPUS</small>
<h1>Background delivery and GPU activity</h1>
<p>Each pair compares two runs on the same GPUs and ordered inputs. Updates 221–400
provide 1,440 rank measurements per run. Trainer time per update uses
the slowest rank’s total divided by 180. Rank time averages all eight GPUs.</p>
PANELS
<footer><h2>Reading the measurements</h2>
<p>Active seconds integrate the sampled GPU activity percentage over rank time.
Inactive seconds are the remainder. Counter watts divide total board energy by
total rank time. Gauge watts average the time-weighted power readings of each GPU.</p>
<p>High peer activity can include synchronization waits. These readings cannot
identify kernels or isolate time lost to late batches. Each result describes
one pair of runs.</p></footer></main></body></html>"""


def summary(crop, comparisons):
    """Compare within each matched pair. Cross-pair changes are descriptive."""
    (first, base), (second, repeat) = comparisons
    require(base["sync"]["timed_valid_tokens"] == repeat["sync"]["timed_valid_tokens"])
    for a, b in zip(first["by_recycles"], second["by_recycles"], strict=True):
        require((a is None and b is None) or (a and b and a["updates"] == b["updates"]))
    if crop == 384:
        require(base["cpu_job"] == repeat["cpu_job"])
        require(
            base["candidate_traffic_per_run"] == repeat["candidate_traffic_per_run"]
        )
        names = ("Sync first", "Background first")
        note = "Each pair uses its own control. The second pair reverses the order."
    else:
        require(base["reference_job"] == repeat["reference_job"] == 9310)
        names = ("Stock optimizer", "Batched optimizer")
        note = "Both runs in pair two batch optimizer work. Boards may differ by pair."
    rows = []
    for name, (_, pair) in zip(names, comparisons, strict=True):
        cells = []
        for arm in ARMS:
            src = pair[arm]
            preclip, power = src["preclip"], src["power"]
            require(
                integer(preclip["count"]) == 1600 and number(preclip["threshold"]) == 10
            )
            clips = integer(preclip["above_threshold"])
            full = integer(power["full_activity" if crop == 384 else "full_gpu"])
            hot = integer(power["full_and_90pct" if crop == 384 else "full_near_limit"])
            samples = integer(power["samples"])
            require(0 <= clips <= 1600 and 0 <= hot <= full <= samples and samples > 0)
            cells.append(
                (f"{src['seconds_per_update']:.3f}", f"{clips}", f"{hot / samples:.1%}")
            )
        rows.append(
            row(
                name,
                f"{pair['comparison']['throughput_pct']:+.2f}%",
                *(" → ".join(x) for x in zip(*cells, strict=True)),
                1440 - pair["receive"]["receiver"]["timed"]["ready"],
            )
        )
    return (
        table(
            f"{crop} tokens · Synchronous → background",
            (
                "Pair",
                "Throughput",
                "Trainer s",
                "Preclip >10",
                "Full and ≥630 W",
                "Late draws",
            ),
            rows,
        )
        + f"""<p class="note">{note} Power shares count timed samples at
100% GPU activity and at least 630 W on a 700 W limit. Preclip counts include
all 1,600 draws. Late draws count the 1,440 timed deliveries.</p>"""
    )


def report(
    folder=ROOT, *, include_768=False, include_reverse=False, include_loop=False
):
    def read(name):
        return json.loads((folder / name).read_bytes(), object_pairs_hook=unique)

    panels = []
    for crop in (384, 768) if include_768 or include_loop else (384,):
        activity = read(f"receiver-activity-{crop}.json")
        require(activity["crop"] == crop)
        base = activity, read(PAIRS[crop][0])
        original = panel(*base)
        if (crop == 384 and include_reverse) or (crop == 768 and include_loop):
            suffix = "reverse" if crop == 384 else "loop"
            other = (
                read(f"receiver-activity-{crop}-{suffix}.json"),
                read(FOLLOWUPS[crop][0]),
            )
            require(other[0]["crop"] == crop)
            added = panel(*other, followup=True)
            panels.extend((summary(crop, (base, other)), original, added))
        else:
            panels.append(original)
    return PAGE.replace("PANELS", "".join(panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-768", action="store_true")
    parser.add_argument("--include-reverse", action="store_true")
    parser.add_argument("--include-loop", action="store_true")
    try:
        print(report(**vars(parser.parse_args())))
    except (KeyError, OSError, TypeError, ValueError, OverflowError):
        parser.exit(2, "Receiver report inputs are missing or inconsistent\n")
