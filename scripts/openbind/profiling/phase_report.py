"""Read the anonymous aggregate and print a phase and power breakdown."""

import json
import math
from itertools import pairwise
from statistics import mean, median

from scripts.openbind.profiling import phase_clock, phase_energy, rerun, shape_report
from scripts.openbind.profiling.hopper_checks import unique


def require(ok):
    if not ok:
        raise ValueError("Inconsistent phase report")


def calibration(data):
    """How often do adjacent and four-tick deltas agree with direct readings?"""
    record = shape_report.receipt(
        data, 9332, "shape-sustain", shape_report.sustain.validate
    )
    lines = []
    for stride in (1, 4):
        for add in (False, True):
            points = []
            for run in record["windows"]:
                if (run["tflops"] is None) != add:
                    continue
                samples = run["samples"]
                for i in range(0, len(samples) - stride, stride):
                    window = samples[i : i + stride + 1]
                    a, b = window[0], window[-1]
                    dt = b["energy_ns"] - a["energy_ns"]
                    watts = 1e6 * (b["energy_mj"] - a["energy_mj"]) / dt
                    direct = sum(
                        (y["power_ns"] - x["power_ns"])
                        * (x["power_mw"] + y["power_mw"])
                        / 2000
                        for x, y in pairwise(window)
                    ) / (b["power_ns"] - a["power_ns"])
                    points.append((dt / 1e6, watts, direct))
            count = len(points)
            over = sum(w >= 630 for _, w, _ in points)
            high = sum(d >= 630 for _, _, d in points)
            diff = median(abs(w - d) for _, w, d in points)
            kind = "Add" if add else "Matrix"
            lines.append(
                f"| {kind} | {mean(t for t, _, _ in points):.0f} | {over}/{count} "
                f"| {high}/{count} | {diff:.1f} |"
            )
    return lines


def validate(q):
    require(
        type(q["nodes"]) is type(q["per_node"]) is int
        and (q["nodes"], q["per_node"]) in ((1, 8), (2, 4))
    )
    require(q["core_sha256"] == rerun.PHASE_CORE and q["reference_job"] == 9310)
    require(type(q["job"]) is int and q["job"] > 9310 and q["limit_w"] == 700)
    require((q["first"], q["last"], q["rank_updates"]) == (221, 244, 192))
    require(q["verified_draws"] == 352 and q["compiled_calls"] == 11264)
    ranks = q["ranks"]
    require([r["rank"] for r in ranks] == list(range(8)))
    for r in ranks:
        require(
            80 <= r["median_sample_ms"] <= 150
            and r["max_sample_ms"] <= 3 * r["median_sample_ms"]
        )
        require(abs(r["drift_ms"]) + 2 * r["uncertainty_ms"] <= r["median_sample_ms"])
        require(r["trainer_seconds"] > 0 and r["reference_seconds"] > 0)
        require(0 < r["sampled_peak_used_gib"] <= 81)
        for source in ("peaks", "reference_peaks"):
            for step in (201, 244):
                require(
                    0
                    < r[source][f"allocated_{step}_gib"]
                    <= r[source][f"reserved_{step}_gib"]
                    <= 81
                )
    total, phases = q["total"], q["phases"]
    require(
        {"loss", "backward", "adam"}
        <= phases.keys()
        <= phase_clock.LABELS | {"unassigned"}
    )
    for k in ("seconds", "samples", "joules"):
        require(math.isclose(total[k], sum(r[k] for r in ranks)))
    for k in ("seconds", "joules", "alignment_seconds", *phase_energy.POINTS):
        require(math.isclose(total[k], sum(r[k] for r in phases.values())))
    for k in phase_energy.GAUGES:
        require(
            math.isclose(
                total["seconds"] * total[k],
                sum(r[k] * r["seconds"] for r in phases.values()),
                abs_tol=1e-7,
            )
        )
    for v in (total, *phases.values()):
        require(
            v["seconds"] > 0 and math.isclose(v["watts"] * v["seconds"], v["joules"])
        )
        require(
            0
            <= v["full_and_90pct"]
            <= min(v["full_activity"], v["at_90pct"])
            <= max(v["full_activity"], v["at_90pct"])
            <= v["samples"]
        )
        require(
            0
            <= v["sustained_intervals"]
            <= v["sustained_seconds"]
            <= v["seconds"] + 1e-7
        )
        a, b, both = [
            v[f"sustained_{k}_at_90pct"] for k in ("counter", "direct", "both")
        ]
        require(0 <= both <= min(a, b) and a + b - both <= v["sustained_intervals"])
        require(len(v["alignment_w"]) == 3)
        require(
            all(
                x is None
                if v["alignment_seconds"] == 0
                else math.isfinite(x) and x >= 0
                for x in v["alignment_w"]
            )
        )
    windows = q["sync_windows"]
    require(
        [(w["node"], w["step"]) for w in windows]
        == [(n, s) for n in range(q["nodes"]) for s in range(221, 245)]
    )
    for w in windows:
        for key in ("host", "stream"):
            v = w[key]
            require(0 <= v["common_ms"] <= v["shortest_ms"] <= v["mean_ms"] + 1e-8)
            require(
                0
                <= v["late_to_last_exit_ms"] - v["common_ms"]
                <= v["exit_spread_ms"] + 1e-8
            )
    sync_ms = phases["_sync_and_average_grads"]["seconds"] * 1000 / 192
    require(
        math.isclose(
            sync_ms, mean(w["stream"]["mean_ms"] for w in windows), abs_tol=1e-6
        )
    )


def receiver_comparison(q, control):
    """Compare two instrumented prefixes, using the same clean reference."""
    validate(control)
    require(control["job"] == 9333 and q["job"] != control["job"])
    require(q["nodes"] == control["nodes"] == 1 and "receiver" not in control)
    for a, b in zip(q["ranks"], control["ranks"], strict=True):
        require(a["reference_seconds"] == b["reference_seconds"])
    r = q["receiver"]
    lines = [
        "",
        "## Background receipt of worker batches",
        "",
        "The worker produces batches in the original order. The receiver thread "
        "reconstructs CPU tensors while the trainer runs. Ready counts deliveries "
        "already reconstructed at the request. Wait measures the trainer’s CPU "
        "handoff. It can overlap device work. A negative offset means ready early.",
        "",
        "| Window | Unpinned tensors | Ready batches | Mean ms | Median ms | P95 ms | "
        "Max ms | Median ready − request ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, n in (("warmup", 160), ("timed", 192)):
        w = r[name]
        require(all(type(w[k]) is int for k in ("deliveries", "unpinned", "ready")))
        require(w["deliveries"] == n <= w["unpinned"] and 0 <= w["ready"] <= n)
        require(0 <= w["median_wait_ms"] <= w["p95_wait_ms"] <= w["max_wait_ms"])
        require(0 <= w["wait_ms"] <= w["max_wait_ms"])
        require(all(type(x) in (int, float) and math.isfinite(x) for x in w.values()))
        lines.append(
            f"| {name} | {w['unpinned']:,} | {w['ready']}/{n} | {w['wait_ms']:.3f} | "
            f"{w['median_wait_ms']:.3f} | {w['p95_wait_ms']:.3f} | "
            f"{w['max_wait_ms']:.3f} | {w['median_ready_minus_request_ms']:.1f} |"
        )
    limit = r["min_fd_limit"]
    require(r["max_open_fds"] > 0 and (limit is None or limit > 0))
    require(r["min_free_shm_gib"] >= 0 and r["peak_trainer_gib"] > 0)
    lines.extend(
        [
            "",
            f"Maximum sampled open descriptors {r['max_open_fds']:,}. "
            f"Smallest finite limit {limit if limit is not None else 'unavailable'}. "
            f"Minimum sampled free shared memory {r['min_free_shm_gib']:.2f} GiB. "
            f"Highest recorded trainer RSS {r['peak_trainer_gib']:.2f} GiB. "
            "Snapshots can miss transient pressure.",
            "",
            "Both profiles cover updates 221–244. Compare the stream wait below "
            "with the CPU handoff above separately. Sync includes waiting for other "
            "ranks. Use clean repeats to measure sustained performance.",
            "",
            f"| Metric | [9333](stack-compile-768-phases.md) | Receiver {q['job']} |",
            "|---|---:|---:|",
        ]
    )
    rows = (control, q)
    for name in (
        "total",
        "wait",
        "pairformer_stack",
        "backward",
        "_sync_and_average_grads",
    ):
        values = [x["total"] if name == "total" else x["phases"][name] for x in rows]
        lines.append(
            f"| `{name}` ms | "
            + " | ".join(f"{v['seconds'] * 1000 / 192:,.1f}" for v in values)
            + " |"
        )
    for name, key in (("Activity %", "activity_pct"), ("Energy W", "watts")):
        lines.append(
            f"| {name} | " + " | ".join(f"{x['total'][key]:.1f}" for x in rows) + " |"
        )
    lines.append(
        "| ≥1 s at ≥630 W by both measures | "
        + " | ".join(
            f"{x['total']['sustained_both_at_90pct']}/{x['total']['sustained_intervals']}"
            for x in rows
        )
        + " |"
    )
    return lines


def render(q, sustain, control=None):
    validate(q)
    require(("receiver" in q) == (control is not None))

    def avg(k):
        return mean(r[k] for r in q["ranks"])

    timed, clean = (avg(k) / 24 for k in ("trainer_seconds", "reference_seconds"))
    total = q["total"]
    placement = f"{q['nodes']}×{q['per_node']}"
    source = "stack-compile-768-phases" + ("-2x4" if q["nodes"] == 2 else "")
    if control is not None:
        source += "-receiver"

    def highwater(key, step):
        return max(r["peaks"][f"{key}_{step}_gib"] for r in q["ranks"])

    rows = sorted(q["phases"].items(), key=lambda p: -p[1]["seconds"])
    lines = [
        "# H100 activity by training phase at 768 tokens",
        "",
        f"Job {q['job']} ran on {placement} H100s with a 700 W limit. "
        "All 352 draws and 11,264 "
        "compiled calls in the 44-update prefix matched job 9310. Updates 221–244 "
        "contribute 192 rank-updates. The trainer averaged "
        f"{timed:.4f} s per update vs {clean:.4f} s over the same reference prefix "
        f"({100 * (timed / clean - 1):+.2f}% time). "
        "Different boards, timing events and a final device drain can change that "
        "comparison. "
        "Use the clean runs for speed claims.",
        "",
        f"The monitor sampled every {avg('median_sample_ms'):.1f} ms on average "
        "across rank medians. "
        f"Maximum gap {max(r['max_sample_ms'] for r in q['ranks']):.1f} ms. "
        f"Maximum end-to-end drift {max(abs(r['drift_ms']) for r in q['ranks']):.2f} "
        "ms. "
        "Largest calibration half-width "
        f"{max(r['uncertainty_ms'] for r in q['ranks']):.2f} ms.",
        "",
        f"Maximum allocated and reserved memory was {highwater('allocated', 201):.2f} "
        f"and {highwater('reserved', 201):.2f} GiB at 201, "
        f"{highwater('allocated', 244):.2f} and {highwater('reserved', 244):.2f} GiB "
        "through 244. The monitor’s largest device reading across the full probe "
        f"was {max(r['sampled_peak_used_gib'] for r in q['ranks']):.2f} GiB. "
        "These measurements leave free memory at each collective unresolved.",
        *(receiver_comparison(q, control) if control is not None else []),
        "",
        "## Time and power",
        "",
        "Each current-stream interval goes to its innermost phase. These intervals "
        "include "
        "submission gaps, waits and work overlapping other streams. Times are rank "
        "means. "
        "Activity is the monitor’s time-weighted GPU reading. The two power "
        "estimates use "
        "cumulative energy and direct readings. The range shifts the energy "
        "measurement "
        "by one sampling period in either direction, with common coverage. It measures "
        "sensitivity and leaves sensor lag unresolved.",
        "",
        "| Phase | ms/update | Time | Activity | Energy W | Direct W | Shifted W | "
        "Full activity and ≥630 W | Both ≥630 W for ≥1 s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, v in [("All", total), *rows]:
        shifts = [w for w in v["alignment_w"] if w is not None]
        bounds = shape_report.span(shifts) if shifts else "—"
        long = v["sustained_intervals"]
        hit = f"{v['sustained_both_at_90pct']}/{long}" if long else "—"
        seconds = v["seconds"]
        lines.append(
            f"| `{label}` | {seconds * 1000 / 192:,.1f} | "
            f"{seconds / total['seconds']:.1%} "
            f"| {v['activity_pct']:.1f}% | {v['watts']:.0f} | {v['direct_w']:.0f} "
            f"| {bounds} | {v['full_and_90pct']:,}/{v['samples']:,} | {hit} |"
        )
    lines.extend(
        [
            "",
            "The last column counts disjoint intervals of at least one second "
            "wholly inside "
            "a span where both power averages clear 630 W. A dash means no such "
            "window fit. "
            "The full-run count allows intervals across phase boundaries. Short "
            "phases can "
            "inherit readings from their neighbors. Avoid using their power to rank "
            "kernels.",
            "",
            "## Gradient synchronization",
            "",
            "Each column averages 24 updates on one machine. The common interval "
            "starts "
            "when the last rank enters and ends when the first leaves, floored at "
            "zero. "
            "The wrapper includes local work. The clocks describe overlapping "
            "activity. Each host uses its own clock. On two hosts, even the "
            "shortest local interval can include a wait on remote ranks.",
            "",
            "| Timeline | Arrival spread ms | Mean duration ms | Shortest ms | "
            "Common ms | Last entry to last exit ms | Exit spread ms |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for node, key in ((n, k) for n in range(q["nodes"]) for k in ("host", "stream")):
        values = [w[key] for w in q["sync_windows"] if w["node"] == node]
        names = (
            "arrival_spread_ms",
            "mean_ms",
            "shortest_ms",
            "common_ms",
            "late_to_last_exit_ms",
            "exit_spread_ms",
        )
        lines.append(
            f"| {key} {node} | "
            + " | ".join(f"{mean(v[n] for v in values):.2f}" for n in names)
            + " |"
        )
    lines.extend(
        [
            "",
            "## Why the one-second check matters",
            "",
            "In the independent [sustained calibration](shape-power.md) on one H100, "
            "adjacent increments can reverse the power classification. Rebinning "
            "the same "
            "samples in groups of four intervals gives this sensitivity check. "
            "Direct readings and energy counters have slightly different timestamp "
            "pairs.",
            "",
            "| Operation | Mean interval ms | Energy ≥630 W | Direct ≥630 W | "
            "Median absolute gap W |",
            "|---|---:|---:|---:|---:|",
            *calibration(sustain),
            "",
            f"[Anonymous phase data]({source}.json) · "
            "[Calibration](shape-sustain.json)",
        ]
    )
    return "\n".join(lines)


def report(folder=shape_report.ROOT, *, two_nodes=False, receiver=False):
    def read(name):
        return json.loads(
            (folder / f"{name}.json").read_bytes(), object_pairs_hook=unique
        )

    require(not (two_nodes and receiver))
    base = "stack-compile-768-phases"
    q = read(base + ("-2x4" if two_nodes else "-receiver" if receiver else ""))
    require(q["nodes"] == 1 + two_nodes)
    return render(q, read("shape-sustain"), read(base) if receiver else None)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--two-nodes", action="store_true")
    mode.add_argument("--receiver", action="store_true")
    print(report(**vars(parser.parse_args())))
