"""Estimate the budget for compiling the two Hopper extensions during training.

Reuses the two verified, separately timed TurboPairFormer comparisons. This
offline model does not compile, import, change or run any GPU code.
"""

import math
from typing import NamedTuple

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import tpf_dual_clock as clocks
from scripts.openbind.profiling import tpf_dual_power as power
from scripts.openbind.profiling.hopper_checks import finite, require

CASES = {42: (card.DUAL, "repeat-rKlwWhc3"), 43: (card.SEED_DUAL, "repeat-E0bUbhVd")}
STOPS = (250, 265, 280, 310)


class Schedule(NamedTuple):
    allocation: float
    build: float
    warmup: float
    all_updates: float
    control: list
    trial: list


def load(seed, root):
    spec, campaign = CASES[seed]
    pair = card.read(root / (spec.timing + ".json"))
    timing = card.read(root / (spec.panel + "-clock.json"))
    sensors = card.read(root / (spec.panel + "-power.json"))
    clocks.validate(timing, campaign, list(spec.jobs), root=root, seed43=seed == 43)
    power.validate(sensors, root, seed43=seed == 43)
    a, b = timing
    require(
        spec.roles == ("original", "tiles")
        and a["job"] == spec.jobs[0]
        and b["job"] == spec.jobs[1]
        and a["build_s"] == 0 < b["build_s"]
        and sensors["columns"][4] == "seconds"
    )
    values = []
    for name in spec.roles:
        rows = [[v[4] for v in board] for board in sensors[name]]
        require(len(rows) == 8 and all(len(r) == 180 for r in rows))
        require(abs(max(map(math.fsum, rows)) - pair[name]["timed_seconds"]) <= 180e-6)
        values.append(rows)
    return Schedule(
        a["allocation_s"],
        b["build_s"],
        pair["original"]["warmup_seconds"],
        a["all_updates_s"],
        *values,
    )


def bounds(warmup, total, prefix, suffix, tolerance=0.0):
    """Bound max(w_i+p_i) using known max(w_i) and max(w_i+p_i+s_i)."""
    require(
        finite(warmup)
        and finite(total)
        and 0 < warmup < total
        and finite(tolerance)
        and tolerance >= 0
        and len(prefix) == len(suffix) > 0
        and all(finite(t) and t >= 0 for t in (*prefix, *suffix))
    )
    # The rank with the largest warmup may differ from the one with the
    # largest prefix. Neither can exceed the full elapsed maximum.
    lo = max(warmup + min(prefix), total - max(suffix)) - tolerance
    hi = min(warmup + max(prefix), total - min(suffix)) + tolerance
    require(lo <= hi)
    return lo, hi


def project(run, stop, *, build_factor=1.0, slowdown=0.0, handoff=0.0):
    """Fixed boundary, one barrier. Include any part of the build still due."""
    require(
        type(stop) is int
        and 220 <= stop < 400
        and finite(build_factor)
        and build_factor > 0
        and all(finite(v) and v >= 0 for v in (slowdown, handoff))
        and 0 < run.all_updates < run.allocation
        and run.build > 0
    )
    i = stop - 220
    prefix = [math.fsum(r[:i]) for r in run.control]
    suffix = [math.fsum(r[i:]) for r in run.control]
    before, after = bounds(run.warmup, run.all_updates, prefix, suffix, 180e-6)
    trial_tail = max(math.fsum(r[i:]) for r in run.trial)
    build = build_factor * run.build
    wait = max(0, build - (1 + slowdown) * after)
    # Charge the longer prefix and reselect the slowest rank for the suffix.
    saving = run.all_updates - ((1 + slowdown) * after + wait + handoff + trial_tail)
    require(run.allocation - saving > 0)
    return dict(
        first=stop + 1,
        lo=before,
        hi=after,
        headroom=before - build,
        wait=wait,
        saving=saving,
        gain=100 * saving / (run.allocation - saving),
        budget=saving - run.allocation / 101,
    )


def report(root=card.ROOT):
    runs = {s: load(s, root) for s in CASES}
    lines = [
        "# Can training start while the Hopper extensions compile?",
        "",
        "Two historical runs compiled attention and multiplication serially "
        "before starting training. The proposal starts the same private build "
        "alongside update 201, runs installed kernels through a fixed boundary "
        "and changes both together on every rank. No artifacts cross jobs.",
        "",
        "## Measured inputs",
        "",
        "| Seed | Installed job | Modified job | Build s | Control allocation s "
        "| First 20 updates s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s, (spec, _) in CASES.items():
        r = runs[s]
        lines.append(
            f"| {s} | [{spec.jobs[0]}]({spec.timing}.json) | "
            f"[{spec.jobs[1]}]({spec.panel}-power.json) | "
            f"[{r.build:.2f}]({spec.panel}-clock.json) | {r.allocation} | "
            f"{r.warmup:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Estimates for a 200-update allocation",
            "",
            "Start gives the first modified update. Margin measures the shortest "
            "plausible installed prefix minus build time. Savings charge any remaining "
            "build time at the boundary. The 1% budget is the additional cost allowed "
            "for checks, loading, switching and contention while retaining a 1% "
            "gain over the installed job. A negative budget misses the target.",
            "",
            "| Seed | Start | Prefix s | Build margin s | Saved s | Full gain "
            "| 1% budget s |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for stop in STOPS:
        for s, r in runs.items():
            p = project(r, stop)
            lines.append(
                f"| {s} | {p['first']} | {p['lo']:.2f}–{p['hi']:.2f} "
                f"| {p['headroom']:+.2f} | {p['saving']:+.2f} | "
                f"{p['gain']:+.2f}% | {p['budget']:+.2f} |"
            )
    lines.extend(
        [
            "",
            "## Sensitivity at a fixed boundary after update 265",
            "",
            "Each additional cost below is hypothetical. Prefix slowdown applies to "
            "the whole installed prefix, even if compilation ends sooner. The last "
            "row charges all three costs together.",
            "",
            "| Build factor | Prefix slowdown | Handoff s | Seed 42 | Seed 43 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for factor, slow, fee in (
        (1, 0, 0),
        (1.25, 0, 0),
        (1.5, 0, 0),
        (1, 0.02, 0),
        (1, 0, 5),
        (1.25, 0.02, 5),
    ):
        gains = [
            project(r, 265, build_factor=factor, slowdown=slow, handoff=fee)["gain"]
            for r in runs.values()
        ]
        lines.append(
            f"| {factor:.2f}× | {slow:.0%} | {fee} | {gains[0]:+.2f}% | "
            f"{gains[1]:+.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Assumptions",
            "",
            "For each job the original timing report takes the slowest cumulative "
            "rank. Per-rank warmup times are unavailable. Bound the installed prefix "
            "from both ends using the largest warmup plus the range of elapsed "
            "timed prefix durations, and the largest full run minus the range of "
            "installed suffix durations. Intersect the ranges and allow 1 µs per "
            "timed rank update for clock alignment. Use the longer bound in the "
            "projection. For the modified suffix reselect the slowest rank.",
            "",
            "This assumes unchanged per-rank work, initial build duration and "
            "control costs outside the 200 updates unless explicitly varied. "
            "Separate traces cannot establish the effect of CPU contention, GPU "
            "context changes, new compilation, graph invalidation or numerical "
            "continuity at a switch. The two seeds also reverse launch order.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
