"""Recheck and present anonymous control-first 384-token phase diagnostics."""

import json
import math
import sys

from scripts.openbind.profiling import phase_energy, phase_followup, zip_phase_clock
from scripts.openbind.profiling.hopper_checks import unique
from scripts.openbind.profiling.phase_skew import SYNC

require = phase_followup.require
COLUMNS = ("seconds", "joules", *phase_energy.POINTS)
LABELS = zip_phase_clock.LABELS | {"unassigned"}


def close(x, y):
    require(math.isclose(x, y, abs_tol=1e-6))


def check_arm(arm):
    require(arm["rank_updates"] == 1440 and arm["limit_w"] == 700)
    total, phases, sync = arm["total"], arm["phases"], arm["sync"]
    rows = arm["calibration"]
    require([r["rank"] for r in rows] == list(range(8)))
    for row in rows:
        p = row["period_ms"]
        require(80 <= p <= 150 and p <= row["max_gap_ms"] <= 3 * p)
        require(abs(row["drift_ms"]) + 2 * row["uncertainty_ms"] <= p)
    for key in ("seconds", "samples"):
        close(sum(row[key] for row in rows), total[key])
    require(
        {"gc_collect", "wait", "backward", SYNC, "adam", "loss"}
        <= phases.keys()
        <= LABELS
    )
    for key in COLUMNS:
        close(sum(p[key] for p in phases.values()), total[key])
    for p in [total, *phases.values()]:
        require(p["seconds"] > 0 and 0 <= p["activity_pct"] <= 100)
        close(p["seconds"] * 1000 / 1440, p["ms_per_rank_update"])
        close(p["watts"] * p["seconds"], p["joules"])
        require(
            0
            <= p["full_and_90pct"]
            <= min(p["at_90pct"], p["full_activity"])
            <= max(p["at_90pct"], p["full_activity"])
            <= p["samples"]
        )
        require(0 <= p["sustained_both_at_90pct"] <= p["sustained_intervals"])
        require(len(p["alignment_w"]) == 3)
    for key in phase_energy.GAUGES:
        close(
            sum(v[key] * v["seconds"] for v in phases.values()),
            total[key] * total["seconds"],
        )
    require(arm["gc"]["calls"] == 128)
    close(
        14 * arm["gc"]["scheduled_ms"] + arm["gc"]["double_tail_ms"],
        180 * phases["gc_collect"]["ms_per_rank_update"],
    )
    close(phases[SYNC]["ms_per_rank_update"], sync["stream"]["mean_ms"])
    arrival = sync["phases"]
    require(arrival.keys() <= ((LABELS - {SYNC}) | {"carry"}) and "carry" in arrival)
    for p in arrival.values():
        close(p["latest_ms"] - p["mean_ms"], p["latest_minus_mean_ms"])
        require(-1e-6 <= p["half_cost_ms"] <= p["removed_ms"] + 1e-6)
    close(
        sum(p["latest_minus_mean_ms"] for p in arrival.values()),
        sync["latest_minus_mean_ms"],
    )
    close(
        sum(p["latest_minus_first_ms"] for p in arrival.values()),
        sync["stream"]["arrival_spread_ms"],
    )


def validate(data):
    require(
        phase_followup.numeric(data)
        and set(data) == {"version", "first", "last", "baseline", "candidate"}
    )
    require((data["version"], data["first"], data["last"]) == (1, 221, 400))
    a, b = data["baseline"], data["candidate"]
    require(all(type(x["job"]) is int for x in (a, b)) and 0 < a["job"] < b["job"])
    for arm in (a, b):
        check_arm(arm)


def render(data):
    validate(data)
    a, b = data["baseline"], data["candidate"]
    out = [
        "# Where the 384-token run spends time",
        "",
        f"Jobs {a['job']} and {b['job']}, control then retention. "
        "Each uses 8 H100s, depth 12, background delivery and scheduled collections. "
        "Each has 1,440 calibrated rank updates across steps 221–400. "
        "Use clean jobs for throughput. These runs include clock and sensor overhead.",
        "",
        "## Exclusive stream time",
        "",
        "Milliseconds per rank update include submission "
        "gaps. Positive savings favor retention. "
        "Activity and power cover the whole board, including work on other streams.",
        "",
        "| Phase | Control ms | Retained ms | Saved "
        "ms | Active % C / R | Counter W C / R |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def row(k, x, y):
        u, v = x["ms_per_rank_update"], y["ms_per_rank_update"]
        return (
            f"| {k} | {u:.2f} | {v:.2f} | {u - v:+.2f} | "
            f"{x['activity_pct']:.1f} / {y['activity_pct']:.1f} "
            f"| {x['watts']:.0f} / {y['watts']:.0f} |"
        )

    x, y = a["phases"], b["phases"]
    empty = dict.fromkeys(("ms_per_rank_update", "activity_pct", "watts"), 0)
    names = sorted(
        set(x) | set(y), key=lambda k: (-x.get(k, empty)["ms_per_rank_update"], k)
    )
    for key in names:
        out.append(row(f"`{key}`", x.get(key, empty), y.get(key, empty)))
    out.append(row("Total", a["total"], b["total"]))
    for label, arm in (("Control", a), ("Retention", b)):
        t = arm["total"]
        s = arm["sync"]
        r = arm["calibration"]
        g = arm["gc"]
        out.extend(
            [
                "",
                f"## {label}",
                "",
                f"Mean activity {t['activity_pct']:.1f}% and "
                f"{t['watts']:.0f} W per GPU at a 700 W limit. "
                f"{t['full_and_90pct']:,} of {t['samples']:,} "
                "samples read 100% active and at least 630 W. "
                "Both power sources averaged at least 630 W "
                f"over {t['sustained_both_at_90pct']:,} of "
                f"{t['sustained_intervals']:,} nonoverlapping "
                "intervals lasting at least a second.",
                "",
                "Median sample periods ranged from "
                f"{min(v['period_ms'] for v in r):.1f} to "
                f"{max(v['period_ms'] for v in r):.1f} "
                "ms. Maximum absolute clock drift "
                f"{max(abs(v['drift_ms']) for v in r):.2f} "
                "ms. A scheduled collection averaged "
                f"{g['scheduled_ms']:.1f} ms. The final double "
                f"collection took {g['double_tail_ms']:.1f} ms.",
                "",
                "Gradient sync entries spanned "
                f"{s['stream']['arrival_spread_ms']:.1f} ms on average. "
                "The latest rank arrived "
                f"{s['latest_minus_mean_ms']:.1f} ms after the mean. "
                f"All ranks shared {s['stream']['common_ms']:.1f} "
                "ms inside the wrapper. "
                "This includes local work.",
                "",
                "| Phase | Last − mean, ms | Saving if cost "
                "halved, ms | Saving at median cap, ms |",
                "|---|---:|---:|---:|",
            ]
        )
        for k, v in sorted(
            s["phases"].items(), key=lambda item: (-item[1]["half_cost_ms"], item[0])
        ):
            out.append(
                f"| `{k}` | {v['latest_minus_mean_ms']:+.2f} | "
                f"{v['half_cost_ms']:.2f} | {v['cap_to_median_ms']:.2f} |"
            )
    out.extend(
        [
            "",
            "Each sensitivity changes one phase and "
            "reselects the latest rank at every update. "
            "Other durations stay fixed. Do not add these "
            "hypothetical savings. The interval begins "
            "at the previous sync exit or first clock anchor "
            "and excludes work after the final sync. "
            "Power estimates for short spans are sensitive "
            "to alignment. Check the three one-period "
            "offsets in the JSON before interpreting them.",
        ]
    )
    return "\n".join(out)


if __name__ == "__main__":
    print(render(json.load(sys.stdin, object_pairs_hook=unique)))
