"""Compare 24 updates including the common drain and timed checkpoint callbacks.

Pass CONTROL_JOB CONTROL.json SCHEDULED_JOB SCHEDULED.json. Rank sums of
pauses include simultaneous work. The elapsed denominator is the longest
cumulative rank time, keeping the same rank for the entire window.
"""

import argparse
import json
from pathlib import Path
from statistics import fmean, median

from scripts.openbind.profiling import gc_cadence
from scripts.openbind.profiling.hopper_checks import require, unique


def summarize(data, job, role):
    require(role in gc_cadence.PINS)
    rows = gc_cadence.validate(data, job, role)["cadence"]
    elapsed = max(r["elapsed_s"] for r in rows)
    full = [v for r in rows for _, v in r["full"]]
    require(
        all(
            221 <= step <= 244 and 0 < ms < 120000
            for r in rows
            for step, ms in r["full"]
        )
    )
    phases = {}
    for i, step in enumerate((220, 232, 244)):
        items = [r["calls"][i] for r in rows]
        times = [sum(n for n, _ in x["calls"]) / 1e6 for x in items]
        phases[str(step)] = dict(
            forced_calls=sum(len(x["calls"]) for x in items),
            median_rank_ms=median(times),
            maximum_rank_ms=max(times),
            total_objects_collected=sum(c for x in items for _, c in x["calls"]),
            max_rss_gib=max(x["rss_kib"] for x in items) / 2**20,
            max_allocated_gib=max(x["allocated"] for x in items) / 2**30,
            max_reserved_gib=max(x["reserved"] for x in items) / 2**30,
        )
    forced = sum(phases[k]["forced_calls"] for k in ("232", "244"))
    return dict(
        job=job,
        helper_sha256=gc_cadence.PINS[role],
        steps=24,
        seconds=elapsed,
        step_ms=1000 * elapsed / 24,
        average_rank_step_ms=[
            1000 * fmean(v) for v in zip(*(r["steps_s"] for r in rows), strict=True)
        ],
        full_collections=len(full),
        unscheduled_full_collections=len(full) - forced,
        full_rank_ms=sum(full),
        median_collection_ms=median(full),
        phases=phases,
    )


def compare(a, b):
    require(a["job"] < b["job"])
    return dict(
        control=a,
        scheduled=b,
        saved_ms=a["step_ms"] - b["step_ms"],
        throughput_gain_pct=100 * (a["seconds"] / b["seconds"] - 1),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in gc_cadence.PINS:
        cli.add_argument(key + "_job", type=int)
        cli.add_argument(key, type=Path)
    args = vars(cli.parse_args())
    summaries = [
        summarize(
            json.loads(args[key].read_bytes(), object_pairs_hook=unique),
            args[key + "_job"],
            key,
        )
        for key in ("control", "scheduled")
    ]
    print(json.dumps(compare(*summaries), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
