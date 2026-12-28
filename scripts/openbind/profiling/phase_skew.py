"""Attribute same-host gradient sync arrival differences to exclusive spans.

Use after phase_energy.extract, accepting its verified summary and segments
function. Durations are local to a node. The prior sync exit (measured window
start on step 221) is the anchor. Residual time between labels is retained.
"""

import json
import math
from collections import Counter
from pathlib import Path
from statistics import correlation, mean, median

from scripts.openbind.profiling import phase_clock as phase

SYNC = "_sync_and_average_grads"


def check_skew(ok):
    if not ok:
        raise ValueError("Phase arrival mismatch")


def intervals(record, splitter):
    """Own each ns between gradient sync envelopes exactly once."""
    phase.validate(record)
    base = phase.host_ns(record, 0)
    end = phase.host_ns(record, record["elapsed_ms"]) - base
    parts = splitter(record, base, end)
    syncs = [s for s in record["spans"] if s["label"] == SYNC]
    check_skew([s["step"] for s in syncs] == list(range(phase.FIRST, phase.LAST + 1)))
    index, prev = 0, base
    result = {}
    for s in syncs:
        lo, hi = (phase.host_ns(record, v) for v in s["cuda_ms"])
        cost = Counter()
        check_skew(prev <= lo <= hi)
        while index < len(parts) and base + parts[index][1] < lo:
            key, a, b = parts[index]
            check_skew(key != SYNC and prev <= a + base and b + base <= lo)
            cost[key] += b - a
            index += 1
        check_skew(sum(cost.values()) == lo - prev)
        check_skew(index < len(parts) and parts[index] == (SYNC, lo - base, hi - base))
        index += 1
        result[s["step"]] = (prev, lo, cost)
        prev = hi
    return result


def balance(rows, sizes):
    """One node and one step. Preserve signed offsets from prior completion."""
    start = min(row[0] for row in rows)
    entry = [row[1] - start for row in rows]
    costs = [dict(carry=prev - start, **c) for prev, _, c in rows]
    check_skew([sum(c.values()) for c in costs] == entry)
    last, first = entry.index(max(entry)), entry.index(min(entry))
    columns = {k: [c.get(k, 0) for c in costs] for k in sorted(set().union(*costs))}
    contribution = {}
    for k, x in columns.items():
        fixed = [t - max(0, v - median(x)) for t, v in zip(entry, x, strict=True)]
        zero = [t - v for t, v in zip(entry, x, strict=True)]
        contribution[k] = dict(
            latest_ms=x[last] / 1e6,
            mean_ms=mean(x) / 1e6,
            latest_minus_first_ms=(x[last] - x[first]) / 1e6,
            latest_minus_mean_ms=(x[last] - mean(x)) / 1e6,
            cap_to_median_ms=(max(entry) - max(fixed)) / 1e6,
            removed_ms=(max(entry) - max(zero)) / 1e6,
        )
    spread = max(entry) - min(entry)
    idle = max(entry) - mean(entry)
    for expected, key in (
        (spread, "latest_minus_first_ms"),
        (idle, "latest_minus_mean_ms"),
    ):
        check_skew(
            math.isclose(
                expected / 1e6, sum(d[key] for d in contribution.values()), abs_tol=1e-6
            )
        )
    check_skew(
        len(sizes) == len(entry) and all(type(x) is int and x > 0 for x in sizes)
    )
    return dict(
        spread_ms=spread / 1e6,
        latest_minus_mean_ms=idle / 1e6,
        max_size_on_latest=int(sizes[last] == max(sizes)),
        max_wait_on_latest=int(
            costs[last].get("wait", 0) == max(c.get("wait", 0) for c in costs) > 0
        ),
        phases=contribution,
    )


def skew(root, verified, splitter):
    root = Path(root)
    folder = root / "observations/candidate-phases"
    job = verified["job"]
    run = root / "candidate/runs" / f"compare-turbo-768-{job}"
    per = verified["per_node"]
    check_skew(per in (4, 8) and per * verified["nodes"] == 8)
    ranks, heights = [], []
    for rank in range(8):
        record = json.loads((folder / f"phase-{rank:05d}.json").read_bytes())
        ranks.append(intervals(record, splitter))
        rows = json.loads((run / f"chunk-{rank:05d}.json").read_bytes())
        check_skew([r["step"] for r in rows] == list(range(201, 245)))
        heights.append({r["step"]: r["height"] for r in rows})
    steps = []
    sizes_centered, arrival_centered = [], []
    for w in verified["sync_windows"]:
        n, step = w["node"], w["step"]
        local = range(per * n, per * (n + 1))
        group = [ranks[r][step] for r in local]
        sizes = [heights[r][step] for r in local]
        b = balance(group, sizes)
        check_skew(math.isclose(b["spread_ms"], w["stream"]["arrival_spread_ms"]))
        steps.append(b)
        sizes_centered.extend(x - mean(sizes) for x in sizes)
        times = [g[1] - min(r[1] for r in group) for g in group]
        arrival_centered.extend(t - mean(times) for t in times)
    check_skew(len(steps) == 24 * verified["nodes"])
    names = set().union(*[d["phases"] for d in steps])
    keys = next(iter(steps[0]["phases"].values())).keys()
    return dict(
        job=job,
        nodes=verified["nodes"],
        local_windows=len(steps),
        spread_ms=mean(s["spread_ms"] for s in steps),
        latest_minus_mean_ms=mean(s["latest_minus_mean_ms"] for s in steps),
        latest_max_height=sum(s["max_size_on_latest"] for s in steps),
        latest_max_wait=sum(s["max_wait_on_latest"] for s in steps),
        centered_height_correlation=correlation(sizes_centered, arrival_centered)
        if any(sizes_centered) and any(arrival_centered)
        else None,
        phases={
            k: {
                field: mean(s["phases"].get(k, {}).get(field, 0) for s in steps)
                for field in keys
            }
            for k in sorted(names)
        },
    )
