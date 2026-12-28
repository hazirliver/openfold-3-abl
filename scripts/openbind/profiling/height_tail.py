"""Relate the four shaped steps to post-crop atom heights and arrival clocks.

Use the anonymous shapes JSONL and the separately checked pairClock JSON.
Fit one coefficient through zero on kernel sums only. Reject extrapolation
by excluding an update if any rank is outside the observed size interval.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import correlation, fmean, median

from scripts.openbind.profiling import hopper_headroom as history
from scripts.openbind.profiling import timeline_report
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.reorder_screen import SEGMENTS

NODE = "CompiledFunctionBackward"


def speedup(arrivals, terms, fraction):
    """Advance arrivals by a fraction of the modeled node cost, then reselect."""
    require(
        0 <= fraction <= 1
        and len(arrivals) == len(terms) == 8
        and max(arrivals) == 0
        and min(terms) >= 0
    )
    revised = [a - fraction * t for a, t in zip(arrivals, terms, strict=True)]
    return -max(revised), arrivals.index(0) != revised.index(max(revised))


def screen(arm, heights, bounds, slope):
    results = []
    for segment in SEGMENTS:
        for step in segment:
            i = step - 201
            sizes = [rank[i] for rank in heights]
            if min(sizes) < bounds[0] or max(sizes) > bounds[1]:
                continue
            rows = [t["rows"][i] for t in arm["timelines"]]
            require(all(row["step"] == step for row in rows))
            arrivals = [r["arrival_relative_ms"] for r in rows]
            results.append((arrivals, [slope * (h / 1000) ** 2 for h in sizes]))
    metrics = {}
    for pct in (25, 50, 100):
        pairs = [speedup(*r, pct / 100) for r in results]
        times = [v for v, _ in pairs]
        metrics[str(pct)] = dict(
            mean_ms=fmean(times),
            median_ms=median(times),
            changed_last_rank=sum(changed for _, changed in pairs),
        )
    return dict(
        job=arm["job"],
        eligible=len(results),
        excluded=164 - len(results),
        by_percent=metrics,
    )


def analyze(traces, clocks, heights):
    require(
        clocks["instrumented"]
        and clocks["seed"] == 42
        and [arm["job"] for arm in clocks["arms"]] == [10325, 10324]
    )
    timeline_report.panel(traces, shaped=True)
    selected, points = [], []
    for step in range(304, 308):
        sizes = []
        for row in traces:
            if row["first"] != step:
                continue
            rank = row["rank"]
            h = heights[rank][step - 201]
            times = Counter(
                {k: v / 1e6 for k, v in row["backward_outside_replay_ns"].items()}
            )
            require(h > 0 and times[NODE] > 0)
            sizes.append((h, rank, times))
            points.append([step, rank, h, times[NODE], times.total()])
        sizes.sort()
        selected.append((sizes[0], sizes[-1]))
    xx = [(p[2] / 1000) ** 2 for p in points]
    yy = [p[3] for p in points]
    slope = sum(x * y for x, y in zip(xx, yy, strict=True)) / sum(x * x for x in xx)
    errors = [abs(y - slope * x) for x, y in zip(xx, yy, strict=True)]
    means = [
        sum((r[2] for r in subset), Counter()) for subset in zip(*selected, strict=True)
    ]
    a, b = means
    keys = sorted(set(a) | set(b), key=lambda k: (a[k] - b[k], k))
    bounds = [min(p[2] for p in points), max(p[2] for p in points)]
    return dict(
        diagnostic=10412,
        point_columns=[
            "step",
            "rank",
            "height",
            "compiled_ms",
            "all_named_backward_ms",
        ],
        points=sorted(points),
        height_bounds=bounds,
        correlation_h_squared=correlation(xx, yy),
        ms_per_million_height_squared=slope,
        max_in_sample_error_ms=max(errors),
        mean_named_backward_ms=[a.total() / 4, b.total() / 4],
        node_columns=["node", "shortest_ms", "tallest_ms", "difference_ms"],
        nodes=[[k, a[k] / 4, b[k] / 4, (b[k] - a[k]) / 4] for k in keys],
        sensitivities=[screen(arm, heights, bounds, slope) for arm in clocks["arms"]],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("traces", type=Path)
    cli.add_argument("clocks", type=Path)
    args = cli.parse_args()
    rows = [
        json.loads(line, object_pairs_hook=unique)
        for line in args.traces.read_bytes().splitlines()
    ]
    heights = history.card.read(history.ROOT / history.sizes.height.FILE)["heights"]
    require(history.sizes.height.digest(heights) == history.sizes.HEIGHTS)
    data = json.loads(args.clocks.read_bytes(), object_pairs_hook=unique)
    print(json.dumps(analyze(rows, data, heights), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
