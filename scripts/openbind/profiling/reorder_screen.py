"""Sensitivity of the observed slowest-rank boundary to reordering.

This is a model, never a claim about equivalent-work throughput. It keeps
each measured service time with its draw, and holds its rank fixed. Sorting
uses post-crop height within the same recycle class. This changes batches,
the loss trajectory, memory demand and potentially RNG and worker state.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from scripts.openbind.profiling import hopper_headroom as history
from scripts.openbind.profiling.hopper_checks import require, unique

SEGMENTS = (range(221, 231), range(247, 401))


@dataclass(frozen=True)
class Draw:
    step: int
    recycle: int
    height: int
    lag: float
    work: float
    ready: float


def samples(arm, heights, segment):
    rows = [[] for _ in range(8)]
    elapsed = 0
    for step in segment:
        idx = step - 201
        interval = arm["arrivals"][idx]["interval_ms"]
        require(interval > 0 and arm["arrivals"][idx]["step"] == step)
        for rank in range(8):
            clock = arm["timelines"][rank]["rows"][idx]
            row = arm["ranks"][rank][idx]
            request = clock["request_relative_ms"]
            lag = interval + request
            lead = row["lead_ns"] / 1e6
            work = clock["arrival_relative_ms"] - request - max(0, -lead)
            # All demand times are relative to the preceding latest arrival.
            # The CPU receipt uses a monotonic stamp within _next_data.
            require(row["step"] == clock["step"] == step and lag > 0 and work > 0)
            require(str(row["recycles"]) == history.SCHEDULES[42][idx])
            rows[rank].append(
                Draw(
                    step,
                    row["recycles"],
                    heights[rank][idx],
                    lag,
                    work,
                    elapsed + lag - lead,
                )
            )
        elapsed += interval
    return rows, elapsed


def schedule(rows, width):
    """Assign sorted draws only within rank, window and number of recycles."""
    require(width >= 1 and len(rows) > 0)
    groups = defaultdict(list)
    for i, group in enumerate(zip(*rows, strict=True)):
        first = group[0]
        require(all(x.step == first.step and x.recycle == first.recycle for x in group))
        groups[i // width, first.recycle].append(i)
    result = [list(row) for row in rows]
    for ids in groups.values():
        for src, dst in zip(rows, result, strict=True):
            values = sorted((src[i] for i in ids), key=lambda d: d.height)
            for i, draw in zip(ids, values, strict=True):
                dst[i] = draw
    return result


def simulate(rows, width, *, ready):
    """Reset the original request clock at each window's first slot.

    The ideal mode assumes precomputed height metadata and immediate
    availability. The two fixed-readiness modes reuse measured ready times,
    with or without requiring an entire rank window before the first slot.
    This omits feedback into producer refill and changes in service costs.
    """
    require(ready in ("ideal", "draw", "window"))
    order = schedule(rows, width)
    elapsed = 0
    moved = max_advance = blocked = 0
    for i in range(0, len(rows[0]), width):
        end = min(i + width, len(rows[0]))
        cursor = elapsed
        tail = [max(d.ready for d in row[i:end]) for row in order]
        for j in range(i, end):
            actual = []
            for rank, row in enumerate(order):
                item, slot = row[j], rows[rank][j]
                moved += item.step != slot.step
                max_advance = max(max_advance, item.step - slot.step)
                start = cursor + slot.lag
                if ready == "window":
                    release = tail[rank]
                elif ready == "draw":
                    release = item.ready
                else:
                    release = start
                blocked += release > start
                actual.append(max(start, release) + item.work)
            cursor = max(actual)
            # Reset at the next boundary in the fixed trace. Carry only
            # the window-local difference into the final savings.
            elapsed += max(
                row[j].lag + row[j].work + max(0, row[j].ready - elapsed - row[j].lag)
                for row in rows
            )
        yield elapsed - cursor, elapsed, moved, max_advance, blocked


def summary(arm, heights):
    cases = [samples(arm, heights, segment) for segment in SEGMENTS]
    steps = sum(map(len, SEGMENTS))
    result = []
    for width in (1, 2, 4, 6, 8, 16, 32, 64):
        for mode in ("ideal", "draw", "window"):
            if width > 8 and mode != "ideal":
                continue
            deltas = []
            moved = advance = blocked = 0
            for rows, elapsed in cases:
                rounds = list(simulate(rows, width, ready=mode))
                deltas.extend(r[0] for r in rounds)
                _, total, count, n, stalled = rounds[-1]
                require(abs(total - elapsed) < 0.001)
                if width == 1 and mode != "ideal":
                    require(max(map(abs, deltas)) < 0.001)
                moved += count
                advance = max(advance, n)
                blocked += stalled
            result.append(
                dict(
                    width=width,
                    mode=mode,
                    mean_saved_ms=sum(deltas) / steps,
                    faster_windows=sum(d > 0.001 for d in deltas),
                    slower_windows=sum(d < -0.001 for d in deltas),
                    windows=len(deltas),
                    moved=moved,
                    max_advance=advance,
                    blocked_demands=blocked,
                )
            )
    return dict(
        steps=steps,
        mean_sync_to_sync_ms=sum(e for _, e in cases) / steps,
        ready_lead_ms=fmean(
            x["lead_ns"] / 1e6
            for rank in arm["ranks"]
            for x in rank
            if any(x["step"] in seg for seg in SEGMENTS)
        ),
        scenarios=result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    pair = json.loads(args.file.read_bytes(), object_pairs_hook=unique)
    heights = history.card.read(history.ROOT / history.sizes.height.FILE)["heights"]
    require(history.sizes.height.digest(heights) == history.sizes.HEIGHTS)
    require(pair["instrumented"] and pair["seed"] == 42)
    require([r["job"] for r in pair["arms"]] == [10325, 10324])
    print(
        json.dumps(
            {a["job"]: summary(a, heights) for a in pair["arms"]},
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
