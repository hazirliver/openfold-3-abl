"""Sensitivity to ordered lookahead and GPU-side savings on the M01 timeline.

Input is the original rank-level M01-timeline.json or a verified depth-8
hopper_markers.py result. Only the 180 timed updates appear. Compare equal
or deeper queues against the actual queue depth of the recorded arm.
"""

import argparse
import json
import math
from functools import partial
from pathlib import Path


def simulate(
    timeline,
    depth,
    *,
    before_ms=0,
    after_ms=0,
    msa_fraction=0,
    reference_depth=2,
    detach_fraction=0,
):
    if (
        reference_depth not in (2, 8)
        or depth < reference_depth
        or not (
            before_ms >= 0
            and after_ms >= 0
            and 0 <= msa_fraction <= 1
            and 0 <= detach_fraction <= 1
        )
    ):
        raise ValueError("Expected equal or deeper queue and nonnegative savings")
    if list(map(int, timeline)) != list(range(221, 401)):
        raise ValueError("Expected the 180 updates of M01 in order")
    origin = shift = 0.0
    previous = []
    takes = []
    for i, entry in enumerate(timeline.values()):
        arrival, ready, requests = [], [], []
        rows = entry["ranks"]
        if [r["rank"] for r in rows] != list(range(8)):
            raise ValueError("Check rank order")
        for rank, row in enumerate(rows):
            w = row["worker"]
            start = origin + w["create_all_features"][0]
            finish = origin + w["collate"][1]
            delta = 0.0
            if i:
                last, earlier = previous[rank]
                old_bound, new_bound = last, last - earlier
                if i >= reference_depth:
                    old_bound = max(last, takes[i - reference_depth][rank][0])
                if i >= depth:
                    take, advance = takes[i - depth][rank]
                    new_bound = max(new_bound, take - advance)
                if old_bound > start + 250:
                    raise ValueError("Queue order inconsistent with source")
                # Preserve the measured gap between the original bound and
                # worker service. Pre-window work cannot be shifted earlier.
                delta = min(max(0, start), max(0, old_bound - new_bound))
            a, b = w["create_msa_features"]
            delta += msa_fraction * max(0, origin + b - max(0, origin + a))
            ready.append((finish, delta))
            request, acquired = (origin + v for v in row["wait"])
            earlier = max(request, finish) - max(request - shift, finish - delta)
            if detach_fraction:
                detach = row.get("ipc", {}).get("detach_ms")
                if (
                    type(detach) not in (int, float)
                    or not 0 <= detach <= acquired - max(request, finish) + 0.01
                ):
                    raise ValueError("Missing or inconsistent descriptor timing")
                # Descriptor receipt is after the worker's collation, before
                # this trainer refills the queue. Advance both dependencies.
                earlier += detach_fraction * detach
            requests.append((acquired, earlier))
            arrival.append(row["arrival"] - earlier - before_ms)
        takes.append(requests)
        previous = ready
        shift = max(r["arrival"] for r in rows) - max(arrival) + after_ms
        origin += min(r["end"] for r in rows)
    if not 0 <= shift < origin:
        raise ValueError("Savings outside the measured window")
    return shift / len(timeline)


def render_ipc(timeline, before, after):
    print("\n## Transfer between CPU processes\n")
    print(
        "Projected milliseconds saved per update relative to the measured depth-8 "
        "schedule. Vary only the time to receive shared storage descriptors, "
        "then vary MSA service and GPU work as above. The model carries the new "
        "refill times into future worker starts. It excludes added packing work.\n"
    )
    print(
        "| Depth | Descriptor time removed | Queue and descriptors | "
        "With 20% less MSA time | With MSA and GPU savings |"
    )
    print("|---:|---:|---:|---:|---:|")
    for depth in (8, 12):
        for fraction in (0, 0.5, 0.8, 1):
            estimate = partial(
                simulate, timeline, depth, reference_depth=8, detach_fraction=fraction
            )
            print(
                f"| {depth} | {fraction:.0%} | {estimate():.1f} | "
                f"{estimate(msa_fraction=0.2):.1f} | "
                f"{estimate(msa_fraction=0.2, before_ms=before, after_ms=after):.1f} |"
            )


def render(timeline, before, after, reference_depth=2):
    estimate = partial(simulate, timeline, reference_depth=reference_depth)
    print("# How queue depth can change the payoff from faster GPU work\n")
    print(
        "This is a sensitivity calculation in **milliseconds saved per update** "
        f"relative to the recorded depth-{reference_depth} cuEq schedule. "
        "The rows are hypotheses. "
        "The M01 trace covers one node, eight ranks and updates 221–400.\n"
    )
    print(
        f"Assume {before:.1f} ms saved before the first gradient reduction and "
        f"{after:.1f} ms after it on every rank. The MSA scenario reduces the "
        "observed service time for that phase by 20%.\n"
    )
    print(
        "| Depth | Queue alone | Queue + GPU work | Incremental GPU gain | "
        "Queue + MSA | All three |"
    )
    print("|---:|---:|---:|---:|---:|---:|")
    for depth in (2, 3, 4, 6, 8, 16) if reference_depth == 2 else (8, 10, 12, 16, 24):
        queue = estimate(depth)
        gpu = estimate(depth, before_ms=before, after_ms=after)
        msa = estimate(depth, msa_fraction=0.2)
        total = estimate(depth, before_ms=before, after_ms=after, msa_fraction=0.2)
        print(
            f"| {depth} | {queue:.1f} | {gpu:.1f} | {gpu - queue:.1f} | "
            f"{msa:.1f} | {total:.1f} |"
        )
    print(
        "\nThe model moves the worker's earliest start from the later of the "
        "previous collation and the original queue boundary to the corresponding "
        "bound at the target depth. It preserves residual gaps, propagates the "
        "latest rank's arrival and freezes starts before the window. Deeper "
        "queues can expose more benefit from faster GPU work by keeping ranks "
        "supplied. It omits cold fill, cache, host contention and memory effects. "
        "Check the full 200-update cost, input hashes and measured control "
        "variation before making a decision."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("--before-ms", type=float, required=True)
    parser.add_argument("--after-ms", type=float, default=0)
    args = parser.parse_args()
    report = json.loads(args.timeline.read_text())
    if "timeline" in report:
        timeline = report["timeline"]
        depth = report["summary"]["depth"]
        if depth != 8 or simulate(timeline, 8, reference_depth=depth):
            raise ValueError("Cannot reconstruct the depth-8 schedule")
    else:
        timeline, depth = report, 2
        if simulate(timeline, 2) or not math.isclose(
            simulate(timeline, 2, msa_fraction=0.2), 650.9, abs_tol=0.1
        ):
            raise ValueError("Cannot reproduce the original M01 sensitivity")
    render(timeline, args.before_ms, args.after_ms, depth)
    if "handoff" in report.get("summary", {}):
        render_ipc(timeline, args.before_ms, args.after_ms)
