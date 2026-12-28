"""Offline 384-token queue sensitivity on three fixed, archived receipts.

The only training observations here are from the depth-8 pre-ZIP trace.
Scale each rank's recorded feature interval by its timed archive wall
reduction at one fixed CPU replay depth. Propagate changes through refill,
ordered worker service and the latest collective arrival. Keep the initial
queue, GPU work and other gaps fixed. Each handoff delta is incremental
to the same service rates and depth. Post-collation wait includes other
costs such as GC. Even the full-hide scenario is only a sensitivity, with
no charge for CPU contention, descriptor pressure or a receiver thread.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

EVIDENCE = (
    Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
)
PINS = {
    "graph-loop-prefetch-8-gc.json": (
        "57f84950d141d3eead14f1ba91b1936bff39a553a460802b9e58ea87b3a95919"
    ),
    "zip-wide-full-parity.json": (
        "fcb6ab6c09a4d14e57229bf2a173170682c7722ce0cd4b673d6b2b5ecd40a05c"
    ),
    "zip-wide-12-full-parity.json": (
        "720f7277fb2192cca319caf61070e6e857030dbe133359227b8ff6864c05cd59"
    ),
}
LEAD_MS = 5000
CAP_MS = 100
ZERO = (0.0,) * 8


def require(ok):
    if not ok:
        raise ValueError(
            "Expected the archived 384 trace and two full wide ZIP replays"
        )


def rates(data, depth):
    require(
        data["job"] == {8: 9324, 12: 9330}[depth]
        and data["ranks"] == 8
        and data["updates"] == 200
        and data["matched_batches"] == data["audited_batches_per_arm"] == 1600
        and data["different_batches"] == 0
        and data["baseline"]["depth"] == data["candidate"]["depth"] == depth
        and data["baseline"]["tensors"] == data["candidate"]["tensors"] > 0
        and set(data["stream"]) == {"201_400", "221_244", "221_400"}
    )
    pair = data["stream"]["221_400"]
    for side in ("baseline", "candidate"):
        values = pair[side]["elapsed_s_by_rank"]
        require(
            len(values) == 8
            and all(math.isfinite(x) and x > 0 for x in values)
            and round(sum(values) * 1e9) == pair[side]["total"]["elapsed_ns"]
        )
    return [
        1 - b / a
        for a, b in zip(
            pair["baseline"]["elapsed_s_by_rank"],
            pair["candidate"]["elapsed_s_by_rank"],
            strict=True,
        )
    ]


def observations(trace):
    summary = trace["summary"]
    timeline = trace["timeline"]
    require(
        summary["depth"] == 8
        and summary["crop"] == 384
        and summary["world_size"] == 8
        and summary["timed_updates"] == 180
        and summary["checked_updates"] == 200
        and summary["matched_samples"] == 1600
        and summary["finite"] is True
        and list(timeline) == list(map(str, range(221, 401)))
    )

    def early(row):
        return row["wait"][0] - row["worker"]["collate"][1] >= LEAD_MS

    rows = [r for step in timeline.values() for r in step["ranks"]]
    last = [
        max(step["ranks"], key=lambda r: r["arrival"]) for step in timeline.values()
    ]
    waits = [r["wait"][1] - r["wait"][0] for r in last if early(r)]
    return dict(
        timed_updates=len(last),
        timed_draws=len(rows),
        early_draws=sum(map(early, rows)),
        early_last_arrivals=len(waits),
        early_last_arrival_median_wait_ms=round(median(waits), 3),
    )


def replay(timeline, depth, service=ZERO, *, fraction=0, lead=LEAD_MS, cap=math.inf):
    """Return mean ms saved vs the recorded trace and early draw count."""
    require(depth in (8, 12, 16) and len(service) == 8 and 0 <= fraction <= 1)
    origin = shift = 0.0
    early = 0
    refills, previous = [], []
    for i, step in enumerate(timeline.values()):
        rows = step["ranks"]
        require([r["rank"] for r in rows] == list(range(8)))
        ready, received, arrivals = [], [], []
        for rank, row in enumerate(rows):
            worker = row["worker"]
            start = origin + worker["create_all_features"][0]
            a, b = (origin + x for x in worker["create_msa_features"])
            end = origin + worker["collate"][1]
            request, acquired = (origin + x for x in row["wait"])
            require(
                start <= a <= b <= end <= acquired
                and request <= acquired
                and row["wait"][1] <= row["arrival"] <= row["end"]
            )
            advance = 0.0
            if i:
                old, new = previous[rank]
                if i >= 8:
                    old = max(old, refills[i - 8][rank][0])
                if i >= depth:
                    new = max(new, refills[i - depth][rank][1])
                require(old <= start + 250)
                if start > 0:
                    advance = min(start, old - new)
            advance += service[rank] * max(0, b - max(a, 0))
            ready.append((end, end - advance))

            # Hide at most the available time between collation and request.
            # Recompute that slack after every prior saving and queue change.
            slack = (request - shift) - (end - advance)
            early += int(slack >= LEAD_MS)
            handoff = acquired - max(request, end)
            hidden = min(slack, cap, handoff * fraction) if slack >= lead else 0
            earlier = max(request, end) - max(request - shift, end - advance) + hidden
            received.append((acquired, acquired - earlier))
            arrivals.append(row["arrival"] - earlier)
        refills.append(received)
        previous = ready
        shift = max(r["arrival"] for r in rows) - max(arrivals)
        origin += min(r["end"] for r in rows)
    require(math.isfinite(shift) and shift < origin)
    return shift / len(timeline), early


def projection(timeline, service):
    scenarios = dict(
        half_early_capped=dict(fraction=0.5, cap=CAP_MS),
        half_early=dict(fraction=0.5),
        full_available_lead=dict(fraction=1, lead=0),
    )
    by_depth = {}
    totals = {}
    for depth in (8, 12, 16):
        base, early = replay(timeline, depth, service)
        totals[depth] = base

        by_depth[str(depth)] = dict(
            queue_and_service_ms_per_update=round(base, 3),
            early_draws=early,
            incremental_handoff_ms_per_update={
                key: round(replay(timeline, depth, service, **args)[0] - base, 3)
                for key, args in scenarios.items()
            },
        )
    return dict(
        depth_12_to_16_ms_per_update=round(totals[16] - totals[12], 3),
        depths=by_depth,
    )


def load(folder=EVIDENCE):
    def read(name):
        content = (Path(folder) / name).read_bytes()
        require(hashlib.sha256(content).hexdigest() == PINS[name])
        return json.loads(content)

    trace = read("graph-loop-prefetch-8-gc.json")
    d8 = read("zip-wide-full-parity.json")
    d12 = read("zip-wide-12-full-parity.json")
    require(d8["limits_mib"] == d12["limits_mib"])
    for window in d8["stream"]:
        a, b = (d["stream"][window]["candidate"]["total"] for d in (d8, d12))
        require(a["fallback_members"] == b["fallback_members"] == 0)
        for key in ("native_members", "native_input_bytes", "native_output_bytes"):
            require(a[key] == b[key] > 0)
    return dict(
        early_lead_ms=LEAD_MS,
        half_cap_ms_per_draw=CAP_MS,
        observed_depth_8=observations(trace),
        projections={
            "unchanged_service": projection(trace["timeline"], ZERO),
            "wide_depth_8_rates": projection(trace["timeline"], rates(d8, 8)),
            "wide_depth_12_rates": projection(trace["timeline"], rates(d12, 12)),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=EVIDENCE)
    print(json.dumps(load(parser.parse_args().folder), indent=2, allow_nan=False))
