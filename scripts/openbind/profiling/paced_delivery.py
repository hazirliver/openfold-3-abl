"""Sensitivity of the depth-12 384 loader to faster training demand.

Retain the observed warmup, starting backlog and handoff overhead. After
step 220, optionally substitute the measured two-worker CPU service times
on the two affected ranks. Advance demand and refill jointly, assuming the
change in the largest per-update lateness is completely exposed. The
serial draw-state recording required for that replay is excluded.
"""

import argparse
import json
from pathlib import Path

from scripts.openbind.profiling import campaign_summary as campaign
from scripts.openbind.profiling.delivery_report import DEPTH, STEPS, require


def replay(ranks, processors, faster_ms=0, service_pct=100):
    require(
        set(processors) in (set(), {2, 3})
        and len(ranks) == 8
        and all(len(r) == STEPS for r in ranks)
        and all(len(v) == STEPS for v in processors.values())
        and type(faster_ms) is int
        and 0 <= faster_ms <= 250
        and type(service_pct) is int
        and service_pct > 0,
        "Invalid replay",
    )
    free = [[0, 0] for _ in ranks]
    previous = [0] * 8
    ready = [None] * 8
    after = []
    late = []
    advance = 0
    for i, step in enumerate(zip(*ranks, strict=True)):
        shifts = []
        observed = []
        delays = []
        for rank, r in enumerate(step):
            require(r["step"] == i + 201, "Draw order changed")
            sub = r["submit_ns"]
            if i >= DEPTH:
                prior = ranks[rank][i - DEPTH]
                require(
                    sub >= prior["request_ns"] + max(0, -prior["lead_ns"]),
                    "Early refill",
                )
                sub -= after[i - DEPTH][rank]
            gap = r["start_ns"] - max(previous[rank], r["submit_ns"])
            service = r["service_ns"]
            previous[rank] = r["start_ns"] + service
            require(gap >= 0 and service > 0, "Negative worker gap or short service")
            pool = free[rank]
            if i >= 20 and rank in processors:
                # Alternating assignment at the original total queue depth.
                worker = i % 2
                service = processors[rank][i] * service_pct // 100
                require(service > 0, "Invalid CPU service")
            else:
                worker = 0
            pool[worker] = max(pool[worker], sub) + gap + service
            if i < 20:
                pool[1] = pool[0]
            arrival = pool[worker] + r["handoff_ns"]
            ready[rank] = max(arrival, ready[rank] if i else arrival)
            request = r["request_ns"] - advance
            delay = max(0, ready[rank] - request)
            old = max(0, -r["lead_ns"])
            if i < 20 or (not processors and not faster_ms):
                require(
                    ready[rank] - request == -r["lead_ns"], "One-worker clock drift"
                )
            shifts.append(advance + old - delay)
            observed.append(old)
            delays.append(delay)
            if i >= 20 and delay:
                late.append((rank, i + 201, delay))
        after.append(shifts)
        if i >= 20:
            advance += faster_ms * 1_000_000 + max(observed) - max(delays)
    return dict(
        nominal_ms=faster_ms,
        service_pct=service_pct,
        parallel_ranks=sorted(processors),
        late_draws=len(late),
        late_updates=len({s for _, s, _ in late}),
        late_by_rank=[sum(r == j for r, _, _ in late) for j in range(8)],
        max_lateness_s=max((t for _, _, t in late), default=0) / 1e9,
        sum_update_max_s=sum(
            max(t for _, k, t in late if k == s) for s in {s for _, s, _ in late}
        )
        / 1e9,
        advance_s=advance / 1e9,
    )


def report(trial, cpu):
    campaign.delivery(trial, cpu)
    dual = {r["rank"]: r["records"][1]["service_ns"] for r in cpu["ranks"]}
    result = {}
    for role in ("baseline", "candidate"):
        arm = trial[role]
        rows = [
            replay(arm["rows"], workers, ms, pct)
            for ms in (0, 50, 100, 150)
            for workers, pct in (({}, 100), (dual, 100), (dual, 125), (dual, 150))
        ]
        require(
            rows[0]["advance_s"] == 0
            and rows[0]["sum_update_max_s"]
            == arm["summary"]["fixed_request_max_lateness_s"]["1"],
            "Incorrect baseline",
        )
        result[role] = rows
    return dict(jobs=trial["jobs"], cpu=cpu["job"], **result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trial", type=Path)
    cli.add_argument("cpu", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            report(campaign.read(args.trial), campaign.read(args.cpu)),
            indent=2,
            allow_nan=False,
        )
    )
