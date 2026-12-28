"""Explain a clean receiver pair using its hardware counters, without retraining.

From the campaign root feed this file to PYTHONPATH=candidate/src python3
-B - SYNC_JOB RECEIVE_JOB. Uses only steps 221–400. Per-step estimates
average across all GPUs. Trainer time instead uses the slowest rank total.
"""

import json
import math
import sys
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from scripts.openbind.profiling import compare_runs, observations
from scripts.openbind.profiling.graph_depth import read, require

STEPS = range(221, 401)
RANKS = range(8)


def reconcile(steps, summary, ranks=RANKS):
    """Reconstruct time and energy, independently of per-rank sensor cadence."""
    timed = [s for s in steps if s["phase"] == "timed"]
    rows = {(s["step"], s["rank"]): s for s in timed}
    require(
        ranks in (RANKS, range(16))
        and len(timed) == len(STEPS) * len(ranks)
        and set(rows) == {(t, r) for t in STEPS for r in ranks}
        and all(
            0 < s["seconds"] < math.inf
            and 0 <= s["gpu"] <= 100
            and 0 < s["joules"] < math.inf
            for s in rows.values()
        ),
        "Unexpected rank window",
    )
    rank_total = [sum(rows[t, r]["seconds"] for t in STEPS) for r in ranks]
    require(
        math.isclose(max(rank_total), summary["timed_seconds"], abs_tol=1e-5)
        and math.isclose(
            sum(s["joules"] for s in timed),
            summary["telemetry"]["joules"],
            rel_tol=1e-7,
        ),
        "Trainer or energy mismatch",
    )
    return rows


def measurements(rows, steps, ranks=RANKS):
    selected = [rows[t, r] for t in steps for r in ranks]
    count = len(selected)
    seconds = sum(s["seconds"] for s in selected)
    active = sum(s["seconds"] * s["gpu"] / 100 for s in selected)
    joules = sum(s["joules"] for s in selected)
    return dict(
        seconds=seconds / count,
        active_s=active / count,
        inactive_s=(seconds - active) / count,
        activity_pct=100 * active / seconds,
        watts=joules / seconds,
        joules=joules / count,
    )


def summarize(sync, receiver, cycles, draws, ranks=RANKS):
    late = set()
    for (t, _), row in draws.items():
        if row["ready_minus_request_ns"] > 0:
            late.add(t)
    require(
        ranks in (RANKS, range(16))
        and set(sync) == {(t, r) for t in STEPS for r in ranks}
        and set(cycles) == set(STEPS)
        and set(draws) == set(sync) == set(receiver)
        and all(type(n) is int and n in range(4) for n in cycles.values()),
        "Unmatched receiver timings",
    )

    def group(indices):
        if not indices:
            return None
        times = sorted(indices)
        a = measurements(sync, times, ranks)
        b = measurements(receiver, times, ranks)
        waits = [max(draws[t, r]["wait_ns"] for r in ranks) / 1e6 for t in times]
        return dict(
            updates=len(times),
            sync=a,
            receive=b,
            saved_ms=1000 * (a["seconds"] - b["seconds"]),
            inactive_saved_ms=1000 * (a["inactive_s"] - b["inactive_s"]),
            active_saved_ms=1000 * (a["active_s"] - b["active_s"]),
            mean_max_wait_ms=fmean(waits),
            max_wait_ms=max(waits),
        )

    def event(t):
        # An ordinal identifies the consumed batch, not the exact start of its
        # host wait. Keep adjacent trainer windows to detect possible lookahead.
        r = max(ranks, key=lambda i: draws[t, i]["ready_minus_request_ns"])
        peers = sorted(set(ranks) - {r})
        return dict(
            step=t,
            rank=r,
            recycles=cycles[t],
            wait_ms=draws[t, r]["wait_ns"] / 1e6,
            late_ranks=sum(draws[t, i]["ready_minus_request_ns"] > 0 for i in ranks),
            sync=measurements(sync, [t], ranks),
            receive=measurements(receiver, [t], ranks),
            waiting=measurements(receiver, [t], [r]),
            peers=measurements(receiver, [t], peers),
            neighbors=[
                dict(
                    step=s,
                    ready_minus_request_ms=draws[s, r]["ready_minus_request_ns"] / 1e6,
                    waiting=measurements(receiver, [s], [r]),
                    peers=measurements(receiver, [s], peers),
                )
                for s in (t - 1, t + 1)
                if s in STEPS
            ],
        )

    return dict(
        all=group(STEPS),
        ready=group(set(STEPS) - late),
        late=group(late),
        late_events=[event(t) for t in sorted(late)],
        by_recycles=[group([t for t in STEPS if cycles[t] == n]) for n in range(4)],
    )


def extract(root, jobs):
    plan = read(root / "plan.json")
    bounded = plan.get("zip16_bounded") is True
    stack = plan.get("stack16_delivery") is True
    require(not (bounded and stack), "Ambiguous two-host pair")
    two = bounded or stack
    if bounded:
        from scripts.openbind.profiling import zip16_receive as pair

        routes = [(side, pair.KEY) for side in pair.SIDES]
    elif stack:
        # Both compiled runs use the candidate tree, with distinct plan keys.
        from scripts.openbind.profiling import stack16_delivery as pair
    elif plan["crop"] == 384:
        from scripts.openbind.profiling import zip_receive as pair
    else:
        from scripts.openbind.profiling import receiver_pair as pair
    if not bounded:
        routes = [("candidate", k) for k in pair.KEYS]
    result = pair.extract(root, *jobs)
    ranks = range(16) if two else RANKS
    cycles = {}
    rows = []
    for (side, key), name in zip(routes, ("sync", "receive"), strict=True):
        attempt = compare_runs.attempt(root, side, key)
        run = compare_runs.run_path(attempt)
        report, batches, _, timed, _ = compare_runs.load_run(run)
        require(set(timed) == set(STEPS), "Wrong timing window")
        summary = result[name]
        steps = []
        observations.training(
            root,
            plan,
            f"{side}-{key}" if key.startswith("clean-") else key,
            report,
            summary["valid_tokens_per_second"],
            SimpleNamespace(writerow=steps.append),
        )
        rows.append(reconcile(steps, summary, ranks))
        for t in STEPS:
            n = cycles.setdefault(t, batches[t][0]["recycles"])
            require(
                len(batches[t]) == len(ranks)
                and all(s["recycles"] == n for s in batches[t]),
                "Different recycle schedule",
            )
    # The paired reader already checked all ordinals and rank-local receipts.
    draws = {}
    for r in ranks:
        info = read(attempt / f"rank-{r}/receiver.json")
        for t in STEPS:
            delivery = info["deliveries"]["draws"][t - 201]
            require(delivery["ordinal"] == t - 200, "Wrong delivery ordinal")
            draws[t, r] = delivery
    extra = {}
    if two:
        timed = result["receive"]["receiver"]["timed"]
        late = [
            dict(
                step=t,
                rank=r,
                wait_ms=d["wait_ns"] / 1e6,
                ready_minus_request_ms=d["ready_minus_request_ns"] / 1e6,
            )
            for (t, r), d in sorted(draws.items())
            if d["ready_minus_request_ns"] > 0
        ]
        require(
            len(draws) == timed["deliveries"] == 2880
            and len(late) + timed["ready"] == len(draws)
            and math.isclose(
                max(d["wait_ns"] for d in draws.values()) / 1e6, timed["max_wait_ms"]
            ),
            "Unmatched two-host receipts",
        )
        extra = dict(world_size=16, late_draws=late)
    return dict(
        jobs=jobs,
        **extra,
        crop=plan["crop"],
        trainer_saved_ms=1000 * result["comparison"]["seconds_saved_per_update"],
        **summarize(*rows, cycles, draws, ranks),
    )


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 3, "Expected two jobs")
        print(
            json.dumps(
                extract(Path.cwd(), tuple(map(int, sys.argv[1:]))), allow_nan=False
            )
        )
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"Receiver activity check failed in {name} at line {tb.tb_lineno}")
