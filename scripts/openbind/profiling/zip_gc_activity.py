"""Inspect a 384-token trainer GC comparison without rerunning training.

From its root use PYTHONPATH=candidate/src python3 -B - SYNC_JOB RECEIVE_JOB
with this file on stdin. For the scheduled pair pass CONTROL_JOB SCHEDULED_JOB.
Both scheduled-pair arms use background receipt. The explicit elapsed totals
exclude 220 and include both calls at 400. Terminal is the first call at 400,
residual the second. Callback time is contained in explicit call time. All
memory peaks are sampled across 16 points. Cgroup counters can share a host.

All rank clocks share one host. Long means a full
generation-2 collection over 500 ms. Groups count updates with any overlap
and can intersect. Late means a positive ready-minus-request for the consumed
ordinal, whose request can precede the measured update.

All group times are means per update. Peer sync averages the other seven
host calls, including concurrent work. GPU inactivity is interpolated over
whole rank updates. Generation totals sum across ranks. Process CPU includes
other threads. The arrival upper sensitivity removes all pre-sync gen-2
overlap, holds starts fixed and chooses a new last rank independently on
each step. It ignores queue refill, concurrent GPU work and deferred GC.
It does not measure recoverable training time or idle communication time.
"""

import json
import math
import sys
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean, linear_regression

from scripts.openbind.profiling import compare_runs, observations, zip_receive
from scripts.openbind.profiling.graph_depth import read, require
from scripts.openbind.summarize import read_rank

RANKS = range(8)
STEPS = range(221, 401)
NS = 10**9
MS = 10**6
LONG = 500 * MS


@dataclass
class Window:
    start: int
    arrival: int
    returned: int
    end: int
    pre: list = field(default_factory=list)
    long_pre: bool = False
    long_sync: bool = False
    long_post: bool = False
    late: bool = False
    inactive: float = 0


def project(trace):
    """Split half-open intervals. Keep CPU for whole events touching the window."""
    ends = trace["gc"]["boundaries"]
    timed_start = ends[19]
    windows = {
        s["step"]: Window(ends[i - 1], s["sync_in"], s["sync_out"], s["end"])
        for i, s in enumerate(trace["steps"])
        if s["step"] in STEPS
    }
    totals = Counter()
    for event in trace["gc"]["events"]:
        a, b = event["start"], event["end"]
        start = max(a, timed_start)
        if event["generation"] != 2 or b <= start:
            continue
        long = b - a > LONG
        totals.update(
            touching_events=1,
            long_events=int(long),
            touching_wall=b - a,
            touching_process_cpu=event["cpu"],
            timed_wall=b - start,
        )
        i = bisect_right(ends, start)
        while start < b:
            w = windows[201 + i]
            end = min(b, w.end)
            pre = max(0, min(end, w.arrival) - start)
            post = max(0, end - max(start, w.returned))
            inside = end - start - pre - post
            totals.update(before_sync=pre, in_sync=inside, after_sync=post)
            if pre:
                w.pre.append((start, start + pre))
            if long:
                w.long_pre |= pre > 0
                w.long_sync |= inside > 0
                w.long_post |= post > 0
            i += 1
            start = end
    require(
        totals["timed_wall"]
        == sum(totals[k] for k in ("before_sync", "in_sync", "after_sync")),
        "GC interval split changed wall time",
    )
    return windows, totals


def update(rows, receiver):
    """Use same-host clocks in ns. Ties use the lowest original rank."""
    last = max(RANKS, key=lambda r: rows[r].arrival)
    tail = rows[last]
    peers = [rows[r] for r in RANKS if r != last]
    moved = [w.arrival - sum(b - a for a, b in w.pre) for w in rows]
    before = any(w.long_pre for w in rows)
    during = any(w.long_sync for w in rows)
    after = any(w.long_post for w in rows)
    groups = dict(
        all=True,
        no_long_gc=not (before or during or after),
        long_before_sync=before,
        long_before_on_last=tail.long_pre,
        long_before_peers_only=before and not tail.long_pre,
        long_in_sync=during,
        long_after_sync=after,
    )
    if receiver:
        late = any(w.late for w in rows)
        groups.update(
            ready=not late,
            late=late,
            late_on_last=tail.late,
            late_with_long_before_same_rank=any(w.late and w.long_pre for w in rows),
        )
    fields = dict(
        rank_ms=fmean(w.end - w.start for w in rows),
        inactive_ms=fmean(w.inactive for w in rows),
        last_inactive_ms=tail.inactive,
        peer_inactive_ms=fmean(w.inactive for w in peers),
        last_sync_ms=tail.returned - tail.arrival,
        peer_sync_ms=fmean(w.returned - w.arrival for w in peers),
        peer_sync_before_last_ms=fmean(
            min(w.returned, tail.arrival) - w.arrival for w in peers
        ),
        peer_sync_during_last_gc_ms=fmean(
            sum(max(0, min(w.returned, b) - max(w.arrival, a)) for a, b in tail.pre)
            for w in peers
        ),
        fixed_last_ms=tail.arrival - moved[last],
        arrival_upper_ms=tail.arrival - max(moved),
    )
    return groups, {k: v / MS for k, v in fields.items()}, moved[last] < max(moved)


def summarize(windows, totals, receiver):
    updates = [update([rank[t] for rank in windows], receiver) for t in STEPS]
    groups = {}
    for name in updates[0][0]:
        values = [row for mask, row, _ in updates if mask[name]]
        groups[name] = dict(updates=len(values))
        if values:
            groups[name].update(
                (k, round(fmean(row[k] for row in values), 6)) for k in values[0]
            )
    return dict(
        checked_rank_updates=1600,
        timed_rank_updates=1440,
        generation_2=dict(
            touching_events=totals["touching_events"],
            long_events=totals["long_events"],
            **{
                k + "_ms": totals[k] / MS
                for k in (
                    "touching_wall",
                    "touching_process_cpu",
                    "timed_wall",
                    "before_sync",
                    "in_sync",
                    "after_sync",
                )
            },
        ),
        changed_last_updates=sum(changed for _, _, changed in updates),
        groups=groups,
    )


def rank_windows(path, rank, run, obs, receiver):
    from scripts.openbind.profiling import zip_gc_rank

    trace = zip_gc_rank.validate(read(path), rank)
    require(trace["enabled"] and not trace["changed"], "Changed GC policy")
    sensor = read(obs / f"gpu-{rank:05d}.json")
    _, samples = observations.device(sensor, 8)
    _, rows, _, timed = read_rank(run / f"metrics/rank-{rank:05d}.jsonl", rank, 8)
    bounds = [round(t * NS) for _, t in sensor["bounds"]]
    require(
        timed == list(STEPS)
        and list(rows) == list(range(201, 401))
        and bounds == [trace["start"], *trace["gc"]["boundaries"]]
        and all(
            math.isclose(
                row["seconds"] * NS, bounds[i] - bounds[i - 1], abs_tol=2, rel_tol=0
            )
            for i, row in enumerate(rows.values(), 1)
        ),
        "Mismatch between trainer, sensor and GC clocks",
    )
    windows, totals = project(trace)
    if receiver:
        draws = read(path.with_name("receiver.json"))["deliveries"]["draws"]
    for t, w in windows.items():
        w.inactive = (w.end - w.start) * (1 - samples[t - 201]["gpu"] / 100)
        if receiver:
            draw = draws[t - 201]
            require(draw["ordinal"] == t - 200, "Wrong delivery ordinal")
            w.late = draw["ready_minus_request_ns"] > 0
    return windows, totals, tuple(trace["thresholds"])


def _trend(samples, key):
    values = [s[key] for s in samples]
    fit = linear_regression([s["step"] for s in samples], values)
    return dict(
        start=values[0],
        peak=max(values),
        end=values[-1],
        delta=values[-1] - values[0],
        slope_per_update=round(fit.slope, 6),
    )


def schedule_stats(receipts, counts, scheduled):
    """Reconcile the verified per-rank calls with the projected timed events."""
    ranks = []
    for rank, receipt, totals in zip(RANKS, receipts, counts, strict=True):
        calls, samples = receipt["calls"], receipt["samples"]
        timed = calls[1:]
        elapsed = [c["end"] - c["start"] for c in timed]
        other = receipt["other_gen2_ns"]
        callbacks = totals["timed_wall"] - other
        require(
            receipt["rank"] == rank
            and receipt["scheduled"] is scheduled
            and [c["step"] for c in calls]
            == ([*range(220, 401, 12), 400] if scheduled else [220, 400, 400])
            and [s["step"] for s in samples] == list(range(220, 401, 12))
            and totals["touching_events"] == len(timed) + receipt["other_gen2_count"]
            and 0 < callbacks <= min(sum(elapsed), totals["after_sync"]),
            "Mismatch between explicit and observed timed collections",
        )
        pressure = samples[0]["pressure"]
        ranks.append(
            dict(
                rank=rank,
                timed_explicit_count=len(timed),
                timed_explicit_ms=sum(elapsed) / MS,
                timed_explicit_collected=sum(c["collected"] for c in timed),
                explicit_callback_ms=callbacks / MS,
                intermediate_ms=sum(elapsed[:-2]) / MS,
                terminal_ms=elapsed[-2] / MS,
                terminal_collected=timed[-2]["collected"],
                residual_ms=elapsed[-1] / MS,
                residual_collected=timed[-1]["collected"],
                other_gen2_count=receipt["other_gen2_count"],
                other_gen2_ms=other / MS,
                rss_kib=_trend(samples, "rss_kib"),
                anon_kib=_trend(samples, "anon_kib"),
                min_headroom_bytes=min(
                    (
                        s["headroom_bytes"]
                        for s in samples
                        if s["headroom_bytes"] is not None
                    ),
                    default=None,
                ),
                pressure_delta=None
                if pressure is None
                else samples[-1]["pressure"] - pressure,
            )
        )
    # Only rank-local collection costs and counts can be summed. Hardware
    # counters can refer to the same cgroup on several or all ranks.
    headroom = [
        r["min_headroom_bytes"] for r in ranks if r["min_headroom_bytes"] is not None
    ]
    changes = [r["pressure_delta"] for r in ranks if r["pressure_delta"] is not None]
    return dict(
        ranks=ranks,
        samples_per_rank=len(receipts[0]["samples"]),
        min_headroom_bytes=min(headroom, default=None),
        headroom_ranks=len(headroom),
        max_pressure_delta=max(changes, default=None),
        pressure_ranks=len(changes),
        **{
            key: round(sum(row[key] for row in ranks), 6)
            for key in ranks[0]
            if key.endswith(("_count", "_ms", "_collected"))
        },
    )


def extract(root, jobs):
    plan = read(root / "plan.json")
    require(
        "receiver_first" not in plan
        and "gc_rank_sha256" in plan
        and "trainer_gc_sha256" in plan,
        "Expected a trainer GC comparison",
    )
    pair = zip_receive.extract(root, *jobs)
    from scripts.openbind.profiling import trainer_gc

    require(
        zip_receive.rerun.sha(Path(trainer_gc.__file__)) == plan["trainer_gc_sha256"],
        "Unexpected trainer recorder",
    )
    result = dict(
        jobs=jobs, crop=384, depth=12, world_size=8, long_threshold_ms=LONG // MS
    )
    active = "gc_schedule_sha256" in plan
    names = ("control", "scheduled") if active else ("sync", "receive")
    if active:
        result["pair"] = pair
    policies = set()
    for key, name in zip(zip_receive.KEYS, names, strict=True):
        receiver = active or name == "receive"
        attempt = compare_runs.attempt(root, "candidate", key)
        run = compare_runs.run_path(attempt)
        obs = root / "observations" / f"candidate-{key}"
        totals, windows, per_rank = Counter(), [], []
        for rank in RANKS:
            path = attempt / f"rank-{rank}/trainer-gc.json"
            rows, counts, policy = rank_windows(path, rank, run, obs, receiver)
            policies.add(policy)
            windows.append(rows)
            totals.update(counts)
            per_rank.append(counts)
        stats = summarize(windows, totals, receiver)
        if active:
            stats["schedule"] = schedule_stats(
                zip_receive.schedule_receipts(attempt, plan, key),
                per_rank,
                name == "scheduled",
            )
        stats["trainer_ms_per_update"] = 1000 * pair[name]["timed_seconds"] / len(STEPS)
        result[name] = stats
    require(len(policies) == 1, "Different GC policies")
    return dict(result, thresholds=policies.pop())


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 3, "Expected two job numbers in submission order")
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
        sys.exit(f"ZIP GC activity check failed in {name} at line {tb.tb_lineno}")
