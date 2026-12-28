"""Summarize one verified clock arm, plus the matching eight-rank SQLite panel.

Consume the anonymous output from combined_report and timeline_sql --panel.
The common host clock only supports single-node comparisons. GPU times are
intervals on the stream, including any waits and launch gaps in between.
"""

from collections import Counter, defaultdict
from statistics import fmean, median

from scripts.openbind.profiling.timeline_sql import KINDS, require, windows


def describe(values):
    data = sorted(values)
    return dict(
        mean=fmean(data),
        median=median(data),
        p95=data[(95 * len(data) - 1) // 100],
        maximum=max(data),
    )


def gc_model(steps):
    """Advance each rank only by measured gen-2 pauses before sync."""
    delays = []
    for rows in steps:
        require(
            len(rows) == 8 and max(x["arrival_relative_ms"] for x in rows) == 0,
            "Wrong arrival reference",
        )
        delays.append(
            min(r["full_gc_before_sync_ms"] - r["arrival_relative_ms"] for r in rows)
        )
    require(min(delays) >= 0, "Negative exposed delay")
    return dict(
        steps=sum(d > 0 for d in delays),
        ms=describe(delays),
        without_max_ms=fmean(sorted(delays)[:-1]),
    )


def arrival_details(matrix):
    """Estimate how much of the last arrival could move before a peer takes over."""
    by_rank = []
    exposed = []
    for step in matrix:
        ordered = sorted(r["arrival_relative_ms"] for r in step)
        exposed.append(-ordered[-2])
    for rank, rows in enumerate(zip(*matrix, strict=True)):
        early = [-r["arrival_relative_ms"] for r in rows]
        by_rank.append(
            dict(
                rank=rank,
                mean_early_ms=fmean(early),
                tied_or_last=sum(t == 0 for t in early),
                first_or_tied=sum(
                    r["arrival_relative_ms"]
                    == min(x["arrival_relative_ms"] for x in step)
                    for r, step in zip(rows, matrix, strict=True)
                ),
                last_without_full_gc=sum(
                    r["arrival_relative_ms"] == 0 and not r["full_gc_before_sync_ms"]
                    for r in rows
                ),
                average_gain_if_rank_never_last_ms=fmean(
                    margin if ahead == 0 else 0
                    for margin, ahead in zip(exposed, early, strict=True)
                ),
            )
        )
    require(
        abs(
            sum(r["average_gain_if_rank_never_last_ms"] for r in by_rank)
            - fmean(exposed)
        )
        < 1e-6,
        "Rank margin mismatch",
    )
    return dict(
        by_rank=by_rank,
        mean_rank_wait_for_last_ms=fmean(r["mean_early_ms"] for r in by_rank),
        last_to_penultimate_ms=describe(exposed),
    )


def clock_summary(arm, *, shaped=False):
    timeline = arm["timelines"]
    require(
        len(timeline) == 8 and len(arm["arrivals"]) == 200, "Incomplete clock panel"
    )
    # Capture starts during the batch-end callback. Drop both neighbors too.
    start, stop = (302, 309) if shaped else (231, 246)
    selected = [
        a
        for a in arm["arrivals"]
        if a["step"] >= 221 and not start <= a["step"] <= stop
    ]
    require(len(selected) == (172 if shaped else 164), "Wrong noncapture window")
    matrix = [[t["rows"][a["step"] - 201] for t in timeline] for a in selected]
    all_rows = [r for step in matrix for r in step]
    critical = [r[a["last_rank"]] for r, a in zip(matrix, selected, strict=True)]
    require(all(r["arrival_relative_ms"] == 0 for r in critical), "Wrong last rank")

    def means(rows):
        keys = sorted(set.intersection(*(set(r["phases"]) for r in rows)))
        return {
            k: [fmean(r["phases"][k][i] for r in rows) for i in range(4)] for k in keys
        }

    full = [ms for r in all_rows for gen, ms in r["gc"] if gen == 2]
    return dict(
        job=arm["job"],
        steps=len(selected),
        last_arrivals=Counter(r["last_rank"] for r in selected),
        host_ms={
            k: describe(r[k] for r in selected)
            for k in ("spread_ms", "sync_tail_ms", "finish_tail_ms")
        },
        phases_columns=["calls", "host_ms", "thread_cpu_ms", "stream_ms"],
        phases_all=means(all_rows),
        phases_last=means(critical),
        drift_ms=[t["drift_ms"] for t in timeline],
        calibration_ms=[t["calibration_ms"] for t in timeline],
        checkpoints=[t["checkpoints"] for t in timeline],
        full_collections=len(full),
        full_pause_ms=describe(full) if full else None,
        gc_model=gc_model(matrix),
        arrivals=arrival_details(matrix),
        max_retries=max(r["retries"] for r in all_rows),
        sampled_allocated_gib=describe(r["allocated"] / 2**30 for r in all_rows),
    )


def total(rows, key):
    result = Counter()
    for row in rows:
        result.update(row[key])
    return result


def partition_summary(rows):
    count = sum(len(x["step_ns"]) for x in rows)
    wall = total(rows, "wall_ns")
    phases = total(rows, "kernel_phase_ns")
    enclosed = total(rows, "untagged_host_phase_ns")
    durations = total(rows, "duration_ns")
    compute = total(rows, "compute_coverage_ns")
    missing = total(rows, "unmarked_compute_ns")
    comm = total(rows, "nccl_kernel_ns")
    operators = total(rows, "extra_ops_ns")
    engines = total(rows, "engine_only_ns")
    require(
        phases.total() == durations["kernel"] > 0
        and compute.total() == phases.total() - comm.total() > 0
        and engines.total() <= compute["autograd_node"]
        and missing.total() == compute["unmarked"]
        and operators.total() == compute["named_op_with_backward_enclosure"]
        and enclosed.total() == phases["untagged"] + phases["no_api"]
        and wall["no_activity"] == total(rows, "gap_ns").total(),
        "Invalid timeline partition",
    )
    api = defaultdict(Counter)
    for row in rows:
        for phase, name, t in row["launch_gaps"]:
            api[phase, name].update(t)
    return dict(
        rank_updates=count,
        activities=total(rows, "calls"),
        wall_ms={k: wall[k] / 1e6 for k in KINDS},
        device_sum_ms={k: v / 1e6 for k, v in durations.items()},
        kernel_phase_ms={k: v / 1e6 for k, v in phases.items()},
        untagged_host_phase_ms={k: v / 1e6 for k, v in enclosed.items()},
        compute_ms={k: v / 1e6 for k, v in compute.items()},
        compute_launch_or_node_pct=100
        * (compute["launch_thread"] + compute["autograd_node"])
        / compute.total(),
        compute_with_host_pct=100 * (1 - compute["unmarked"] / compute.total()),
        additional_engine_ms={k: v / 1e6 for k, v in engines.most_common()},
        extra_backward_ops_ms={k: v / 1e6 for k, v in operators.most_common()},
        compute_unmarked_ms={k: v / 1e6 for k, v in missing.most_common()},
        ambiguous_correlations=sum(r["ambiguous_correlations"] for r in rows),
        direct_or_node_pct=100 * (1 - enclosed.total() / phases.total()),
        with_host_enclosure_pct=100 * (1 - enclosed["unmarked"] / phases.total()),
        gaps_ms={k: v / 1e6 for k, v in total(rows, "gap_ns").items()},
        nccl_kernel_ms={k: v / 1e6 for k, v in total(rows, "nccl_kernel_ns").items()},
        leading_gap_sources=[
            dict(
                phase=k[0],
                api=k[1],
                gaps=v["count"],
                ms=v["ns"] / 1e6,
                before_api_ms=v["before_api_ns"] / 1e6,
            )
            for k, v in sorted(api.items(), key=lambda t: -t[1]["ns"])[:20]
        ],
    )


def gap_context(arm, rank, step, start, end):
    """Approximate start/end relative to this step's host EMA event.

    NVTX starts just after the CUDA event is recorded. Compare to local
    monotonic timestamps at millisecond precision, never to another GPU.
    """
    host = arm["timelines"][rank]["rows"][step - 201]
    require(host["step"] == step, "Incorrect gap alignment")
    offsets = host["capture_offsets_ms"]

    def overlap(a, b):
        return max(0, min(end, b) - max(start, a))

    labels = {
        name: sum(overlap(a, b) for a, b in intervals)
        for name, intervals in offsets["host"].items()
    }
    return dict(
        host_ms={k: v for k, v in labels.items() if v > 0.01},
        gen2_ms=sum(overlap(a, b) for g, a, b in offsets["gc"] if g == 2),
        after_callback_ms=overlap(offsets["until_callback"], end),
    )


def gap_step(trace, at):
    """Assign an internal gap to the update owning its next activity."""
    offset = 0
    for step, interval in enumerate(trace["step_ns"], trace["first"]):
        end = offset + sum(interval.values())
        if offset <= at < end:
            return step, offset
        offset = end
    raise ValueError("Gap outside observed step")


def gap_arrival(arm, rank, step, start, end):
    """Limit a single gap's possible benefit by the next peer arrival.

    Split at entry and return of the host sync call. A post-return saving
    must survive to the following entry to count. No benefit is assigned
    inside sync, where the peer and launch dependencies are unresolved.
    """

    def margin(at):
        peers = [t["rows"][at - 201] for t in arm["timelines"]]
        require(len(peers) == 8 and all(p["step"] == at for p in peers), "Missing peer")
        arrivals = [p["arrival_relative_ms"] for p in peers]
        require(max(arrivals) == 0, "Wrong arrival reference")
        own = arrivals.pop(rank)
        return -own, -max(arrivals)

    host = arm["timelines"][rank]["rows"][step - 201]
    offsets = host["capture_offsets_ms"]["host"]
    ((sync, done),) = offsets["_sync_and_average_grads"]
    require(start < end and sync <= done, "Invalid gap or sync interval")
    early, lead = margin(step)
    following, next_lead = margin(step + 1)
    before = max(0.0, min(end, sync) - max(0, start))
    after = max(0.0, end - max(done, start))
    return dict(
        before_last_ms=early,
        before_sync_ms=before,
        isolated_advance_ms=min(before, lead),
        in_sync_ms=max(0.0, min(done, end) - max(sync, start)),
        after_return_ms=after,
        before_next_last_ms=following,
        next_advance_ms=min(after, next_lead),
        crosses_ema=start < 0,
    )


def large_gaps(traces, arm):
    """Retain all internal gaps of at least 100 ms, including mixed windows."""
    result = []
    for trace in traces:
        rank = trace["rank"]
        for sample in trace["gaps_at_least_100ms"]:
            ns, at, prior, next_name, phase, status, api, before, outer = sample
            require(100_000_000 <= ns <= at and 0 <= before <= ns, "Invalid gap")
            step, offset = gap_step(trace, at)
            start, end = (at - offset - ns) / 1e6, (at - offset) / 1e6
            result.append(
                dict(
                    rank=rank,
                    step=step,
                    ms=ns / 1e6,
                    end_ms=end,
                    before_api_ms=before / 1e6,
                    prior=prior,
                    next=next_name,
                    phase=phase,
                    status=status,
                    api=api,
                    enclosure=outer,
                    **gap_context(arm, rank, step, max(0, start), end),
                    **gap_arrival(arm, rank, step, start, end),
                )
            )
    return sorted(
        result, key=lambda x: (-x["ms"], -x["rank"], -x["step"], -x["end_ms"])
    )


def checkpoints(rows, labels):
    """Join two passes by rank, step and closure number. Keep unpaired calls."""
    origins = {(rank, step, seq): (name, n) for rank, step, seq, name, n in labels}
    require(len(origins) == len(labels), "Duplicate checkpoint identity")
    totals = defaultdict(Counter)
    slots = defaultdict(list)
    seen = set()
    for r in rows:
        for step, seq, fwd, replay in r["checkpoint_pairs_ns"]:
            ident = r["rank"], step, seq
            require(
                r["first"] <= step <= r["last"]
                and ident not in seen
                and ident in origins
                and fwd > 0
                and replay >= 0,
                "Unmatched closure",
            )
            seen.add(ident)
            name, i = origins[ident]
            totals[name].update(
                count=1,
                replayed=int(replay > 0),
                forward_ms=fwd / 1e6,
                replay_ms=replay / 1e6,
            )
            if name == "pairformer_stack":
                slots[i].append((fwd / 1e6, replay / 1e6))
    count = sum(len(r["step_ns"]) for r in rows)
    require(
        set(slots) == set(range(48)) and all(len(v) == count for v in slots.values()),
        "Expected all 48 Pairformer blocks in each rank-update",
    )
    return dict(
        modules=totals,
        pairformer_columns=["block", "forward_median_ms", "replay_median_ms"],
        pairformer=[
            [i, median(a for a, b in slots[i]), median(b for a, b in slots[i])]
            for i in sorted(slots)
        ],
    )


def panel(rows, arm=None, labels=None, *, shaped=False):
    expected = (
        {(r, step, step) for r in range(8) for step in range(304, 308)}
        if shaped
        else {(r, a, b) for r in range(8) for a, b in windows(r)}
    )
    require(
        len(rows) == len(expected)
        and {(x["rank"], x["first"], x["last"]) for x in rows} == expected,
        "Incomplete rank-window set",
    )
    steps = []
    gaps = []
    for x in rows:
        require(
            x["wall_ns"] == total([dict(w=t) for t in x["step_ns"]], "w"),
            "Invalid step boundaries",
        )
        for i, t in zip(range(x["first"], x["last"] + 1), x["step_ns"], strict=True):
            steps.append([x["rank"], i, *[t[k] / 1e6 for k in KINDS]])
        for ns, at, prior, next_name, phase, source, api, before, outer in x[
            "longest_gaps"
        ]:
            step, offset = gap_step(x, at)
            gaps.append(
                [
                    ns / 1e6,
                    x["rank"],
                    step,
                    (at - offset) / 1e6,
                    prior,
                    next_name,
                    phase,
                    source,
                    api,
                    before / 1e6,
                    outer,
                ]
            )
    traced = (
        rows if shaped else [x for x in rows if x["rank"] == 3 and x["first"] == 233]
    )
    copies = Counter()
    for x in traced:
        for k, v in x["copy_context_ns"]:
            copies[tuple(k)] += v
    top = sorted(gaps, reverse=True)[:10]
    return dict(
        entire=partition_summary(rows),
        common={
            str(k): partition_summary([x for x in rows if x["first"] == k])
            for k in (range(304, 308) if shaped else (232, 233))
        },
        step_columns=["rank", "step", *KINDS],
        step_ms=sorted(steps),
        gap_columns=[
            "ms",
            "rank",
            "next_step",
            "end_ms",
            "prior",
            "next",
            "phase",
            "status",
            "api",
            "before_api_ms",
            "next_enclosure",
        ],
        longest=top,
        longest_context=[
            gap_context(arm, r, step, end - ms, end) for ms, r, step, end, *_ in top
        ]
        if arm
        else [],
        shaped_step=partition_summary(traced) if not shaped else None,
        checkpoints=checkpoints(rows, labels) if labels is not None else None,
        backward_outside_replay_ms={
            k: v / 1e6
            for k, v in total(traced, "backward_outside_replay_ns").most_common(20)
        },
        copy_context_ms=[[*k, v / 1e6] for k, v in copies.most_common(20)],
    )
