"""Check all four recycle counts per device on the matched shape diagnostics.

Pass the validated combined_report --shapes JSON, the timeline_sql
--shapes JSONL and the timeline_blocks JSON. Preserve the aggregate,
exclusive backward and unclassified timing per rank and update.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from scripts.openbind.profiling import allrank_stage as stage
from scripts.openbind.profiling import integrated_profile, latency_trial, live_gate
from scripts.openbind.profiling import timeline_report as report
from scripts.openbind.profiling.hopper_checks import require, unique

STEPS = {304: 3, 305: 2, 306: 0, 307: 1}
PROFILE_JOB = 10716


def row(arm, trace):
    i, rank = trace["first"] - 201, trace["rank"]
    draw = arm["ranks"][rank][i]
    timeline = arm["timelines"][rank]
    require(timeline["capture"] == [303, 308])
    clocks = timeline["rows"][i]
    require(
        trace["first"] == trace["last"] == draw["step"] == clocks["step"]
        and draw["recycles"] == STEPS[draw["step"]]
        and trace["backward_nodes_ns"]
        and trace["engine_only_ns"]
        and len(trace["step_ns"]) == 1
    )
    stats = report.partition_summary([trace])
    require(stats["rank_updates"] == 1 and stats["ambiguous_correlations"] == 0)
    return dict(
        step=draw["step"],
        rank=rank,
        recycles=draw["recycles"],
        tokens=draw["tokens"],
        clipped=draw["norm"] > 10,
        before_last_ms=-clocks["arrival_relative_ms"],
        gc_before_sync_ms=clocks["full_gc_before_sync_ms"],
        device_wall_ms=stats["wall_ms"],
        kernel_count=stats["activities"]["kernel"],
        compute_ms=stats["compute_ms"],
        direct_pct=stats["compute_launch_or_node_pct"],
        named_engine_ms=sum(stats["additional_engine_ms"].values()),
        unassigned_direct_ms=sum(
            v
            for k, v in stats["compute_ms"].items()
            if k not in ("launch_thread", "autograd_node")
        ),
        nested_replay_ms=sum(trace["nested_replay_ns"].values()) / 1e6,
        backward_ms={
            k: v / 1e6
            for k, v in Counter(trace["backward_outside_replay_ns"]).most_common(10)
        },
    )


def scheduler_summary(arm):
    """Report per-update means on the calling threads, including nested spans."""
    rows = []
    for timeline in arm["timelines"]:
        require(len(timeline["rows"]) == 200)
        for step, entry in enumerate(timeline["rows"], 201):
            require(entry["step"] == step)
            groups = entry["phases"]
            require(groups.keys() == entry["scheduler"].keys())
            for k, n in (("flat_sync", 1), ("flat_sum", 2), ("flat_normalize", 1)):
                require(groups[k][0] == n)
            if step >= 221 and not 302 <= step <= 309:
                rows.append(entry)
    require(len(rows) == 172 * 8)
    keys = sorted(set.intersection(*(set(r["scheduler"]) for r in rows)))
    result = {}
    for key in keys:
        waits = [r["scheduler"][key][0] for r in rows]
        result[key] = dict(
            mean_runnable_ms=fmean(waits),
            max_runnable_ms=max(waits),
            mean_timeslices=fmean(r["scheduler"][key][1] for r in rows),
            mean_host_ms=fmean(r["phases"][key][1] for r in rows),
            mean_thread_ms=fmean(r["phases"][key][2] for r in rows),
        )
    return result


def summarize(data, traces, labels):
    arm = data["arm"]
    integrated = "screens" in data
    expected = integrated_profile if integrated else stage
    require(
        type(data["job"]) is int
        and data["job"]
        == data["measurements"]["job"]
        == arm["job"]
        == (PROFILE_JOB if integrated else 10412)
        and data["plan_sha256"] == expected.PLAN
        and data["timeline_sha256"] == expected.TIMELINE
        and len(arm["ranks"]) == len(arm["timelines"]) == 8
    )
    extra = {}
    if integrated:
        for rank, (screen, draws) in enumerate(
            zip(data["screens"], arm["ranks"], strict=True)
        ):
            latency_trial.validate(screen, rank)
            live_gate.validate(screen["gates"], [r["recycles"] for r in draws])
        extra["scheduler"] = scheduler_summary(arm)
    panel = report.panel(traces, arm, labels, shaped=True)
    rows = sorted((row(arm, t) for t in traces), key=lambda x: (x["step"], x["rank"]))
    require(len(rows) == 32)
    require(
        sum(r["kernel_count"] for r in rows) == panel["entire"]["activities"]["kernel"]
    )
    gaps = report.large_gaps(traces, arm)
    require(
        [(g["ms"], g["rank"], g["step"]) for g in gaps[:10]]
        == [tuple(v[:3]) for v in panel["longest"] if v[0] >= 100]
    )
    return dict(
        job=data["job"],
        plan_sha256=expected.PLAN,
        timeline_sha256=expected.TIMELINE,
        timeline=report.clock_summary(arm, shaped=True),
        recycle_counts=STEPS,
        per_rank_update=rows,
        over_95=sum(x["direct_pct"] >= 95 for x in rows),
        gaps_at_least_100ms=gaps,
        traces=panel,
        **extra,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("export", "traces", "owners"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    traces = [
        json.loads(line, object_pairs_hook=unique)
        for line in args.traces.read_bytes().splitlines()
    ]
    data = json.loads(args.export.read_bytes(), object_pairs_hook=unique)
    owners = json.loads(args.owners.read_bytes(), object_pairs_hook=unique)
    print(json.dumps(summarize(data, traces, owners), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
