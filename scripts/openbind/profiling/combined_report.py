"""Read verified combined campaigns from a private training directory.

Feed this file to PYTHONPATH=candidate/src python3 -BS - ORIGINAL TILES
PLAN_SHA256. A private run must pass the staged reader before any metrics
are exported. Emit relative times and counts only. The inter-rank arrival
comparison is defined for a single host with a common monotonic clock.
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

ROLES = ("original", "tiles")
STEPS = range(201, 401)
TIMED = range(221, 401)
BOUNDARY = "_sync_and_average_grads"
REQUIRED = {
    "backward",
    "loss",
    "clip_and_accumulate",
    BOUNDARY,
    "adam",
    "metrics",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _one(group, label):
    require(len(group[label]) == 1, f"Expected one {label} span")
    return group[label][0]


def clocks(data, rank):
    """Keep nested intervals separate. Align arrivals on host time only."""
    require(data["version"] == 1 and data["rank"] == rank, "Wrong clock source")
    require(
        [r["step"] for r in data["memory"]] == list(STEPS), "Incomplete memory trace"
    )
    start, end = data["start"], data["end"]
    require(start[0] <= start[1] < end[0] <= end[1], "Clock calibration order")
    elapsed = data["elapsed_ms"]
    delta = (sum(end) - sum(start)) / 2e6 - elapsed
    error = max(bounds[1] - bounds[0] for bounds in (start, end)) / 2e6
    groups = defaultdict(lambda: defaultdict(list))
    scheduling = any("runnable_ns" in row or "slices" in row for row in data["spans"])
    for row in data["spans"]:
        lo, hi = row["host_ns"]
        a, b = row["cuda_ms"]
        require(
            row["step"] in STEPS
            and start[0] <= lo <= hi <= end[1]
            and 0 <= a <= b <= elapsed + 0.25
            and row["thread_ns"] >= 0
            and row["streams"][0] == row["streams"][1],
            "Invalid host or stream span",
        )
        if scheduling:
            require(
                all(
                    type(row.get(k)) is int and row[k] >= 0
                    for k in ("runnable_ns", "slices")
                ),
                "Incomplete scheduler data",
            )
        groups[row["step"]][row["label"]].append(row)
    snapshots = []
    for m in data["memory"]:
        step = m["step"]
        labels = groups[step]
        require(labels.keys() >= REQUIRED, "Missing training phase")
        sync = _one(labels, BOUNDARY)
        backward = _one(labels, "backward")
        metrics = _one(labels, "metrics")
        # Lightning runs the metrics callback before the module's batch-end
        # hook. Once the counter advances, EMA belongs to the preceding step.
        # The final EMA happens after the observer has been detached.
        if step == 201:
            require("ema" not in labels, "Unexpected initial EMA")
        else:
            ema = _one(labels, "ema")
            require(
                snapshots[-1]["finish"]
                <= ema["host_ns"][0]
                <= ema["host_ns"][1]
                <= backward["host_ns"][0],
                "EMA outside the previous batch-end hook",
            )
        require(
            backward["host_ns"][1]
            <= sync["host_ns"][0]
            < sync["host_ns"][1]
            <= metrics["host_ns"][0]
            <= metrics["host_ns"][1]
            <= m["end"],
            "Invalid update ordering",
        )
        phases = {}
        for name, rows in labels.items():
            # Rows of distinct labels can overlap, e.g. backward and recompute.
            phases["previous_ema" if name == "ema" else name] = [
                len(rows),
                sum(t["host_ns"][1] - t["host_ns"][0] for t in rows) / 1e6,
                sum(t["thread_ns"] for t in rows) / 1e6,
                sum(t["cuda_ms"][1] - t["cuda_ms"][0] for t in rows),
            ]
        collections = [(gen, (b - a) / 1e6) for i, gen, a, b in data["gc"] if i == step]
        gc_before = sum(
            max(0, min(sync["host_ns"][0], b) - a)
            for i, gen, a, b in data["gc"]
            if i == step and gen == 2
        )
        snapshots.append(
            dict(
                step=step,
                arrival=sync["host_ns"][0],
                sync_end=sync["host_ns"][1],
                finish=m["end"],
                phases=phases,
                gc=collections,
                full_gc_before_sync_ms=gc_before / 1e6,
                allocated=m["allocated"],
                peak=m["peak"],
                reserved=m["reserved"],
                retries=m["retries"],
            )
        )
        if scheduling:
            snapshots[-1]["scheduler"] = {
                "previous_ema" if name == "ema" else name: [
                    sum(r["runnable_ns"] for r in entries) / 1e6,
                    sum(r["slices"] for r in entries),
                ]
                for name, entries in labels.items()
            }
        if "wait" in labels:
            wait = _one(labels, "wait")
            require(wait["host_ns"][1] <= sync["host_ns"][0], "Demand after sync")
            snapshots[-1]["request"] = wait["host_ns"][0]
        if data["capture"][0] <= step <= data["capture"][1]:
            anchor = ema["host_ns"][0]
            snapshots[-1]["capture_offsets_ms"] = {
                "host": {
                    label: [[(v - anchor) / 1e6 for v in x["host_ns"]] for x in spans]
                    for label, spans in labels.items()
                },
                "gc": [
                    [gen, (a - anchor) / 1e6, (b - anchor) / 1e6]
                    for i, gen, a, b in data["gc"]
                    if i == step
                ],
                "until_callback": (m["end"] - anchor) / 1e6,
            }
    return dict(
        checkpoints=data["checkpoints"],
        capture=data["capture"],
        drift_ms=delta,
        calibration_ms=error,
        rows=snapshots,
    )


def alignment(ranks):
    """Normalize before export. No rank's absolute host timestamp leaves the host."""
    require(len(ranks) == 8, "Wrong world size")
    summary = []
    previous = None
    for step, rows in enumerate(zip(*(r["rows"] for r in ranks), strict=True), 201):
        require(all(r["step"] == step for r in rows), "Step drift")
        arrival = [row["arrival"] for row in rows]
        last = max(arrival)
        # A host API may return asynchronously. The time after the last
        # arrival describes common host work and can include GPU waits.
        summary.append(
            dict(
                step=step,
                last_rank=arrival.index(last),
                interval_ms=(last - previous) / 1e6 if previous is not None else None,
                spread_ms=(last - min(arrival)) / 1e6,
                sync_tail_ms=(max(row["sync_end"] for row in rows) - last) / 1e6,
                finish_tail_ms=(max(row["finish"] for row in rows) - last) / 1e6,
            )
        )
        previous = last
        for row in rows:
            if "request" in row:
                row["request_relative_ms"] = (row.pop("request") - last) / 1e6
            for key in ("arrival", "sync_end", "finish"):
                row[key + "_relative_ms"] = (row.pop(key) - last) / 1e6
    return summary


def _read(path):
    require(path.resolve(strict=True) == path, "Linked receipt")
    return json.loads(path.read_bytes())


def samples(record):
    """Count raw samples within the timed window, independent of integrations."""
    lo, hi = (record["bounds"][i][1] for i in (20, 200))
    rows = [r for r in record["samples"] if lo <= r["t"] < hi]
    require(rows and all(r["limit_w"] == 700 for r in rows), "Wrong board limit")
    return dict(
        total=len(rows),
        active_100=sum(r["gpu"] == 100 for r in rows),
        watts_630=sum(r["watts"] >= 630 for r in rows),
        both=sum(r["gpu"] == 100 and r["watts"] >= 630 for r in rows),
        watts_700=sum(r["watts"] >= 700 for r in rows),
        both_700=sum(r["gpu"] == 100 and r["watts"] >= 700 for r in rows),
    )


def telemetry(root, run, role, job, ranks):
    from scripts.openbind.profiling import observations

    boards, devices, counts = [], [], Counter()
    path = root / "observations" / ("candidate-joint-" + role)
    for rank, updates in enumerate(ranks):
        record = _read(path / f"gpu-{rank:05d}.json")
        require(record["rank"] == rank and record["job"] == str(job), "Wrong board")
        devices.append(record["device"])
        (_, timed), steps = observations.device(record, 8)
        require(
            all(
                abs(s["seconds"] - d["seconds"]) <= 1e-6
                for s, d in zip(steps, updates, strict=True)
            ),
            "Monitor window drift",
        )
        for s, d in zip(steps, updates, strict=True):
            d.update({k: s[k] for k in ("gpu", "watts", "joules")})
        boards.append(timed)
        counts.update(samples(record))
    placement = _read(run / "summary.json")["provenance"]["placement"]
    require(
        len(set(devices)) == 8
        and hashlib.sha256(json.dumps(devices).encode()).hexdigest() == placement,
        "Wrong placement",
    )
    return dict(
        samples=counts,
        boards=boards,
        timed=observations.combine(boards, len(TIMED)),
    )


def read_run(root, role, job, profile, *, switch=False):
    from scripts.openbind.profiling import compare_runs, queue_thread
    from scripts.openbind.summarize import read_rank

    folder = compare_runs.attempt(root, "candidate", "candidate-joint-" + role)
    run = compare_runs.run_path(folder)
    require(
        int((folder / "id").read_text()) == job and (folder / "verified").is_file(),
        "Expected completed timing role",
    )
    updates, timelines = [], []
    for rank in range(8):
        directory = folder / f"rank-{rank}"
        proof = _read(directory / "receiver.json")
        queue_thread.check_record(proof, rank, count=200)
        if profile:
            timelines.append(clocks(_read(directory / "timeline.json"), rank))
        _, steps, _, timed = read_rank(run / f"metrics/rank-{rank:05d}.jsonl", rank, 8)
        require(
            list(steps) == list(STEPS) and timed == list(TIMED),
            "Different epoch schedule",
        )
        values = []
        for i, draw in enumerate(proof["deliveries"]["draws"], 201):
            row = steps[i]
            (sample,) = row["microbatches"]
            require(row["finite"] and draw["ordinal"] == i - 200, "Invalid update")
            values.append(
                dict(
                    step=i,
                    seconds=row["seconds"],
                    tokens=sample["valid_tokens"],
                    recycles=sample["recycles"],
                    norm=row["grad_norm"],
                    loss=row["loss"],
                    peak=row["peak_allocated_bytes"],
                    reserved=row["peak_reserved_bytes"],
                    wait_ns=draw["wait_ns"],
                    lead_ns=-draw["ready_minus_request_ns"],
                )
            )
        updates.append(values)
    info = dict(job=job, ranks=updates)
    if switch:
        from scripts.openbind.profiling import sampler_switch

        info["sampler"] = []
        for rank in range(8):
            row = _read(folder / f"rank-{rank}/sampler-switch.json")
            sampler_switch.validate(row, rank, role)
            info["sampler"].append(row)
    info["hardware"] = telemetry(root, run, role, job, updates)
    if role == "tiles":
        from scripts.openbind.profiling import rerun, stack_joint_pair
        from scripts.openbind.profiling import tpf_concurrent_gate as gate

        info["startup"] = stack_joint_pair.startup_clock(
            gate.export(folder, job),
            "concurrent",
            job,
            gate.build._read(folder / "joint-build.json"),
            rerun.TPF_JOINT_TEXT,
            gate,
            training=True,
        )
    if profile:
        info.update(arrivals=alignment(timelines), timelines=timelines)
    return info


def analyze(arms, pair):
    """Compare actual updates. Never take a different slowest rank per step."""
    results = {}
    for role, arm in zip(ROLES, arms, strict=True):
        ranks = arm["ranks"]
        require(len(ranks) == 8 and arm["job"] == pair[role]["job"], "Unexpected role")
        for rank in ranks:
            require([row["step"] for row in rank] == list(STEPS), "Wrong draw order")
        timed = [d for rank in ranks for d in rank[20:]]
        times = [sum(d["seconds"] for d in rank[20:]) for rank in ranks]
        clips = [
            [r["step"], i]
            for i, rank in enumerate(ranks)
            for r in rank
            if r["norm"] > 10
        ]
        require(
            pair[role]["preclip"]["above_threshold"] == len(clips),
            "Clip audit mismatch",
        )
        seconds = max(times)
        tokens = sum(d["tokens"] for d in timed)
        require(tokens == pair[role]["timed_valid_tokens"], "Token audit mismatch")
        results[role] = dict(
            seconds=seconds,
            step_s=seconds / len(TIMED),
            tokens_s=tokens / seconds,
            peak_gib=max(d["peak"] for d in timed) / 2**30,
            clipped=clips,
            ready=sum(d["lead_ns"] >= 0 for d in timed),
            wait_max_ms=max(d["wait_ns"] for d in timed) / 1e6,
        )
        if "timelines" in arm:
            observed = arm["arrivals"][20:]
            results[role].update(
                last_arrivals=Counter(row["last_rank"] for row in observed),
                mean_spread_ms=fmean(row["spread_ms"] for row in observed),
                median_sync_tail_ms=median(row["sync_tail_ms"] for row in observed),
                mean_finish_tail_ms=fmean(row["finish_tail_ms"] for row in observed),
            )
    blocks = []
    for i in range(20, 200, 15):
        elapsed = [
            max(sum(d["seconds"] for d in r[i : i + 15]) for r in a["ranks"])
            for a in arms
        ]
        blocks.append((elapsed[0] - elapsed[1]) * 1000 / 15)
    mismatches = []
    for rank, (a, b) in enumerate(zip(*(arm["ranks"] for arm in arms), strict=True)):
        for x, y in zip(a, b, strict=True):
            require(
                (x["tokens"], x["recycles"]) == (y["tokens"], y["recycles"]),
                "Different inputs",
            )
            if (x["norm"] > 10) != (y["norm"] > 10):
                mismatches.append([x["step"], rank])
    a, b = (results[k]["seconds"] for k in ROLES)
    require(math.isfinite(a / b) and min(a, b) > 0, "Invalid duration")
    results.update(
        throughput_gain_pct=100 * (a / b - 1),
        saved_ms=(a - b) * 1000 / len(TIMED),
        faster_blocks=sum(t > 0 for t in blocks),
        block_saved_ms=blocks,
        clip_mismatches=mismatches,
    )
    return results


def collect(root, jobs, stamp):
    path = root / "plan.json"
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == stamp, "Wrong experiment plan"
    )
    plan = _read(path)
    require(
        plan["optimizer_prefix_job"] == 10110 and plan["receiver_loop"] is True,
        "Missing optimizer evidence",
    )
    if plan["train_seed"] == 43:
        from scripts.openbind.profiling import stack_dual_seed_pair as reader
    else:
        from scripts.openbind.profiling import stack_joint_pair as reader
    pair = reader.extract(root, *jobs)
    profile = "timeline_sha256" in plan
    switch = "sampler_switch_sha256" in plan
    require(not (switch and profile), "Confounded diagnostics")
    arms = [
        read_run(root, r, j, profile, switch=switch)
        for r, j in zip(ROLES, jobs, strict=True)
    ]
    return dict(
        plan_sha256=stamp,
        seed=plan["train_seed"],
        instrumented=profile or switch,
        pair=pair,
        summary=analyze(arms, pair),
        arms=arms,
    )


def shapes(root, job, stamp):
    """Verify the single tuned all-rank capture against the original base."""
    from scripts.openbind.profiling import rerun, stack_joint_pair, stack_placement

    require(
        hashlib.sha256((root / "plan.json").read_bytes()).hexdigest() == stamp,
        "Wrong diagnostic plan",
    )
    key = stack_joint_pair.KEYS[1]
    require(
        (root / "submission/ids").read_text().splitlines()
        == [f"candidate {key} {job}"],
        "Unexpected shape job",
    )
    stage_dir = root.parents[1]
    plan = stack_joint_pair.preflight(root, stage_dir)
    archive = stage_dir / rerun.PHASE_PROBE_REFERENCE
    _, reference, identity = stack_placement.arm(
        archive.parents[2], stack_placement.REFERENCE
    )
    trial = stack_joint_pair._arm(root, plan, key, job, reference, identity)
    arm = read_run(root, "tiles", job, True)
    require(
        all(x["capture"] == [303, 308] for x in arm["timelines"]), "Wrong shape range"
    )
    extra = {}
    if "activation_gate" in plan:
        from scripts.openbind.profiling import compare_runs, latency_trial

        folder = compare_runs.attempt(root, "candidate", key)
        screens = [_read(folder / f"rank-{i}/latency.json") for i in range(8)]
        for rank, record in enumerate(screens):
            latency_trial.validate(record, rank)
        extra["screens"] = screens
    return dict(
        plan_sha256=stamp,
        timeline_sha256=plan["timeline_sha256"],
        job=job,
        measurements=trial[0],
        arm=arm,
        **extra,
    )


def _control_arm(previous, role, job, plan_pin, reference, identity):
    """Load a control under its original job and source checks."""
    import importlib.util
    from unittest.mock import patch

    from scripts.openbind import profiling
    from scripts.openbind.profiling import (
        compare_runs,
        graph_depth,
        receiver_pair,
        stack_index_pair,
    )

    require(
        previous.resolve(strict=True) == previous
        and hashlib.sha256((previous / "plan.json").read_bytes()).hexdigest()
        == plan_pin,
        "Unexpected control",
    )
    plan = _read(previous / "plan.json")
    graph_depth.sources(previous, plan)
    source = previous / "candidate/src/scripts/openbind/profiling/stack_joint_pair.py"
    require(source.resolve(strict=True) == source, "Unexpected reader link")
    spec = importlib.util.spec_from_file_location(
        profiling.__name__ + ".archived_stack_joint_pair", source
    )
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    reader.validate_plan(plan)
    with patch.object(profiling, "stack_joint_pair", reader):
        original = receiver_pair.arm(previous, plan, role, job, reference, identity)
    folder = compare_runs.attempt(previous, "candidate", role)
    state = stack_index_pair._replay(compare_runs.run_path(folder))
    return *original, state


def integrated(root, previous, job, stamp, latency=None):
    """Join a single trial to the earlier seed-42 controls on the same boards."""
    from scripts.openbind.profiling import (
        compare_runs,
        rerun,
        stack_index_pair,
        stack_joint_pair,
        stack_placement,
    )

    require(
        previous.parent == root.parent
        and previous != root
        and previous.resolve(strict=True) == previous,
        "Expected sibling campaign",
    )
    require(
        hashlib.sha256((root / "plan.json").read_bytes()).hexdigest() == stamp
        and hashlib.sha256((previous / "plan.json").read_bytes()).hexdigest()
        == "cec22f1dd60ae94e9e6b3403f39306775e451f249cfe2bf1e7fad9f02cc79622",
        "Wrong plans",
    )
    key = stack_joint_pair.KEYS[1]
    require(
        (root / "submission/ids").read_text().splitlines() == [f"candidate {key} {job}"]
        and (previous / "submission/ids").read_text().splitlines()
        == [
            "candidate candidate-joint-tiles 10320",
            "candidate candidate-joint-original 10321",
        ],
        "Unexpected controls",
    )
    stage_dir = root.parents[1]
    plan = stack_joint_pair.preflight(root, stage_dir)
    require(
        plan["sampler_gate"] == 10335 and plan["reduction_gate"] == 10358,
        "Missing isolated trials",
    )
    archive = stage_dir / rerun.PHASE_PROBE_REFERENCE
    _, reference, identity = stack_placement.arm(
        archive.parents[2], stack_placement.REFERENCE
    )
    trial = stack_joint_pair._arm(root, plan, key, job, reference, identity)
    comparisons = {}
    for name, control_id, role in zip(
        ROLES, (10321, 10320), stack_joint_pair.KEYS, strict=True
    ):
        original = _control_arm(
            previous,
            role,
            control_id,
            "cec22f1dd60ae94e9e6b3403f39306775e451f249cfe2bf1e7fad9f02cc79622",
            reference,
            identity,
        )
        comparisons[name] = stack_index_pair._comparison(original, trial)
    if latency is not None:
        require(
            latency.parent == root.parent
            and latency not in (root, previous)
            and (latency / "submission/ids").read_text().splitlines()
            == [f"candidate {key} 10397"]
            and plan["activation_gate"] == 10456,
            "Expected integrated control",
        )
        prior = _control_arm(
            latency,
            key,
            10397,
            "1331c1a0cc0b894f98dba98d05eeeaa340a344866fa1acf92dfadefeb664cbd0",
            reference,
            identity,
        )
        comparisons["integrated"] = stack_index_pair._comparison(prior, trial)
    folder = compare_runs.attempt(root, "candidate", key)
    screens = [_read(folder / f"rank-{i}/latency.json") for i in range(8)]
    return dict(
        plan_sha256=stamp,
        checkpoint_sha256=_read(compare_runs.run_path(folder) / "verified.json")[
            "sha256"
        ],
        comparisons=comparisons,
        measurements=trial[0],
        arm=read_run(root, "tiles", job, False),
        screens=screens,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=int, nargs="+")
    parser.add_argument("stamp")
    command = parser.add_mutually_exclusive_group()
    command.add_argument("--shapes", action="store_true")
    command.add_argument("--integrated", type=Path, metavar="SEED42_ROOT")
    parser.add_argument("--gate-control", type=Path, metavar="INTEGRATED_ROOT")
    args = parser.parse_args()
    if args.gate_control and not args.integrated:
        parser.error("--gate-control requires --integrated")
    if args.shapes:
        (job,) = args.jobs
        result = shapes(Path.cwd(), job, args.stamp)
    elif args.integrated:
        (job,) = args.jobs
        latency = args.gate_control.absolute() if args.gate_control else None
        result = integrated(
            Path.cwd(), args.integrated.absolute(), job, args.stamp, latency
        )
    else:
        require(len(args.jobs) == 2, "Expected installed and tuned job numbers")
        result = collect(Path.cwd(), args.jobs, args.stamp)
    print(json.dumps(result, allow_nan=False))
