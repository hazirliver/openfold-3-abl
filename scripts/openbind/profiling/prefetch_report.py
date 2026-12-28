"""Summarize an isolated S01 prefetch pair without exposing logs or private paths.

Use `python3 -B prefetch_report.py ROOT --depth 4` on the private snapshot or
a local copy preserving relative paths. The script also works on stdin. Only
the numeric report may be shared. --clean-only is provisional until the
original compare_runs.py verifies the full clean and replay pair.
--gaps-only verifies the same pair and returns only its five profiled steps.
"""

import argparse
import json
import math
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

SIDES = ("baseline", "candidate")
SOURCE = "openfold3/core/data/framework/data_module.py"
# Pin the exact study files. A different patch needs fresh qualification.
DIGEST = {
    2: "09bb8da362b50a787b4604151c9df95284335ae6a121f65477fe4c7f477c9191",
    4: "25c41b970553d5547c4f274906c914bffaf63e1c4418830e60c813cd2184ba83",
    8: "96204dad38a73e7c0cd18be4b0256179034105ae756aac1eaa01665fc8486981",
    12: "2586dec24194718e6a51efa42bff5d00a7dd680873e930cfa43bc7f4b17ababc",
}
STEPS = range(233, 238)
PHASES = (
    "ema",
    "wait",
    "transfer",
    "run_trunk",
    "_rollout",
    "_train_diffusion",
    "loss",
    "backward",
    "clip_and_accumulate",
    "_sync_and_average_grads",
    "adam",
    "reset_accumulator",
)
DETAIL = (
    "sample_diffusion",
    "_attention",
    "api_sync",
    "runtime_launch_api",
    "osrt_ge_100us",
)


class InvalidReport(ValueError):
    """Safe messages only. Never interpolate untrusted input or filesystem names."""


def require(condition, message):
    if not condition:
        raise InvalidReport(message)


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), "Invalid measurement")
    return value


def attempt(root, key, job, depth):
    mode = "nsys" if key == "S01" else "off"
    # Plan pointers are absolute on the cluster. Never follow them directly.
    name = Path((root / "plan" / key).read_text().splitlines()[-1]).name
    require(re.fullmatch(rf"cueq-384-{mode}\.[a-zA-Z0-9]+", name), "Wrong attempt")
    path = root / name
    require((path / "id").read_text().strip() == job, "Job mismatch")
    verified = "partial-verified" if mode == "nsys" else "verified"
    require((path / verified).is_file(), "Missing attempt audit")
    log = (path / "job.log").read_text(errors="replace")
    if depth == 2:
        require("OF3_PREFETCH" not in log, "Unexpected baseline override")
    else:
        matches = re.findall(
            rf"OF3_PREFETCH rank=([0-7]) workers=1 depth={depth} persistent=False\b",
            log,
        )
        require(
            len(matches) == log.count("OF3_PREFETCH")
            and set(matches) == set("01234567"),
            "Missing or inconsistent prefetch markers",
        )
    stamps = re.findall(r"(?m)^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", log)
    elapsed = None
    # launch.sh inserts UTC lines around srun, including startup and shutdown.
    if len(stamps) == 4 and mode == "off":
        a, b = (datetime.strptime(x, "%Y-%m-%dT%H:%M:%SZ") for x in stamps[1:3])
        elapsed = (b - a).total_seconds()
        require(elapsed > 0, "Nonpositive srun duration")
    return path, elapsed


def summary(root, path, job):
    name = Path((path / "run").read_text().strip()).name
    require(name == f"compare-cueq-384-{job}", "Wrong run")
    s = json.loads((root / "runs" / name / "summary.json").read_text())
    expected = dict(
        run=name,
        start_step=200,
        end_step=400,
        updates=200,
        crops=1600,
        timed_updates=180,
        world_size=8,
        distinct_devices=8,
        diffusion_samples=32,
        matmul_precision="high",
        precision="bf16-mixed",
        turbo_backend=None,
    )
    require(
        all(s[k] == v for k, v in expected.items())
        and s["complete"] is True
        and s["finite"] is True
        and s["provenance"]["dispatch_observed"] is True
        and s["requested_backends"]["use_cueq_triangle_kernels"] is True,
        "Unexpected workload, dispatch or completion",
    )
    for group, keys in (
        (
            "input_hashes",
            (
                "pdb_id",
                "tokens",
                "crop_sha256",
                "preferred_chain_or_interface",
                "recycles",
            ),
        ),
        ("provenance", ("placement", "runtime", "source", "data", "instrumentation")),
    ):
        require(
            all(re.fullmatch("[a-f0-9]{64}", s[group][k]) for k in keys),
            "Incomplete receipt",
        )
    metrics = {
        field: number(s[field])
        for field in (
            "warmup_seconds",
            "timed_seconds",
            "all_updates_seconds",
            "seconds_per_update",
            "p50_max_rank_seconds",
            "p95_max_rank_seconds",
            "mean_preclip_grad_norm",
            "peak_allocated_bytes",
        )
    }
    require(
        min(metrics.values()) > 0
        and s["p50_max_rank_seconds"] <= s["p95_max_rank_seconds"]
        and s["all_updates_seconds"] >= max(s["warmup_seconds"], s["timed_seconds"])
        and s["all_updates_seconds"] <= s["warmup_seconds"] + s["timed_seconds"] + 1e-6
        and math.isclose(s["timed_seconds"], s["seconds_per_update"] * 180),
        "Inconsistent timing",
    )
    return metrics, (
        s["input_hashes"],
        s["provenance"],
        s["device"],
        s["torch_version"],
    )


def arrivals(path):
    """Single-node monotonic timestamps, first reduction inside gradient averaging."""
    files = [path / f"rank-{i}/trainer.jsonl" for i in range(8)]
    if not any(f.exists() for f in files):
        return None
    require(all(f.is_file() for f in files), "Missing trainer rank")
    by_step = {step: [] for step in STEPS}
    for rank, file in enumerate(files):
        phases = {
            step: {"wait": [], "_sync_and_average_grads": [], "reduce": []}
            for step in STEPS
        }
        with file.open() as stream:
            for line in stream:
                row = json.loads(line)
                require(row["rank"] == rank, "Trainer rank mismatch")
                if row["step"] not in phases or row["phase"] not in phases[row["step"]]:
                    continue
                start, end = number(row["start"]), number(row["end"])
                require(0 <= start <= end, "Invalid host interval")
                phases[row["step"]][row["phase"]].append((start, end))
        for step, ranges in phases.items():
            require(
                len(ranges["wait"]) == len(ranges["_sync_and_average_grads"]) == 1,
                "Incomplete wait or sync",
            )
            ((start, end),) = ranges["wait"]
            ((lo, hi),) = ranges["_sync_and_average_grads"]
            reductions = sorted(
                (a, b) for a, b in ranges["reduce"] if lo <= a <= b <= hi
            )
            require(end <= lo and len(reductions) == 3, "Incomplete reductions")
            by_step[step].append((reductions[0][0], (end - start) / 1e6))
    rows = []
    for step, times in by_step.items():
        first = min(t[0] for t in times)
        rank = max(range(8), key=lambda i: times[i][0])
        arrival, wait = times[rank]
        rows.append(
            dict(
                step=step,
                last_rank=rank,
                last_wait_ms=wait,
                arrival_spread_ms=(arrival - first) / 1e6,
            )
        )
    return dict(
        steps=rows,
        **{
            f"mean_{field}": statistics.fmean(row[field] for row in rows)
            for field in ("last_wait_ms", "arrival_spread_ms")
        },
    )


def trace_gaps(path, evidence, duration):
    """Keep only numeric fields from a fully correlated S01 trace."""
    a = json.loads(evidence.read_bytes())
    c = a["coverage"]
    require(
        a["rank"] == 0
        and not a["warnings"]
        and not a["dropped_records"]
        and c["joined_RUNTIME"] == c["device_records"] > 0,
        "Incomplete device correlation",
    )
    times = {step: {k: [0.0] * 8 for k in PHASES} for step in STEPS}
    for rank in range(8):
        source = path / f"rank-{rank}/trainer.jsonl"
        with source.open() as stream:
            for line in stream:
                r = json.loads(line)
                step, phase = r["step"], r["phase"]
                if step in times and phase in PHASES:
                    start, end = number(r["start"]), number(r["end"])
                    require(
                        r["rank"] == rank and 0 <= start <= end, "Bad phase interval"
                    )
                    times[step][phase][rank] += (end - start) / 1e6
    windows = {}
    for step in STEPS:
        raw = a["windows"][str(step)]
        wall, busy, idle, solo = (
            number(raw[k])
            for k in (
                "wall_ms",
                "gpu_busy_ms",
                "no_recorded_activity_ms",
                "nccl_without_other_activity_ms",
            )
        )
        require(
            0 <= solo <= busy <= wall
            and idle >= 0
            and math.isclose(busy + idle, wall, abs_tol=1e-5),
            "Bad GPU coverage",
        )
        host = {}
        for key in PHASES + DETAIL:
            if key not in raw["host"] and key in DETAIL:
                continue
            row = raw["host"][key]
            calls = row["calls"]
            length = number(row["union_ms"])
            gap = number(row["without_recorded_gpu_ms"])
            require(
                type(calls) is int
                and calls >= 0
                and 0 <= gap <= min(idle, length) + 1e-5
                and 0 <= length <= wall + 1e-5,
                "Invalid host phase coverage",
            )
            host[key] = dict(calls=calls, union_ms=length, without_recorded_gpu_ms=gap)
        windows[str(step)] = dict(
            wall_ms=wall,
            gpu_busy_ms=busy,
            no_recorded_activity_ms=idle,
            nccl_without_other_activity_ms=solo,
            host=host,
            host_rank0_ms={k: v[0] for k, v in times[step].items()},
            median_host_peer_ms={
                k: statistics.median(v[1:]) for k, v in times[step].items()
            },
        )
    require(
        math.isclose(
            statistics.fmean(w["wall_ms"] for w in windows.values()),
            duration,
            abs_tol=1e-3,
        ),
        "Profiled wall time mismatch",
    )
    return windows


def report(root, depth, clean_only=False, gaps_only=False):
    require(not (clean_only and gaps_only), "Choose one export mode")
    plan = json.loads((root / "plan.json").read_text())
    ref = plan.get("reference_prefetch", 2)
    require(
        (ref, depth) in ((2, 4), (2, 8), (4, 8), (2, 12), (8, 12)),
        "Invalid reference depth",
    )
    require(
        [
            plan[k]
            for k in (
                "case",
                "backend",
                "crop",
                "rank",
                "first",
                "last",
                "stop",
                "nodes",
                "per_node",
            )
        ]
        == ["S01", "cueq", 384, 0, 233, 237, 244, 1, 8]
        and plan["changes"] == {SOURCE: [DIGEST[ref], DIGEST[depth]]},
        "Expected isolated one-node cuEq prefetch experiment",
    )
    ledger = [s.split() for s in (root / "submission/ids").read_text().splitlines()]
    jobs = {(side, key): job for side, key, job in ledger}
    expected = [(side, key) for side, key, _ in plan["jobs"]] + [
        ("analysis", "compare")
    ]
    require(
        list(jobs) == expected
        and len(set(jobs.values())) == len(ledger)
        and all(re.fullmatch("[1-9][0-9]*", job) for job in jobs.values()),
        "Invalid job ledger",
    )
    clean = [
        key for side, key, mode in plan["jobs"] if side == "baseline" and mode == "off"
    ]
    require(
        clean and clean == [f"clean-{i + 1}" for i in range(len(clean))],
        "No complete pairs",
    )
    final = None if clean_only else json.loads((root / "comparison.json").read_text())
    shared_graph = plan.get("shared_graph_loop", False)
    if shared_graph:
        from scripts.openbind.profiling import graph_depth

        require(not gaps_only, "The shared graph comparison has no replay")
        graph_depth.validate_plan(plan)
        if final is not None:
            require(
                final.get("shared_graph_loop") is True
                and final["clean"] == graph_depth.validate(root, plan),
                "Shared graph results failed verification",
            )
    if final is not None:
        require(len(final["clean"]) == len(clean), "Incomplete comparison")
    pairs = []
    for index, key in enumerate(clean):
        pair, receipts = {}, []
        for side, d in zip(SIDES, (ref, depth)):
            job = jobs[side, key]
            path, elapsed = attempt(root / side, key, job, d)
            metrics, receipt = summary(root / side, path, job)
            require(
                elapsed is None or elapsed + 1 >= metrics["all_updates_seconds"],
                "srun shorter than training window",
            )
            pair[side] = {**metrics, "srun_seconds": elapsed}
            receipts.append(receipt)
        require(receipts[0] == receipts[1], "Unmatched inputs, placement or runtime")
        a, b = (pair[s] for s in SIDES)
        pair["throughput_pct"] = 100 * (a["timed_seconds"] / b["timed_seconds"] - 1)
        pair["all_updates_saved_seconds"] = (
            a["all_updates_seconds"] - b["all_updates_seconds"]
        )
        pair["p95_saved_seconds"] = (
            a["p95_max_rank_seconds"] - b["p95_max_rank_seconds"]
        )
        if a["srun_seconds"] is not None and b["srun_seconds"] is not None:
            pair["srun_saved_seconds"] = a["srun_seconds"] - b["srun_seconds"]
        if final is not None:
            r = final["clean"][index]
            pair["max_loss_delta"] = number(r["max_loss_delta"])
            require(
                all(
                    math.isclose(number(r[s]), pair[s]["seconds_per_update"])
                    for s in SIDES
                )
                and math.isclose(
                    number(r["throughput_pct"]), pair["throughput_pct"], abs_tol=1e-8
                ),
                "Timings disagree with comparison",
            )
            pair["max_loss_delta"] = number(r["max_loss_delta"])
        pairs.append(pair)
    result = dict(
        provisional=clean_only,
        **(
            {"stock_depth_assumed": 2} if ref == 2 else {"baseline_depth_verified": ref}
        ),
        candidate_depth_verified=depth,
        pairs=pairs,
        median_throughput_pct=statistics.median(p["throughput_pct"] for p in pairs),
    )
    if shared_graph:
        result.update(shared_graph_loop=True, reader_sha256=plan["reader_sha256"])
    elif final is not None:
        replay = {}
        gaps = {}
        for side, d in zip(SIDES, (ref, depth)):
            path, _ = attempt(root / side, "S01", jobs[side, "S01"], d)
            trace = final[side]
            wall = number(trace["wall_ms"])
            busy = number(trace["busy_pct"])
            solo = number(trace["nccl_without_other_activity_ms"])
            require(
                wall > 0 and 0 <= busy <= 100 and 0 <= solo <= wall * busy / 100,
                "Inconsistent GPU interval coverage",
            )
            replay[side] = dict(
                all_rank_host=arrivals(path),
                rank0_wall_ms=wall,
                rank0_gpu_busy_pct=busy,
                rank0_busy_excluding_nccl_alone_pct=busy - 100 * solo / wall,
                rank0_input_gap_ms=number(trace["wait"]),
                rank0_nccl_alone_ms=solo,
            )
            if "mean_power_w" in trace:
                replay[side]["all_gpu_replay_mean_w_including_startup_export"] = number(
                    trace["mean_power_w"]
                )
            if gaps_only:
                gaps[side] = dict(
                    job=int(jobs[side, "S01"]),
                    windows=trace_gaps(
                        path, root / "traces" / side / "analysis.json", wall
                    ),
                )
        require(
            (replay["baseline"]["all_rank_host"] is None)
            == (replay["candidate"]["all_rank_host"] is None),
            "Mismatched trainer coverage",
        )
        result["diagnostic_233_237"] = replay
        if gaps_only:
            return gaps
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--depth", type=int, choices=(4, 8, 12), default=4)
    parser.add_argument("--clean-only", action="store_true")
    parser.add_argument("--gaps-only", action="store_true")
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                report(args.root, args.depth, args.clean_only, args.gaps_only),
                indent=2,
                allow_nan=False,
            )
        )
    except InvalidReport as exc:
        sys.exit(str(exc))
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError):
        sys.exit("Missing or malformed prefetch receipts")


if __name__ == "__main__":
    main()
