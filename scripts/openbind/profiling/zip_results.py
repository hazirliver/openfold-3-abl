"""Read one completed ZIP campaign, using its staged package on PYTHONPATH.

Run PYTHONPATH=candidate/src python3 -B - 8 with this script on stdin, or
substitute 12 for the wider decoder. Compare each arm to its own control.
The two campaigns change both the prefetch depth and the decoder limits.
Worker times sum eight workers' processing for timed draws. Their work can
overlap training and the other workers.
"""

import json
import math
import re
import sys
from pathlib import Path
from statistics import median

from scripts.openbind.profiling import graph_depth as graph
from scripts.openbind.profiling import zip_compare
from scripts.openbind.summarize import read_rank, require

SIDES = ("baseline", "candidate")
SCOPES = {8: ("zip-stream", 9308), 12: ("zip-wide-12", 9330)}
CADENCE = (
    "seconds_per_update",
    "p50_max_rank_seconds",
    "p95_max_rank_seconds",
    "first_update_seconds",
    "warmup_seconds",
    "all_updates_seconds",
    "peak_allocated_bytes",
    "peak_reserved_bytes",
)


def number(v):
    require(type(v) in (int, float) and math.isfinite(v), "Invalid measurement")
    return v


def matches(saved, actual):
    """Allow only small float summation differences across Python versions."""
    if type(saved) is not type(actual):
        return False
    if isinstance(actual, dict):
        return saved.keys() == actual.keys() and all(
            matches(saved[k], v) for k, v in actual.items()
        )
    if isinstance(actual, list):
        return len(saved) == len(actual) and all(
            matches(a, b) for a, b in zip(saved, actual, strict=True)
        )
    if isinstance(actual, float):
        return math.isclose(number(saved), number(actual), rel_tol=1e-12, abs_tol=1e-12)
    return saved == actual


def variation(values):
    return dict(min=min(values), median=median(values), max=max(values))


def cadence(root, side, key, job):
    attempt, run = graph.receipt(root, side, key, job)
    summary = graph.read(run / "summary.json")
    require(
        graph.read(attempt / "audit.json")["audit"] == "audit-8047"
        and re.search(
            r"(?m)^[a-f0-9]{64}  .*/parent-cueq-384-8051/checkpoints/last\.ckpt$",
            (run / "inputs.sha256").read_text(),
        )
        and summary["torch_version"] == "2.10.0+cu128"
        and summary["p50_max_rank_seconds"] <= summary["p95_max_rank_seconds"]
        and summary["peak_allocated_bytes"] <= summary["peak_reserved_bytes"]
        and all(number(summary[k]) > 0 for k in CADENCE),
        "Unexpected workload or timing",
    )
    # observations.training verifies the timed maximum. Check every individual
    # rank/update as well, without comparing absolute timestamps across jobs.
    for rank in range(8):
        path = run / f"metrics/rank-{rank:05d}.jsonl"
        start, rows, epochs, timed = read_rank(path, rank, 8)
        sensor = graph.read(
            root / "observations" / f"{side}-{key}" / f"gpu-{rank:05d}.json"
        )
        bounds = dict(sensor["bounds"])
        require(
            start["epoch"] == 1
            and len(epochs) == 1
            and math.isclose(
                sum(rows[s]["seconds"] for s in timed), epochs[0][1], abs_tol=1e-5
            )
            and all(
                math.isclose(
                    bounds[s] - bounds[s - 1], number(r["seconds"]), abs_tol=1e-6
                )
                and number(r["seconds"]) > 0
                and number(r["lr"]) > 0
                and len(r["microbatches"]) == 1
                and r["microbatches"][0]["batch_idx"] == s - 201
                for s, r in rows.items()
            ),
            "Observer or trainer step mismatch",
        )
    return {k: number(summary[k]) for k in CADENCE}


def arm(root, side, key, job, pair):
    result = cadence(root, side, key, job)
    hw = pair["hardware"][side]
    require(
        hw["limit_w"] == 700
        and hw["samples"] >= hw["full_activity"] >= hw["full_and_90pct"] >= 0
        and hw["samples"] - 8 == hw["intervals"] >= hw["intervals_90pct"] >= 0
        and math.isclose(result["seconds_per_update"], pair[side], rel_tol=1e-12),
        "Inconsistent power or duration",
    )
    gauges = (
        "gpu",
        "memory",
        "used_gib",
        "watts",
        "limited",
        "sm_mhz",
        "peak_temp",
        "cpu",
        "ram_gib",
        "read_mib_s",
        "write_mib_s",
        "j_update",
        "tokens_j",
    )
    power = (
        "limit_w",
        "samples",
        "full_activity",
        "full_and_90pct",
        "intervals",
        "intervals_90pct",
        "max_rank_update_w",
    )
    window = pair["stream"]["221_400"][side]
    total = window["total"]
    return dict(
        job=int(job),
        **result,
        tokens_s=number(hw["tokens_s"]),
        telemetry={k: number(hw["timed"][k]) for k in gauges},
        power={k: number(hw[k]) for k in power},
        worker_peak_kib=max(pair["worker_peak_kib"][side]),
        archive_elapsed_s=total["elapsed_ns"] / 1e9,
        archive_cpu_s=total["cpu_ns"] / 1e9,
        archive_elapsed_s_per_worker=variation(window["elapsed_s_by_rank"]),
        archive_cpu_s_per_worker=variation(window["cpu_s_by_rank"]),
    )


def paired(root, index, jobs, pair):
    key = f"clean-{index}"
    arms = {s: arm(root, s, key, jobs[s, key], pair) for s in SIDES}
    a, b = arms.values()
    stream = pair["stream"]["221_400"]
    saved = [
        x - y
        for x, y in zip(
            stream["baseline"]["elapsed_s_by_rank"],
            stream["candidate"]["elapsed_s_by_rank"],
            strict=True,
        )
    ]
    return dict(
        **arms,
        candidate_first=int(index == 2),
        throughput_pct=number(pair["throughput_pct"]),
        seconds_saved_per_update=a["seconds_per_update"] - b["seconds_per_update"],
        all_updates_saved_s=a["all_updates_seconds"] - b["all_updates_seconds"],
        p95_saved_s=a["p95_max_rank_seconds"] - b["p95_max_rank_seconds"],
        archive_elapsed_saved_pct=100
        * (1 - b["archive_elapsed_s"] / a["archive_elapsed_s"]),
        archive_cpu_saved_pct=100 * (1 - b["archive_cpu_s"] / a["archive_cpu_s"]),
        faster_workers=sum(v > 0 for v in saved),
        archive_elapsed_saved_s_per_worker=variation(saved),
    )


def extract(root, depth):
    root = Path(root).resolve()
    require(type(depth) is int and depth in SCOPES, "Expected depth 8 or 12")
    experiment, proof_job = SCOPES[depth]
    plan = graph.read(root / "plan.json")
    require(plan["experiment"] == experiment, "Wrong decoder experiment")
    # This verifies the staged sources, pinned CPU proof and all three traffic
    # windows, six clean checkpoints, rank assignments and the ordered ledger.
    clean = zip_compare.validate(root, plan)
    expected = dict(clean=clean, shared_graph_loop=True, zip_stream=True)
    # The original depth-8 comparison predates the extra publication fields.
    if depth == 12:
        expected.update(
            experiment=experiment, zip_parity_sha256=plan["zip_parity_sha256"]
        )
    require(
        len(clean) == 3 and matches(graph.read(root / "comparison.json"), expected),
        "Changed or incomplete comparison",
    )
    ledger = [
        line.split() for line in (root / "submission/ids").read_text().splitlines()
    ]
    jobs = {(side, key): job for side, key, job in ledger}
    pairs = [paired(root, i, jobs, pair) for i, pair in enumerate(clean, 1)]
    spreads = {
        side: {
            k: variation([p[side][k] for p in pairs])
            for k in (
                "seconds_per_update",
                "p95_max_rank_seconds",
                "all_updates_seconds",
            )
        }
        for side in SIDES
    }
    spreads["paired"] = {
        k: variation([p[k] for p in pairs])
        for k in (
            "throughput_pct",
            "seconds_saved_per_update",
            "all_updates_saved_s",
            "p95_saved_s",
            "archive_elapsed_saved_pct",
            "archive_cpu_saved_pct",
        )
    }
    return dict(
        depth=depth,
        analysis_job=int(jobs["analysis", "compare"]),
        cpu_job=proof_job,
        matched_draws_per_run=1600,
        timed_updates_per_run=180,
        faster_pairs=sum(p["throughput_pct"] > 0 for p in pairs),
        candidate_traffic_per_run={
            window: {
                field: number(clean[0]["stream"][window]["candidate"]["total"][field])
                for field in (
                    "native_members",
                    "native_input_bytes",
                    "native_output_bytes",
                    "fallback_members",
                    "fallback_input_bytes",
                    "fallback_output_bytes",
                )
            }
            for window in ("201_400", "221_244", "221_400")
        },
        pairs=pairs,
        variation=spreads,
    )


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 2, "Expected one depth")
        print(json.dumps(extract(Path.cwd(), int(sys.argv[1])), allow_nan=False))
    except Exception as err:
        # Never echo raw file contents, paths or the supplied argument.
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"ZIP verification failed in {name} at line {tb.tb_lineno}")
