"""One ordered 2×8 bounded-reader screen, with background delivery throughout.

Run from a completed campaign via PYTHONPATH=candidate/src python3 -BS - D16 D12
with this file on stdin. Physical baseline is the first, depth-16 treatment.
Positive improvements always compare depth 16 to the second, depth-12 control.
Wait maxima are diagnostic. Cross-rank overlap prevents adding them to wall time.
"""

import json
import sys
from pathlib import Path
from statistics import fmean, median
from unittest.mock import patch

from scripts.openbind.profiling import (
    compare_runs,
    hopper_tails,
    lead_cpu,
    rerun,
    stack_placement,
    zip16_depth_rank,
    zip16_receive,
    zip16_stage,
)
from scripts.openbind.summarize import compare, read_rank, require

SIDES, KEY, WORLD = zip16_receive.SIDES, zip16_receive.KEY, zip16_receive.WORLD
read = zip16_receive.read
DEPTHS = zip16_depth_rank.DEPTHS
REFERENCE = "repeat-Vu3eMDlY"
JOBS = (9515, 9516)
CPU_JOB = 9548
CPU_MANIFEST = "3cc7e5c89c6fd32a76fad98a833c07f7b6b75c92a887a32a9a3ebafc730afad0"
TIMINGS = "zip16-bounded-receive-cpu-timings.json"
PINS = {
    "zip16_depth_rank.py": (
        "df8598269131507e8398b066f6beb27c31e41cc3c2c41588369cc54634ab92ac"
    ),
    "queue_thread.py": (
        "51d69fd956fa03073031ee8fd4310f5ab64b7c86b3b064c947a1d13c2db0ced5"
    ),
    "receive_rank.py": zip16_receive.PINS["receive_rank.py"],
    "zip16_receive.py": (
        "d5c424ddb45e25c78f079cfc100de7e1ce3fc42f5996f6e722595a4008180888"
    ),
    "zip16_compare.py": (
        "2584437815d81a64b3bbbb5c97ec0664732695c1f6e6823fc929225f6c67710f"
    ),
    "zip_worker.py": zip16_stage.WORKER,
    "zip_replay.py": zip16_stage.REPLAY,
}
MARKERS = dict(
    zip16_receive=True,
    zip16_bounded=True,
    zip16_depth_pair=True,
    zip16_depths=[16, 12],
    zip16_depth_rank_sha256=PINS["zip16_depth_rank.py"],
    receiver_sha256=PINS["queue_thread.py"],
    receive_rank_sha256=PINS["receive_rank.py"],
    zip16_depth_cpu_sha256="2673ed29377c84ded1c3a9504145ef4d0a3af436b831e6fd494b289d7370885f",
)


def validate_plan(plan):
    require(
        type(plan) is dict
        and "decoder_first" not in plan
        and all(
            type(plan.get(k)) is type(v) and plan[k] == v for k, v in MARKERS.items()
        )
        and all(type(d) is int for d in plan["zip16_depths"])
        and plan["zip16_depths"] == [DEPTHS[s] for s in SIDES],
        "Wrong ordered depth comparison",
    )
    zip16_stage.validate_plan({k: v for k, v in plan.items() if k not in MARKERS})


def check_rank_files(tools):
    require(
        all(rerun.sha(tools / name) == digest for name, digest in PINS.items())
        and {p.name for p in tools.glob("zip16*_rank.py")} == {"zip16_depth_rank.py"}
        and not any(tools.glob("zip_*_rank.py"))
        and not (tools / "stack16.py").exists(),
        "Wrong depth worker",
    )


def stage(root, plan):
    validate_plan(plan)
    zip16_receive.graph.sources(root, plan)
    for side in SIDES:
        src = root / side / "src"
        tools = src / zip16_stage.TOOLS
        check_rank_files(tools)
        proof = zip16_stage.check_helpers(src)
        require(
            rerun.sha(tools / TIMINGS) == MARKERS["zip16_depth_cpu_sha256"]
            and rerun.sha(tools / lead_cpu.TRACE) == lead_cpu.SCHEDULE,
            "Wrong paced depth qualification",
        )
        lead_cpu.validate(read(tools / TIMINGS), job=CPU_JOB, manifest=CPU_MANIFEST)
    return proof


def _draws(attempt, rank):
    return read(attempt / f"rank-{rank}/receiver.json")["deliveries"]["draws"]


def reference(root):
    """Recheck the original delivery pair, including its own decoder reference."""
    ref = root.parent / REFERENCE
    require(ref.resolve() == ref and ref != root, "Wrong delivery reference")
    plan = read(ref / "plan.json")
    require(plan.get("zip16_bounded") is True, "Expected bounded reference")
    report = zip16_receive.extract(ref, *JOBS)
    require(
        report["matched_samples"] == 3200 and report["reference_job"] == 9392,
        "Missing verified delivery comparison",
    )
    attempt = compare_runs.attempt(ref, "candidate", KEY)
    require(
        not any(attempt.glob("rank-*/depth.json"))
        and all(
            [row[1:] for row in rows]
            == [
                [d["ready_minus_request_ns"], d["wait_ns"]]
                for d in _draws(attempt, rank)
            ]
            for rank, rows in enumerate(lead_cpu.schedule())
        ),
        "Wrong 9516 request clocks",
    )
    for name in (
        "metrics.py",
        "dispatch.py",
        "pilot_rank.py",
        "replay.py",
        "turbo.py",
        "pilot.sbatch",
    ):
        file = "candidate/src/scripts/openbind/" + name
        require(
            rerun.sha(ref / file) == rerun.sha(root / file), "Pilot differs from 9516"
        )
    return ref, attempt


def preflight(root, stage_dir):
    require(stage_dir == root.parents[1], "Unexpected stage")
    stage(root, read(root / "plan.json"))
    ref, _ = reference(root)
    zip16_receive.preflight(ref, stage_dir)


def _window(draws, requests, rows, start, stop):
    indices = range(start - 201, stop - 200)
    wait = [max(rank[i]["wait_ns"] for rank in draws) for i in indices]
    by_rank = [sum(r[i]["ready_minus_request_ns"] > 0 for i in indices) for r in draws]
    return dict(
        late=sum(by_rank),
        late_by_rank=by_rank,
        late_steps=sum(
            any(r[i]["ready_minus_request_ns"] > 0 for r in draws) for i in indices
        ),
        sum_step_max_wait_s=sum(wait) / 1e9,
        max_wait_s=max(wait) / 1e9,
        median_request_interval_ms=median(
            (r[i] - r[i - 1]) / 1e6 for i in indices for r in requests
        ),
        mean_max_rank_seconds=fmean(
            max(r[i + 201]["seconds"] for r in rows) for i in indices
        ),
    )


def depth_receipts(attempt, run, depth):
    paths = [attempt / f"rank-{r}/depth.json" for r in range(WORLD)]
    require(set(attempt.glob("rank-*/depth.json")) == set(paths), "Missing clocks")
    requests, draws, samples, rows = [], [], [], []
    for rank, p in enumerate(paths):
        require(not p.is_symlink(), "Linked request clock")
        delivery = read(p.with_name("receiver.json"))["deliveries"]
        clock = zip16_depth_rank.validate(read(p), delivery, rank, depth)
        draws.append(delivery["draws"])
        requests.append(clock["requests_ns"])
        samples.extend(clock["samples"])
        rows.append(read_rank(run / f"metrics/rank-{rank:05d}.jsonl", rank, WORLD)[1])
    tensors = [[d["cpu_unpinned"] for d in r] for r in draws]
    require(sum(map(sum, tensors)) == lead_cpu.TENSORS, "Changed loader payload")
    return dict(
        depth=depth,
        handoff={
            f"{lo}_{hi}": _window(draws, requests, rows, lo, hi)
            for lo, hi in ((221, 400), (221, 370), (371, 400))
        },
        queue_resources=dict(
            samples=len(samples),
            max_open_fds=max(s["fds"] for s in samples),
            max_worker_fds=max(s["worker_fds"] for s in samples),
            min_fd_limit=min(s["fd_limit"] for s in samples),
            min_free_shm_gib=min(s["shared_free"] for s in samples) / 2**30,
            peak_trainer_gib=max(s["peak_kib"] for s in samples) / 2**20,
        ),
    ), tensors


def arm(root, plan, side, job, proof, *, pending=False):
    from scripts.openbind.profiling import queue_thread

    # The original postcheck verifies the depth-12 constructor marker on both
    # sides. Require its stricter receiver path for BOTH physical job slots.
    resources = zip16_receive.resources
    depth = DEPTHS[side]

    def threaded(attempt, expected):
        require(expected is (side == "candidate"), "Unexpected job role")
        return resources(attempt, True)

    with (
        patch.object(queue_thread, "DEPTH", depth),
        patch.object(zip16_receive, "resources", threaded),
    ):
        result, data, identity = zip16_receive.arm(
            root, plan, side, job, proof, pending=pending
        )
    attempt = compare_runs.attempt(root, side, KEY)
    evidence, tensors = depth_receipts(attempt, compare_runs.run_path(attempt), depth)
    result.update(evidence)
    return result, data, (*identity, tensors)


def check_attempt(run, attempt, key):
    root, side = attempt.parent.parent, attempt.parent.name
    plan = read(root / "plan.json")
    proof = stage(root, plan)
    require(
        side in SIDES
        and key == KEY
        and compare_runs.attempt(root, side, KEY) == attempt
        and compare_runs.run_path(attempt) == run,
        "Wrong depth attempt",
    )
    arm(root, plan, side, int((attempt / "id").read_text()), proof, pending=True)


def extract(root, depth16_job, depth12_job):
    root = Path(root).resolve()
    plan = read(root / "plan.json")
    proof = stage(root, plan)
    jobs = (depth16_job, depth12_job)
    ledger = root / "submission/ids"
    require(
        all(type(j) is int and j > CPU_JOB for j in jobs)
        and depth16_job < depth12_job
        and not ledger.is_symlink()
        and ledger.read_text().splitlines()
        == [f"{s} {KEY} {j}" for s, j in zip(SIDES, jobs, strict=True)]
        and not (root / "submission/profiles").exists(),
        "Wrong D16 then D12 submissions",
    )
    (trial, b, x), (control, a, y) = (
        arm(root, plan, s, j, proof) for s, j in zip(SIDES, jobs, strict=True)
    )
    require(x == y, "Different hosts, dispatch, runner, schedule or tensor counts")
    paired = compare_runs.clean_pair(a, b, WORLD)
    ref, attempt = reference(root)
    run = compare_runs.run_path(attempt)
    old = compare_runs.load_run(run)
    match = compare(a, old)
    require(
        (match["speedup"] is not None or match["cross_node_ratio"] is not None)
        and y[1] == read(run / "dispatch.json")
        and y[2]
        == stack_placement.runner(
            ref, read(ref / "plan.json"), run, old[0]["provenance"], world=WORLD
        )
        and y[4]
        == [[d["cpu_unpinned"] for d in _draws(attempt, r)] for r in range(WORLD)],
        "Different schedule, configuration or payload from 9516",
    )
    tails = hopper_tails.compare_verified(jobs[::-1], (a, b))
    control["preclip"], trial["preclip"] = tails["control"], tails["candidate"]
    paired.update(
        baseline_depth=12,
        candidate_depth=16,
        seconds_saved_per_update=paired["baseline"] - paired["candidate"],
        p95_saved_s=control["p95_max_rank_seconds"] - trial["p95_max_rank_seconds"],
        all_updates_saved_s=control["all_updates_seconds"]
        - trial["all_updates_seconds"],
        mean_abs_mean_loss_delta=tails["mean_absolute_loss_delta"],
        mean_capped_norm_delta=trial["preclip"]["mean_capped"]
        - control["preclip"]["mean_capped"],
        worst_update=tails["worst_update"],
        largest_changes=tails["largest_changes"],
    )
    return dict(
        crop=384,
        world_size=WORLD,
        nodes=2,
        per_node=8,
        updates=200,
        timed_updates=180,
        matched_samples=3200,
        cpu_job=CPU_JOB,
        decoder_cpu_job=proof["job"],
        zip16_bounded=True,
        zip16_depth_pair=True,
        depth_order=[16, 12],
        reference_job=JOBS[1],
        same_reference_placement=match["same_rank_placement"],
        depth12=control,
        depth16=trial,
        comparison=paired,
    )


if __name__ == "__main__":
    try:
        args = sys.argv[1:]
        if args == ["check"]:
            stage(Path.cwd(), read(Path("plan.json")))
        elif args == ["preflight"]:
            preflight(Path.cwd(), Path.cwd().parents[1])
        elif len(args) == 3:
            check_attempt(Path(args[0]), Path(args[1]), args[2])
        else:
            require(len(args) == 2, "Expected D16 D12 jobs")
            print(json.dumps(extract(Path.cwd(), *map(int, args)), allow_nan=False))
    except Exception as err:
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(f"Depth check failed in {tb.tb_frame.f_code.co_name}:{tb.tb_lineno}")
