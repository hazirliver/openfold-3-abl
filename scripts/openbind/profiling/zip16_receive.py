"""Compare synchronous and background delivery on 2×8 GPUs at depth 12.

Locally run python3 -B -m scripts.openbind.profiling.zip16_receive prepare DIR.
From the completed campaign use PYTHONPATH=candidate/src python3 -B - SYNC RECEIVE
with this file on stdin. Only the new pair is compared for speed. Revalidate
9392 and 9393 as source, schedule and input references across allocations.
The bounded variant pins both decoders to the 9392 control. Decoder counters
must stay zero, while CPU and elapsed times must advance on every rank.
"""

import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind import check_audit
from scripts.openbind.profiling import (
    compare_runs,
    hopper_tails,
    rerun,
    stack_placement,
    suite,
    zip16_compare,
    zip16_stage,
)
from scripts.openbind.profiling import graph_depth as graph
from scripts.openbind.summarize import compare, require

SIDES = zip16_compare.SIDES
KEY = zip16_compare.KEY
WORLD = zip16_compare.WORLD
read = graph.read
REFERENCE = "repeat-UBDFrLS0"
JOBS = (9392, 9393)
PINS = {
    "queue_thread.py": (
        "5944c16133b5e17bf9c2418d8d9e4f42019c55a6a067b7a99a9147dbbeaefcab"
    ),
    "receive_rank.py": (
        "cfb6bac959be42e93a8c2a6bae8e488269e9a46e40331264781a4be3100d5a1c"
    ),
    "zip16_receive_rank.py": (
        "73dc0e476a3bfc80202ed623b40a923f4a26e1a7635b42123f0b3df95c4db303"
    ),
}
MARKERS = dict(
    zip16_receive=True,
    receiver_sha256=PINS["queue_thread.py"],
    receive_rank_sha256=PINS["receive_rank.py"],
    zip16_receive_rank_sha256=PINS["zip16_receive_rank.py"],
)
BOUNDED_MARKERS = dict(
    MARKERS,
    zip16_bounded=True,
    zip16_receive_rank_sha256=(
        "204fb94f909d1866991cc40dbe98ad36e995df3d5758e69f47e97e458ca570fa"
    ),
)


def validate_plan(plan):
    require(type(plan) is dict, "Missing receiver plan")
    markers = BOUNDED_MARKERS if "zip16_bounded" in plan else MARKERS
    require(
        "decoder_first" not in plan
        and all(
            type(plan.get(k)) is type(v) and plan[k] == v for k, v in markers.items()
        ),
        "Expected the fixed two-host receiver comparison",
    )
    zip16_stage.validate_plan({k: v for k, v in plan.items() if k not in markers})


def decoder(plan):
    """Worker receipt side for both jobs, independent of the delivery role."""
    return "baseline" if plan.get("zip16_bounded") else "candidate"


def check_rank_files(tools, plan=None):
    if plan is None:
        # The pinned entry calls us from SIDE/src/scripts/openbind/profiling.
        plan = read(tools.parents[4] / "plan.json")
    validate_plan(plan)
    pins = PINS | {"zip16_receive_rank.py": plan["zip16_receive_rank_sha256"]}
    require(
        all(rerun.sha(tools / k) == v for k, v in pins.items())
        and rerun.sha(tools / "zip_worker.py") == zip16_stage.WORKER
        and rerun.sha(tools / "zip_replay.py") == zip16_stage.REPLAY,
        "Unexpected receiver or decoder worker",
    )


def stage(root, plan):
    validate_plan(plan)
    graph.sources(root, plan)
    for side in SIDES:
        src = root / side / "src"
        tools = src / zip16_stage.TOOLS
        check_rank_files(tools, plan)
        require(
            not any(tools.glob("zip_*_rank.py"))
            and {p.name for p in tools.glob("zip16*_rank.py")}
            == {"zip16_receive_rank.py"}
            and all(
                (tools / k).is_file()
                for k in ("zip16_stage.py", "zip16_compare.py", "zip16_receive.py")
            )
            and not (tools / "stack16.py").exists(),
            "Unexpected two-host comparison helpers",
        )
        proof = zip16_stage.check_helpers(src)
    return proof


def reference(root, plan):
    validate_plan(plan)
    side = decoder(plan)
    ref = root.parent / REFERENCE
    require(ref.resolve() == ref and ref != root, "Wrong reference directory")
    saved = zip16_compare.extract(ref, *JOBS)
    require(
        saved["matched_samples"] == 3200 and saved["cpu_job"] == zip16_stage.JOB,
        "Wrong decoder reference",
    )
    source = ref / side / "src/scripts/openbind"
    for name in (
        "metrics.py",
        "dispatch.py",
        "pilot_rank.py",
        "replay.py",
        "turbo.py",
        "pilot.sbatch",
    ):
        require(
            rerun.sha(source / name)
            == rerun.sha(root / "candidate/src/scripts/openbind" / name),
            "Different pilot from the matched reference",
        )
    return ref, ref / side / "runs" / f"compare-cueq-384-{saved[side]['job']}"


def preflight(root, stage_dir):
    """Run before either job. The local dry run requires no private records."""
    require(stage_dir == root.parents[1], "Unexpected stage")
    _, reference_run = reference(root, read(root / "plan.json"))
    parent = stage_dir / "runs/parent-native-384-8433"
    control = stage_dir / rerun.GRAPH_REFERENCE
    receipt = read(control / "verified.json")
    runtime = "runtime-8399.sha256"
    required = [
        stage_dir / "env/runtime-8399.tar",
        stage_dir / "pilot.verified",
        stage_dir / "pilot/train_pdb_subset.yaml",
        parent / "checkpoints/last.ckpt",
        *(parent / f"replay/epoch-00001/rank-{r:05d}.pt" for r in range(WORLD)),
    ]
    require(
        all(p.is_file() and p.stat().st_size > 0 for p in required)
        and (stage_dir / "env" / runtime).read_bytes()
        == (control / runtime).read_bytes()
        and (receipt["global_step"], receipt["next_epoch"], receipt["sha256"])
        == (400, 2, rerun.GRAPH_REFERENCE_SHA256)
        and [
            s.split("  ", 1)[0]
            for s in (control / "inputs.sha256").read_text().splitlines()
            if s.endswith(".ckpt")
        ]
        == [read(parent / "verified.json")["sha256"]],
        "Missing parent, replay state or schedule",
    )
    with patch.object(check_audit, "RANKS", WORLD):
        ranks, _ = check_audit.load_audit(stage_dir / "audit-8431", 2)
        check_audit.preflight(parent, ranks, 384, 42)
        check_audit.compare(ranks, parent, 0)
        check_audit.compare(ranks, control, 1)
        check_audit.compare(ranks, reference_run, 1)


def resources(attempt, receive):
    from scripts.openbind.profiling import queue_thread

    paths = [attempt / f"rank-{i}/resource-check.json" for i in range(WORLD)]
    require(
        set(attempt.glob("rank-*/resource-check.json")) == set(paths)
        and (receive or not any(attempt.glob("rank-*/receiver.json")))
        and not any(attempt.glob("rank-*/update-checks.json"))
        and not any(attempt.glob("rank-*/pair-layout.json")),
        "Unexpected receiver or resource coverage",
    )
    if receive:
        observed = queue_thread.prefix_stats(attempt, count=200)
    snapshots = []
    for path in paths:
        require(
            not path.is_symlink() and not path.parent.is_symlink(), "Linked resources"
        )
        rows = read(path)
        queue_thread.validate_resources(rows, count=200)
        if receive:
            require(
                rows == read(path.with_name("receiver.json"))["resources"],
                "Inconsistent resource snapshots",
            )
        snapshots.extend(rows)
    result = dict(
        resources=dict(
            max_open_fds=max(s["fds"] for s in snapshots),
            min_fd_limit=min(
                (s["fd_limit"] for s in snapshots if s["fd_limit"] != -1), default=-1
            ),
            min_free_shm_gib=min(s["shared_free"] for s in snapshots) / 2**30,
            peak_trainer_gib=max(s["peak_kib"] for s in snapshots) / 2**20,
        )
    )
    if receive:
        require(
            observed["warmup"]["deliveries"] == 320
            and observed["timed"]["deliveries"] == 2880,
            "Incomplete receiver deliveries",
        )
        result["receiver"] = {k: observed[k] for k in ("warmup", "timed")}
    return result


def arm(root, plan, side, job, proof, *, pending=False):
    attempt = compare_runs.attempt(root, side, KEY)
    run = compare_runs.run_path(attempt)
    nodes = (attempt / "node").read_text().strip().split(",")
    require(
        side in SIDES
        and re.fullmatch(r"cueq-384-off\.[a-zA-Z0-9]{8}", attempt.name)
        and len(nodes) == len(set(nodes)) == 2
        and all(n and n != "auto" for n in nodes)
        and attempt.resolve() == attempt
        and run.resolve() == run
        and run == root / side / "runs" / f"compare-cueq-384-{job}"
        and (attempt / "id").read_text().strip() == str(job)
        and (attempt / "config").read_text().split()
        == ["cueq", "384", "off", "232", "238", "400", "0"]
        and not (attempt / "verified").is_symlink()
        and (pending or graph.receipt(root, side, KEY, str(job)) == (attempt, run)),
        "Wrong two-host timing attempt",
    )
    calls = read(run / "dispatch.json")
    expected = {
        graph.GRAPH: 20,
        graph.CLIP: 1,
        "_cueq_triangle_attn": 376,
        "_cueq_triangle_mult": 328,
    }
    require(
        calls.keys() <= expected.keys() | {"_attention", "_combine_projections"}
        and all(type(v) is int and v >= 0 for v in calls.values())
        and all(calls.get(k) == v for k, v in expected.items()),
        "Wrong first-batch dispatch",
    )
    suite.check_prefetch((attempt / "job.log").read_text(errors="replace"), 12, WORLD)
    suite.compiler_stats(run, WORLD, False)
    worker = decoder(plan)
    costs = zip16_compare.worker_costs(
        worker, proof, *zip16_stage.workers(attempt, worker, proof)
    )
    delivery = resources(attempt, side == "candidate")
    data = compare_runs.load_run(run)
    audit, hashes = graph.audit(attempt, run, data, world=WORLD)
    require(audit == "audit-8431", "Wrong CPU schedule")
    config = stack_placement.runner(root, plan, run, data[0]["provenance"], world=WORLD)
    results = zip16_compare.metrics(root, plan, f"{side}-{KEY}", run, data)
    return (
        dict(job=job, **costs, **delivery, **results),
        data,
        (nodes, calls, config, hashes),
    )


def check_attempt(run, attempt, key):
    root, side = attempt.parent.parent, attempt.parent.name
    plan = read(root / "plan.json")
    proof = stage(root, plan)
    require(
        side in SIDES
        and key == KEY
        and compare_runs.attempt(root, side, KEY) == attempt
        and compare_runs.run_path(attempt) == run,
        "Unexpected attempt",
    )
    arm(root, plan, side, int((attempt / "id").read_text()), proof, pending=True)


def extract(root, sync_job, receive_job):
    root = Path(root).resolve()
    plan = read(root / "plan.json")
    proof = stage(root, plan)
    jobs = (sync_job, receive_job)
    require(
        all(type(j) is int and j > max(JOBS) for j in jobs)
        and sync_job < receive_job
        and (root / "submission/ids").read_text().splitlines()
        == [f"{side} {KEY} {job}" for side, job in zip(SIDES, jobs, strict=True)]
        and not (root / "submission/profiles").exists(),
        "Unexpected timing jobs",
    )
    (sync, a, identity), (receive, b, other) = (
        arm(root, plan, side, job, proof) for side, job in zip(SIDES, jobs, strict=True)
    )
    require(identity == other, "Different hosts, dispatch, runner or schedule")
    paired = compare_runs.clean_pair(a, b, WORLD)
    ref, run = reference(root, plan)
    data = compare_runs.load_run(run)
    match = compare(a, data)
    require(
        (match["speedup"] is not None or match["cross_node_ratio"] is not None)
        and identity[1] == read(run / "dispatch.json")
        and identity[2]
        == stack_placement.runner(
            ref, read(ref / "plan.json"), run, data[0]["provenance"], world=WORLD
        ),
        "Different inputs, dispatch, runtime or runner from the matched reference",
    )
    tails = hopper_tails.compare_verified(jobs, (a, b))
    sync["preclip"] = tails["control"]
    receive["preclip"] = tails["candidate"]
    paired.update(
        seconds_saved_per_update=paired["baseline"] - paired["candidate"],
        p95_saved_s=sync["p95_max_rank_seconds"] - receive["p95_max_rank_seconds"],
        all_updates_saved_s=sync["all_updates_seconds"]
        - receive["all_updates_seconds"],
        mean_abs_mean_loss_delta=tails["mean_absolute_loss_delta"],
        mean_capped_norm_delta=receive["preclip"]["mean_capped"]
        - sync["preclip"]["mean_capped"],
        worst_update=tails["worst_update"],
        largest_changes=tails["largest_changes"],
    )
    report = dict(
        crop=384,
        depth=12,
        world_size=WORLD,
        nodes=2,
        per_node=8,
        updates=200,
        timed_updates=180,
        matched_samples=3200,
        cpu_job=proof["job"],
        reference_jobs=JOBS,
        same_reference_placement=match["same_rank_placement"],
        sync=sync,
        receive=receive,
        comparison=paired,
    )
    if plan.get("zip16_bounded"):
        report.update(zip16_bounded=True, reference_job=JOBS[0])
    return report


if __name__ == "__main__":
    try:
        args = sys.argv[1:]
        if len(args) == 2 and args[0] == "prepare":
            from scripts.openbind.profiling.zip16_receive_prepare import build

            build(Path(args[1]).absolute())
        elif args == ["check"]:
            stage(Path.cwd(), read(Path("plan.json")))
        elif args == ["preflight"]:
            stage(Path.cwd(), read(Path("plan.json")))
            preflight(Path.cwd(), Path.cwd().parents[1])
        elif len(args) == 3:
            check_attempt(Path(args[0]), Path(args[1]), args[2])
        else:
            require(len(args) == 2, "Expected synchronous and receiver jobs")
            print(json.dumps(extract(Path.cwd(), *map(int, args)), allow_nan=False))
    except Exception as err:
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(
            f"Delivery check failed in {tb.tb_frame.f_code.co_name}:{tb.tb_lineno}"
        )
