"""Check the synchronous and background 2x8 runs against 9367 and 9368.

From the completed pair root use PYTHONPATH=candidate/src python3 -BS -
SYNC_JOB RECEIVE_JOB with this file on stdin. The timing comparison uses
only the two new jobs. The historical allocation can differ from this one.
"""

import json
import re
import sys
from pathlib import Path

if not __package__ and __name__ != "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import compare_runs, rerun, stack16, suite
from scripts.openbind.profiling.graph_depth import read, sources
from scripts.openbind.summarize import compare, load_run, require

RANKS = range(16)
KEYS = ("candidate-scale-sync", "candidate-scale-receive")
ENTRY = "stack16_delivery_rank.py"
SMOKE = "profiling/repeat-5vvY78bC/candidate/runs/compare-turbo-768-9367"
CONTROL = "profiling/repeat-byWyR3vF/candidate/runs/compare-turbo-768-9368"
PINS = {
    "queue_thread.py": (
        "a011849bb73d7e793413cfa547257ef70bc623de36db458540bcdf8d6f4fffe5"
    ),
    "receive_rank.py": (
        "cfb6bac959be42e93a8c2a6bae8e488269e9a46e40331264781a4be3100d5a1c"
    ),
    ENTRY: "ddf7621ccea7eb89958e54578615839d1bfca7f2f3b1a458d3542f4e6d74c965",
}


def fields():
    return dict(
        case="stack16-delivery",
        jobs=[["candidate", k, "off"] for k in KEYS],
        stack16_delivery=True,
        receiver_sha256=PINS["queue_thread.py"],
        receive_rank_sha256=PINS["receive_rank.py"],
        delivery_rank_sha256=PINS[ENTRY],
        stack16_control_reference=CONTROL,
    )


def normalized(plan):
    """Validate the role metadata before applying the original single-run gates."""
    expected = fields()
    require(
        all(type(plan.get(k)) is type(v) and plan[k] == v for k, v in expected.items())
        and plan.get("stack16_smoke_reference") == SMOKE,
        "Wrong 16-rank comparison or references",
    )
    single = {k: v for k, v in plan.items() if k not in expected}
    single.update(
        case="candidate-scale", jobs=[["candidate", "candidate-scale", "off"]]
    )
    rerun.validate_stack16(single)
    return single


def validate_plan(plan):
    normalized(plan)


def check_files(directory):
    require(
        all(
            (directory / name).is_file()
            and not (directory / name).is_symlink()
            and rerun.sha(directory / name) == digest
            for name, digest in PINS.items()
        ),
        "Wrong 16-rank receiver helpers",
    )


def stage(root, plan):
    validate_plan(plan)
    sources(root, plan)
    tools = root / "candidate/src/scripts/openbind/profiling"
    check_files(tools)
    delta = root / "candidate.patch"
    require(
        not delta.is_symlink()
        and rerun.sha(delta) == rerun.STACK_PLACEMENT_PATCH
        and rerun.sha(tools.parent / "dispatch.py") == rerun.STACK_HOOKS
        and rerun.sha(tools / "compile_chunk.py") == rerun.CHUNK_SHA256
        and all(
            (tools / name).is_file()
            for name in ("hopper_tails.py", "stack16.py", "stack16_delivery.py")
        )
        and not any(
            (tools / name).exists()
            for name in ("phase_clock.py", "zip_worker.py", "zip16_stage.py")
        ),
        "Unexpected compiled stack or receiver staging",
    )


def _reference(root):
    """Revalidate both original single-job ledgers independently of this pair."""
    base = root.parents[1]
    control, smoke = base / CONTROL, base / SMOKE
    ref = control.parents[2]
    require(
        control.resolve() == control
        and smoke.resolve() == smoke
        and root not in (ref, smoke.parents[2]),
        "Aliased reference",
    )
    proof = stack16.extract(ref, 9368)
    require(
        proof["smoke_job"] == 9367
        and proof["matched_samples"] == 3200
        and read(ref / "plan.json")["stack16_smoke_reference"] == SMOKE
        and all(
            rerun.sha(ref / "candidate/src/scripts/openbind" / name)
            == rerun.sha(root / "candidate/src/scripts/openbind" / name)
            for name in (
                "metrics.py",
                "dispatch.py",
                "pilot_rank.py",
                "replay.py",
                "turbo.py",
            )
        ),
        "Different control or pilot",
    )
    calls = read(control / "dispatch.json")
    heights = suite.check_chunks(read(ref / "plan.json"), "candidate", calls, control)
    evidence = stack16.schedule(base)
    config = stack16.metrics(ref, control, evidence, False)[0]
    return evidence, calls, heights, config, load_run(control)


def preflight(root, stage_dir):
    root, stage_dir = Path(root), Path(stage_dir)
    plan = read(root / "plan.json")
    stage(root, plan)
    parent = stage_dir / stack16.PARENT
    require(
        stage_dir == root.parents[1]
        and all(
            p.is_file() and p.stat().st_size > 0
            for p in (
                stage_dir / "env/runtime-8399.tar",
                stage_dir / "pilot.verified",
                stage_dir / "pilot/train_pdb_subset.yaml",
                parent / "checkpoints/last.ckpt",
                *(parent / f"replay/epoch-00001/rank-{r:05d}.pt" for r in RANKS),
            )
        ),
        "Missing 16-rank input or runtime",
    )
    _reference(root)
    return plan


def resources(attempt, key):
    from scripts.openbind.profiling import queue_thread

    receive = key == KEYS[1]
    paths = [attempt / f"rank-{r}/resource-check.json" for r in RANKS]
    require(
        key in KEYS
        and set(attempt.glob("rank-*/resource-check.json")) == set(paths)
        and not any(attempt.glob("rank-*/*-checks.json"))
        and not any(attempt.glob("rank-*/pair-layout.json"))
        and (receive or not any(attempt.glob("rank-*/receiver.json"))),
        "Wrong receiver or resource coverage",
    )
    evidence = {}
    if receive:
        stats = queue_thread.prefix_stats(attempt, count=200)
        require(
            stats["warmup"]["deliveries"] == 320
            and stats["timed"]["deliveries"] == 2880,
            "Incomplete rank handoff",
        )
        evidence["receiver"] = {k: stats[k] for k in ("warmup", "timed")}
    samples = []
    for p in paths:
        require(
            not p.is_symlink() and not p.parent.is_symlink(), "Linked resource record"
        )
        rows = read(p)
        queue_thread.validate_resources(rows, count=200)
        require(
            not receive or rows == read(p.with_name("receiver.json"))["resources"],
            "Inconsistent resource snapshots",
        )
        samples.extend(rows)
    evidence["resources"] = dict(
        max_open_fds=max(s["fds"] for s in samples),
        min_fd_limit=min(
            (s["fd_limit"] for s in samples if s["fd_limit"] != -1), default=-1
        ),
        min_free_shm_gib=min(s["shared_free"] for s in samples) / 2**30,
        peak_trainer_gib=max(s["peak_kib"] for s in samples) / 2**20,
    )
    return evidence


def _arm(root, plan, key, job, ref, *, pending=False):
    folder = compare_runs.attempt(root, "candidate", key)
    run = compare_runs.run_path(folder)
    nodes = (folder / "node").read_text().strip().split(",")
    marker = folder / "verified"
    command = (folder / "job").read_text()
    require(
        key in KEYS
        and type(job) is int
        and job > 9368
        and folder.resolve() == folder
        and re.fullmatch(r"turbo-768-off\.[A-Za-z0-9]{8}", folder.name)
        and run == run.resolve() == root / "candidate/runs" / f"compare-turbo-768-{job}"
        and (folder / "config").read_text().split()
        == ["turbo", "768", "off", "232", "238", "400", "0"]
        and (folder / "id").read_text().strip() == str(job)
        and len(nodes) == len(set(nodes)) == 2
        and all(n and n != "auto" for n in nodes)
        and not marker.is_symlink()
        and (pending or marker.is_file())
        and command.count(f"exec python scripts/openbind/profiling/{ENTRY}") == 1
        and "exec python scripts/openbind/pilot_rank.py" not in command
        and not any(p.is_symlink() for p in run.glob("chunk-*.json")),
        "Unexpected delivery attempt, command or placement",
    )
    check_files(folder / "tools")
    delivery = resources(folder, key)
    evidence, dispatch, expected, config, archive = ref
    suite.check_prefetch((folder / "job.log").read_text(errors="replace"), 8, 16)
    suite.compiler_stats(run, 16, False)
    calls = read(run / "dispatch.json")
    suite.check_hybrid(plan, "candidate", calls)
    heights = suite.check_chunks(plan, "candidate", calls, run)
    current, seconds, peaks = stack16.metrics(root, run, evidence, False)
    data = load_run(run)
    match = compare(data, archive)
    require(
        calls == dispatch
        and heights == expected
        and current == config
        and (match["speedup"] is not None or match["cross_node_ratio"] is not None),
        "Control inputs, dispatch, compilation or runner changed",
    )
    # stack16.telemetry gets the observation directory from the case name.
    stats = stack16.clean(root, dict(plan, case=key), folder, run, evidence[1], seconds)
    loss = dict(
        mean=stats["mean_loss"],
        first20=data[0]["mean_loss_first"],
        last20=data[0]["mean_loss_last"],
        maximum=max(data[2].values()),
    )
    return (
        dict(job=job, loss=loss, **peaks, **stats, **delivery),
        data,
        nodes,
        match["same_rank_placement"],
    )


def check_attempt(root, attempt, key):
    root, attempt = Path(root), Path(attempt)
    plan = read(root / "plan.json")
    stage(root, plan)
    require(
        key in KEYS and compare_runs.attempt(root, "candidate", key) == attempt,
        "Wrong role",
    )
    _arm(
        root,
        normalized(plan),
        key,
        int((attempt / "id").read_text()),
        _reference(root),
        pending=True,
    )


def extract(root, sync_job, receive_job):
    from scripts.openbind.profiling import hopper_tails

    root = Path(root).resolve()
    plan = read(root / "plan.json")
    stage(root, plan)
    jobs = (sync_job, receive_job)
    ledger = root / "submission/ids"
    require(
        all(type(j) is int for j in jobs)
        and 9368 < sync_job < receive_job
        and not ledger.is_symlink()
        and ledger.read_text().splitlines()
        == [f"candidate {k} {j}" for k, j in zip(KEYS, jobs, strict=True)]
        and not (root / "submission/profiles").exists(),
        "Wrong delivery ledger",
    )
    ref = _reference(root)
    (sync, a, nodes, same), (receive, b, other, matched) = (
        _arm(root, normalized(plan), key, job, ref)
        for key, job in zip(KEYS, jobs, strict=True)
    )
    require(nodes == other and same == matched, "Different host assignments")
    paired = compare_runs.clean_pair(a, b, 16)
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
    return dict(
        crop=768,
        depth=8,
        world_size=16,
        nodes=2,
        per_node=8,
        updates=200,
        timed_updates=180,
        matched_samples=3200,
        reference_job=9368,
        smoke_job=9367,
        parent_job=8433,
        audit_job=8432,
        schedule_job=9007,
        matched_prefix_heights=80,
        matched_chunk_heights=3200,
        compiled_calls_per_arm=102400,
        graphs_per_rank=1,
        same_reference_placement=same,
        sync=sync,
        receive=receive,
        comparison=paired,
    )


if __name__ == "__main__":
    try:
        args = sys.argv[1:]
        if len(args) == 3:
            check_attempt(*args)
        else:
            require(len(args) == 2, "Expected synchronous and receiver jobs")
            print(json.dumps(extract(Path.cwd(), *map(int, args)), allow_nan=False))
    except Exception as err:
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"16-rank delivery check failed in {name}:{tb.tb_lineno}")
