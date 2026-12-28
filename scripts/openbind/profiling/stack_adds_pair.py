"""Verify two compiled 768 receiver runs after the 9513 upstream control.

From the private pair root, run PYTHONPATH=candidate/src python3 -BS -
ORIGINAL_JOB FUSED_JOB with this file on stdin. Only the two new runs
contribute to the timing comparison.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

if __package__ or __name__ == "__main__":
    from scripts.openbind.profiling import graph_depth as graph
    from scripts.openbind.profiling import rerun
else:
    import graph_depth as graph
    import rerun

require = graph.require
read = graph.read
KEYS = ("candidate-adds-original", "candidate-adds-fused")
ENTRY = "stack_adds_pair_rank.py"
RANK = "1ac436d3403d173eb72339ec577b314e0e21ca87dd9214a1ff712665ade2d614"
LOOP_RANK = "b97506231e807bcc97284ef2f173f8c92fd0bf40e8ac57678801fef02f999684"
FAST = "380605c3d53c15a1a474e81bd34c32fada5a232ecd6682af35319e4170494d3a"
SMOKE = "profiling/repeat-rXuW5CWZ"
# Canonical JSON for the forty rank-major proofs of bias-adds-768-control.json.
PROOF = "8f03e37f4bade6efc8ecac9fef17465a1427742c888e97665540cc0c31760db3"


def fields(*, loop=False):
    return dict(
        case="stack-adds-pair",
        jobs=[["candidate", key, "off"] for key in KEYS],
        adds_rank_sha256=LOOP_RANK if loop else RANK,
        adds_fast_sha256=FAST,
        adds_smoke_job=9513,
        **{
            key + "_sha256": value[1] for key, value in rerun.adds_helpers(True).items()
        },
    )


def validate_plan(plan):
    expected = fields(loop=type(plan) is dict and plan.get("receiver_loop") is True)
    require(
        type(plan) is dict
        and all(
            type(plan.get(k)) is type(v) and plan[k] == v for k, v in expected.items()
        ),
        "Wrong addition roles, source or smoke",
    )
    common = {k: v for k, v in plan.items() if k not in expected}
    common.update(
        case="receiver-pair",
        jobs=[
            ["candidate", key, "off"] for key in ("candidate-sync", "candidate-receive")
        ],
    )
    rerun.validate_receiver_pair(common)


def stage(root, plan):
    """Validate the complete snapshots, including the shared candidate tree."""
    validate_plan(plan)
    root = Path(root)
    graph.sources(root, plan)
    src = root / "candidate/src"
    tools = src / "scripts/openbind/profiling"
    delta = root / "candidate.patch"
    rerun.adds_files(tools, control=True)
    require(
        not delta.is_symlink()
        and rerun.sha(delta) == plan["patch_sha256"]
        and rerun.sha(src / rerun.EXPERIMENTS["stack-compile"]) == rerun.CHUNK_SOURCE
        and rerun.sha(tools.parent / "dispatch.py") == rerun.STACK_HOOKS
        and rerun.sha(tools / "compile_chunk.py") == rerun.CHUNK_SHA256
        and rerun.sha(tools / "queue_thread.py") == rerun.RECEIVER_SHA256
        and rerun.sha(tools / "receive_rank.py") == rerun.RECEIVE_RANK_SHA256
        and rerun.sha(tools / ENTRY) == plan["adds_rank_sha256"]
        and rerun.sha(tools / "adds_fast.py") == FAST
        and all(
            (tools / name).is_file()
            for name in (
                "stack_adds_pair.py",
                "stack_index_pair.py",
                "receiver_pair.py",
            )
        )
        and not any(
            (tools / name).exists()
            for name in (
                "gate_rank.py",
                "bmm_rank.py",
                "stack_index_pair_rank.py",
                "stack_optimizer_pair_rank.py",
                "residual_fast.py",
                "kernel_window.py",
                "phase_clock.py",
            )
        ),
        "Changed compiled snapshot or additions helpers",
    )


def _smoke(stage_dir):
    # Use the current staged validators and the old stage's own manifests.
    # Never import the old campaign's runner into the timing process.
    from scripts.openbind.profiling import compare_runs, suite

    root = Path(stage_dir) / SMOKE
    plan = read(root / "plan.json")
    rerun.validate_adds(plan)
    graph.sources(root, plan)
    folder = compare_runs.attempt(root, "candidate", "candidate-smoke")
    run = root / "candidate/runs/compare-turbo-768-9513"
    require(
        plan.get("adds_control_sha256") == rerun.ADDS_CONTROL
        and rerun.sha(root / "candidate.patch") == rerun.STACK_PLACEMENT_PATCH
        and (root / "submission/ids").read_text().splitlines()
        == ["candidate candidate-smoke 9513"]
        and re.fullmatch(r"turbo-768-markers\.[a-zA-Z0-9]+", folder.name)
        and not folder.is_symlink()
        and compare_runs.run_path(folder) == run == run.resolve()
        and run.is_dir()
        and (folder / "partial-verified").is_file()
        and (folder / "id").read_text().strip() == "9513"
        and (folder / "config").read_text().split()
        == ["turbo", "768", "markers", "202", "204", "205", "0"]
        and read(folder / "prefix.json")
        == dict(first=201, last=205, ranks=8, matched=40),
        "Unverified upstream control",
    )
    rows = suite.adds_proofs(plan, folder)
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(
        len(rows) == 40
        and all(row["eligible"] == 1 for row in rows)
        and hashlib.sha256(payload.encode()).hexdigest() == PROOF,
        "Missing, ineligible or changed 9513 proofs",
    )


def preflight(root, stage_dir):
    root = Path(root)
    plan = read(root / "plan.json")
    stage(root, plan)
    _smoke(Path(stage_dir).resolve())
    return plan


def coverage(folder, mode):
    """Verify all 1,600 rank-updates, returning numeric branch totals."""
    from scripts.openbind.profiling import stack_adds_pair_rank as worker

    folder = Path(folder)
    paths = [folder / f"rank-{rank}/adds-counts.json" for rank in range(8)]
    require(
        not folder.is_symlink()
        and sorted(folder.glob("rank-*/adds-*.json")) == paths
        and all(
            p.is_file() and not p.is_symlink() and not p.parent.is_symlink()
            for p in paths
        )
        and not any(folder.glob("rank-*/*-checks.json"))
        and not any(folder.glob("rank-*/prefix"))
        and not (folder / "prefix.json").exists(),
        "Incorrect additions timing receipts",
    )
    ranks = [worker.validate(read(p), rank, mode) for rank, p in enumerate(paths)]
    return dict(
        ranks=len(ranks),
        updates=200,
        rank_updates=sum(r["updates"] for r in ranks),
        **{k: sum(r[k] for r in ranks) for k in ranks[0] if k != "updates"},
    )


def _arm(root, plan, key, job, reference, identity):
    from scripts.openbind.profiling import compare_runs, receiver_pair, stack_index_pair

    result, data, host = receiver_pair.arm(root, plan, key, job, reference, identity)
    folder = compare_runs.attempt(root, "candidate", key)
    script = folder / "job"
    require(
        not script.is_symlink()
        and script.read_text().count(f"exec python scripts/openbind/profiling/{ENTRY}")
        == 1
        and rerun.sha(folder / "tools" / ENTRY) == plan["adds_rank_sha256"]
        and result["receiver"]["warmup"]["deliveries"] == 160
        and result["receiver"]["timed"]["deliveries"] == 1440,
        "Unmatched receiver or timing entry point",
    )
    result["coverage"] = coverage(folder, key.removeprefix("candidate-adds-"))
    if plan.get("receiver_loop"):
        dispatch = read(compare_runs.run_path(folder) / "dispatch.json")
        count = dispatch.get(rerun.CLIP_CALL)
        require(type(count) is int and count == 1, "Wrong optimizer dispatch")
        result["first_clip_calls"] = count
    return result, data, host, stack_index_pair._replay(compare_runs.run_path(folder))


def extract(root, original_job, fused_job):
    from scripts.openbind.profiling import stack_index_pair, stack_placement

    root = Path(root).resolve()
    jobs = original_job, fused_job
    require(
        all(type(n) is int for n in jobs)
        and 9513 < original_job < fused_job
        and (root / "submission/ids").read_text().splitlines()
        == [f"candidate {key} {job}" for key, job in zip(KEYS, jobs, strict=True)]
        and not (root / "submission/profiles").exists(),
        "Expected original then fused timing jobs",
    )
    stage_dir = root.parents[1]
    plan = preflight(root, stage_dir)
    archive = stage_dir / rerun.PHASE_PROBE_REFERENCE
    _, reference, identity = stack_placement.arm(
        archive.parents[2], stack_placement.REFERENCE
    )
    arms = [
        _arm(root, plan, key, job, reference, identity)
        for key, job in zip(KEYS, jobs, strict=True)
    ]
    return dict(
        reference_job=stack_placement.REFERENCE,
        smoke_job=9513,
        depth=8,
        crop=768,
        world_size=8,
        updates=200,
        timed_updates=180,
        original=arms[0][0],
        fused=arms[1][0],
        comparison=stack_index_pair._comparison(*arms),
        **({"receiver_loop": True} if plan.get("receiver_loop") else {}),
    )


if __name__ == "__main__":
    try:
        a, b = map(int, sys.argv[1:])
        print(json.dumps(extract(Path.cwd(), a, b), allow_nan=False))
    except Exception:
        sys.exit("Ordered additions pair verification failed")
