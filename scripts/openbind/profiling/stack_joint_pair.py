"""Verify two compiled 768 receiver runs after the 9571 upstream control.

From the private pair root, run PYTHONPATH=candidate/src python3 -BS -
ORIGINAL_JOB TILES_JOB with this file on stdin. Only the two new runs
contribute to the timing comparison.
"""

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
KEYS = ("candidate-joint-original", "candidate-joint-tiles")
ENTRY = "stack_joint_pair_rank.py"
RANK = "81f010c091c676706c9663aabf51ffa6d0beea80f0f17e75665019621e750ae6"
SMOKE = "profiling/repeat-SwiZ5JrR"
TIMING = "b566d886f43f3ed549cfb4a70d9d3d18fb582b27ccc2806efeb3d97a40f5c589"
RECEIVER = "9ea15c3ff5e6fc6a9117bf1596c2612cbdf43fb39b4a1bb418fc05c2582d17e3"


def adapt(root, plan):
    """Stage a new pair without changing any historical readers."""
    if __package__:
        from scripts.openbind.profiling import stack_adds_pair_prepare as prep
    else:
        import stack_adds_pair_prepare as prep

    def reader(folder):
        path = prep._delivery_reader(folder)
        path.write_text(path.read_text().replace("stack-adds-pair", "stack-joint-pair"))
        require(rerun.sha(path) == RECEIVER, "Changed joint delivery reader")
        return path

    return prep._stage(
        root,
        plan,
        reader,
        ("stack_index_pair.py", "stack_joint_pair.py", ENTRY, "tpf_joint_timing.py"),
        sys.modules[__name__],
        rerun.tpf_joint_files(rerun.HERE),
    )


def fields():
    return dict(
        case="stack-joint-pair",
        jobs=[["candidate", key, "off"] for key in KEYS],
        joint_rank_sha256=RANK,
        joint_smoke_job=9571,
        joint_timing_sha256=TIMING,
        tpf_joint_sha256=rerun.TPF_JOINT_BUNDLE,
        tpf_joint_text=dict(rerun.TPF_JOINT_TEXT),
    )


def validate_plan(plan):
    expected = fields()
    require(
        type(plan) is dict
        and "receiver_loop" not in plan
        and all(
            type(plan.get(k)) is type(v) and plan[k] == v for k, v in expected.items()
        ),
        "Wrong attention roles, source or smoke",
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
    rerun.tpf_joint_files(tools)
    require(
        not delta.is_symlink()
        and rerun.sha(delta) == rerun.STACK_PLACEMENT_PATCH
        and rerun.sha(src / rerun.EXPERIMENTS["stack-compile"]) == rerun.CHUNK_SOURCE
        and rerun.sha(tools.parent / "dispatch.py") == rerun.STACK_HOOKS
        and rerun.sha(tools / "compile_chunk.py") == rerun.CHUNK_SHA256
        and rerun.sha(tools / "queue_thread.py") == rerun.RECEIVER_SHA256
        and rerun.sha(tools / "receive_rank.py") == rerun.RECEIVE_RANK_SHA256
        and rerun.sha(tools / ENTRY) == RANK
        and rerun.sha(tools / "tpf_joint_timing.py") == TIMING
        and rerun.sha(tools / "receiver_pair.py") == RECEIVER
        and all(
            (tools / name).is_file()
            for name in (
                "stack_joint_pair.py",
                "stack_index_pair.py",
                "receiver_pair.py",
            )
        )
        and not any(
            (tools / name).exists()
            for name in (
                "stack_adds_pair_rank.py",
                "stack_head_pair_rank.py",
                "gate_rank.py",
                "bmm_rank.py",
                "stack_index_pair_rank.py",
                "stack_optimizer_pair_rank.py",
                "residual_fast.py",
                "kernel_window.py",
                "phase_clock.py",
            )
        ),
        "Changed compiled snapshot or attention helpers",
    )


def _smoke(stage_dir):
    # Use the current staged validators and the old stage's own manifests.
    # Never import the old campaign's runner into the timing process.
    from scripts.openbind.profiling import compare_runs, suite

    root = Path(stage_dir) / SMOKE
    plan = read(root / "plan.json")
    rerun.validate_tpf_joint(plan)
    graph.sources(root, plan)
    folder = compare_runs.attempt(root, "candidate", "candidate-smoke")
    run = root / "candidate/runs/compare-turbo-768-9571"
    require(
        plan.get("tpf_joint_sha256") == rerun.TPF_JOINT_BUNDLE
        and rerun.sha(root / "candidate.patch") == rerun.STACK_PLACEMENT_PATCH
        and (root / "submission/ids").read_text().splitlines()
        == ["candidate candidate-smoke 9571"]
        and re.fullmatch(r"turbo-768-markers\.[a-zA-Z0-9]+", folder.name)
        and not folder.is_symlink()
        and compare_runs.run_path(folder) == run == run.resolve()
        and run.is_dir()
        and (folder / "partial-verified").is_file()
        and (folder / "id").read_text().strip() == "9571"
        and (folder / "config").read_text().split()
        == ["turbo", "768", "markers", "202", "204", "205", "0"]
        and read(folder / "prefix.json")
        == dict(first=201, last=205, ranks=8, matched=40),
        "Unverified upstream control",
    )
    rows = suite.tpf_joint_proofs(plan, folder)
    require(
        len(rows) == 40
        and sum(row["checked_forward"] for row in rows) == 14976
        and sum(row["checked_backward"] for row in rows) == 4160
        and sum(row["rng_checks"] for row in rows) == 19136,
        "Missing live 9571 coverage",
    )


def preflight(root, stage_dir):
    root = Path(root)
    plan = read(root / "plan.json")
    stage(root, plan)
    _smoke(Path(stage_dir).resolve())
    return plan


def coverage(folder, mode):
    """Verify all 1,600 rank-updates, returning numeric branch totals."""
    from scripts.openbind.profiling import hopper_checks, tpf_joint_build
    from scripts.openbind.profiling import stack_joint_pair_rank as worker

    folder = Path(folder)
    build = folder / "joint-build.json"
    require(build.is_file() and not build.is_symlink(), "Missing executable evidence")
    tpf_joint_build.validate(
        json.loads(build.read_bytes(), object_pairs_hook=hopper_checks.unique),
        rerun.TPF_JOINT_TEXT,
    )
    paths = [folder / f"rank-{rank}/joint-counts.json" for rank in range(8)]
    require(
        not folder.is_symlink()
        and sorted(folder.glob("rank-*/joint-*.json")) == paths
        and all(
            p.is_file() and not p.is_symlink() and not p.parent.is_symlink()
            for p in paths
        )
        and not any(folder.glob("rank-*/*-checks.json"))
        and not any(folder.glob("rank-*/prefix"))
        and not (folder / "prefix.json").exists(),
        "Incorrect attention timing receipts",
    )
    ranks = [
        worker.validate(
            json.loads(p.read_bytes(), object_pairs_hook=hopper_checks.unique),
            rank,
            mode,
        )
        for rank, p in enumerate(paths)
    ]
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
        and script.read_text().count('source "$ATTEMPT/tools/prebuild.sh"') == 1
        and rerun.sha(folder / "tools" / ENTRY) == RANK
        and rerun.sha(folder / "tools/tpf_joint_timing.py") == TIMING
        and result["receiver"]["warmup"]["deliveries"] == 160
        and result["receiver"]["timed"]["deliveries"] == 1440,
        "Unmatched receiver or timing entry point",
    )
    result["coverage"] = coverage(folder, key.removeprefix("candidate-joint-"))
    for rank in range(8):
        rows = read(folder / f"rank-{rank}/joint-counts.json")
        require(
            [row["proof"]["recycles"] for row in rows]
            == [batch[rank]["recycles"] for batch in data[1].values()],
            "Attention counts do not match the ordered draws",
        )
    return result, data, host, stack_index_pair._replay(compare_runs.run_path(folder))


def extract(root, original_job, tiles_job):
    from scripts.openbind.profiling import stack_index_pair, stack_placement

    root = Path(root).resolve()
    jobs = original_job, tiles_job
    require(
        all(type(n) is int for n in jobs)
        and 9571 < original_job < tiles_job
        and (root / "submission/ids").read_text().splitlines()
        == [f"candidate {key} {job}" for key, job in zip(KEYS, jobs, strict=True)]
        and not (root / "submission/profiles").exists(),
        "Expected original then tiles timing jobs",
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
        smoke_job=9571,
        depth=8,
        crop=768,
        world_size=8,
        updates=200,
        timed_updates=180,
        original=arms[0][0],
        tiles=arms[1][0],
        comparison=stack_index_pair._comparison(*arms),
    )


if __name__ == "__main__":
    try:
        a, b = map(int, sys.argv[1:])
        print(json.dumps(extract(Path.cwd(), a, b), allow_nan=False))
    except Exception:
        sys.exit("Hopper attention pair verification failed")
