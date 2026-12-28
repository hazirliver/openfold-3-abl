"""Recheck the 16-rank compiled vs batched optimizer pair with delivery.

From the campaign root feed this file to PYTHONPATH=candidate/src python3
-BS - COMPILED_JOB BATCHED_JOB. Only the two fresh allocations contribute
timings. Both must agree with the 9368 workload and the new optimizer smoke.
"""

import json
import re
import sys
from pathlib import Path

if not __package__ and __name__ != "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import stack16_delivery as delivery
from scripts.openbind.profiling.graph_depth import read, sources
from scripts.openbind.summarize import compare, load_run, require

rerun, stack16 = delivery.rerun, delivery.stack16
compare_runs, suite = delivery.compare_runs, delivery.suite
TOOLS = "scripts/openbind/profiling"
RANKS = range(16)
SIDES = ("baseline", "candidate")
KEYS = ("candidate-scale-compiled", "candidate-scale-batched")
ENTRY = "stack16_optimizer_rank.py"
RANK = "d38babeb579485402f74c4d8a04f037de5b4aa538585a07ad40b5957acfa0854"
PINS = {
    **delivery.PINS,
    ENTRY: RANK,
    "stack16.py": "ed9e2080df221e1a8d36184d70da53ef1593acf641d01d7976cda14c744a8c83",
    "stack16_delivery.py": (
        "b2ca0f35955dd180baff1c4f46bc0e22e920e594baf1e1c7d120e79d762fdb71"
    ),
    "stack16_optimizer_smoke.py": (
        "d9e451d2b58ea079dc34636b60b7a93a5354000658a5e240fcdfa54b818fbd9f"
    ),
    "compile_chunk.py": rerun.CHUNK_SHA256,
}
LOSS = rerun.EXPERIMENTS["stack-compile"]


def side(key):
    return SIDES[KEYS.index(key)]


def fields(optimizer_smoke_reference):
    require(
        type(optimizer_smoke_reference) is str
        and re.fullmatch(
            r"profiling/repeat-[a-zA-Z0-9]{8}/candidate/runs/compare-turbo-768-[1-9][0-9]*",
            optimizer_smoke_reference,
        )
        and int(optimizer_smoke_reference.split("-")[-1]) > 9552,
        "Expected a fresh optimizer smoke",
    )
    return dict(
        case="stack16-optimizer",
        jobs=[[side(key), key, "off"] for key in KEYS],
        stack16_optimizer=True,
        stack16_optimizer_rank_sha256=RANK,
        optimizer_smoke_reference=optimizer_smoke_reference,
        changes={k: list(v) for k, v in rerun.STACK_LOOP_CHANGES.items()},
        patch_sha256=rerun.LOOP_SCREEN_PATCH,
    )


def normalized(plan):
    """Verify the optimizer delta before projecting the shared 16-rank workload."""
    expected = fields(plan.get("optimizer_smoke_reference"))
    require(
        all(type(plan.get(k)) is type(v) and plan[k] == v for k, v in expected.items())
        and "stack16_delivery" not in plan
        and "delivery_rank_sha256" not in plan
        and plan["manifests"]["baseline/core"] == rerun.PHASE_CORE
        and plan["manifests"]["candidate/core"] == rerun.STACK_LOOP_CORE,
        "Wrong 16-rank optimizer comparison",
    )
    common = {k: v for k, v in plan.items() if k not in expected}
    common.update(
        case="stack16-delivery",
        jobs=delivery.fields()["jobs"],
        stack16_delivery=True,
        delivery_rank_sha256=delivery.PINS[delivery.ENTRY],
        changes={LOSS: [rerun.CHUNK_BASE, rerun.CHUNK_SOURCE]},
        patch_sha256=rerun.STACK_PLACEMENT_PATCH,
        manifests=plan["manifests"]
        | {
            "baseline/core": rerun.STACK_CONTROL_CORE,
            "candidate/core": rerun.PHASE_CORE,
        },
    )
    return delivery.normalized(common)


def validate_plan(plan):
    normalized(plan)


def check_files(tools):
    require(
        all(
            (tools / name).is_file()
            and not (tools / name).is_symlink()
            and rerun.sha(tools / name) == pin
            for name, pin in PINS.items()
        ),
        "Changed 16-rank optimizer helper",
    )


def stage(root, plan):
    validate_plan(plan)
    sources(root, plan)
    patch = root / "candidate.patch"
    require(
        not patch.is_symlink() and rerun.sha(patch) == rerun.LOOP_SCREEN_PATCH,
        "Wrong optimizer delta",
    )
    for i, name in enumerate(SIDES):
        src = root / name / "src"
        tools = src / TOOLS
        check_files(tools)
        require(
            rerun.sha(src / LOSS) == rerun.CHUNK_SOURCE
            and all(
                rerun.sha(src / path) == hashes[i]
                for path, hashes in rerun.STACK_LOOP_CHANGES.items()
            )
            and rerun.sha(tools.parent / "dispatch.py") == rerun.STACK_HOOKS
            and (tools / "stack16_optimizer.py").is_file()
            and (tools / "hopper_tails.py").is_file()
            and not any(
                (tools / f).exists()
                for f in (
                    "phase_clock.py",
                    "zip_worker.py",
                    "stack_optimizer_pair_rank.py",
                )
            ),
            "Unexpected optimizer sources or timing mode",
        )


def dispatch(run, batched):
    """Check the only extra counter before comparing against the original."""
    path = run / "dispatch.json"
    calls = read(path)
    require(
        not path.is_symlink()
        and all(type(v) is int and v >= 0 for v in calls.values())
        and (
            calls.get(rerun.CLIP_CALL) == 1 if batched else rerun.CLIP_CALL not in calls
        ),
        "Wrong first optimizer dispatch",
    )
    calls.pop(rerun.CLIP_CALL, None)
    return calls


def _reference(root, plan):
    from scripts.openbind.profiling import stack16_optimizer_smoke as smoke

    ref = delivery._reference(root)
    evidence, calls, heights, config, _ = ref
    run = root.parents[1] / plan["optimizer_smoke_reference"]
    prev = run.parents[2]
    job = int(run.name.split("-")[-1])
    require(run.resolve() == run and prev != root, "Aliased optimizer prefix")
    proof = smoke.extract(prev, job)
    prior = read(prev / "plan.json")
    require(
        prior["stack16_optimizer_smoke"] is True
        and prior["manifests"]["candidate/core"] == rerun.STACK_LOOP_CORE
        and proof["job"] == job
        and proof["matched_samples"] == 80
        and proof["compiled_calls"] == 2560
        and proof["backward_checks"] == 12480
        and proof["optimizer"] == dict(updates=80, sums=240, ema_fields=391200)
        and dispatch(run, True) == calls
        and stack16.metrics(prev, run, evidence, True)[0] == config
        and all(
            [x["height"] for x in read(run / f"chunk-{r:05d}.json")] == heights[r][:5]
            for r in RANKS
        ),
        "Unmatched optimizer prefix",
    )
    return ref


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
        "Incomplete 16-rank input or runtime",
    )
    _reference(root, plan)
    return plan


def _replay(run):
    folder = run / "replay/epoch-00002"
    paths = [folder / f"rank-{r:05d}.pt" for r in RANKS]
    require(
        not folder.is_symlink()
        and not folder.parent.is_symlink()
        and sorted(folder.iterdir()) == paths
        and all(p.is_file() and not p.is_symlink() and p.stat().st_size for p in paths),
        "Incomplete endpoint replay",
    )
    return [rerun.sha(p) for p in paths]


def _arm(root, plan, key, job, ref, *, pending=False):
    batched = key == KEYS[1]
    base = root / side(key)
    folder = compare_runs.attempt(root, base.name, key)
    run = compare_runs.run_path(folder)
    nodes = (folder / "node").read_text().strip().split(",")
    marker, script = folder / "verified", folder / "job"
    require(
        folder.parent == base
        and folder.resolve() == folder
        and re.fullmatch(r"turbo-768-off\.[A-Za-z0-9]{8}", folder.name)
        and run == run.resolve() == base / "runs" / f"compare-turbo-768-{job}"
        and (folder / "config").read_text().split()
        == ["turbo", "768", "off", "232", "238", "400", "0"]
        and (folder / "id").read_text().strip() == str(job)
        and len(nodes) == len(set(nodes)) == 2
        and all(n and n != "auto" for n in nodes)
        and not marker.is_symlink()
        and (pending or marker.is_file())
        and not script.is_symlink()
        and script.read_text().count(f"exec python {TOOLS}/{ENTRY}") == 1
        and "exec python scripts/openbind/pilot_rank.py" not in script.read_text(),
        "Unexpected optimizer attempt, command or placement",
    )
    check_files(folder / "tools")
    resources = delivery.resources(folder, delivery.KEYS[1])
    evidence, expected, heights, config, archive = ref
    suite.check_prefetch((folder / "job.log").read_text(errors="replace"), 8, 16)
    suite.compiler_stats(run, 16, False)
    calls = dispatch(run, batched)
    common = normalized(plan)
    suite.check_hybrid(common, "candidate", calls)
    actual = suite.check_chunks(common, "candidate", calls, run)
    current, seconds, peaks = stack16.metrics(root, run, evidence, False)
    data = load_run(run)
    match = compare(data, archive)
    require(
        calls == expected
        and actual == heights
        and current == config
        and (match["speedup"] is not None or match["cross_node_ratio"] is not None),
        "Unmatched 9368 configuration, inputs or dispatch",
    )
    stats = stack16.clean(
        root, dict(common, case=key), folder, run, evidence[1], seconds
    )
    result = dict(
        job=job,
        first_clip_calls=int(batched),
        loss=dict(
            mean=stats["mean_loss"],
            first20=data[0]["mean_loss_first"],
            last20=data[0]["mean_loss_last"],
            maximum=max(data[2].values()),
        ),
        **peaks,
        **stats,
        **resources,
    )
    return result, data, (nodes, match["same_rank_placement"], _replay(run))


def extract(root, compiled_job, batched_job, *, pending=None):
    from scripts.openbind.profiling import hopper_tails

    root = Path(root).resolve()
    plan = read(root / "plan.json")
    stage(root, plan)
    smoke = int(plan["optimizer_smoke_reference"].split("-")[-1])
    jobs = (compiled_job, batched_job)
    ledger = root / "submission/ids"
    require(
        all(type(j) is int for j in jobs)
        and smoke < compiled_job < batched_job
        and not ledger.is_symlink()
        and ledger.read_text().splitlines()
        == [f"{side(k)} {k} {j}" for k, j in zip(KEYS, jobs, strict=True)]
        and not (root / "submission/profiles").exists()
        and (pending is None or pending in KEYS),
        "Wrong optimizer job order",
    )
    ref = _reference(root, plan)
    first, a, identity = _arm(
        root, plan, KEYS[0], compiled_job, ref, pending=pending == KEYS[0]
    )
    if pending == KEYS[0]:
        return
    second, b, other = _arm(
        root, plan, KEYS[1], batched_job, ref, pending=pending == KEYS[1]
    )
    require(identity == other, "Changed placement or endpoint replay")
    comparison = compare_runs.clean_pair(a, b, 16)
    tails = hopper_tails.compare_verified(jobs, (a, b))
    first["preclip"], second["preclip"] = tails["control"], tails["candidate"]
    comparison.update(
        matched_replay_ranks=len(identity[2]),
        lr_updates=len(a[4]),
        speedup=comparison["baseline"] / comparison["candidate"],
        seconds_saved_per_update=comparison["baseline"] - comparison["candidate"],
        p95_saved_s=first["p95_max_rank_seconds"] - second["p95_max_rank_seconds"],
        all_updates_saved_s=first["all_updates_seconds"]
        - second["all_updates_seconds"],
        mean_abs_mean_loss_delta=tails["mean_absolute_loss_delta"],
        mean_capped_norm_delta=second["preclip"]["mean_capped"]
        - first["preclip"]["mean_capped"],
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
        optimizer_smoke_job=smoke,
        background_delivery=True,
        parent_job=8433,
        audit_job=8432,
        schedule_job=9007,
        matched_prefix_heights=80,
        matched_chunk_heights=3200,
        compiled_calls_per_arm=102400,
        graphs_per_rank=1,
        same_reference_placement=identity[1],
        compiled=first,
        batched=second,
        comparison=comparison,
    )


def check_attempt(root, attempt, key):
    root, attempt = Path(root), Path(attempt)
    require(
        compare_runs.attempt(root, side(key), key) == attempt,
        "Wrong optimizer attempt",
    )
    jobs = [
        int(row.split()[-1])
        for row in (root / "submission/ids").read_text().splitlines()
    ]
    extract(root, *jobs, pending=key)


if __name__ == "__main__":
    try:
        args = sys.argv[1:]
        if __package__:
            check_attempt(*args)
        else:
            data = extract(Path.cwd(), *map(int, args))
            print(json.dumps(data, allow_nan=False))
    except Exception as err:
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(
            f"Optimizer check failed in {tb.tb_frame.f_code.co_name}:{tb.tb_lineno}"
        )
