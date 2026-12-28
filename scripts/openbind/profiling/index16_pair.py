"""Recheck the 16-rank control and indexed timing runs with background delivery.

In the campaign directory, pass this file to PYTHONPATH=candidate/src python3
-BS - CONTROL_JOB INDEXED_JOB on stdin. Only the two fresh jobs supply timing.
Both must match the original stack, 9367/9368, and the new 9887 prefix.
"""

import json
import re
import sys
from pathlib import Path

if not __package__ and __name__ != "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import index16_smoke as smoke
from scripts.openbind.profiling import stack16_delivery as delivery
from scripts.openbind.profiling.graph_depth import read, sources
from scripts.openbind.summarize import compare, load_run, require

rerun, stack16 = delivery.rerun, delivery.stack16
compare_runs, suite = delivery.compare_runs, delivery.suite
TOOLS = "scripts/openbind/profiling"
RANKS = range(16)
SIDES = ("baseline", "candidate")
KEYS = ("candidate-scale-control", "candidate-scale-indexed")
ENTRY = "index16_pair_rank.py"
RANK = "8a61989f41cfca8585cc292b359cf68e6252c87e762a2563e171593c096b2df1"
PINS = {
    **delivery.PINS,
    ENTRY: RANK,
    "stack16.py": "ed9e2080df221e1a8d36184d70da53ef1593acf641d01d7976cda14c744a8c83",
    "stack16_delivery.py": (
        "b2ca0f35955dd180baff1c4f46bc0e22e920e594baf1e1c7d120e79d762fdb71"
    ),
    "index16_smoke.py": (
        "14765457405c12a571c0c425be7d7d481f1961aeb6c3ac9f5623b0f5a8678e34"
    ),
    "compile_chunk.py": rerun.CHUNK_SHA256,
    "verify_index_batch.py": smoke.VERIFIER,
    "index16_proof.py": smoke.PROOF,
}
SMOKE = "profiling/repeat-84Xpdw2z/candidate/runs/compare-turbo-768-9887"
PATCH = "ac4651b9ba609da120833e8a8b4221796f9d09eb02688914f3b6b2b047a750f4"
FIRST = 20
LOSS = rerun.EXPERIMENTS["stack-compile"]


def side(key):
    return SIDES[KEYS.index(key)]


def fields():
    return dict(
        case="stack16-index",
        jobs=[[side(key), key, "off"] for key in KEYS],
        stack16_index_pair=True,
        index16_rank_sha256=RANK,
        index_smoke_reference=SMOKE,
        index_patch_sha256=smoke.BATCH,
        changes={smoke.TARGET: list(smoke.CHANGE)},
        patch_sha256=PATCH,
    )


def normalized(plan):
    """Verify the indexing delta before projecting the shared 16-rank workload."""
    expected = fields()
    require(
        all(type(plan.get(k)) is type(v) and plan[k] == v for k, v in expected.items())
        and "stack16_delivery" not in plan
        and "delivery_rank_sha256" not in plan
        and plan["manifests"]["baseline/core"] == rerun.PHASE_CORE
        and plan["manifests"]["candidate/core"] == smoke.CORE,
        "Wrong 16-rank indexing comparison",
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
        "Changed 16-rank indexing helper",
    )


def stage(root, plan):
    validate_plan(plan)
    sources(root, plan)
    patch = root / "candidate.patch"
    require(
        not patch.is_symlink() and rerun.sha(patch) == PATCH,
        "Wrong indexing delta",
    )
    for i, name in enumerate(SIDES):
        src = root / name / "src"
        tools = src / TOOLS
        check_files(tools)
        require(
            rerun.sha(src / LOSS) == rerun.CHUNK_SOURCE
            and rerun.sha(src / smoke.TARGET) == smoke.CHANGE[i]
            and all(
                rerun.sha(src / path) == hashes[0]
                for path, hashes in rerun.STACK_LOOP_CHANGES.items()
            )
            and rerun.sha(tools.parent / "dispatch.py") == rerun.STACK_HOOKS
            and (tools / "index16_pair.py").is_file()
            and (tools / "hopper_tails.py").is_file()
            and not any(
                (tools / f).exists()
                for f in (
                    "phase_clock.py",
                    "zip_worker.py",
                    "stack_optimizer_pair_rank.py",
                )
            ),
            "Unexpected indexing sources or timing mode",
        )


def dispatch(run, indexed):
    """Strip only the index counter after comparing it with job 9887."""
    path = run / "dispatch.json"
    calls = read(path)
    require(
        not path.is_symlink()
        and all(type(v) is int and v >= 0 for v in calls.values())
        and rerun.CLIP_CALL not in calls
        and (
            calls.get(rerun.INDEX_CALL) == FIRST
            if indexed
            else rerun.INDEX_CALL not in calls
        ),
        "Unexpected first-batch dispatch",
    )
    calls.pop(rerun.INDEX_CALL, None)
    return calls


def _reference(root, plan):
    """Read the two archived stack runs and all index and RNG receipts."""
    ref = delivery._reference(root)
    evidence, calls, heights, config, _ = ref
    run = root.parents[1] / plan["index_smoke_reference"]
    prev = run.parents[2]
    require(
        run.resolve() == run
        and prev != root
        and plan["index_smoke_reference"] == SMOKE,
        "Wrong index reference",
    )
    proof = smoke.extract(prev, 9887)
    require(
        proof["first_calls"] == FIRST
        and proof["index"]["calls"] == 80
        and dispatch(run, True) == calls
        and stack16.metrics(prev, run, evidence, True)[0] == config
        and all(
            [x["height"] for x in read(run / f"chunk-{r:05d}.json")] == heights[r][:5]
            for r in RANKS
        ),
        "Unmatched indexing prefix",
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
    indexed = key == KEYS[1]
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
        and not any(folder.glob("rank-*/index-checks.json"))
        and not any(folder.glob("rank-*/update-checks.json"))
        and not marker.is_symlink()
        and (pending or marker.is_file())
        and not script.is_symlink()
        and script.read_text().count(f"exec python {TOOLS}/{ENTRY}") == 1
        and "exec python scripts/openbind/pilot_rank.py" not in script.read_text(),
        "Unexpected indexing attempt, command or placement",
    )
    check_files(folder / "tools")
    resources = delivery.resources(folder, delivery.KEYS[1])
    evidence, expected, heights, config, archive = ref
    suite.check_prefetch((folder / "job.log").read_text(errors="replace"), 8, 16)
    suite.compiler_stats(run, 16, False)
    calls = dispatch(run, indexed)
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
        first_index_calls=FIRST if indexed else 0,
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


def extract(root, control_job, indexed_job, *, pending=None):
    from scripts.openbind.profiling import hopper_tails

    root = Path(root).resolve()
    plan = read(root / "plan.json")
    stage(root, plan)
    prefix_job = int(plan["index_smoke_reference"].split("-")[-1])
    jobs = (control_job, indexed_job)
    ledger = root / "submission/ids"
    require(
        all(type(j) is int for j in jobs)
        and prefix_job < control_job < indexed_job
        and not ledger.is_symlink()
        and ledger.read_text().splitlines()
        == [f"{side(k)} {k} {j}" for k, j in zip(KEYS, jobs, strict=True)]
        and not (root / "submission/profiles").exists()
        and (pending is None or pending in KEYS),
        "Wrong indexing job order",
    )
    ref = _reference(root, plan)
    first, a, identity = _arm(
        root, plan, KEYS[0], control_job, ref, pending=pending == KEYS[0]
    )
    if pending == KEYS[0]:
        return
    second, b, other = _arm(
        root, plan, KEYS[1], indexed_job, ref, pending=pending == KEYS[1]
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
        index_smoke_job=prefix_job,
        background_delivery=True,
        parent_job=8433,
        audit_job=8432,
        schedule_job=9007,
        matched_prefix_heights=80,
        matched_chunk_heights=3200,
        compiled_calls_per_arm=102400,
        graphs_per_rank=1,
        same_reference_placement=identity[1],
        control=first,
        indexed=second,
        comparison=comparison,
    )


def check_attempt(root, attempt, key):
    root, attempt = Path(root), Path(attempt)
    require(
        compare_runs.attempt(root, side(key), key) == attempt,
        "Wrong indexing attempt",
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
            f"Indexing check failed in {tb.tb_frame.f_code.co_name}:{tb.tb_lineno}"
        )
