"""Read the standard optimizer ordered-addition pair across sixteen H100s.

Run from the campaign with PYTHONPATH=candidate/src and arguments ORIGINAL FUSED
in logical order. The fused job runs first. Both jobs use the compiled candidate
with the same receiver, and only the ordered FP32 additions change.
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

if not __package__ and __name__ != "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import adds16_pair_rank as rank
from scripts.openbind.profiling import adds16_smoke as smoke
from scripts.openbind.profiling import stack16_delivery as delivery
from scripts.openbind.profiling.graph_depth import read, require

rerun, stack16 = delivery.rerun, delivery.stack16
compare_runs, RANKS = delivery.compare_runs, delivery.RANKS
TOOLS = smoke.TOOLS
KEYS = ("candidate-scale-original", "candidate-scale-fused")
ENTRY = "adds16_pair_rank.py"
SMOKE = "profiling/repeat-8ukDAMox"
PLAN = "04edeb3f6eed14797c5c3b1809513bd54fdb28728a54a1e41abf14b95b05a31f"
PINS = {
    **delivery.PINS,
    ENTRY: "5a64c6b04d0bf79c6a5efb965a48dd75f774903b52f45da46a4ee7cf974d05d4",
    "adds16_callbacks.py": (
        "1ac436d3403d173eb72339ec577b314e0e21ca87dd9214a1ff712665ade2d614"
    ),
    "adds_fast.py": "380605c3d53c15a1a474e81bd34c32fada5a232ecd6682af35319e4170494d3a",
    "adds16_smoke.py": (
        "1379cba81636739971e3002cda3a2aaaea4ee8973427954dc9c1ca7526359faa"
    ),
    "adds16_proof.py": smoke.PROOF,
    "stack16.py": "ed9e2080df221e1a8d36184d70da53ef1593acf641d01d7976cda14c744a8c83",
    "stack16_delivery.py": (
        "b2ca0f35955dd180baff1c4f46bc0e22e920e594baf1e1c7d120e79d762fdb71"
    ),
    "compile_chunk.py": rerun.CHUNK_SHA256,
}


def fields():
    return dict(
        case="stack16-adds",
        jobs=[["candidate", key, "off"] for key in reversed(KEYS)],
        stack16_adds_pair=True,
        trial_first=True,
        additions_smoke_reference=SMOKE,
        additions_rank_sha256=PINS[ENTRY],
        additions_fast_sha256=PINS["adds_fast.py"],
    )


def _delivery_plan(plan):
    expected = fields()
    require(
        all(type(plan.get(k)) is type(v) and plan[k] == v for k, v in expected.items())
        and "stack16_delivery" not in plan
        and "delivery_rank_sha256" not in plan
        and plan.get("stack16_control_reference") == delivery.CONTROL,
        "Wrong delivery configuration or order",
    )
    base = {k: v for k, v in plan.items() if k not in expected}
    for k, v in delivery.fields().items():
        require(k not in base or base[k] == v, "Wrong delivery helper")
        base[k] = v
    return base


def normalized(plan):
    return delivery.normalized(_delivery_plan(plan))


def validate_plan(plan):
    normalized(plan)


def check_files(tools):
    rerun.adds_files(tools, control=True)
    require(
        all(
            (tools / name).resolve(strict=True) == tools / name
            and rerun.sha(tools / name) == digest
            for name, digest in PINS.items()
        ),
        "Changed ordered addition or delivery helpers",
    )


def stage(root, plan):
    delivery.stage(root, _delivery_plan(plan))
    for side in ("candidate", "baseline"):
        tools = root / side / "src" / TOOLS
        check_files(tools)
        require(
            rerun.sha(tools / "adds16_pair.py")
            == rerun.sha(rerun.HERE / "adds16_pair.py")
            and not (tools / "stack_adds_pair_rank.py").exists(),
            "Changed addition reader or competing worker",
        )


def _reference(root, plan):
    previous = root.parents[1] / plan["additions_smoke_reference"]
    require(
        previous == previous.resolve(strict=True)
        and previous != root
        and rerun.sha(previous / "plan.json") == PLAN,
        "Changed 9953 campaign",
    )
    proof = smoke.compare_reference(previous, 9953)
    require(
        proof["matched_prefix_heights"] == 80 and proof["additions"]["eligible"] == 80,
        "Missing live backward comparison",
    )
    return delivery._reference(root)


def preflight(root, stage_dir):
    root = Path(root)
    plan = read(root / "plan.json")
    stage(root, plan)
    parent = stage_dir / stack16.PARENT
    require(
        root.parents[1] == stage_dir
        and all(
            p.is_file() and p.stat().st_size
            for p in (
                stage_dir / "env/runtime-8399.tar",
                stage_dir / "pilot.verified",
                stage_dir / "pilot/train_pdb_subset.yaml",
                parent / "checkpoints/last.ckpt",
                *(parent / f"replay/epoch-00001/rank-{r:05d}.pt" for r in RANKS),
            )
        ),
        "Missing 16-rank parent or stage input",
    )
    _reference(root, plan)


def coverage(folder, mode):
    paths = [folder / f"rank-{r}/adds-counts.json" for r in RANKS]
    require(
        set(folder.glob("rank-*/adds-*")) == set(paths)
        and all(
            path.resolve(strict=True) == path
            and path.stat().st_nlink == 1
            and path.stat().st_size < (1 << 20)
            for path in paths
        ),
        "Wrong rank evidence",
    )
    counts = [
        rank.validate(
            json.loads(p.read_bytes(), object_pairs_hook=smoke.adds16_proof._unique),
            r,
            mode,
        )
        for r, p in enumerate(paths)
    ]
    totals = {k: sum(row[k] for row in counts) for k in counts[0]}
    totals["rank_updates"] = totals.pop("updates")
    require(
        totals["rank_updates"] == 3200
        and totals[mode] == 153600
        and totals["forward"] == totals["recompute"] == 76800,
        "Missing addition calls",
    )
    return dict(ranks=16, updates=200, **totals)


def _arm(root, plan, key, job, ref, pending):
    # Both roles use background delivery. Scope the existing resource audit to
    # its receiver path and keep the original role for placement and telemetry.
    config = normalized(plan)
    resources = delivery.resources
    with patch.multiple(
        delivery,
        KEYS=KEYS,
        ENTRY=ENTRY,
        check_files=check_files,
        resources=lambda folder, role: resources(folder, KEYS[1]),
    ):
        arm, data, nodes, matched = delivery._arm(
            root, config, key, job, ref, pending=pending
        )
    folder = compare_runs.attempt(root, "candidate", key)
    run = compare_runs.run_path(folder)
    require(rerun.CLIP_CALL not in read(run / "dispatch.json"), "Optimizer batching")
    arm["coverage"] = coverage(folder, rank.MODES[KEYS.index(key)])
    directory = run / "replay/epoch-00002"
    paths = [directory / f"rank-{r:05d}.pt" for r in RANKS]
    require(
        sorted(directory.iterdir()) == paths
        and all(
            p.resolve(strict=True) == p and p.is_file() and p.stat().st_size
            for p in paths
        ),
        "Invalid endpoint replay files",
    )
    return arm, data, (nodes, matched, [rerun.sha(p) for p in paths])


def extract(root, original_job, fused_job, *, pending=None):
    from scripts.openbind.profiling import hopper_tails

    root = Path(root).resolve()
    plan = read(root / "plan.json")
    stage(root, plan)
    jobs = (original_job, fused_job)
    ledger = root / "submission/ids"
    require(
        all(type(n) is int for n in jobs)
        and 9953 < fused_job < original_job
        and ledger.resolve(strict=True) == ledger
        and ledger.read_text().splitlines()
        == [
            f"candidate {key} {job}"
            for key, job in zip(reversed(KEYS), reversed(jobs), strict=True)
        ]
        and not (root / "submission/profiles").exists()
        and (pending is None or pending in KEYS),
        "Expected fused then original",
    )
    ref = _reference(root, plan)
    y, b, other = _arm(root, plan, KEYS[1], fused_job, ref, pending == KEYS[1])
    if pending == KEYS[1]:
        return
    x, a, identity = _arm(root, plan, KEYS[0], original_job, ref, pending == KEYS[0])
    require(identity == other, "Placement or replay differs")
    comparison = compare_runs.clean_pair(a, b, 16)
    tails = hopper_tails.compare_verified(jobs, (a, b))
    x["preclip"], y["preclip"] = tails["control"], tails["candidate"]
    comparison.update(
        matched_replay_ranks=len(identity[2]),
        lr_updates=len(a[4]),
        speedup=comparison["baseline"] / comparison["candidate"],
        seconds_saved_per_update=comparison["baseline"] - comparison["candidate"],
        p95_saved_s=x["p95_max_rank_seconds"] - y["p95_max_rank_seconds"],
        all_updates_saved_s=x["all_updates_seconds"] - y["all_updates_seconds"],
        mean_abs_mean_loss_delta=tails["mean_absolute_loss_delta"],
        mean_capped_norm_delta=y["preclip"]["mean_capped"]
        - x["preclip"]["mean_capped"],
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
        additions_smoke_job=9953,
        background_delivery=True,
        trial_first=True,
        parent_job=8433,
        audit_job=8432,
        schedule_job=9007,
        matched_prefix_heights=80,
        matched_chunk_heights=3200,
        compiled_calls_per_arm=102400,
        graphs_per_rank=1,
        same_reference_placement=identity[1],
        original=x,
        fused=y,
        comparison=comparison,
    )


def check_attempt(root, attempt, key):
    root = Path(root)
    require(
        key in KEYS and compare_runs.attempt(root, "candidate", key) == Path(attempt),
        "Wrong role",
    )
    first, second = (
        int(s.split()[-1]) for s in (root / "submission/ids").read_text().splitlines()
    )
    extract(root, second, first, pending=key)


if __name__ == "__main__":
    try:
        if len(sys.argv) == 4:
            check_attempt(*sys.argv[1:])
        else:
            require(len(sys.argv) == 3, "Expected original then fused job IDs")
            print(
                json.dumps(
                    extract(Path.cwd(), *map(int, sys.argv[1:])), allow_nan=False
                )
            )
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(
            f"Addition check failed in {tb.tb_frame.f_code.co_name} at {tb.tb_lineno}"
        )
