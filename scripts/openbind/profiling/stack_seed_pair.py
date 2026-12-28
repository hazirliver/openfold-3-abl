"""Seed 43, one 768-token ordered-addition comparison on eight H100s.

Read using the staged comparison's candidate/src from inside the campaign.
Job 9310 provides the original dispatch, source provenance and learning rate
schedule. CPU audit 9635 anchors both runs' heights and ordered draws.
"""

import hashlib
import json
import sys
from pathlib import Path

from scripts.openbind import check_audit
from scripts.openbind.profiling import compare_runs, rerun, stack_placement
from scripts.openbind.profiling import stack_adds_pair as original
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import stack_seed_evidence as evidence

KEYS, ENTRY = original.KEYS, original.ENTRY
graph, coverage = original.graph, original.coverage
require = graph.require
RANK = "702c26727787de9e4d5bccdf45c6f3cec2c82d1238443aec401864c6bb8dac93"
RECEIVER = "d30f7fc8f0100786887a4f95e108f06e02807ca014d3998daad5bfd85b75cd5c"
LAUNCHER = "910df980b12bfec0b0d5a1a8480f8af70ac0f56ad280e7e816ce0bbc0d0aa9ff"
# Manifest digest omitting this module to avoid a circular hash.
HELPERS = "7badf003b071eb86a4a7f84de1789e793596fa98488c56b18736eeeef76c1837"
TOOL = "scripts/openbind/profiling/stack_seed_pair.py"


def validate_plan(plan):
    evidence._plan(plan)
    require(
        plan["parent_job"] > 9635
        and graph.digest(plan.get("seed_receipt_sha256"))
        and plan.get("launcher_sha256") == LAUNCHER
        and plan.get("adds_rank_sha256") == RANK
        and plan.get("receiver_sha256") == RECEIVER,
        "Wrong independent parent or helper",
    )
    # Check every unchanged field under the original contract. The staged
    # worker and queue validate seed 43 at runtime on each of the eight ranks.
    base = dict(plan)
    for key in ("audit_job", "audit384_job", "parent_job", "seed_receipt_sha256"):
        del base[key]
    base.update(
        train_seed=42,
        adds_rank_sha256=original.LOOP_RANK,
        receiver_sha256=rerun.RECEIVER_SHA256,
    )
    original.validate_plan(base)


def stage(root, plan):
    validate_plan(plan)
    graph.sources(root, plan)
    lines = (root / "candidate/preflight/helpers").read_text().splitlines(keepends=True)
    reader = [l for l in lines if l.endswith(f"  {TOOL}\n")]
    payload = "".join(l for l in lines if l not in reader).encode()
    require(
        reader == [f"{rerun.sha(Path(__file__))}  {TOOL}\n"]
        and hashlib.sha256(payload).hexdigest() == HELPERS
        and rerun.sha(root / "candidate.patch") == rerun.STACK_LOOP_PATCH
        and not (root / "candidate.patch").is_symlink(),
        "Changed seed helper or core patch",
    )
    tools = root / "candidate/src/scripts/openbind/profiling"
    rerun.adds_files(tools, control=True)
    for name, digest in (
        (ENTRY, RANK),
        ("queue_thread.py", RECEIVER),
        ("adds_fast.py", original.FAST),
        ("receive_rank.py", rerun.RECEIVE_RANK_SHA256),
        ("compile_chunk.py", rerun.CHUNK_SHA256),
        ("../dispatch.py", rerun.STACK_HOOKS),
    ):
        require(rerun.sha(tools / name) == digest, "Changed compiled seed worker")


def inputs(stage_dir, plan):
    """Bind the private parent and both audits to the original full export."""
    job = plan["parent_job"]
    parent = stage_dir / "runs" / f"parent-cueq-384-{job}"
    audit._pilot(stage_dir)
    previous = check_audit.RANKS
    try:
        checked, first, second = audit._draws(stage_dir, 9634, 9635)
        check_audit.preflight(parent, first, 384, 43)
        check_audit.preflight(parent, second, 768, 43)
        matched = check_audit.compare(first, parent, 0)
    finally:
        check_audit.RANKS = previous
    receipt = audit._load(parent / "verified.json")
    summary = audit._load(parent / "summary.json")
    checked.update(
        parent_job=job,
        checkpoint_sha256=receipt["sha256"],
        matched_parent_samples=matched["matched_samples"],
        replay_ranks=audit._replay(parent, receipt),
        parent_recycles_sha256=summary["input_hashes"]["recycles"],
    )
    require(
        checked["matched_parent_samples"] == 1600
        and checked["replay_ranks"] == 8
        and audit._hash(checked, canonical=True) == plan["seed_receipt_sha256"],
        "Independent input export changed",
    )
    return checked


def preflight(root, stage_dir):
    root = Path(root).resolve()
    plan = audit._load(root / "plan.json")
    require(root.parents[1] == stage_dir, "Wrong independent stage")
    stage(root, plan)
    original._smoke(stage_dir)
    inputs(stage_dir, plan)
    archive = stage_dir / rerun.PHASE_PROBE_REFERENCE
    require(
        rerun.sha(archive.parents[1] / "preflight/core") == rerun.PHASE_CORE,
        "Wrong compiled reference source",
    )
    evidence.receiver_evidence(plan, archive, reference=True)
    return plan


def _schedule(data, archive):
    summary, draws, _, timed, lr = data
    anchor = compare_runs.load_run(archive)
    expected = audit._hash([[int(k)] * 8 for k in audit.SCHEDULE[200:]])
    require(
        list(draws) == list(range(201, 401))
        and timed == anchor[3]
        and lr == anchor[4]
        and len(lr) == 200
        and summary["input_hashes"]["recycles"] == expected
        and summary["provenance"]["data"] == anchor[0]["provenance"]["data"]
        and summary["provenance"]["runtime"] == anchor[0]["provenance"]["runtime"],
        "Wrong seed-43 schedule or runtime",
    )


def postcheck(plan, run, reference):
    """Run before the Slurm job can release the next arm."""
    validate_plan(plan)
    stage_dir = run.parents[4]
    require(
        reference == stage_dir / rerun.PHASE_PROBE_REFERENCE,
        "Unexpected seed reference",
    )
    calls, heights = evidence.receiver_evidence(plan, run)
    ref, _ = evidence.receiver_evidence(plan, reference, reference=True)
    require(calls == evidence.project(ref), "Unexpected seed dispatch")
    checked = inputs(stage_dir, plan)
    require(
        audit._hash(heights) == checked["heights_sha256"], "Changed CPU height vector"
    )
    _schedule(compare_runs.load_run(run), reference)


def extract(root, original_job, fused_job):
    from scripts.openbind.profiling import stack_index_pair

    root = Path(root).resolve()
    plan = preflight(root, root.parents[1])
    jobs = original_job, fused_job
    require(
        all(type(j) is int for j in jobs)
        and plan["parent_job"] < original_job < fused_job
        and (root / "submission/ids").read_text().splitlines()
        == [f"candidate {key} {job}" for key, job in zip(KEYS, jobs, strict=True)]
        and not (root / "submission/profiles").exists(),
        "Wrong seed comparison order",
    )
    # The original arm independently passes the audit, LR and dispatch guards
    # before serving as the within-seed reference for config and placement.
    first = compare_runs.attempt(root, "candidate", KEYS[0])
    run = compare_runs.run_path(first)
    control = compare_runs.load_run(run)
    archive = root.parents[1] / rerun.PHASE_PROBE_REFERENCE
    _schedule(control, archive)
    calls, heights = evidence.receiver_evidence(plan, run)
    config = stack_placement.runner(root, plan, run, control[0]["provenance"])
    valid, _, _ = stack_placement.training(run, first, control)
    arms = [
        original._arm(root, plan, key, j, control, (config, valid, calls, heights))
        for key, j in zip(KEYS, jobs, strict=True)
    ]
    for arm in arms:
        _schedule(arm[1], archive)
    return dict(
        train_seed=43,
        parent_job=plan["parent_job"],
        audit_job=9635,
        audit384_job=9634,
        dispatch_reference=9310,
        reference_job=original_job,
        smoke_job=9513,
        depth=8,
        crop=768,
        world_size=8,
        updates=200,
        timed_updates=180,
        original=arms[0][0],
        fused=arms[1][0],
        comparison=stack_index_pair._comparison(*arms),
        receiver_loop=True,
    )


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 3, "Expected two jobs")
        print(json.dumps(extract(Path.cwd(), *map(int, sys.argv[1:])), allow_nan=False))
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(f"Seed check failed in {tb.tb_frame.f_code.co_name} at {tb.tb_lineno}")
