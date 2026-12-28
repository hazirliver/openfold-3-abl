"""Read a private seed-43 repeat of the 768-token dual comparison.

The staged reader pins both the seed-43 parent and the helpers. The control
in this pair supplies the timing reference. Job 9310 supplies only the
compiler dispatch, learning rates and runtime identity.
"""

import hashlib
import json
import sys
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun, stack_placement
from scripts.openbind.profiling import stack_joint_pair as original
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import stack_seed_evidence as evidence
from scripts.openbind.profiling import stack_seed_pair as seed

KEYS, ENTRY = original.KEYS, original.ENTRY
graph, coverage = original.graph, original.coverage
require = graph.require
inputs, _schedule = seed.inputs, seed._schedule
PARENT = 9662
DIGEST = "a48b66a7847f7a4be56baa8bc79287d293780b3b9bc50b5b2c580f0a44acc837"
ATTENTION = "ad33cb6451423f6b41dd5b623a068ae72490aeb19c8ae7a4798fd655df4cec4a"
TIMING = "44a8fc86481207144f103b85a3e9e315dc6c49aaac4b9c5063e05e6771443064"
RANK = "<RANK>"
RECEIVER = "<RECEIVER>"
LAUNCHER = "<LAUNCHER>"
# Exclude this reader alone from the digest to avoid a circular dependency.
HELPERS = "<HELPERS>"
TOOL = "scripts/openbind/profiling/stack_dual_seed_pair.py"


def validate_plan(plan):
    evidence._plan(plan)
    expected = dict(
        case="stack-joint-pair",
        train_seed=43,
        parent_job=PARENT,
        audit384_job=9634,
        audit_job=9635,
        seed_receipt_sha256=DIGEST,
        joint_smoke_job=9799,
        joint_timing_sha256=TIMING,
        joint_rank_sha256=RANK,
        launcher_sha256=LAUNCHER,
        receiver_sha256=RECEIVER,
        expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL],
    )
    require(
        type(plan) is dict
        and all(
            type(plan.get(k)) is type(v) and plan[k] == v for k, v in expected.items()
        )
        and "receiver_loop" not in plan
        and all(graph.digest(v) for v in (RANK, RECEIVER, LAUNCHER, HELPERS, DIGEST)),
        "Wrong seed-43 dual comparison",
    )
    # Let the original reader check all unchanged parameters, including
    # the ordered worker roles and the pinned dual build.
    base = dict(plan)
    for key in ("parent_job", "audit384_job", "audit_job", "seed_receipt_sha256"):
        del base[key]
    base.update(
        train_seed=42,
        joint_rank_sha256=original.RANK,
        receiver_sha256=rerun.RECEIVER_SHA256,
    )
    original.validate_plan(base)


def _timing(tools):
    require(
        rerun.sha(audit._file(tools / "tpf_joint_timing.py")) == TIMING
        and rerun.sha(audit._file(tools / "tpf_attn_timing.py")) == ATTENTION,
        "Changed dual timing helpers",
    )


def stage(root, plan):
    validate_plan(plan)
    root = Path(root)
    graph.sources(root, plan)
    manifest = audit._file(root / "candidate/preflight/helpers")
    lines = manifest.read_bytes().splitlines(keepends=True)
    reader = [line for line in lines if line.endswith(f"  {TOOL}\n".encode())]
    payload = b"".join(line for line in lines if line not in reader)
    require(
        reader == [f"{rerun.sha(Path(__file__))}  {TOOL}\n".encode()]
        and hashlib.sha256(payload).hexdigest() == HELPERS
        and rerun.sha(audit._file(root / "candidate.patch"))
        == rerun.STACK_PLACEMENT_PATCH,
        "Changed seed helper or core patch",
    )
    tools = root / "candidate/src/scripts/openbind/profiling"
    rerun.tpf_joint_files(tools)
    _timing(tools)
    for name, digest in (
        (ENTRY, RANK),
        ("queue_thread.py", RECEIVER),
        ("receive_rank.py", rerun.RECEIVE_RANK_SHA256),
        ("compile_chunk.py", rerun.CHUNK_SHA256),
        ("../dispatch.py", rerun.STACK_HOOKS),
    ):
        require(rerun.sha(tools / name) == digest, "Changed seed worker")


def _preflight(root, stage_dir):
    root = Path(root).resolve()
    require(root.parents[1] == stage_dir, "Wrong independent stage")
    plan = audit._load(root / "plan.json")
    stage(root, plan)
    original._smoke(stage_dir)
    checked = inputs(stage_dir, plan)
    reference = stage_dir / rerun.PHASE_PROBE_REFERENCE
    require(
        rerun.sha(reference.parents[1] / "preflight/core") == rerun.PHASE_CORE,
        "Wrong compiled reference source",
    )
    calls, _ = evidence.receiver_evidence(plan, reference, reference=True)
    return plan, checked, evidence.project(calls)


def preflight(root, stage_dir):
    return _preflight(root, stage_dir)[0]


def _dispatch(plan, run, checked, projected):
    calls, heights = evidence.receiver_evidence(plan, run)
    require(calls == projected, "Unexpected seed dispatch")
    require(
        audit._hash(heights) == checked["heights_sha256"], "Changed CPU height vector"
    )
    return calls, heights


def postcheck(plan, run, reference):
    """Verify the seed and dispatch before releasing the next timing arm."""
    validate_plan(plan)
    stage_dir = run.parents[4]
    require(
        reference == stage_dir / rerun.PHASE_PROBE_REFERENCE,
        "Unexpected seed reference",
    )
    calls, _ = evidence.receiver_evidence(plan, reference, reference=True)
    _dispatch(plan, run, inputs(stage_dir, plan), evidence.project(calls))
    _schedule(compare_runs.load_run(run), reference)


def extract(root, original_job, tiles_job):
    from scripts.openbind.profiling import stack_index_pair

    root = Path(root).resolve()
    stage_dir = root.parents[1]
    jobs = original_job, tiles_job
    profiles = root / "submission/profiles"
    require(
        all(type(job) is int for job in jobs)
        and 9835 < original_job < tiles_job
        and audit._file(root / "submission/ids").read_text().splitlines()
        == [f"candidate {key} {job}" for key, job in zip(KEYS, jobs, strict=True)]
        and not profiles.exists()
        and not profiles.is_symlink(),
        "Expected original then tiles timing jobs",
    )
    plan, checked, projected = _preflight(root, stage_dir)
    reference = stage_dir / rerun.PHASE_PROBE_REFERENCE
    first = compare_runs.attempt(root, "candidate", KEYS[0])
    run = compare_runs.run_path(first)
    control = compare_runs.load_run(run)
    _schedule(control, reference)
    calls, heights = _dispatch(plan, run, checked, projected)
    config = stack_placement.runner(root, plan, run, control[0]["provenance"])
    valid, _, _ = stack_placement.training(run, first, control)
    identity = config, valid, calls, heights
    arms = []
    for key, job in zip(KEYS, jobs, strict=True):
        # _arm checks the same config, dispatch, draws and heights on each
        # side, including trial counts for every rank and update and a clean control.
        arm = original._arm(root, plan, key, job, control, identity)
        folder = compare_runs.attempt(root, "candidate", key)
        _timing(folder / "tools")
        epochs = audit._load(folder / "audit.json")["epochs"]
        require(
            audit._hash(epochs, canonical=True) == checked["audit768_sha256"],
            "Changed CPU audit",
        )
        _schedule(arm[1], reference)
        arms.append(arm)
    return dict(
        train_seed=43,
        parent_job=PARENT,
        audit_job=9635,
        audit384_job=9634,
        dispatch_reference=9310,
        reference_job=original_job,
        smoke_job=9799,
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
        require(len(sys.argv) == 3, "Expected two jobs")
        print(json.dumps(extract(Path.cwd(), *map(int, sys.argv[1:])), allow_nan=False))
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(f"Seed check failed in {tb.tb_frame.f_code.co_name} at {tb.tb_lineno}")
