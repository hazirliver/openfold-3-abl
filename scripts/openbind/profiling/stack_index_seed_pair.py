"""Check the two 768-token indexing arms on the independent 9662 schedule.

The archived 9310 and 9721 checks run with their original placement reader.
Only the fresh control supplies the reference draws for the timing comparison.
"""

import hashlib
import inspect
import json
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack_index_pair as original
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import stack_seed_evidence as evidence
from scripts.openbind.profiling.stack_seed_pair import _schedule, inputs

KEYS, side = original.KEYS, original.side
graph, require = original.graph, original.require
BATCH_CALL = "_checked_index_batch"
PARENT = 9662
DIGEST = "a48b66a7847f7a4be56baa8bc79287d293780b3b9bc50b5b2c580f0a44acc837"
RANK = "<RANK>"
RECEIVER = "<RECEIVER>"
LAUNCHER = "<LAUNCHER>"
# Hash the helper manifest without the entry for this reader.
HELPERS = "<HELPERS>"
TOOL = "scripts/openbind/profiling/stack_index_seed_pair.py"
FIRST = dict(first_index_groups=12, first_index_completed=1, first_index_splits=24)


def observe_first(observer, source, indexed):
    """Count the input workload and completed calls on both paths, on rank zero."""
    outer = source.get_final_atom_permutation_index
    signature = inspect.signature(outer)
    name = rerun.INDEX_CALL.split(":")[1] if indexed else "split_feats_by_id"

    def wrapper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        groups = len(bound.arguments["optimal_mol_permutation"])
        split = getattr(source, name)

        def count(*a, **kw):
            result = split(*a, **kw)
            observer.record("first_index_splits")
            return result

        # Other callers can use the same helper outside this operation.
        with patch.object(source, name, count):
            result = outer(*args, **kwargs)
        observer.counts["first_index_groups"] += groups
        observer.record("first_index_completed")
        return result

    observer.stack.enter_context(
        patch.object(source, "get_final_atom_permutation_index", wrapper)
    )
    observer.expected.extend(FIRST)


def counts(calls, key):
    """Require a fixed independent input count, every split and no fallback."""
    require(key in KEYS, "Unknown indexing arm")
    observed = {k: calls.get(k) for k in FIRST}
    require(
        all(type(n) is int for n in observed.values()) and observed == FIRST,
        "Incomplete seed-43 workload",
    )
    groups = observed["first_index_groups"]
    split, checked = calls.get(rerun.INDEX_CALL), calls.get(BATCH_CALL)
    if key == KEYS[1]:
        require(
            type(split) is type(checked) is int
            and split == observed["first_index_splits"] == 2 * groups
            and checked == groups,
            "Unmatched first-batch instrumentation",
        )
    else:
        require(
            rerun.INDEX_CALL not in calls and BATCH_CALL not in calls,
            "Unexpected candidate dispatch",
        )
    return dict(observed, first_index_calls=split or 0, first_batch_checks=checked or 0)


def validate_plan(plan):
    expected = dict(
        train_seed=43,
        parent_job=PARENT,
        audit384_job=9634,
        audit_job=9635,
        seed_receipt_sha256=DIGEST,
        stack_index_reference=(
            "profiling/repeat-ih3aUJq7/candidate/runs/compare-turbo-768-9721"
        ),
        stack_index_rank_sha256=RANK,
        launcher_sha256=LAUNCHER,
        receiver_sha256=RECEIVER,
    )
    require(
        type(plan) is dict
        and all(
            type(plan.get(k)) is type(v) and plan[k] == v for k, v in expected.items()
        )
        and all(graph.digest(v) for v in (RANK, RECEIVER, LAUNCHER, HELPERS, DIGEST)),
        "Unexpected indexing repeat or parent",
    )
    # Delegate all unchanged fields to the 9725/9726 staged reader.
    base = dict(plan)
    for key in ("parent_job", "audit384_job", "audit_job", "seed_receipt_sha256"):
        del base[key]
    base.update(
        train_seed=42,
        stack_index_rank_sha256=original.RANK,
        receiver_sha256=rerun.RECEIVER_SHA256,
    )
    original.validate_plan(base)


def stage(root, plan):
    validate_plan(plan)
    root = Path(root)
    graph.sources(root, plan)
    require(
        rerun.sha(audit._file(root / "candidate.patch")) == original.PATCH,
        "Changed indexing patch",
    )
    for i, name in enumerate(original.SIDES):
        base = root / name
        manifest = audit._file(base / "preflight/helpers")
        lines = manifest.read_bytes().splitlines(keepends=True)
        reader = [line for line in lines if line.endswith(f"  {TOOL}\n".encode())]
        payload = b"".join(line for line in lines if line not in reader)
        src = base / "src"
        tools = src / "scripts/openbind/profiling"
        require(
            reader == [f"{rerun.sha(Path(__file__))}  {TOOL}\n".encode()]
            and hashlib.sha256(payload).hexdigest() == HELPERS
            and rerun.sha(src / original.LOSS) == rerun.CHUNK_SOURCE
            and rerun.sha(src / original.SOURCE) == rerun.INDEX_FILES[i]
            and rerun.sha(tools / "stack_index_pair_rank.py") == RANK
            and rerun.sha(tools / "queue_thread.py") == RECEIVER
            and rerun.sha(tools / "receive_rank.py") == rerun.RECEIVE_RANK_SHA256
            and rerun.sha(tools / "compile_chunk.py") == rerun.CHUNK_SHA256
            and rerun.sha(tools / "verify_group_index.py") == rerun.INDEX_VERIFIER
            and rerun.sha(tools.parent / "dispatch.py") == rerun.STACK_HOOKS,
            "Changed seed helper or source",
        )


def _preflight(root, stage_dir):
    root = Path(root).resolve()
    require(root.parents[1] == stage_dir, "Wrong independent stage")
    plan = audit._load(root / "plan.json")
    stage(root, plan)
    _, identity = original.references(stage_dir)
    checked = inputs(stage_dir, plan)
    return plan, checked, evidence.project(identity[2])


def preflight(root, stage_dir):
    return _preflight(root, stage_dir)[0]


def _dispatch(plan, key, run):
    """Validate standard-optimizer counters and the per-rank CPU height vector."""
    validate_plan(plan)
    require(run.parents[1].name == side(key), "Unexpected dispatch side")
    stage_dir = run.parents[4]
    archive = stage_dir / rerun.PHASE_PROBE_REFERENCE
    projected = evidence.project(audit._load(archive / "dispatch.json"))
    calls = audit._load(run / "dispatch.json")
    checked = counts(calls, key)
    extra = (
        {
            rerun.INDEX_CALL: checked["first_index_calls"],
            BATCH_CALL: checked["first_batch_checks"],
        }
        if key == KEYS[1]
        else {}
    )
    require(
        calls == projected | FIRST | extra
        and all(type(n) is int for n in calls.values()),
        "Unexpected optimizer, indexing or compiled dispatch",
    )
    return projected, evidence._chunks(run, evidence._heights(stage_dir))


def _control_identity(root, plan, folder, run, data, projected, checked):
    # This private copy checks the independent parent and audit. The original
    # placement module still verifies the full historical 9310 campaign.
    from scripts.openbind.profiling import stack_seed_placement as stack

    cfg = stack.runner(root, plan, run, data[0]["provenance"])
    valid, _, _ = stack.training(run, folder, data)
    heights = evidence._heights(root.parents[1])
    require(audit._hash(heights) == checked["heights_sha256"], "Wrong CPU heights")
    return cfg, valid, projected, heights


def extract(root, control_job, index_job, *, pending=None):
    root = Path(root).resolve()
    jobs = control_job, index_job
    audit._file(root / "submission/ids")
    original._ledger(root, jobs)
    require(
        control_job > 9726
        and not (root / "submission/profiles").is_symlink()
        and (pending is None or pending[2] in KEYS),
        "Expected a fresh control then an indexing trial",
    )
    plan, checked, projected = _preflight(root, root.parents[1])
    reference = root.parents[1] / rerun.PHASE_PROBE_REFERENCE
    first = compare_runs.attempt(root, side(KEYS[0]), KEYS[0])
    run = compare_runs.run_path(first)
    control = compare_runs.load_run(run)
    identity = _control_identity(root, plan, first, run, control, projected, checked)
    arms = []
    for key, job in zip(KEYS, jobs, strict=True):
        current = pending is not None and pending[2] == key
        arm = original._arm(
            root,
            plan,
            key,
            job,
            control,
            identity,
            pending=pending[:2] if current else None,
        )
        folder = compare_runs.attempt(root, side(key), key)
        epochs = audit._load(folder / "audit.json")["epochs"]
        require(
            audit._hash(epochs, canonical=True) == checked["audit768_sha256"],
            "Changed CPU audit",
        )
        _schedule(arm[1], reference)
        if current and key == KEYS[0]:
            return
        arms.append(arm)
    return dict(
        train_seed=43,
        parent_job=PARENT,
        audit384_job=9634,
        audit_job=9635,
        dispatch_reference=9310,
        reference_job=control_job,
        smoke_job=9721,
        depth=8,
        crop=768,
        world_size=8,
        updates=200,
        timed_updates=180,
        control=arms[0][0],
        indexed=arms[1][0],
        comparison=original._comparison(*arms),
    )


def postcheck(run, folder, key):
    root = folder.parents[1]
    require(key in KEYS and folder.parent == root / side(key), "Wrong worker role")
    rows = audit._file(root / "submission/ids").read_text().splitlines()
    jobs = [int(row.split()[-1]) for row in rows]
    extract(root, *jobs, pending=(run, folder, key))


if __name__ == "__main__":
    try:
        if len(sys.argv) == 4:
            postcheck(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
        else:
            require(len(sys.argv) == 3, "Expected two timing jobs")
            row = extract(Path.cwd(), *map(int, sys.argv[1:]))
            print(json.dumps(row, allow_nan=False))
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(f"Seed check failed in {tb.tb_frame.f_code.co_name} at {tb.tb_lineno}")
