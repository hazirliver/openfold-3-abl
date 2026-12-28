"""Private 9662 optimizer reader with a batched-first physical queue.

This module runs inside the disposable snapshot created by
index_optimizer_seed_stage. The first job has no completed peer to compare
against, so its pending check binds directly to the two CPU audits and
the projected dispatch. The subsequent checks use the new compiled arm
as the within-seed reference.
"""

import hashlib
import json
import sys
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack_index_pair as paired
from scripts.openbind.profiling import stack_optimizer_pair as base
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import stack_seed_evidence as evidence
from scripts.openbind.summarize import require

KEYS, side = base.KEYS, base.side
HELPERS = "<HELPERS>"
LAUNCHER = "<LAUNCHER>"
TOOL = "scripts/openbind/profiling/index_optimizer_seed_reader.py"


def sources(root, plan):
    """Bind the helper contents even if both manifests and the plan change."""
    require(
        plan["launcher_sha256"] == LAUNCHER
        and base.graph.digest(HELPERS)
        and base.graph.digest(LAUNCHER),
        "Changed optimizer launcher or helper anchor",
    )
    for name in base.SIDES:
        path = root / name / "preflight/helpers"
        lines = audit._file(path).read_bytes().splitlines(keepends=True)
        reader = [line for line in lines if line.endswith(f"  {TOOL}\n".encode())]
        rest = b"".join(line for line in lines if line not in reader)
        require(
            reader == [f"{rerun.sha(Path(__file__))}  {TOOL}\n".encode()]
            and hashlib.sha256(rest).hexdigest() == HELPERS,
            "Changed optimizer helpers",
        )


def _preflight(root, stage):
    from scripts.openbind.profiling.stack_seed_pair import inputs

    require(root.parents[1] == stage and root.resolve() == root, "Wrong stage")
    plan = audit._load(root / "plan.json")
    base.stage(root, plan)
    _, identity = base.references(stage)
    checked = inputs(stage, plan)
    return plan, checked, evidence.project(identity[2])


def preflight(root, stage):
    return _preflight(root, stage)[0]


def dispatch(key, run, projected, heights):
    from scripts.openbind.profiling import stack_optimizer_pair_rank as worker

    require(key in KEYS and run.parents[1].name == side(key), "Wrong dispatch role")
    batched = key == KEYS[1]
    calls = audit._load(run / "dispatch.json")
    counts = worker.counts(calls, batched)
    expected = projected | worker.FIRST | {rerun.INDEX_CALL: 24, worker.BATCH_CALL: 12}
    if batched:
        expected[rerun.CLIP_CALL] = 1
    require(
        calls == expected and all(type(n) is int for n in calls.values()),
        "Unexpected first optimizer draw",
    )
    return counts, evidence._chunks(run, heights)


def _attempt(root, key):
    folder = compare_runs.attempt(root, side(key), key)
    require(
        folder.parent == root / side(key) and folder.resolve(strict=True) == folder,
        "Unexpected private attempt",
    )
    return folder


def _order(root, jobs, pending):
    require(
        all(type(j) is int for j in jobs)
        and 10036 < jobs[1] < jobs[0] < 10**9
        and (pending is None or (len(pending) == 3 and pending[2] in KEYS)),
        "Expected compiled, batched job IDs with batched first",
    )
    ledger = root / "submission/ids"
    rows = [f"{side(k)} {k} {n}" for k, n in zip(KEYS, jobs, strict=True)]
    require(
        audit._file(ledger).read_text().splitlines() == rows[::-1]
        and not (root / "submission/profiles").exists()
        and not (root / "submission/profiles").is_symlink(),
        "Unexpected optimizer ledger",
    )
    for key, job in zip(KEYS, jobs, strict=True):
        folder = _attempt(root, key)
        marker = folder / "verified"
        require(
            audit._file(folder / "id").read_text().strip() == str(job)
            and not marker.is_symlink(),
            "Wrong optimizer job or linked verification",
        )
        if pending is not None and pending[2] == key:
            require(
                not marker.exists()
                and pending[:2] == (compare_runs.run_path(folder), folder),
                "Invalid pending attempt",
            )
        elif pending is not None and pending[2] == KEYS[1]:
            require(
                not marker.exists()
                and not (folder / "run").exists()
                and not (folder / "run").is_symlink(),
                "Compiled job started before the batched check",
            )
        else:
            require(marker.is_file(), "Missing prior verification")


def extract(root, compiled_job, batched_job, *, pending=None):
    from scripts.openbind.profiling import stack_seed_placement as stack
    from scripts.openbind.profiling.stack_seed_pair import _schedule

    root = Path(root).absolute()
    jobs = (compiled_job, batched_job)
    _order(root, jobs, pending)
    stage = root.parents[1]
    plan, checked, projected = _preflight(root, stage)
    heights = evidence._heights(stage)
    require(audit._hash(heights) == checked["heights_sha256"], "Wrong audited heights")
    first_only = pending is not None and pending[2] == KEYS[1]
    anchor = _attempt(root, KEYS[int(first_only)])
    run = compare_runs.run_path(anchor)
    reference = compare_runs.load_run(run)
    config = stack.runner(root, plan, run, reference[0]["provenance"])
    valid, _, _ = stack.training(run, anchor, reference)
    identity = (config, valid, projected, heights)
    arms = {}
    for key, job in zip(KEYS[::-1], jobs[::-1], strict=True):
        folder = _attempt(root, key)
        receipt = audit._load(folder / "audit.json")
        require(
            audit._hash(receipt["epochs"], canonical=True)
            == checked["audit768_sha256"],
            "Changed epoch audit",
        )
        current = pending is not None and pending[2] == key
        arm = base._arm(
            root,
            plan,
            key,
            job,
            reference,
            identity,
            pending[:2] if current else None,
        )
        _schedule(arm[1], stage / rerun.PHASE_PROBE_REFERENCE)
        require(arm[0]["timed_valid_tokens"] == 820614, "Wrong timed work")
        if first_only:
            return
        arms[key] = arm
    compiled, batched = (arms[key] for key in KEYS)
    return dict(
        train_seed=43,
        parent_job=plan["parent_job"],
        audit384_job=9634,
        audit_job=9635,
        dispatch_reference=9310,
        reference_job=compiled_job,
        trial_first=True,
        index_smoke_job=9721,
        combined_smoke_job=9968,
        optimizer_smoke_job=10011,
        crop=768,
        depth=8,
        world_size=8,
        updates=200,
        timed_updates=180,
        compiled=compiled[0],
        batched=batched[0],
        comparison=paired._comparison(compiled, batched),
    )


def postcheck(run, folder, key):
    root = folder.parents[1]
    ledger = audit._file(root / "submission/ids")
    first, second = (int(line.split()[-1]) for line in ledger.read_text().splitlines())
    extract(root, second, first, pending=(run, folder, key))


def main():
    try:
        if len(sys.argv) == 4:
            postcheck(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
        else:
            require(len(sys.argv) == 3, "Expected two optimizer IDs")
            data = extract(Path.cwd(), *map(int, sys.argv[1:]))
            print(json.dumps(data, allow_nan=False))
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(f"Seed check failed in {tb.tb_frame.f_code.co_name} at {tb.tb_lineno}")
