"""Prepare a paired optimizer comparison with background delivery in both arms."""

import json
import subprocess
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import stack_optimizer_pair as pair
    from scripts.openbind.profiling.stack_index_pair_prepare import _replace
else:
    import stack_optimizer_pair as pair
    from stack_index_pair_prepare import _replace

rerun = pair.rerun
HERE = Path(__file__).resolve().parent
EXTRA = (
    "receiver_pair.py",
    "stack_index_pair.py",
    "stack_optimizer_pair.py",
    "stack_optimizer_pair_rank.py",
)


def adapt(root, plan):
    """Only a fresh compiled receiver comparison may supply the two snapshots."""
    root = Path(root)
    staged = pair.graph.read(root / "plan.json")
    pair.require(
        staged.get("receiver_loop") is True
        and {
            k: v
            for k, v in plan.items()
            if k not in ("nodes", "per_node", "train_seed")
        }
        == staged
        and {p.name for p in root.iterdir()}
        == {"baseline", "candidate", "candidate.patch", "plan.json", "run_pair.sh"}
        and all(
            {p.name for p in (root / side).iterdir()} == {"src", "preflight", "runs"}
            and not any((root / side / "runs").iterdir())
            for side in pair.SIDES
        )
        and rerun.sha(root / "candidate.patch") == rerun.STACK_LOOP_PATCH,
        "Expected a fresh compiled optimizer comparison",
    )
    rerun.receiver_pair_plan(plan)
    pair.graph.sources(root, plan)
    # The original receiver pair runs twice from the same candidate snapshot.
    # Give its unused baseline the identical compiled loss, preserving all other
    # baseline code. Only the two optimizer-related source files now differ.
    loss = rerun.EXPERIMENTS["stack-compile"]
    _replace(root / "baseline", plan, "core", {loss: root / "candidate/src" / loss})
    helpers = {f"scripts/openbind/profiling/{name}": HERE / name for name in EXTRA}
    for side in pair.SIDES:
        _replace(root / side, plan, "helpers", helpers)
    diff = subprocess.run(
        [
            "git",
            "diff",
            "--no-index",
            "--binary",
            "--no-ext-diff",
            "--no-textconv",
            "--no-renames",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "baseline/src/openfold3",
            "candidate/src/openfold3",
        ],
        cwd=root,
        stdout=subprocess.PIPE,
    )
    pair.require(diff.returncode == 1 and diff.stdout, "Missing optimizer delta")
    (root / "candidate.patch").write_bytes(diff.stdout)
    pair.require(
        rerun.sha(root / "candidate.patch") == rerun.LOOP_SCREEN_PATCH,
        "Unexpected optimizer patch",
    )
    del plan["receiver_loop"]
    plan.update(expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL], **pair.fields())
    pair.stage(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan
