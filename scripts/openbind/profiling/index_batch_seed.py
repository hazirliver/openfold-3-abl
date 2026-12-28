"""Rehearse the 9725/9726 index timing pair on independent schedule 43.

The two timing arms retain the original standard optimizer and delivery.
The seed changes the placement and input checks for the live arms only.
Both historical references still use the original seed-42 readers.
"""

import argparse
import inspect
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from shutil import copyfile

from scripts.openbind.profiling import index_batch_pair as trial
from scripts.openbind.profiling import index_batch_quality as original
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import stack_seed_pair as schedule
from scripts.openbind.profiling import stack_seed_pair_prepare as seed
from scripts.openbind.profiling import stack_seed_quality as quality
from scripts.openbind.profiling import tpf_tri_seed as triangle
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

PARENT, DIGEST = triangle.PARENT, triangle.DIGEST
READER = "stack_index_seed_pair.py"
PANEL = "5f73d922a823c29ecb0e2be9f69e3e74e42332eb34845dab163239533b00e75a"
SNAPSHOT = "42266adb286a8f5ce2f42ae6960c056ea5b3c5fbb5419c98ba2f01f1d221ab8d"
PLAN = "132f6fbe9dc1cebd7c4b1d9bc68e92ae760c2d64cd14591ce01c3f8c6eb8d0c9"
SCRIPT = triangle.SCRIPT
PREPARE = """
import sys
from pathlib import Path
from scripts.openbind.profiling import rerun, stack_index_pair_prepare
root = Path(sys.argv[1])
plan = rerun.prepare(
    root, "suite", rerun.BASE, 1, candidate="turbo", crop=768,
    candidate_name="stack-compile", experiment="stack-compile",
    turbo_runtime=8399, shared_prefetch=8, stack_index_check=True,
)
stack_index_pair_prepare.adapt(root, plan)
"""
VERIFY = replace_once(triangle.VERIFY, "stack_tri_seed_pair", "stack_index_seed_pair")


def _base(root):
    require(
        root.resolve(strict=True) == root and not any(root.iterdir()),
        "Expected empty private directory",
    )
    with tempfile.TemporaryDirectory() as tmp:
        tools = trial.stage(Path(tmp).resolve() / "trial")
        subprocess.run(
            [sys.executable, "-BS", "-c", PREPARE, str(root)],
            cwd=tools.parents[2],
            check=True,
        )
    path = root / "plan.json"
    require(audit._digest(path) == original.PLAN, "Changed original timing plan")
    return audit._load(path)


def _adapt_side(root, side, parent, digest):
    src = root / side / "src"
    tools = src / seed.TOOLS
    manifest = src.parent / "preflight/helpers"
    keys = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}

    def new(name):
        path = tools / name
        require(not path.exists() and not path.is_symlink(), "Duplicate seed reader")
        keys.add(str(seed.TOOLS / name))
        return path

    for name in ("stack_seed_audit.py", "stack_seed_evidence.py"):
        copyfile(audit._file(rerun.HERE / name), new(name))
    # Extract just the two shared checks. The original module also imports
    # a different optimizer and assumes a candidate-only comparison.
    new("stack_seed_pair.py").write_text(
        "from scripts.openbind import check_audit\n"
        "from scripts.openbind.profiling import compare_runs, "
        "stack_seed_audit as audit\n"
        "from scripts.openbind.summarize import require\n\n"
        + inspect.getsource(schedule.inputs)
        + "\n"
        + inspect.getsource(schedule._schedule)
    )
    placement = new("stack_seed_placement.py")
    copyfile(tools / "stack_placement.py", placement)
    seed.rewrite(placement, seed.WORKER["stack_placement.py"])
    seed.rewrite(tools / "queue_thread.py", seed.WORKER["queue_thread.py"])
    seed.rewrite(
        tools / trial.RANK,
        {
            seed.REF + "stack_index_pair as pair": seed.REF
            + "stack_index_seed_pair as pair",
            'OF3_TRAIN_SEED="42"': 'OF3_TRAIN_SEED="43"',
            'PARENT="parent-cueq-384-8051"': "PARENT=" + seed.PARENT,
            "                self.expected.append(pair.BATCH_CALL)": (
                "                self.expected.append(pair.BATCH_CALL)\n"
                "            if trainer.is_global_zero:\n"
                "                pair.observe_first(self, source, indexed)\n\n"
                "        def on_train_batch_end(self, trainer, *args, **kwargs):\n"
                "            if self.stack is not None:\n"
                "                pair.counts(self.counts, pair.KEYS[int(indexed)])\n"
                "            super().on_train_batch_end(trainer, *args, **kwargs)"
            ),
        },
    )
    # Preserve references() in the original reader for 9310 and 9721.
    arm = seed.REF + "stack_placement as stack\n    from scripts.openbind.summarize"
    seed.rewrite(
        tools / trial.READER,
        {
            arm: arm.replace("stack_placement", "stack_seed_placement"),
            "    calls, heights = _dispatch(plan, key, run)": (
                "    from scripts.openbind.profiling import stack_index_seed_pair\n"
                "    calls, heights = stack_index_seed_pair._dispatch(plan, key, run)"
            ),
            "dispatch or compiled heights differ from 9310": (
                "dispatch or compiled heights differ from the seed-43 control"
            ),
            "        first_batch_checks=4 if key == KEYS[1] else 0,\n"
            "        first_index_calls=8 if key == KEYS[1] else 0,": (
                "        **stack_index_seed_pair.counts(\n"
                '            stack_index_seed_pair.audit._load(run / "dispatch.json"),'
                " key),"
            ),
        },
    )
    seed.rewrite(
        tools / "launch.sh",
        {
            seed.SHAPE + "42": seed.SHAPE + "43",
            "profiling.stack_index_pair ": "profiling.stack_index_seed_pair ",
        },
    )
    rank = rerun.sha(tools / trial.RANK)
    queue = rerun.sha(tools / "queue_thread.py")
    rerun.manifest(manifest, {k: rerun.sha(src / k) for k in keys})
    reader = new(READER)
    copyfile(audit._file(rerun.HERE / READER), reader)
    seed.rewrite(
        reader,
        {
            "<RANK>": rank,
            "<RECEIVER>": queue,
            "<LAUNCHER>": rerun.sha(root / "run_pair.sh"),
            "<HELPERS>": rerun.sha(manifest),
            f"PARENT = {PARENT}": f"PARENT = {parent}",
            DIGEST: digest,
        },
    )
    rerun.manifest(manifest, {k: rerun.sha(src / k) for k in keys})
    return rank, queue, rerun.sha(manifest)


def _stage(root, parent, digest):
    root = Path(root).absolute()
    require(
        type(parent) is int and parent > 9635 and re.fullmatch("[a-f0-9]{64}", digest),
        "Bad parent receipt",
    )
    plan = _base(root)
    edits = {
        k: v
        for k, v in seed.LAUNCHER.items()
        if k.startswith((seed.PARENT_CHECK, seed.AUDIT))
    }
    edits[seed.REF + "stack_index_pair\n"] = (
        seed.REF + "stack_index_seed_pair as stack_index_pair\n"
    )
    edits["stack_index_pair.references(stage)"] = (
        "stack_index_pair.preflight(Path.cwd(),stage)"
    )
    seed.rewrite(root / "run_pair.sh", edits)
    (pins,) = {_adapt_side(root, s, parent, digest) for s in trial.old.SIDES}
    rank, queue, helpers = pins
    for side in trial.old.SIDES:
        plan["manifests"][side + "/helpers"] = helpers
    plan.update(
        train_seed=43,
        audit384_job=9634,
        audit_job=9635,
        parent_job=parent,
        seed_receipt_sha256=digest,
        stack_index_rank_sha256=rank,
        receiver_sha256=queue,
        launcher_sha256=rerun.sha(root / "run_pair.sh"),
    )
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    subprocess.run(
        [sys.executable, "-BS", "-c", VERIFY],
        cwd=root,
        env={"PYTHONPATH": "candidate/src"},
        check=True,
    )
    return plan


def build(root):
    from scripts.openbind.profiling import hopper_scorecard as card
    from scripts.openbind.profiling import paired_blocks

    spec = card.INDEX_BATCH
    first = audit._load(card.ROOT / (spec.timing + ".json"))
    card.timing(spec, 768, first)
    paired_blocks.verify(audit._load(card.ROOT / (spec.timing + "-blocks.json")), first)
    path = card.ROOT / spec.quality
    panel = audit._load(path)
    require(
        panel["quality_job"] == 9731 and audit._digest(path) == PANEL,
        "Changed first checkpoint comparison",
    )
    card.panel(spec, 768, panel)
    require(
        audit._hash(audit._load(triangle.prior.RECEIPT), canonical=True) == DIGEST,
        "Changed 9662 parent or CPU audit",
    )
    trial.prior()
    plan = _stage(root, PARENT, DIGEST)
    require(
        quality.snapshot(root) == SNAPSHOT and rerun.sha(root / "plan.json") == PLAN,
        "Changed seed-43 timing sources",
    )
    return plan


def launcher(parent, digest, snap):
    """Reuse the seed-43 parent export, idle-worker and submission checks."""
    source = triangle.launcher(parent, digest, snap)
    source = replace_once(
        source, "import stack_tri_seed_pair as s", "import stack_index_seed_pair as s"
    )
    return replace_once(
        source,
        "^candidate candidate-joint-(original|tiles)",
        "^(baseline candidate-control|candidate candidate-index)",
    )


def run(worker, mode):
    require(
        mode in ("check", "submit", "dry")
        and re.fullmatch("worker-([0-9]|10)", worker),
        "Bad mode or worker",
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        build(root)
        subprocess.run(
            [
                "bash",
                "-c",
                launcher(PARENT, DIGEST, SNAPSHOT),
                str(SCRIPT),
                mode,
                worker,
                str(root),
            ],
            check=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("dry", "check", "submit"))
    cli.add_argument("worker")
    args = cli.parse_args()
    run(args.worker, args.mode)
