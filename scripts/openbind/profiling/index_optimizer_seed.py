"""Local rehearsal of batched then standard optimizer on the 9662 schedule.

The private launcher rejects submission until the seed-43 timing reader
and checks for both unfinished jobs are available.
"""

import argparse
import inspect
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_batch_seed as independent
from scripts.openbind.profiling import index_optimizer_clip as clip
from scripts.openbind.profiling import index_optimizer_interaction as interaction
from scripts.openbind.profiling import index_optimizer_pair as pair
from scripts.openbind.profiling import index_optimizer_power as power
from scripts.openbind.profiling import index_optimizer_quality as panel
from scripts.openbind.profiling import rerun, stack_index_seed_pair
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import stack_seed_pair_prepare as seed
from scripts.openbind.profiling import stack_seed_quality as quality
from scripts.openbind.summarize import require

PARENT, DIGEST = independent.PARENT, independent.DIGEST
PANEL = "a31106aab9c3c22413bb58fbe356e5da6f04b24af78d255de1923869120414e7"
PLAN = "3724cbc5433490a6a113927bb23fcc845a4f44fec66322c45100500311a1383d"
SNAPSHOT = "a7f742403d38cd508f7a533469b10117395c57256baf159a2e917a2e45519686"
SCHEDULE = dict(
    train_seed=43,
    parent_job=PARENT,
    audit384_job=9634,
    audit_job=9635,
    seed_receipt_sha256=DIGEST,
)
ORDER = [
    ["candidate", "candidate-batched", "off"],
    ["baseline", "candidate-compiled", "off"],
]
PREPARE = """
import sys
from pathlib import Path
from scripts.openbind.profiling import rerun, stack_optimizer_pair_prepare as prep
root = Path(sys.argv[1])
plan = rerun.prepare(
    root, "suite", rerun.BASE, 1, candidate="turbo", crop=768,
    candidate_name="stack-compile", experiment="stack-compile",
    turbo_runtime=8399, shared_prefetch=8, receiver_pair=True, receiver_loop=True,
)
plan.update(nodes=1, per_node=8, train_seed=42)
prep.adapt(root, plan)
"""


def evidence(root=card.ROOT):
    """Check both the independently audited parent and the first pair."""
    parent = audit._load(root / "stack-seed43-parent.json")
    records = audit._load(root / "stack-seed43-audits.json")
    omitted = {
        "parent_job",
        "parent_recycles_sha256",
        "checkpoint_sha256",
        "matched_parent_samples",
        "replay_ranks",
    }
    require(
        audit._hash(parent, canonical=True) == DIGEST
        and audit._hash(
            {k: v for k, v in parent.items() if k not in omitted}, canonical=True
        )
        == audit._hash(records, canonical=True)
        and parent["parent_job"] == PARENT == 9662
        and parent["seed"] == 43
        and parent["ranks"] == parent["replay_ranks"] == 8
        and (parent["audit384"], parent["audit768"]) == (9634, 9635)
        and parent["matched_parent_samples"] == 1600,
        "Unexpected seed-43 parent or audit",
    )
    pair.evidence()
    spec = card.INDEX_OPTIMIZER
    timing, _, blocks = interaction._load(root, spec)
    jobs = card.allocations(root)
    lengths = [jobs[j]["elapsed_s"] for j in spec.jobs]
    card.allocation_line(spec, timing, jobs)
    require(
        interaction.qualifies(blocks["saved_ms"], blocks["faster_blocks"], *lengths)
        and audit._digest(root / spec.quality) == PANEL,
        "Unqualified first timing pair or changed panel",
    )
    panel.validate(audit._load(root / spec.quality), timing, 10036)
    clip.check(audit._load(root / "index-optimizer-768-clip.json"))
    power.check(audit._load(root / "index-optimizer-768-power.json"))


def _base(root):
    require(
        root.resolve(strict=True) == root and not any(root.iterdir()),
        "Expected empty private directory",
    )
    with tempfile.TemporaryDirectory() as tmp:
        tools = pair.stage(Path(tmp).resolve() / "trial")
        subprocess.run(
            [sys.executable, "-BS", "-c", PREPARE, str(root)],
            cwd=tools.parents[2],
            check=True,
        )
    plan = audit._load(root / "plan.json")
    pair.verify(plan)
    pair.original.graph.sources(root, plan)
    return plan


def _worker(path):
    # The first draw has three recycles and 12 groups. Count the outer call
    # even on the standard optimizer branch, since both use the indexed path.
    observe = inspect.getsource(stack_index_seed_pair.observe_first)
    counts = "def counts(calls, batched):"
    first = f"FIRST = {stack_index_seed_pair.FIRST!r}\n\n\n"
    result = "first_index_calls=splits, first_batch_checks=checks"
    expected = "    counter.expected.extend((rerun.INDEX_CALL, BATCH_CALL))"
    seed.rewrite(
        path,
        {
            'OF3_TRAIN_SEED="42"': 'OF3_TRAIN_SEED="43"',
            'PARENT="parent-cueq-384-8051"': "PARENT=" + seed.PARENT,
            "import os\n": "import inspect\nimport os\n",
            counts: first + observe + "\n\n" + counts,
            "and (splits, checks) == (8, 4)": (
                "and all(type(calls.get(k)) is int and calls[k] == v "
                "for k,v in FIRST.items())\n"
                '        and splits == calls["first_index_splits"] == 2 * checks\n'
                '        and checks == calls["first_index_groups"]'
            ),
            f"return dict({result})": f"return dict(FIRST, {result})",
            expected: expected + "\n    observe_first(counter, source, True)",
        },
    )
    return rerun.sha(path)


def _guards(reader, worker, queue):
    """Reuse the original optimizer validation on the unchanged model cores."""
    require(audit._digest(reader) == pair.REPORT, "Changed base reader")
    # No seed-42 extractor can be invoked from this private rehearsal.
    source, marker, _ = reader.read_text().partition("\ndef _arm(")
    require(marker, "Missing optimizer extractor boundary")
    reader.write_text(
        source + '\nif __name__ == "__main__":\n'
        '    raise SystemExit("Seed-43 reporting is disabled in rehearsal")\n'
    )
    seed.rewrite(
        reader,
        {
            pair.WORKER: worker,
            "for key in KEYS],": "for key in reversed(KEYS)],",
            "== rerun.RECEIVER_SHA256": f'== "{queue}"',
            "def validate_plan(plan):": f"""def validate_plan(plan):
    expected = {SCHEDULE | dict(receiver_sha256=queue)!r}
    require(all(type(plan.get(k)) is type(v) and plan[k] == v
                for k, v in expected.items()), "Unexpected seed-43 workload")
    plan = {{k:v for k,v in plan.items() if k not in expected}}
    plan.update(train_seed=42, receiver_sha256=rerun.RECEIVER_SHA256)""",
        },
    )


def _side(root, name):
    src = root / name / "src"
    tools = src / seed.TOOLS
    manifest = src.parent / "preflight/helpers"
    keys = [line.split("  ", 1)[1] for line in manifest.read_text().splitlines()]
    worker = _worker(tools / pair.original.ENTRY)
    seed.rewrite(tools / "queue_thread.py", seed.WORKER["queue_thread.py"])
    queue = rerun.sha(tools / "queue_thread.py")
    _guards(tools / pair.READER, worker, queue)
    dependency = "candidate-{} && -z ${{AFTER_OK:-}} || $RUN_KEY == candidate-{}"
    seed.rewrite(
        tools / "launch.sh",
        {
            "node=${4:?node}": "node=${4:?node}\n"
            '[[ $node == dry && $STAGE == "$PAIR_ROOT" '
            "&& $(type -t sbatch) == function ]]",
            seed.SHAPE + "42": seed.SHAPE + "43",
            dependency.format("compiled", "batched"): dependency.format(
                "batched", "compiled"
            ),
        },
    )
    rerun.manifest(manifest, {key: rerun.sha(src / key) for key in keys})
    return worker, queue, rerun.sha(manifest)


def _stage(root):
    base = _base(root)
    edits = {
        k: v
        for k, v in seed.LAUNCHER.items()
        if k.startswith((seed.PARENT_CHECK, seed.AUDIT))
    }
    edits["[[ $action == dry || $action == submit ]]"] = "[[ $action == dry ]]"
    seed.rewrite(root / "run_pair.sh", edits)
    worker, queue, helpers = _side(root, "candidate")
    require(_side(root, "baseline") == (worker, queue, helpers), "Unequal helpers")
    for side in pair.original.SIDES:
        base["manifests"][side + "/helpers"] = helpers
    base.update(
        **SCHEDULE,
        jobs=ORDER,
        receiver_sha256=queue,
        stack_optimizer_rank_sha256=worker,
        launcher_sha256=rerun.sha(root / "run_pair.sh"),
    )
    (root / "plan.json").write_text(json.dumps(base, indent=2) + "\n")


def verify(root):
    """Pin every source, plan and role before running the dry launcher."""
    path = root / "plan.json"
    require(
        audit._digest(path) == PLAN and quality.snapshot(root) == SNAPSHOT,
        "Changed optimizer rehearsal",
    )
    plan = audit._load(path)
    pair.original.graph.sources(root, plan)
    return plan


def build(root):
    root = Path(root).absolute()
    evidence()
    _stage(root)
    return verify(root)


def _ledger(root):
    directory = root / "submission"
    ids = audit._file(directory / "ids").read_text().splitlines()
    commands = audit._file(directory / "commands").read_text().splitlines()
    require(
        ids == ["candidate candidate-batched 100", "baseline candidate-compiled 101"]
        and len(commands) == 2
        and not (directory / "profiles").exists(),
        "Unexpected optimizer order",
    )
    for slot, ((side, key, _), line) in enumerate(zip(ORDER, commands, strict=True)):
        command = shlex.split(line)
        flags = [
            "-N1",
            "-n8",
            "--ntasks-per-node=8",
            "--gres=gpu:nvidia_h100_80gb_hbm3:8",
            "-t",
            "01:00:00",
            "-w",
            "dry",
        ]
        dep = ["--dependency=afterok:100", "--kill-on-invalid-dep=yes"] if slot else []
        attempt = Path(audit._file(root / side / "plan" / key).read_text().strip())
        require(
            command
            == [
                "--parsable",
                *dep,
                *flags,
                "-J",
                "prof-turbo-768-off",
                "-o",
                str(attempt / "job.log"),
                str(attempt / "job"),
                "compare",
                "turbo",
                "768",
                "rehearsal",
                "high",
            ]
            and attempt.parent == root / side
            and audit._file(attempt / "config").read_text().split()
            == ["turbo", "768", "off", "232", "238", "400", "0"]
            and audit._file(attempt / "id").read_text().strip() == str(100 + slot),
            "Unexpected dry allocation or dependency",
        )
    return ids


def rehearse(root):
    verify(root)
    subprocess.run(
        ["bash", "run_pair.sh", "dry"],
        cwd=root,
        check=True,
        env={"PATH": os.environ["PATH"], "PYTHONDONTWRITEBYTECODE": "1"},
        stdout=subprocess.PIPE,
    )
    verify(root)
    return _ledger(root)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["dry"])
    cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        plan = build(root)
        print(
            json.dumps(
                {
                    "seed": plan["train_seed"],
                    "parent": plan["parent_job"],
                    "plan": PLAN,
                    "snapshot": SNAPSHOT,
                    "simulated_jobs": rehearse(root),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
