"""Repeat 9714/9715 under the independently audited 9662 parent.

Build a private copy of the original launcher, change only its seed,
provenance and dispatch guards. Keep the original optimizer and two fresh
builds. The installed and replacement kernels are exactly those of 9712.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from shutil import copyfile

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import stack_seed_pair_prepare as seed
from scripts.openbind.profiling import stack_seed_quality as quality
from scripts.openbind.profiling import stack_seed_softmax as prior
from scripts.openbind.profiling import tpf_tri_pair as trial
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

PARENT, DIGEST = prior.PARENT, prior.DIGEST
READER = "stack_tri_seed_pair.py"
WORKER = "stack_joint_pair_rank.py"
SNAPSHOT = "bbd83d71e9e42cdd65ecc47618d0835c2fa7f3b98cc94e5a3a9e24630e7262a5"
PLAN = "2583e22e8c981c01a4127a50b39b5dcb4e5c3beb44d4529cfc81137b58026314"
SCRIPT = rerun.HERE / "stack_seed_compare.sh"
PREPARE = """
import sys
from pathlib import Path
from scripts.openbind.profiling import rerun, stack_joint_pair
root = Path(sys.argv[1])
plan = rerun.prepare(
    root, "suite", rerun.BASE, 1, candidate="turbo", crop=768,
    candidate_name="stack-compile", experiment="stack-compile",
    turbo_runtime=8399, shared_prefetch=8, receiver_pair=True
)
plan.update(nodes=1,per_node=8,train_seed=42)
stack_joint_pair.adapt(root,plan)
"""
# This command runs inside the prepared candidate, without the local checkout.
VERIFY = """
from pathlib import Path
from scripts.openbind.profiling import stack_tri_seed_pair as pair
from scripts.openbind.profiling import graph_depth
pair.stage(Path.cwd(), graph_depth.read(Path("plan.json")))
"""


def _base(root):
    require(
        root.resolve(strict=True) == root and not any(root.iterdir()),
        "Expected empty private directory",
    )
    with tempfile.TemporaryDirectory() as tmp:
        tools = trial.stage(Path(tmp) / "trial")
        subprocess.run(
            [sys.executable, "-BS", "-c", PREPARE, str(root)],
            cwd=tools.parents[2],
            check=True,
        )
    plan = audit._load(root / "plan.json")
    require(
        plan["case"] == "stack-joint-pair"
        and plan["train_seed"] == 42
        and "receiver_loop" not in plan
        and plan["joint_smoke_job"] == trial.SMOKE
        and plan["joint_timing_sha256"] == trial.TIMING
        and plan["tpf_joint_sha256"] == trial.prefix.BUNDLE
        and plan["manifests"]["candidate/core"] == rerun.PHASE_CORE
        and plan["manifests"]["candidate/helpers"]
        == plan["manifests"]["baseline/helpers"]
        == trial.HELPERS,
        "Changed prior timing campaign",
    )
    return plan


def _adapt_side(root, side, old_rank, parent, digest, reader, adapt_order):
    module = Path(reader).stem
    src = root / side / "src"
    tools = src / seed.TOOLS
    manifest = src.parent / "preflight/helpers"
    keys = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
    for name in ("stack_seed_audit.py", "stack_seed_evidence.py", "stack_seed_pair.py"):
        path = tools / name
        require(not path.exists() and not path.is_symlink(), "Duplicate audit source")
        copyfile(audit._file(rerun.HERE / name), path)
        keys.add(str(seed.TOOLS / name))
    seed.rewrite(
        tools / "stack_seed_pair.py",
        {
            seed.REF + "stack_adds_pair as original": seed.REF
            + "stack_joint_pair as original"
        },
    )
    seed.rewrite(
        tools / "stack_seed_evidence.py",
        {
            'case="stack-adds-pair",\n        receiver_loop=True,': (
                'case="stack-joint-pair",'
            ),
            ", rerun.CLIP_CALL]": "]",
            'and not plan.get("stack16")': (
                'and "receiver_loop" not in plan\n        and not plan.get("stack16")'
            ),
            "calls == projected | {rerun.CLIP_CALL: 1}": "calls == projected",
            "    del calls[rerun.CLIP_CALL]\n": "",
            "without the checked clip counter": "for the standard optimizer",
        },
    )
    for file in ("stack_placement.py", "queue_thread.py", "receiver_pair.py"):
        seed.rewrite(tools / file, seed.WORKER[file])
    seed.rewrite(
        tools / WORKER,
        {
            seed.REF + "stack_joint_pair as pair": seed.REF + f"{module} as pair",
            'OF3_TRAIN_SEED="42"': 'OF3_TRAIN_SEED="43"',
            'PARENT="parent-cueq-384-8051"': "PARENT=" + seed.PARENT,
        },
    )
    # Both the prebuild and the postcheck validate this independent plan.
    launch = tools / "launch.sh"
    original = seed.REF + "stack_joint_pair\n"
    new = seed.REF + f"{module} as stack_joint_pair\n"
    text = launch.read_text()
    require(text.count(original) == 2, "Unexpected timing guards")
    launch.write_text(text.replace(original, new))
    seed.rewrite(
        launch,
        {
            seed.SHAPE + "42": seed.SHAPE + "43",
            '$C == "$PAIR_ROOT/candidate" && $OF3_TRAIN_SEED == 42': (
                '$C == "$PAIR_ROOT/candidate" && $OF3_TRAIN_SEED == 43'
            ),
            seed.POSTCHECK: seed.REF
            + f"{module}\n"
            + f"{module}.postcheck(plan, Path(sys.argv[1]), reference)",
        },
    )
    if adapt_order:
        adapt_order(tools)
    rank, queue = rerun.sha(tools / WORKER), rerun.sha(tools / "queue_thread.py")
    seed.rewrite(tools / "stack_joint_pair.py", {old_rank: rank})
    rerun.manifest(manifest, {k: rerun.sha(src / k) for k in keys})
    pins = {
        "<RANK>": rank,
        "<RECEIVER>": queue,
        "<LAUNCHER>": rerun.sha(root / "run_pair.sh"),
        "<HELPERS>": rerun.sha(manifest),
        f"PARENT = {PARENT}": f"PARENT = {parent}",
        DIGEST: digest,
    }
    require(not (tools / reader).exists(), "Duplicate timing reader")
    copyfile(audit._file(rerun.HERE / reader), tools / reader)
    seed.rewrite(tools / reader, pins)
    keys.add(str(seed.TOOLS / reader))
    rerun.manifest(manifest, {k: rerun.sha(src / k) for k in keys})
    return rank, queue, rerun.sha(manifest)


def _stage(root, parent, digest):
    return stage_repeat(root, parent, digest, _base, READER)


def stage_repeat(root, parent, digest, base, reader, adapt_order=None):
    """Bind a verified timing pair to the audited seed-43 parent in scratch."""
    root = Path(root).absolute()
    require(
        type(parent) is int and parent > 9635 and re.fullmatch("[a-f0-9]{64}", digest),
        "Bad parent receipt",
    )
    plan = base(root)
    module = Path(reader).stem
    changes = {k: v for k, v in seed.LAUNCHER.items() if k != seed.PAIR}
    changes[seed.REF + "stack_joint_pair\n"] = (
        seed.REF + f"{module} as stack_joint_pair\n"
    )
    seed.rewrite(root / "run_pair.sh", changes)
    (pins,) = {
        _adapt_side(
            root, side, plan["joint_rank_sha256"], parent, digest, reader, adapt_order
        )
        for side in ("baseline", "candidate")
    }
    rank, queue, helpers = pins
    for side in ("baseline", "candidate"):
        plan["manifests"][side + "/helpers"] = helpers
    plan.update(
        train_seed=43,
        audit384_job=9634,
        audit_job=9635,
        parent_job=parent,
        seed_receipt_sha256=digest,
        joint_rank_sha256=rank,
        receiver_sha256=queue,
        launcher_sha256=rerun.sha(root / "run_pair.sh"),
    )
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    subprocess.run(
        [
            sys.executable,
            "-BS",
            "-c",
            replace_once(VERIFY, "stack_tri_seed_pair", module),
        ],
        cwd=root,
        env={"PYTHONPATH": "candidate/src"},
        check=True,
    )
    return plan


def build(root):
    from scripts.openbind.profiling import hopper_scorecard as card
    from scripts.openbind.profiling import paired_blocks

    base = card.read(card.ROOT / (card.TRI.timing + ".json"))
    card.timing(card.TRI, 768, base)
    paired_blocks.verify(
        card.read(card.ROOT / (card.TRI.timing + "-blocks.json")), base
    )
    panel = card.read(card.ROOT / card.TRI.quality)
    require(panel["quality_job"] == 9728, "Missing first evaluation")
    card.panel(card.TRI, 768, panel)
    require(
        audit._hash(audit._load(prior.RECEIPT), canonical=True) == DIGEST,
        "Changed parent or CPU audit",
    )
    trial.prior()
    plan = _stage(root, PARENT, DIGEST)
    require(
        quality.snapshot(root) == SNAPSHOT and rerun.sha(root / "plan.json") == PLAN,
        "Changed seed-43 timing sources",
    )
    return plan


def launcher(parent, digest, snap):
    require(
        type(parent) is int
        and parent > 9635
        and all(re.fullmatch("[0-9a-f]{64}", x) for x in (digest, snap)),
        "Invalid snapshot or parent",
    )
    source = prior.launcher()
    for old, new in (
        (
            f"parent={PARENT}\ndigest={DIGEST}\nsnap={prior.SNAPSHOT}",
            f"parent={parent}\ndigest={digest}\nsnap={snap}",
        ),
        ("import stack_seed_pair as s", "import stack_tri_seed_pair as s"),
        ("candidate-adds-(original|fused)", "candidate-joint-(original|tiles)"),
    ):
        source = replace_once(source, old, new)
    return source


def run(worker, mode):
    run_repeat(worker, mode, build, launcher, SNAPSHOT)


def run_repeat(worker, mode, prepare, script, snapshot):
    require(
        mode in ("check", "submit", "dry")
        and re.fullmatch("worker-([0-9]|10)", worker),
        "Bad mode or worker",
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        prepare(root)
        subprocess.run(
            [
                "bash",
                "-c",
                script(PARENT, DIGEST, snapshot),
                str(SCRIPT),
                mode,
                worker,
                str(root),
            ],
            check=True,
        )


def validate(report, first, second):
    """Audit the anonymous aggregate before reading any speed comparison."""
    from scripts.openbind.profiling import tpf_tri_quality

    return validate_repeat(
        report, first, second, trial.SMOKE, 9728, tpf_tri_quality.dispatch_counts
    )


def validate_repeat(report, first, second, smoke, panel, dispatch_counts):
    """Reconcile both control-first comparisons against the same audited draws."""
    from scripts.openbind.profiling import hopper_scorecard as card
    from scripts.openbind.profiling.hopper_checks import expect
    from scripts.openbind.profiling.phase_followup import numeric

    require(
        type(first) is type(second) is int and panel < first < second,
        "Expected control then trial",
    )
    fixed = dict(
        train_seed=43,
        parent_job=PARENT,
        audit_job=9635,
        audit384_job=9634,
        dispatch_reference=9310,
        reference_job=first,
        smoke_job=smoke,
        depth=8,
        crop=768,
        world_size=8,
        updates=200,
        timed_updates=180,
    )
    require(
        type(report) is dict
        and numeric(report)
        and report.keys() == fixed.keys() | {"original", "tiles", "comparison"},
        "Changed workload or optimizer",
    )
    expect({k: report[k] for k in fixed}, fixed)
    schedule = list(map(int, audit.SCHEDULE[200:]))
    require(
        len(schedule) == 200 and sum(schedule) == 317 and sum(schedule[:20]) == 41,
        "Wrong audited schedule",
    )
    arms = []
    for name, job in (("original", first), ("tiles", second)):
        row = report[name]
        require(
            type(row) is dict and "first_clip_calls" not in row,
            "Expected standard optimizer",
        )
        expect(row["job"], job)
        expect(row["timed_valid_tokens"], 820614)
        expect(
            row["coverage"],
            dict(
                ranks=8,
                updates=200,
                rank_updates=1600,
                **dispatch_counts(200, sum(schedule), name),
            ),
        )
        for key, n in (("warmup", 160), ("timed", 1440)):
            expect(row["receiver"][key]["deliveries"], n)
        for key, n in (("step", 400), ("model_entries", 4890), ("adam_slots", 4147)):
            expect(row["checkpoint"][key], n)
        require(0 < row["timed_seconds"] < row["all_updates_seconds"], "Missing warmup")
        arms.append(card.arm(row, job, 8, 768))
    comparison = report["comparison"]
    for k, n in dict(
        matched_samples=1600,
        matched_rank_heights=1600,
        compiled_calls_per_run=51200,
        matched_replay_ranks=8,
        graphs_per_rank=1,
        lr_updates=200,
    ).items():
        expect(comparison.get(k), n)
    control, trial_arm = arms
    ratio = control.seconds / trial_arm.seconds
    card.close(comparison["speedup"], ratio)
    card.close(comparison["throughput_pct"], 100 * (ratio - 1))
    card.close(
        comparison["seconds_saved_per_update"], control.seconds - trial_arm.seconds
    )
    card.close(comparison["p95_saved_s"], control.p95 - trial_arm.p95)
    card.close(
        comparison["all_updates_saved_s"],
        report["original"]["all_updates_seconds"]
        - report["tiles"]["all_updates_seconds"],
    )
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("dry", "check", "submit"))
    ap.add_argument("worker")
    args = ap.parse_args()
    run(args.worker, args.mode)


if __name__ == "__main__":
    main()
