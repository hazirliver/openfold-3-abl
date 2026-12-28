"""Rehearse the 9625/9626 softmax comparison on the independent 9662 parent.

Run as a module with worker-N. Only --check and --submit use the cluster.
From the private campaign, run the staged stack_seed_pair module with the
ordered and fused job numbers. Pipe its JSON to --validate FIRST SECOND.
The 9608 detached replay is a seed-42 kernel prerequisite. It does not
establish gradient parity on new inputs or checkpoint quality at seed 43.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_seed_pair as reader
from scripts.openbind.profiling import stack_seed_pair_prepare as seed
from scripts.openbind.profiling import stack_seed_quality as quality
from scripts.openbind.profiling import stack_softmax_prepare as soft
from scripts.openbind.profiling import stack_softmax_quality as checks
from scripts.openbind.profiling.snapshot_edits import replace

require = reader.require
PARENT = 9662
RECEIPT = (
    rerun.ROOT / "docs/research/profiling/hopper-20261225/stack-seed43-parent.json"
)
DIGEST = "a48b66a7847f7a4be56baa8bc79287d293780b3b9bc50b5b2c580f0a44acc837"
COMPARE = "151b80f769c7e9116aaa7ca8aef1866b8d9c4a4fc07b2834fc83c014e7765dff"
EXPORT = "1da392583d27ad873e09cc5446b7ee190b45b1d0a93d48a6591d2569e4326b6e"
READER = "bf9a13593792b49579a7bf95f82183dc2b66f12be56a42cf8c09e38f8bc76c43"
RANK = "f4e50de52955be1bc50870cc8c971dd46f621bc84c8567f4917c792a06f2a917"
HELPERS = "3642d7146541ee94742911ba2c75b8bf130743f12b501f2eabf4ab51fd28aa63"
SNAPSHOT = "8d0a6b771ca05ab7a914d227c45eb3b910e548fda133598e6b33b5403cbb8753"


def _overlay(tools, parent, digest):
    # Keep the compiled receiver, seed-43 worker guard and batched optimizer.
    # Apply the exact 9625/26 edits to the timed dispatch and proof readers.
    soft.smoke._stage(tools)
    soft._replace(tools / "adds_fast.py", soft.pair.FAST, soft.FAST_EDITS)
    soft._replace(tools / reader.ENTRY, reader.RANK, soft.RANK_EDITS)
    replace(
        tools / "stack_adds_pair.py",
        soft.base.LOOP_READER,
        [(a, b, 1) for a, b in soft.reader_edits(True).items()] + [("9513", "9608", 8)],
    )
    require(
        rerun.sha(tools / "adds_fast.py") == soft.FAST
        and rerun.sha(tools / "stack_adds_pair.py") == soft.LOOP_READER
        and rerun.sha(tools / reader.ENTRY) == RANK,
        "Changed softmax dispatch or reader",
    )
    replace(
        tools / "stack_seed_pair.py",
        READER,
        [
            ("ordered-addition comparison", "incremental softmax comparison", 1),
            (reader.RANK, RANK, 1),
            (reader.HELPERS, HELPERS, 1),
            ('plan["parent_job"] > 9635', f'plan["parent_job"] == {parent}', 1),
            (
                'graph.digest(plan.get("seed_receipt_sha256"))',
                f'plan.get("seed_receipt_sha256") == "{digest}"',
                1,
            ),
            (
                "smoke_job=9513,",
                'smoke_job=9608,\n        original_mode="ordered",'
                '\n        fused_mode="softmax",',
                1,
            ),
        ],
    )


def _stage(root, parent, digest):
    require(
        type(parent) is int and parent > 9635 and reader.graph.digest(digest),
        "Bad seed identity",
    )
    plan = seed.build(root, parent, digest)
    reader.stage(root, plan)
    require(quality.snapshot(root) == quality.SNAPSHOT, "Changed seed-43 sources")
    for side in ("baseline", "candidate"):
        src = root / side / "src"
        helpers = src.parent / "preflight/helpers"
        keys = {line.split("  ", 1)[1] for line in helpers.read_text().splitlines()}
        _overlay(src / seed.TOOLS, parent, digest)
        keys.add(str(seed.TOOLS / soft.smoke.KERNEL[0]))
        rerun.manifest(helpers, {key: rerun.sha(src / key) for key in keys})
        plan["manifests"][side + "/helpers"] = rerun.sha(helpers)
    plan.update(soft._fields(True))
    plan["adds_rank_sha256"] = RANK
    reader.graph.sources(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def build(root):
    root = Path(root).resolve(strict=True)
    require(
        RECEIPT.resolve(strict=True) == RECEIPT
        and reader.audit._hash(reader.audit._load(RECEIPT), canonical=True) == DIGEST,
        "Changed 9662 parent",
    )
    plan = _stage(root, PARENT, DIGEST)
    require(quality.snapshot(root) == SNAPSHOT, "Changed softmax comparison")
    subprocess.run(
        [
            sys.executable,
            "-BS",
            "-c",
            "from pathlib import Path\n"
            "from scripts.openbind.profiling import stack_seed_pair as pair\n"
            "pair.stage(Path.cwd(), pair.audit._load(Path.cwd() / 'plan.json'))",
        ],
        cwd=root,
        env={"PYTHONPATH": "candidate/src"},
        check=True,
    )
    return plan


def launcher():
    """Reuse placement, parent export, upload and dependent Slurm controls."""
    script = rerun.HERE / "stack_seed_compare.sh"
    require(
        rerun.sha(script) == COMPARE
        and rerun.sha(rerun.HERE / "stack_seed_parent.sh") == EXPORT,
        "Changed comparison launcher",
    )
    source = script.read_text().replace(
        "[[ $1 == dry || ( $# == 3 && -s $3 ) ]]",
        "[[ $# == 3 && -d $3 && -s $3/plan.json ]]",
    )
    start = source.index("receipt=\n")
    stop = source.index("if [[ $action == dry ]]")
    # Supply our verified snapshot instead of rebuilding the ordered-add pair.
    source = (
        source[:start]
        + (
            'cd "$tools/../../.."\nscratch=$3\n'
            f"parent={PARENT}\ndigest={DIGEST}\nsnap={SNAPSHOT}\n"
        )
        + source[stop:]
    )
    return source


def run(worker, mode):
    require(
        mode in ("dry", "check", "submit")
        and re.fullmatch(r"worker-([0-9]|10)", worker),
        "Bad placement",
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        build(root)
        subprocess.run(
            [
                "bash",
                "-c",
                launcher(),
                str(rerun.HERE / "stack_seed_compare.sh"),
                mode,
                worker,
                str(root),
            ],
            check=True,
        )


def validate(report, first, second):
    """Recheck job identity and timing counters on the anonymous export."""
    require(
        type(first) is int and type(second) is int and PARENT < first < second,
        "Wrong jobs",
    )
    identity = dict(
        train_seed=43,
        parent_job=PARENT,
        audit384_job=9634,
        audit_job=9635,
        receiver_loop=True,
        crop=768,
        depth=8,
        world_size=8,
        updates=200,
        timed_updates=180,
        reference_job=first,
        dispatch_reference=9310,
        smoke_job=9608,
        original_mode="ordered",
        fused_mode="softmax",
    )
    counters = dict(
        matched_samples=1600,
        matched_rank_heights=1600,
        matched_replay_ranks=8,
        compiled_calls_per_run=51200,
        graphs_per_rank=1,
        lr_updates=200,
    )
    for data, fields in ((report, identity), (report["comparison"], counters)):
        require(
            all(
                type(data.get(k)) is type(v) and data[k] == v for k, v in fields.items()
            ),
            "Wrong seed-43 softmax workload",
        )
    for role, job in zip(("original", "fused"), (first, second), strict=True):
        checks.verify_arm(report[role], soft.ROLES[role], job, True)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker", nargs="?")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--submit", action="store_true")
    group.add_argument("--validate", type=int, nargs=2)
    args = cli.parse_args()
    if args.validate:
        if args.worker:
            cli.error("No worker for validation")
        data = validate(
            json.load(sys.stdin, object_pairs_hook=reader.audit._unique), *args.validate
        )
        print(json.dumps(data, allow_nan=False, indent=2))
    else:
        if not args.worker:
            cli.error("Pass one worker")
        run(args.worker, "submit" if args.submit else "check" if args.check else "dry")
