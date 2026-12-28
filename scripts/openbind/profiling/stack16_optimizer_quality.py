"""Score the two delivered 16-rank optimizer endpoints using one baseline evaluator.

The five paired evaluation seeds measure variation conditional on these two
update-400 EMA checkpoints. All reported changes are batched minus compiled.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import stack16_optimizer as pair
from scripts.openbind.profiling import zip_quality as panel
from scripts.openbind.summarize import require

ROLES = ("compiled", "batched")
SMOKE = "profiling/repeat-vHLscIJ6/candidate/runs/compare-turbo-768-9622"
TOOLS = Path(pair.TOOLS)
READER = "ae6f999c2069d5c9ccee4f82d1d10f57161258863bab7312381ffa00b44c6b05"
CORE = (
    "5f35067e12feffe1d8c22815502890ec3f8689eb3f919dd5c69f0945163bd925",
    "43964b46b3040562d82a27e51bc206eaabfb16dbccedbc784f8365bdff389f71",
)
QUEUE = [(1, side, seed) for seed in panel.SEEDS for side in panel.ARMS]


def request(out):
    cfg = out / "config"
    match = re.fullmatch(
        r"(repeat-[a-zA-Z0-9]{8}) ([1-9][0-9]{0,8}) ([1-9][0-9]{0,8})\n",
        cfg.read_text(),
    )
    require(not cfg.is_symlink() and match, "Unexpected optimizer panel request")
    name, first, last = match.groups()
    jobs = (int(first), int(last))
    require(9622 < jobs[0] < jobs[1], "Wrong optimizer job order")
    return name, jobs


def sources(out):
    return dict(
        request=panel.digest(out / "config"),
        driver=panel.digest(__file__),
        comparison=panel.digest(pair.__file__),
        delivery=panel.digest(pair.delivery.__file__),
        control=panel.digest(pair.stack16.__file__),
        runner=panel.digest(panel.__file__),
        reader=panel.digest(panel.zip_results.__file__),
    )


def endpoint(root, index, side, job):
    slot = pair.SIDES.index(side)
    folder = pair.compare_runs.attempt(root, side, pair.KEYS[slot])
    run = root / side / "runs" / f"compare-turbo-768-{job}"
    checkpoint = run / "checkpoints/last.ckpt"
    receipt = run / "verified.json"
    command = folder / "job"
    require(
        index == 1
        and folder.resolve() == folder
        and (folder / "id").read_text().strip() == str(job)
        and (folder / "verified").is_file()
        and not (folder / "verified").is_symlink()
        and pair.compare_runs.run_path(folder) == run == run.resolve()
        and command.resolve() == command
        and command.read_text().count(f"exec python {TOOLS}/{pair.ENTRY}") == 1
        and receipt.resolve() == receipt
        and checkpoint.is_file()
        and checkpoint.resolve().parent == checkpoint.parent,
        "Unexpected optimizer checkpoint",
    )
    pair.check_files(folder / "tools")
    return run, dict(
        job=job,
        checkpoint=panel.graph.read(receipt)["sha256"],
        script=panel.digest(command),
    )


def manifest(out, name, depth):
    campaign, jobs = request(out)
    require(name == campaign and depth == 8, "Unexpected campaign")
    root = panel.campaign(out, name)
    stage = root.parents[1]
    plan = pair.preflight(root, stage)
    require(plan["optimizer_smoke_reference"] == SMOKE, "Wrong optimizer smoke")
    report = pair.extract(root, *jobs)
    require(
        (report["crop"], report["depth"], report["world_size"]) == (768, 8, 16)
        and (report["nodes"], report["per_node"]) == (2, 8)
        and (report["reference_job"], report["smoke_job"]) == (9368, 9367)
        and report["optimizer_smoke_job"] == 9622
        and report["background_delivery"] is True
        and (report["parent_job"], report["audit_job"]) == (8433, 8432)
        and report["schedule_job"] == 9007
        and (report["updates"], report["timed_updates"]) == (200, 180)
        and report["matched_samples"] == report["matched_chunk_heights"] == 3200
        and report["matched_prefix_heights"] == 80
        and report["compiled_calls_per_arm"] == 102400
        and report["graphs_per_rank"] == 1
        and report["comparison"]["matched_replay_ranks"] == 16
        and report["comparison"]["lr_updates"] == 200,
        "Unexpected two-host optimizer comparison",
    )
    endpoints = {}
    for i, (side, job, role) in enumerate(zip(pair.SIDES, jobs, ROLES, strict=True)):
        arm = report[role]
        require(
            arm["job"] == job
            and arm["first_clip_calls"] == i
            and arm["preclip"]["count"] == 3200
            and arm["receiver"]["warmup"]["deliveries"] == 320
            and arm["receiver"]["timed"]["deliveries"] == 2880,
            "Unexpected optimizer role",
        )
        run, endpoints[side] = endpoint(root, 1, side, job)
        with (run / "checkpoints/last.ckpt").open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest()
                == endpoints[side]["checkpoint"],
                "Changed optimizer checkpoint",
            )
    control = stage / pair.delivery.CONTROL
    return dict(
        campaign=name,
        depth=depth,
        cpu_job=report["audit_job"],
        analysis_job=jobs[-1],
        plan=panel.digest(root / "plan.json"),
        anchors=[
            panel.digest(root / "submission/ids"),
            panel.digest((stage / SMOKE).parents[2] / "plan.json"),
            panel.digest(stage / SMOKE / "dispatch.json"),
            panel.digest((stage / pair.delivery.SMOKE).parents[2] / "plan.json"),
            panel.digest(control.parents[2] / "plan.json"),
            panel.digest(control / "verified.json"),
            panel.digest(stage / pair.rerun.GRAPH_REFERENCE / "verified.json"),
            panel.digest(stage / pair.stack16.PARENT / "verified.json"),
            panel.digest(stage / "env/runtime-8399.sha256"),
        ],
        pairs=[endpoints],
        training=report,
        **sources(out),
    )


def export(out):
    require(not (out / "manifest.json").is_symlink(), "Linked panel manifest")
    raw = panel.export(out)
    (result,) = raw["pairs"]
    for old, role in zip(("bounded", "decoder"), ROLES, strict=True):
        result[role + "_job"] = result.pop(old + "_job")
        for row in (result["selection"], result["rmsd"], *result["per_seed"]):
            row[role] = row.pop(old)
    return dict(
        crop=768,
        depth=8,
        world_size=16,
        nodes=2,
        per_node=8,
        reference_job=9368,
        optimizer_smoke_job=9622,
        background_delivery=True,
        quality_job=raw["quality_job"],
        train_seed=42,
        checkpoint_step=400,
        checkpoints=2,
        evaluations=len(QUEUE),
        targets=len(panel.quality.PANEL),
        rollouts=5,
        seeds=panel.SEEDS,
        pairs=[result],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare").add_argument("root", type=Path)
    one = commands.add_parser("score")
    one.add_argument("round", type=int, choices=(1,))
    one.add_argument("side", choices=tuple(panel.ARMS))
    one.add_argument("seed", type=int, choices=panel.SEEDS)
    commands.add_parser("export")
    args = parser.parse_args()
    os.umask(0o077)
    out = Path.cwd()
    campaign, jobs = request(out)
    root = panel.campaign(out, campaign)
    src = root / "baseline/src"
    require(
        Path(panel.quality.__file__).resolve() == src / TOOLS / "quality.py"
        and Path(pair.__file__).resolve() == src / TOOLS / "stack16_optimizer.py"
        and Path(pair.delivery.__file__).resolve()
        == src / TOOLS / "stack16_delivery.py"
        and Path(pair.stack16.__file__).resolve() == src / TOOLS / "stack16.py",
        "Expected archived baseline imports",
    )
    for side, core in zip(pair.SIDES, CORE, strict=True):
        tree = root / side / "src"
        require(
            panel.digest(tree / TOOLS / "quality.py") == panel.EVALUATOR
            and panel.digest(tree / "docs/research/baseline.py") == panel.CONFIG
            and panel.digest(tree.parent / "preflight/core") == core
            and panel.digest(tree / TOOLS / "stack16_optimizer.py") == READER,
            "Wrong optimizer sources",
        )
        pair.check_files(tree / TOOLS)
    with patch.multiple(
        panel, ROUNDS=(1,), QUEUE=QUEUE, manifest=manifest, endpoint=endpoint
    ):
        if args.action == "prepare":
            require(args.root == root, "Unexpected campaign")
            for slot in panel.prepare(out, root, 8):
                print(*slot)
        elif args.action == "score":
            record = panel.graph.read(out / "manifest.json")
            require(
                record["campaign"] == campaign
                and record["analysis_job"] == jobs[-1]
                and record["plan"] == panel.digest(root / "plan.json")
                and tuple(record["pairs"][0][s]["job"] for s in panel.ARMS) == jobs
                and all(record[k] == v for k, v in sources(out).items())
                and Path(os.environ["STAGE"]) == out.parents[1],
                "Changed panel request",
            )
            panel.score(out, args.round, args.side, args.seed)
        else:
            print(json.dumps(export(out), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("Two-host optimizer panel verification failed")
