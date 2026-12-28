"""Compare 9552 with 9551 using the archived baseline evaluator on one GPU.

Both update-400 EMA checkpoints are in the compiled candidate tree. The five
paired evaluation seeds measure variation conditional on those checkpoints.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import stack16_delivery as delivery
from scripts.openbind.profiling import zip_quality as panel
from scripts.openbind.summarize import require

JOBS = (9551, 9552)
ROLES = ("sync", "receive")
CAMPAIGN = "repeat-SMAZjsTY"
TOOLS = Path("scripts/openbind/profiling")
CORE = "4d0522c20049facab515c8c5e4cb4f0be8bf25e0518e4e03cff6a964bd9be98a"
READER = "b2ca0f35955dd180baff1c4f46bc0e22e920e594baf1e1c7d120e79d762fdb71"
CONTROL = "ed9e2080df221e1a8d36184d70da53ef1593acf641d01d7976cda14c744a8c83"
QUEUE = [slot for slot in panel.QUEUE if slot[0] == 1]


def sources():
    return dict(
        driver=panel.digest(__file__),
        comparison=panel.digest(delivery.__file__),
        control=panel.digest(delivery.stack16.__file__),
        runner=panel.digest(panel.__file__),
        reader=panel.digest(panel.zip_results.__file__),
    )


def endpoint(root, index, side, job):
    """The evaluator names the sync slot baseline, but both use candidate runs."""
    slot = tuple(panel.ARMS).index(side)
    folder = delivery.compare_runs.attempt(root, "candidate", delivery.KEYS[slot])
    run = root / "candidate/runs" / f"compare-turbo-768-{job}"
    checkpoint = run / "checkpoints/last.ckpt"
    receipt = run / "verified.json"
    command = folder / "job"
    require(
        root.name == CAMPAIGN
        and index == 1
        and job == JOBS[slot]
        and folder.resolve() == folder
        and (folder / "id").read_text().strip() == str(job)
        and (folder / "verified").is_file()
        and not (folder / "verified").is_symlink()
        and delivery.compare_runs.run_path(folder) == run == run.resolve()
        and command.resolve() == command
        and command.read_text().count(f"exec python {TOOLS}/{delivery.ENTRY}") == 1
        and receipt.resolve() == receipt
        and checkpoint.is_file()
        and checkpoint.resolve().parent == checkpoint.parent,
        "Unexpected delivery checkpoint",
    )
    delivery.check_files(folder / "tools")
    return run, dict(
        job=job,
        checkpoint=panel.graph.read(receipt)["sha256"],
        script=panel.digest(command),
    )


def manifest(out, name, depth):
    require(name == CAMPAIGN and depth == 8, "Expected the 9551/9552 comparison")
    root = panel.campaign(out, name)
    stage = root.parents[1]
    report = delivery.extract(root, *JOBS)
    require(
        (report["crop"], report["depth"], report["world_size"]) == (768, 8, 16)
        and (report["nodes"], report["per_node"]) == (2, 8)
        and (report["reference_job"], report["smoke_job"]) == (9368, 9367)
        and (report["parent_job"], report["audit_job"]) == (8433, 8432)
        and report["schedule_job"] == 9007
        and (report["updates"], report["timed_updates"]) == (200, 180)
        and report["matched_samples"] == report["matched_chunk_heights"] == 3200
        and report["matched_prefix_heights"] == 80
        and report["compiled_calls_per_arm"] == 102400
        and report["graphs_per_rank"] == 1
        and tuple(report[k]["job"] for k in ROLES) == JOBS
        and "receiver" not in report["sync"]
        and report["receive"]["receiver"]["warmup"]["deliveries"] == 320
        and report["receive"]["receiver"]["timed"]["deliveries"] == 2880,
        "Unexpected two-host comparison",
    )
    endpoints = {}
    for side, job in zip(panel.ARMS, JOBS, strict=True):
        run, endpoints[side] = endpoint(root, 1, side, job)
        with (run / "checkpoints/last.ckpt").open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest()
                == endpoints[side]["checkpoint"],
                "Changed delivery checkpoint",
            )
    control = stage / delivery.CONTROL
    return dict(
        campaign=name,
        depth=depth,
        cpu_job=report["audit_job"],
        # This is the scorer's strict job-number floor. No separate analysis job.
        analysis_job=JOBS[-1],
        plan=panel.digest(root / "plan.json"),
        anchors=[
            panel.digest((stage / delivery.SMOKE).parents[2] / "plan.json"),
            panel.digest(control.parents[2] / "plan.json"),
            panel.digest(control / "verified.json"),
            panel.digest(stage / delivery.rerun.GRAPH_REFERENCE / "verified.json"),
            panel.digest(stage / delivery.stack16.PARENT / "verified.json"),
            panel.digest(stage / "env/runtime-8399.sha256"),
        ],
        pairs=[endpoints],
        training=report,
        **sources(),
    )


def export(out):
    require(not (out / "manifest.json").is_symlink(), "Linked panel manifest")
    # The ZIP scorer checks every archived score and its job/seed receipt.
    raw = panel.export(out)
    (pair,) = raw["pairs"]
    for old, role in zip(("bounded", "decoder"), ROLES, strict=True):
        pair[role + "_job"] = pair.pop(old + "_job")
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            row[role] = row.pop(old)
    return dict(
        crop=768,
        depth=8,
        world_size=16,
        nodes=2,
        per_node=8,
        reference_job=9368,
        quality_job=raw["quality_job"],
        train_seed=42,
        checkpoint_step=400,
        checkpoints=2,
        evaluations=len(QUEUE),
        targets=len(panel.quality.PANEL),
        rollouts=5,
        seeds=panel.SEEDS,
        pairs=[pair],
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
    root = panel.campaign(out, CAMPAIGN)
    src = root / "baseline/src"
    require(
        Path(panel.quality.__file__).resolve() == src / TOOLS / "quality.py"
        and panel.digest(panel.quality.__file__) == panel.EVALUATOR
        and panel.digest(src / "docs/research/baseline.py") == panel.CONFIG
        and panel.digest(src.parent / "preflight/core") == CORE
        and Path(delivery.__file__).resolve() == src / TOOLS / "stack16_delivery.py"
        and panel.digest(delivery.__file__) == READER
        and Path(delivery.stack16.__file__).resolve() == src / TOOLS / "stack16.py"
        and panel.digest(delivery.stack16.__file__) == CONTROL,
        "Expected the archived baseline evaluator and two-host readers",
    )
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
                record["campaign"] == CAMPAIGN
                and record["analysis_job"] == JOBS[-1]
                and record["plan"] == panel.digest(root / "plan.json")
                and tuple(record["pairs"][0][s]["job"] for s in panel.ARMS) == JOBS
                and all(record[k] == v for k, v in sources().items())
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
        sys.exit("Two-host delivery panel verification failed")
