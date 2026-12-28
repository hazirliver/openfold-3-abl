"""Compare scoped freezing on EMA checkpoints with five evaluation seeds.

Both endpoints use background delivery and scheduled collections. The frozen
arm freezes after the warmup drain. Deltas are frozen minus control in both
submission orders.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.summarize import require

if __package__:
    from scripts.openbind.profiling import zip_gc_quality as gc_panel
else:
    import zip_gc_quality as gc_panel

shared, panel = gc_panel.shared, gc_panel.panel
CAMPAIGN = "repeat-GiGVCReJ"
JOBS = (9609, 9610)
# Keys clean-1 and clean-2 always identify the control and frozen arms.
PANELS = {CAMPAIGN: JOBS, "repeat-eWy9Ooxl": (9650, 9649)}
READER = "b75fc0b7a0af5619d5da9e2d98db9d059c8c40833c3093469c7014b22c6bbbab"
PINS = dict(
    gc_counts_sha256="58cab47f5865406061c75663660dbd29709dbe26a3d9e2c951b21435e44e0bd0",
    freeze_rank_sha256="20e2520dd02cbf41bfd1c0da86ef0054f06c3d352d01e3a083350cfdb79fc84b",
    freeze_pair_sha256="07a9ba874717e2806fc1fa2e7035d15db09820f0db1504c8d3ed5c7ae45f15c5",
)


def sources():
    return gc_panel.sources() | dict(freeze_driver=panel.digest(__file__))


def manifest(out, first, campaign):
    require(first == campaign and campaign in PANELS, "Expected one freeze pair")
    jobs = PANELS[campaign]
    root = panel.campaign(out, campaign)
    plan = panel.graph.read(root / "plan.json")
    require(
        plan.get("gc_freeze_384") is True
        and all(plan.get(k) == v for k, v in PINS.items())
        and (
            plan.get("receiver_first") is True
            if jobs[0] > jobs[1]
            else "receiver_first" not in plan
        )
        and plan["manifests"]["candidate/core"] == gc_panel.CORE
        and panel.digest(shared.zip_receive.__file__) == READER
        and panel.digest(panel.quality.__file__) == panel.EVALUATOR
        and panel.digest(root / "candidate/src/docs/research/baseline.py")
        == panel.CONFIG,
        "Wrong collector, order or evaluator",
    )
    report = shared.zip_receive.extract(root, *jobs)
    require(
        report["gc_freeze_384"] is True
        and (report["crop"], report["depth"], report["world_size"]) == (384, 12, 8)
        and report["comparison"]["matched_samples"] == 1600
        and report["cpu_job"] == 9330,
        "Unexpected workload",
    )
    pair = {}
    for index, (side, role, job) in enumerate(
        zip(panel.ARMS, gc_panel.ROLES, jobs, strict=True), 1
    ):
        arm = report[role]
        counts = arm["gen2"]
        require(
            arm["job"] == job
            and arm["receiver"]["timed"]["deliveries"] == 1440
            and counts["total"] >= counts["explicit"] == 128
            and counts["residual"] == 0
            and len(arm["gc_boundaries"]) == 8,
            "Incomplete delivery, scheduled collection or terminal drains",
        )
        run, pair[side] = panel.endpoint(root, index, "candidate", job)
        with (run / "checkpoints/last.ckpt").open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest()
                == pair[side]["checkpoint"],
                "Changed checkpoint",
            )
    return dict(
        first=first,
        campaign=campaign,
        pairs=[pair],
        analysis_job=max(jobs),
        plans=[panel.digest(root / "plan.json")],
        training=[report],
        gc_clean=True,
        gc_freeze_384=True,
        **sources(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare").add_argument("root", type=Path)
    score = commands.add_parser("score")
    score.add_argument("side", choices=tuple(panel.ARMS))
    score.add_argument("seed", type=int, choices=panel.SEEDS)
    commands.add_parser("export")
    args = parser.parse_args()
    os.umask(0o077)
    out = Path.cwd()
    config = out / "config"
    require(config.is_file() and not config.is_symlink(), "Missing freeze campaign")
    (campaign,) = config.read_text().splitlines()
    require(campaign in PANELS, "Unknown freeze campaign")
    jobs = PANELS[campaign]
    root = panel.campaign(out, campaign)
    tools = root / "candidate/src/scripts/openbind/profiling"
    require(
        Path(panel.quality.__file__).resolve() == tools / "quality.py"
        and Path(shared.zip_receive.__file__).resolve() == tools / "zip_receive.py"
        and panel.digest(shared.zip_receive.__file__) == READER,
        "Expected the archived freeze campaign",
    )
    if args.action == "prepare":
        require(args.root == root, "Expected sibling campaign")
        record = manifest(out, campaign, campaign)
        (out / "round-1").mkdir()
        with (out / "manifest.json").open("x") as stream:
            json.dump(record, stream, sort_keys=True, allow_nan=False)
        for _, side, seed in gc_panel.QUEUE:
            print(side, seed)
        return
    record = panel.graph.read(out / "manifest.json")
    require(
        record["first"] == record["campaign"] == campaign
        and record["gc_clean"] is record["gc_freeze_384"] is True
        and all(record[k] == v for k, v in sources().items()),
        "Changed freeze panel",
    )
    # Keep the established clean-1 / clean-2 endpoint lookup, slot signatures
    # and single-job audit with a single comparison.
    with patch.multiple(
        shared,
        JOBS=(jobs,),
        LAST=max(jobs),
        QUEUE=gc_panel.QUEUE,
        manifest=manifest,
        summarize=gc_panel.summarize,
    ):
        if args.action == "score":
            shared.score(out, 1, args.side, args.seed)
        else:
            result = shared.export(out)
            result.update(
                checkpoints=2,
                background_delivery=True,
                gc_schedule=True,
                gc_clean=True,
                gc_freeze_384=True,
            )
            print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("Freeze panel verification failed")
