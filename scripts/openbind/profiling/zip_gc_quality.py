"""Evaluate scheduled trainer collection against its matched D12 control.

Both endpoints use background delivery. The ten slots pair five evaluation
seeds on the two EMA checkpoints. Deltas are scheduled minus control.
The clean campaign selects its submission order and archived reader. Only
prepare accepts --clean. Scoring and export verify the recorded mode and jobs.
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
    from scripts.openbind.profiling import zip_receive_quality as shared
else:
    import zip_receive_quality as shared


panel = shared.panel
JOBS = (9457, 9458)
CLEAN_JOBS = (9483, 9482)  # Control, scheduled, independent of submission order.
CLEAN_CAMPAIGN = "repeat-39cRGPrs"
CLEAN_READER = "a9352b9f890b09b4c1c09c25280db334b01da8bb1b206d052c93c7a3c85af67d"
CONTROL_FIRST = "repeat-ZwMqyEmt"
CONTROL_READER = "f95df8ca5f55070bfbeff9e76839a4f6073f1edb57b3a6cd3fb5088b9637cd64"
CLEAN_PANELS = {
    CLEAN_CAMPAIGN: (CLEAN_JOBS, CLEAN_READER),
    CONTROL_FIRST: ((9522, 9523), CONTROL_READER),
}
COUNTS = "385ad5099a19ee527fc2f8ac5e3b7088796f0084abe8408102d57c0d44a43729"
ROLES = ("control", "scheduled")
QUEUE = [slot for slot in shared.QUEUE if slot[0] == 1]
READER = "5f9c6c60ece176f15a6a4ff0bbce3d71c9efbb41990eb0bd7004646f40743018"
CORE = "f0036bbbc4c7fe15d919603d9d59ec73bdac05f5d4a5164e1a5569a36121c5f4"
PINS = {
    "gc_schedule_sha256": (
        "0ee76e2d3e6f2032391da5caf4f89d39f773b1d21937a0266b42453254a2716a"
    ),
    "gc_schedule_rank_sha256": (
        "39259ccec8d277af85e66c038c1a6020e2bcdd13540239aedb096778fe06caff"
    ),
    "gc_rank_sha256": (
        "742fa7cff543b2c8375490c365477770932209e62ca2b88041b6fc0a665a2b44"
    ),
    "trainer_gc_sha256": (
        "cbe9b97eb47e59a7e59c255ac7c1a4c2906362879e708c22a31beaa48a106b80"
    ),
}


def sources():
    return dict(
        driver=panel.digest(shared.__file__),
        runner=panel.digest(panel.__file__),
        reader=panel.digest(panel.zip_results.__file__),
        comparison=panel.digest(shared.zip_receive.__file__),
        gc_driver=panel.digest(__file__),
    )


def manifest(out, first, campaign):
    # Both campaign references in the shared scorer must point to this one pair.
    require(first == campaign, "Expected one scheduled collection comparison")
    root = panel.campaign(out, campaign)
    plan = panel.graph.read(root / "plan.json")
    clean = campaign in CLEAN_PANELS
    jobs, reader = CLEAN_PANELS.get(campaign, (JOBS, READER))
    if clean:
        require(
            plan.get("gc_counts_sha256") == COUNTS
            and (
                plan.get("receiver_first") is True
                if jobs[0] > jobs[1]
                else "receiver_first" not in plan
            )
            and not PINS.keys() & plan.keys(),
            "Unexpected counts-only comparison or submission order",
        )
    else:
        require(
            all(plan.get(k) == v for k, v in PINS.items())
            and "receiver_first" not in plan
            and "gc_counts_sha256" not in plan,
            "Expected the traced schedule",
        )
    require(
        plan["manifests"]["candidate/core"] == CORE
        and panel.digest(shared.zip_receive.__file__) == reader,
        "Wrong collection schedule or sources",
    )
    report = shared.zip_receive.extract(root, *jobs)
    src = root / "candidate/src"
    require(
        (report["crop"], report["depth"], report["world_size"]) == (384, 12, 8)
        and report["comparison"]["matched_samples"] == 1600
        and report["cpu_job"] == 9330
        and panel.digest(src / "scripts/openbind/profiling/quality.py")
        == panel.EVALUATOR
        and panel.digest(src / "docs/research/baseline.py") == panel.CONFIG,
        "Unexpected workload or evaluator",
    )
    pair = {}
    for index, (side, role, job) in enumerate(
        zip(panel.ARMS, ROLES, jobs, strict=True), 1
    ):
        arm = report[role]
        require(
            arm["job"] == job and arm["receiver"]["timed"]["deliveries"] == 1440,
            "Unexpected job or background delivery count",
        )
        if clean:
            # extract validates both step-400 collections on all eight ranks.
            counts = arm["gen2"]
            require(
                counts["explicit"] == (16 if role == "control" else 128)
                and counts["total"] >= counts["explicit"]
                and counts["residual"] == 0,
                "Incomplete collection schedule or terminal drain",
            )
        run, pair[side] = panel.endpoint(root, index, "candidate", job)
        with (run / "checkpoints/last.ckpt").open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest()
                == pair[side]["checkpoint"],
                "Changed endpoint",
            )
    return dict(
        first=first,
        campaign=campaign,
        pairs=[pair],
        analysis_job=max(jobs),
        plans=[panel.digest(root / "plan.json")],
        training=[report],
        **({"gc_clean": True} if clean else {}),
        **sources(),
    )


def summarize(out, i, pair):
    result = panel.summarize(out / "round-1", i, pair)
    for field, role in zip(("bounded", "decoder"), ROLES, strict=True):
        result[role + "_job"] = result.pop(field + "_job")
        for row in (result["selection"], result["rmsd"], *result["per_seed"]):
            row[role] = row.pop(field)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("root", type=Path)
    prep.add_argument("--clean", action="store_true")
    one = commands.add_parser("score")
    one.add_argument("side", choices=tuple(panel.ARMS))
    one.add_argument("seed", type=int, choices=panel.SEEDS)
    commands.add_parser("export")
    args = parser.parse_args()
    os.umask(0o077)
    out = Path.cwd()
    if args.action == "prepare":
        root = panel.campaign(out, args.root.name)
        clean = args.clean
        require(
            root == args.root and (root.name in CLEAN_PANELS) is clean,
            "Expected a sibling campaign for the selected mode",
        )
    else:
        record = panel.graph.read(out / "manifest.json")
        clean = record["campaign"] in CLEAN_PANELS
        require(
            record["first"] == record["campaign"]
            and (record.get("gc_clean") is True if clean else "gc_clean" not in record)
            and all(record[k] == v for k, v in sources().items()),
            "Changed evaluation driver",
        )
        root = panel.campaign(out, record["campaign"])
    jobs, reader = CLEAN_PANELS.get(root.name, (JOBS, READER))
    tools = root / "candidate/src/scripts/openbind/profiling"
    require(
        Path(panel.quality.__file__).resolve() == tools / "quality.py"
        and Path(shared.zip_receive.__file__).resolve() == tools / "zip_receive.py"
        and panel.digest(shared.zip_receive.__file__) == reader,
        "Expected the archived scheduled receiver",
    )
    if args.action == "prepare":
        record = manifest(out, root.name, root.name)
        (out / "round-1").mkdir()
        with (out / "manifest.json").open("x") as stream:
            json.dump(record, stream, sort_keys=True, allow_nan=False)
        for _, side, seed in QUEUE:
            print(side, seed)
        return
    # Keep the shared candidate/clean-1 and candidate/clean-2 endpoint lookup
    # and the full per-slot and single-job verification for this single round.
    with patch.multiple(
        shared,
        JOBS=(jobs,),
        LAST=max(jobs),
        QUEUE=QUEUE,
        manifest=manifest,
        summarize=summarize,
    ):
        if args.action == "score":
            shared.score(out, 1, args.side, args.seed)
        else:
            result = shared.export(out)
            result.update(checkpoints=2, background_delivery=True, gc_schedule=True)
            if clean:
                result["gc_clean"] = True
            print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("GC panel verification failed")
