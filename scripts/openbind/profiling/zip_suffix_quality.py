"""Evaluate regular and retained-suffix checkpoints on one archived baseline.

The first pair uses synchronous delivery. The second uses a background
receiver. All four endpoints use the second regular evaluator and seeds 0–4.
Each delta is retained minus regular within the same delivery mode.
The separate --reverse comparison uses one receiver campaign with the
retained candidate first. It reuses its own regular baseline evaluator.
Both scheduled comparisons require scheduled collection and delivery.
--scheduled runs the regular control first, --scheduled-reverse the suffix.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

from scripts.openbind.profiling import zip_suffix
from scripts.openbind.summarize import require

if __package__:
    from scripts.openbind.profiling import zip_index_quality as shared
else:
    import zip_index_quality as shared


panel = shared.panel
QUEUE, SIDES = shared.QUEUE, shared.SIDES
JOBS = ((9418, 9419), (9455, 9456))
LAST = 9456
READER = "b6f51f66b902a28d9fc198c18f78aa973de05b9b9b3fd37a224e7ad59bb546ca"
RETAINED = "660c6c5a5466fc25f6563b5e33f3073105dfe3d28278925c41defe59cd2cb614"
REVERSE_READER = "3455e1fe21f30d8fdcfbe683f2896e4a60f5caca05a6ce63b68eb2e538e06217"
REVERSE = "repeat-wcau5nXw"
REVERSE_JOBS = (9487, 9486)  # Regular, retained, regardless of submission order.
SINGLE_QUEUE = [slot for slot in QUEUE if slot[0] == 1]
SCHEDULED = "repeat-2hEDSt6P"
SCHEDULED_JOBS = (9527, 9528)
SCHEDULED_REVERSE = "repeat-2mTT7rwC"
SCHEDULED_REVERSE_JOBS = (9570, 9569)
SCHEDULED_READER = "8380d80c14b6ea245e926db74438ae2743030fb370c8a15e400e57101d0a6629"


class SinglePair(NamedTuple):
    option: str
    jobs: tuple
    reader: str
    flags: tuple


SINGLES = {
    REVERSE: SinglePair("--reverse", REVERSE_JOBS, REVERSE_READER, ("suffix_first",)),
    SCHEDULED: SinglePair(
        "--scheduled", SCHEDULED_JOBS, SCHEDULED_READER, ("suffix_gc",)
    ),
    SCHEDULED_REVERSE: SinglePair(
        "--scheduled-reverse",
        SCHEDULED_REVERSE_JOBS,
        SCHEDULED_READER,
        ("suffix_first", "suffix_gc"),
    ),
}


def receipt(root, side, key, job):
    """Check exact suffix dispatch instead of the default full recomputation."""
    attempt, run = panel.graph.receipt_paths(root, side, key, job)
    zip_suffix.dispatch_counts(panel.graph.read(run / "dispatch.json"), side)
    return attempt, run


def manifest(out, first, second):
    single = SINGLES.get(second)
    scheduled = second in (SCHEDULED, SCHEDULED_REVERSE)
    reverse = second in (REVERSE, SCHEDULED_REVERSE)
    require(
        (first == second) == bool(single) and (first in SINGLES) == bool(single),
        "Expected the two original campaigns or one pinned receiver campaign",
    )
    pairs, reports, plans = [], [], []
    metadata = dict.fromkeys(single.flags, True) if single else {}
    if scheduled:
        metadata["count_receipts"] = {}
    campaigns = (
        ((second, single.jobs),) if single else zip((first, second), JOBS, strict=True)
    )
    for i, (name, jobs) in enumerate(campaigns):
        root = panel.campaign(out, name)
        plan = panel.graph.read(root / "plan.json")
        report = zip_suffix.extract(root, *jobs)
        src = root / "baseline/src"
        receiver = bool(single) or i == 1
        require(
            plan.get("suffix_receiver_384", False) is receiver
            and report.get("suffix_receiver_384", False) is receiver
            and plan.get("suffix_first", False) is reverse
            and report.get("suffix_first", False) is reverse
            and ("suffix_gc_sha256" in plan) is scheduled
            and ("suffix_counts_sha256" in plan) is scheduled
            and report.get("suffix_gc", False) is scheduled
            and report["suffix_smoke_job"] == 9034
            and plan["manifests"]["baseline/core"] == shared.CONTROL
            and plan["manifests"]["candidate/core"] == RETAINED
            and (report["crop"], report["depth"], report["world_size"]) == (384, 12, 8)
            and report["matched_samples"] == 1600
            and report["cpu_job"] == 9330
            and panel.digest(src / "scripts/openbind/profiling/quality.py")
            == panel.EVALUATOR
            and panel.digest(src / "docs/research/baseline.py") == panel.CONFIG,
            "Wrong retention campaign or evaluator",
        )
        pair = {}
        for side, job in zip(SIDES, jobs, strict=True):
            arm = report[side]
            require(
                arm["job"] == job
                and arm["retained_blocks"] == (16 if side == "candidate" else 0)
                and ("gen2" in arm) is scheduled
                and ("receiver" in arm) is receiver
                and (not receiver or arm["receiver"]["timed"]["deliveries"] == 1440),
                "Unexpected retention role or delivery",
            )
            if scheduled:
                counts = arm["gen2"]
                require(
                    counts["total"] >= counts["explicit"] == 128
                    and counts["residual"] == 0,
                    "Incomplete scheduled collection evidence",
                )
                # Also bind each count receipt to catch changes preserving totals.
                attempt, _ = panel.graph.receipt_paths(root, side, "clean-1", str(job))
                metadata["count_receipts"][side] = [
                    panel.digest(attempt / f"rank-{r}/gc-counts.json") for r in range(8)
                ]
            run, pair[side] = panel.endpoint(root, 1, side, job)
            with (run / "checkpoints/last.ckpt").open("rb") as stream:
                require(
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    == pair[side]["checkpoint"],
                    "Changed checkpoint",
                )
        pairs.append(pair)
        reports.append(report)
        plans.append(panel.digest(root / "plan.json"))
    return dict(
        first=first,
        campaign=second,
        pairs=pairs,
        analysis_job=max(single.jobs) if single else LAST,
        plans=plans,
        training=reports,
        runner=panel.digest(panel.__file__),
        reader=panel.digest(panel.zip_results.__file__),
        comparison=panel.digest(shared.zip_index.__file__),
        driver=panel.digest(shared.__file__),
        suffix_driver=panel.digest(__file__),
        suffix_reader=panel.digest(zip_suffix.__file__),
        **metadata,
    )


def summarize(out, i, pair):
    result = panel.summarize(out / f"round-{i}", i, pair)
    result["suffix_receiver_384"] = i == 2 or result["bounded_job"] in (
        REVERSE_JOBS[0],
        SCHEDULED_JOBS[0],
        SCHEDULED_REVERSE_JOBS[0],
    )
    result["control_job"] = result.pop("bounded_job")
    result["suffix_job"] = result.pop("decoder_job")
    for row in (result["selection"], result["rmsd"], *result["per_seed"]):
        row["control"] = row.pop("bounded")
        row["suffix"] = row.pop("decoder")
    return result


def main():
    # For score and export the private manifest selects the one pinned campaign.
    out = Path.cwd()
    preparing = sys.argv[1:2] == ["prepare"]
    name = None
    if preparing:
        name = next((n for n, v in SINGLES.items() if v.option in sys.argv[2:]), None)
    elif sys.argv[1:2] in (["score"], ["export"]):
        record = panel.graph.read(out / "manifest.json")
        name = record["campaign"]
        flags = SINGLES[name].flags if name in SINGLES else ()
        require(
            all(
                record.get(flag) is True if flag in flags else flag not in record
                for flag in ("suffix_first", "suffix_gc")
            )
            and ("count_receipts" in record) == ("suffix_gc" in flags)
            and (record["first"] == name) == (name in SINGLES)
            and (record["first"] in SINGLES) == (name in SINGLES)
            and record["suffix_driver"] == panel.digest(__file__)
            and record["suffix_reader"] == panel.digest(zip_suffix.__file__),
            "Wrong suffix panel or archived driver",
        )
    single = SINGLES.get(name)
    require(
        Path(zip_suffix.__file__).resolve()
        == Path(panel.quality.__file__).resolve().with_name("zip_suffix.py")
        and panel.digest(zip_suffix.__file__) == (single.reader if single else READER),
        "Expected the archived suffix reader",
    )
    original = shared.export

    def export(out):
        result = original(out)
        del result["index_smoke_job"], result["index_receiver_384"]
        if single:
            result.update(checkpoints=2)
            result.update(dict.fromkeys(single.flags, True))
        return dict(result, suffix_smoke_job=9034, retained_blocks=16)

    with (
        patch.object(panel.graph, "receipt", receipt),
        patch.multiple(
            shared,
            JOBS=(single.jobs,) if single else JOBS,
            LAST=max(single.jobs) if single else LAST,
            QUEUE=SINGLE_QUEUE if single else QUEUE,
            manifest=manifest,
            summarize=summarize,
            export=export,
        ),
    ):
        if preparing and single:
            parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
            parser.add_argument("root", type=Path)
            parser.add_argument(single.option, required=True, action="store_true")
            root = parser.parse_args(sys.argv[2:]).root
            tools = root / "baseline/src/scripts/openbind/profiling"
            require(
                root == panel.campaign(out, name)
                and Path(panel.quality.__file__).resolve() == tools / "quality.py"
                and Path(shared.zip_index.__file__).resolve() == tools / "zip_index.py",
                "Expected the pinned receiver control",
            )
            os.umask(0o077)
            record = manifest(out, name, name)
            (out / "round-1").mkdir()
            with (out / "manifest.json").open("x") as stream:
                json.dump(record, stream, sort_keys=True, allow_nan=False)
            for slot in SINGLE_QUEUE:
                print(*slot)
            return
        shared.main()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("Suffix panel verification failed")
