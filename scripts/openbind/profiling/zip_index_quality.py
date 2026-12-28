"""Evaluate four ordered-index checkpoints with the fixed ZIP panel.

Both comparisons use the wide decoder and background delivery. Evaluate all
four endpoints on the second archived baseline, without the index patch.
Deltas are always index minus control. Seeds repeat the evaluation of a
single checkpoint and do not represent independent training runs.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import zip_index
from scripts.openbind.summarize import require

if __package__:
    from scripts.openbind.profiling import zip_quality as panel
else:
    import zip_quality as panel


# Rows are in role order, regardless of submission order.
JOBS = ((9437, 9438), (9465, 9464))
SIDES = ("baseline", "candidate")
QUEUE = [slot for slot in panel.QUEUE if slot[0] in (1, 2)]
LAST = 9465
# The same unmodified index implementation for all four evaluations.
CONTROL = "f0036bbbc4c7fe15d919603d9d59ec73bdac05f5d4a5164e1a5569a36121c5f4"
INDEX = "c2dc569b04e7bf5f69698f011e3ab2c720f97fe6001f8e189f565c6cbe2cb423"


def manifest(out, first, second):
    require(first != second, "Expected two distinct indexing campaigns")
    pairs, reports, plans = [], [], []
    for i, (name, jobs) in enumerate(zip((first, second), JOBS, strict=True)):
        root = panel.campaign(out, name)
        plan = panel.graph.read(root / "plan.json")
        report = zip_index.extract(root, *jobs)
        src = root / "baseline/src"
        require(
            plan.get("index_first", False) is bool(i)
            and report.get("index_first", False) is bool(i)
            and report["index_receiver_384"] is True
            and report["index_smoke_job"] == 9157
            and plan["manifests"]["baseline/core"] == CONTROL
            and plan["manifests"]["candidate/core"] == INDEX
            and (report["crop"], report["depth"], report["world_size"]) == (384, 12, 8)
            and report["matched_samples"] == 1600
            and report["cpu_job"] == 9330
            and panel.digest(src / "scripts/openbind/profiling/quality.py")
            == panel.EVALUATOR
            and panel.digest(src / "docs/research/baseline.py") == panel.CONFIG,
            "Wrong indexing campaign or evaluator",
        )
        pair = {}
        for side, job in zip(SIDES, jobs, strict=True):
            arm = report[side]
            require(
                arm["job"] == job
                and arm["first_batch_group_calls"] == (8 if side == "candidate" else 0)
                and arm["receiver"]["timed"]["deliveries"] == 1440,
                "Wrong index role or incomplete receiver",
            )
            run, pair[side] = panel.endpoint(root, 1, side, job)
            with (run / "checkpoints/last.ckpt").open("rb") as stream:
                require(
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    == pair[side]["checkpoint"],
                    "Changed endpoint",
                )
        pairs.append(pair)
        reports.append(report)
        plans.append(panel.digest(root / "plan.json"))
    return dict(
        first=first,
        campaign=second,
        pairs=pairs,
        # Only the job-number floor is used by the shared scorer.
        analysis_job=LAST,
        plans=plans,
        training=reports,
        runner=panel.digest(panel.__file__),
        reader=panel.digest(panel.zip_results.__file__),
        comparison=panel.digest(zip_index.__file__),
        driver=panel.digest(__file__),
    )


def prepare(out, first, second):
    for root in (first, second):
        require(panel.campaign(out, root.name) == root, "Expected a sibling campaign")
    record = manifest(out, first.name, second.name)
    for i in (1, 2):
        (out / f"round-{i}").mkdir()
    with (out / "manifest.json").open("x") as stream:
        json.dump(record, stream, sort_keys=True, allow_nan=False)
    return QUEUE


def score(out, i, side, seed):
    record = panel.graph.read(out / "manifest.json")
    require(
        type(i) is type(seed) is int
        and (i, side, seed) in QUEUE
        and record["driver"] == panel.digest(__file__)
        and record["comparison"] == panel.digest(zip_index.__file__)
        and record["reader"] == panel.digest(panel.zip_results.__file__)
        and record["analysis_job"] == LAST
        and Path(os.environ["STAGE"]) == out.parents[1],
        "Wrong index panel request",
    )
    name = record["first"] if i == 1 else record["campaign"]
    root = panel.campaign(out, name)
    require(
        panel.digest(root / "plan.json") == record["plans"][i - 1]
        and tuple(record["pairs"][i - 1][s]["job"] for s in SIDES) == JOBS[i - 1],
        "Changed index plan or jobs",
    )
    # Both campaigns use clean-1. Redirect only the lookup, preserving all
    # checks in the five-seed scorer and the original evaluator.
    original = panel.endpoint

    def lookup(_, index, arm, job):
        require(
            (index, arm, job) == (i, side, JOBS[i - 1][SIDES.index(side)]),
            "Unexpected endpoint",
        )
        return original(root, 1, side, job)

    with patch.object(panel, "endpoint", lookup):
        panel.score(out, i, side, seed)


def summarize(out, i, pair):
    result = panel.summarize(out / f"round-{i}", i, pair)
    result["index_first"] = i == 2
    result["control_job"] = result.pop("bounded_job")
    result["index_job"] = result.pop("decoder_job")
    for row in (result["selection"], result["rmsd"], *result["per_seed"]):
        row["control"] = row.pop("bounded")
        row["index"] = row.pop("decoder")
    return result


def export(out):
    record = panel.graph.read(out / "manifest.json")
    matches = panel.zip_results.matches
    require(
        not (out / "manifest.json").is_symlink()
        and matches(record, manifest(out, record["first"], record["campaign"])),
        "Changed campaign or runner",
    )
    for file in ("scores.json", "checked.json"):
        require(
            set(out.rglob(file)) == {panel.folder(out, *slot) / file for slot in QUEUE},
            "Missing or extra scores",
        )
    jobs = set()
    for slot in QUEUE:
        path = panel.folder(out, *slot) / "checked.json"
        row = panel.graph.read(path)
        job = row.pop("quality_job")
        require(
            not path.is_symlink()
            and type(job) is int
            and job > LAST
            and matches(row, panel.check(out, record, *slot)),
            "Unverified index panel",
        )
        jobs.add(job)
    require(len(jobs) == 1, "Mixed quality jobs")
    return dict(
        crop=384,
        depth=12,
        world_size=8,
        cpu_job=9330,
        index_smoke_job=9157,
        index_receiver_384=True,
        quality_job=jobs.pop(),
        train_seed=42,
        checkpoint_step=400,
        checkpoints=4,
        evaluations=len(QUEUE),
        targets=len(panel.quality.PANEL),
        rollouts=5,
        seeds=panel.SEEDS,
        pairs=[summarize(out, i, p) for i, p in enumerate(record["pairs"], 1)],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("first", type=Path)
    prep.add_argument("second", type=Path)
    one = commands.add_parser("score")
    one.add_argument("round", type=int, choices=(1, 2))
    one.add_argument("side", choices=SIDES)
    one.add_argument("seed", type=int, choices=panel.SEEDS)
    commands.add_parser("export")
    args = parser.parse_args()
    os.umask(0o077)
    out = Path.cwd()
    name = (
        args.second.name
        if args.action == "prepare"
        else panel.graph.read(out / "manifest.json")["campaign"]
    )
    tools = panel.campaign(out, name) / "baseline/src/scripts/openbind/profiling"
    require(
        Path(panel.quality.__file__).resolve() == tools / "quality.py"
        and Path(zip_index.__file__).resolve() == tools / "zip_index.py",
        "Expected the second archived baseline",
    )
    if args.action == "prepare":
        for slot in prepare(out, args.first, args.second):
            print(*slot)
    elif args.action == "score":
        score(out, args.round, args.side, args.seed)
    else:
        print(json.dumps(export(out), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("Index panel verification failed")
