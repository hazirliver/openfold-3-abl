"""Verify the two 768 receiver comparisons on the same fixed evaluation panel.

From a private sibling run python -B -m scripts.openbind.profiling.stack_receive_quality
using the second campaign's baseline/src on PYTHONPATH, as in quality.sbatch.
All four checkpoints use the same evaluation settings regardless of training
crop or optimizer. Report receiver minus sync within each pair. Evaluation
seeds reuse a single training checkpoint and are not independent trainings.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import receiver_pair
from scripts.openbind.profiling import zip_quality as panel
from scripts.openbind.summarize import require

JOBS = ((9357, 9358), (9389, 9390))
ROLES = {"baseline": "sync", "candidate": "receive"}
QUEUE = [slot for slot in panel.QUEUE if slot[0] in (1, 2)]
LAST = 9390
# Baseline source used for the 9310–9314 evaluation, independent of training changes.
CORE = "4d0522c20049facab515c8c5e4cb4f0be8bf25e0518e4e03cff6a964bd9be98a"


def endpoint(root, i, side, job):
    role = ROLES[side]
    folder = receiver_pair.compare_runs.attempt(root, "candidate", "candidate-" + role)
    run = root / "candidate/runs" / f"compare-turbo-768-{job}"
    checkpoint = run / "checkpoints/last.ckpt"
    receipt = run / "verified.json"
    require(
        JOBS[i - 1][int(role == "receive")] == job
        and (folder / "id").read_text().strip() == str(job)
        and (folder / "verified").is_file()
        and not folder.is_symlink()
        and receiver_pair.compare_runs.run_path(folder) == run == run.resolve()
        and receipt.resolve() == receipt
        and checkpoint.is_file()
        and checkpoint.resolve().parent == checkpoint.parent,
        "Expected the verified candidate checkpoint",
    )
    return run, dict(job=job, checkpoint=panel.graph.read(receipt)["sha256"])


def manifest(out, first, second):
    require(first != second, "Expected two distinct receiver campaigns")
    pairs, reports, plans = [], [], []
    for i, (name, jobs) in enumerate(zip((first, second), JOBS, strict=True)):
        root = panel.campaign(out, name)
        plan = panel.graph.read(root / "plan.json")
        report = receiver_pair.extract(root, *jobs)
        src = root / "baseline/src"
        require(
            plan["case"] == "receiver-pair"
            and plan.get("receiver_loop", False) is bool(i)
            and report.get("receiver_loop", False) is bool(i)
            and plan["manifests"]["baseline/core"] == CORE
            and (report["crop"], report["depth"], report["world_size"]) == (768, 8, 8)
            and report["reference_job"] == 9310
            and report["comparison"]["matched_samples"] == 1600
            and report["comparison"]["matched_rank_heights"] == 1600
            and report["comparison"]["compiled_calls_per_run"] == 51200
            and panel.digest(src / "scripts/openbind/profiling/quality.py")
            == panel.EVALUATOR
            and panel.digest(src / "docs/research/baseline.py") == panel.CONFIG,
            "Wrong receiver campaign or evaluator",
        )
        pair = {}
        for side, job in zip(ROLES, jobs, strict=True):
            require(report[ROLES[side]]["job"] == job, "Wrong receiver role")
            run, pair[side] = endpoint(root, i + 1, side, job)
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
        comparison=panel.digest(receiver_pair.__file__),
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
        and record["comparison"] == panel.digest(receiver_pair.__file__)
        and record["reader"] == panel.digest(panel.zip_results.__file__)
        and record["analysis_job"] == LAST
        and Path(os.environ["STAGE"]) == out.parents[1],
        "Wrong receiver panel request",
    )
    name = record["first"] if i == 1 else record["campaign"]
    root = panel.campaign(out, name)
    require(
        panel.digest(root / "plan.json") == record["plans"][i - 1]
        and tuple(record["pairs"][i - 1][s]["job"] for s in ROLES) == JOBS[i - 1],
        "Changed receiver plan or jobs",
    )

    # The shared scorer resolves both campaigns from the manifest's second
    # root. Redirect only its endpoint lookup to the correct candidate run.
    def lookup(_, index, arm, job):
        require((index, arm) == (i, side), "Wrong panel slot")
        return endpoint(root, index, arm, job)

    with patch.object(panel, "endpoint", lookup):
        panel.score(out, i, side, seed)


def summarize(out, i, pair):
    result = panel.summarize(out / f"round-{i}", i, pair)
    result["receiver_loop"] = i == 2
    result["sync_job"] = result.pop("bounded_job")
    result["receive_job"] = result.pop("decoder_job")
    for row in (result["selection"], result["rmsd"], *result["per_seed"]):
        row["sync"] = row.pop("bounded")
        row["receive"] = row.pop("decoder")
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
            "Unverified receiver panel",
        )
        jobs.add(job)
    require(len(jobs) == 1, "Mixed quality jobs")
    return dict(
        crop=768,
        depth=8,
        world_size=8,
        reference_job=9310,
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
    one.add_argument("side", choices=tuple(ROLES))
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
    src = panel.campaign(out, name) / "baseline/src"
    require(
        Path(panel.quality.__file__).resolve()
        == src / "scripts/openbind/profiling/quality.py"
        and Path(receiver_pair.__file__).resolve()
        == Path(__file__).with_name("receiver_pair.py").resolve()
        and panel.digest(src.parent / "preflight/core") == CORE,
        "Expected the reference evaluator and isolated reader",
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
        sys.exit("Receiver panel verification failed")
