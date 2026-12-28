"""Recheck the two decoder panels or the bounded 9515/9516 delivery pair.

Run in a private sibling directory with zip16_compare.py, zip_quality.py and
zip_results.py. Use the archived candidate source on PYTHONPATH. Only the
aggregate export can leave the stage. The two endpoints share a train seed.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from scripts.openbind.summarize import require

if __package__:
    from scripts.openbind.profiling import zip16_compare
    from scripts.openbind.profiling import zip_quality as panel
else:
    import zip16_compare
    import zip_quality as panel


# Always (control, treatment), irrespective of submission order.
JOBS = (9392, 9393)
DECODER_FIRST = (9469, 9468)
BOUNDED = (9515, 9516)
DELIVERY = "repeat-Vu3eMDlY"
RECEIVER = "d5c424ddb45e25c78f079cfc100de7e1ce3fc42f5996f6e722595a4008180888"
COMPARISON = "2584437815d81a64b3bbbb5c97ec0664732695c1f6e6823fc929225f6c67710f"
QUEUE = [slot for slot in panel.QUEUE if slot[0] == 1]


def endpoints(root, *, bounded=False):
    plan = panel.graph.read(root / "plan.json")
    require(type(bounded) is bool, "Expected explicit delivery selection")
    if bounded:
        tools = root / "candidate/src/scripts/openbind/profiling"
        require(
            root.name == DELIVERY
            and plan.get("zip16_bounded") is plan.get("zip16_receive") is True
            and "decoder_first" not in plan
            and panel.digest(tools / "zip16_receive.py") == RECEIVER
            and panel.digest(tools / "zip16_compare.py")
            == panel.digest(zip16_compare.__file__)
            == COMPARISON,
            "Wrong bounded delivery campaign or reader",
        )
        return BOUNDED
    require(
        root.name != DELIVERY
        and "zip16_bounded" not in plan
        and "zip16_receive" not in plan,
        "Unexpected delivery campaign",
    )
    if "decoder_first" not in plan:
        return JOBS
    require(plan["decoder_first"] is True, "Unexpected order marker")
    return DECODER_FIRST


def manifest(out, name, *, bounded=False):
    root = panel.campaign(out, name)
    jobs = endpoints(root, bounded=bounded)
    src = root / "candidate/src"
    if bounded:
        # The receiver requires the archived 16-rank queue implementation.
        from scripts.openbind.profiling import zip16_receive

        require(
            Path(zip16_receive.__file__).resolve()
            == src / "scripts/openbind/profiling/zip16_receive.py",
            "Expected archived delivery reader",
        )
        report = zip16_receive.extract(root, *jobs)
        require(
            report["zip16_bounded"] is True
            and report["reference_job"] == JOBS[0]
            and tuple(report["reference_jobs"]) == JOBS,
            "Unexpected delivery reference",
        )
        # The timing reader returns a tuple. Keep JSON rechecks type-exact.
        report["reference_jobs"] = list(JOBS)
        roles = ("sync", "receive")
    else:
        report = zip16_compare.extract(root, *jobs)
        roles = panel.ARMS
    require(
        (report["crop"], report["depth"], report["world_size"]) == (384, 12, 16)
        and report["matched_samples"] == 3200
        and report["cpu_job"] == 9372
        and report.get("decoder_first", False) is (jobs == DECODER_FIRST)
        and tuple(report[side]["job"] for side in roles) == jobs
        and panel.digest(src / "scripts/openbind/profiling/quality.py")
        == panel.EVALUATOR
        and panel.digest(src / "docs/research/baseline.py") == panel.CONFIG,
        "Unexpected two-host ZIP comparison or evaluator",
    )
    pair = {
        side: panel.endpoint(root, 1, side, job)[1]
        for side, job in zip(panel.ARMS, jobs, strict=True)
    }
    return dict(
        campaign=name,
        pairs=[pair],
        # The shared scorer uses this private field only as a job-ID floor.
        # This comparison has no separate analysis job.
        analysis_job=max(jobs),
        plan=panel.digest(root / "plan.json"),
        training=report,
        runner=panel.digest(panel.__file__),
        reader=panel.digest(panel.zip_results.__file__),
        comparison=panel.digest(zip16_compare.__file__),
        driver=panel.digest(__file__),
        **({"receiver": RECEIVER} if bounded else {}),
    )


def prepare(out, root, *, bounded=False):
    require(
        panel.campaign(out, root.name) == root.resolve(), "Expected sibling campaign"
    )
    record = manifest(out, root.name, bounded=bounded)
    (out / "round-1").mkdir()
    with (out / "manifest.json").open("x") as stream:
        json.dump(record, stream, sort_keys=True, allow_nan=False)
    return QUEUE


def score(out, side, seed, *, bounded=False):
    record = panel.graph.read(out / "manifest.json")
    root = panel.campaign(out, record["campaign"])
    jobs = endpoints(root, bounded=bounded)
    require(
        type(seed) is int
        and (1, side, seed) in QUEUE
        and tuple(record["pairs"][0][s]["job"] for s in panel.ARMS) == jobs
        and record["analysis_job"] == max(jobs)
        and record["plan"] == panel.digest(root / "plan.json")
        and record["driver"] == panel.digest(__file__)
        and record["comparison"] == panel.digest(zip16_compare.__file__)
        and record["reader"] == panel.digest(panel.zip_results.__file__)
        and record.get("receiver") == (RECEIVER if bounded else None)
        and Path(os.environ["STAGE"]) == root.parents[1],
        "Wrong evaluation request",
    )
    # The original evaluator verifies checkpoint bytes before loading the EMA.
    panel.score(out, 1, side, seed)


def export(out, *, bounded=False):
    record = panel.graph.read(out / "manifest.json")
    matches = panel.zip_results.matches
    require(
        not (out / "manifest.json").is_symlink()
        and matches(record, manifest(out, record["campaign"], bounded=bounded)),
        "Changed campaign or runner",
    )
    for file in ("scores.json", "checked.json"):
        require(
            set(out.rglob(file)) == {panel.folder(out, *slot) / file for slot in QUEUE},
            "Missing or extra evidence",
        )
    jobs = set()
    for slot in QUEUE:
        path = panel.folder(out, *slot) / "checked.json"
        row = panel.graph.read(path)
        job = row.pop("quality_job")
        require(
            not path.is_symlink()
            and type(job) is int
            and job > record["analysis_job"]
            and matches(row, panel.check(out, record, *slot)),
            "Unverified evaluation",
        )
        jobs.add(job)
    require(len(jobs) == 1, "Mixed evaluation jobs")
    pair = panel.summarize(out / "round-1", 1, record["pairs"][0])
    if bounded:
        pair["sync_job"] = pair.pop("bounded_job")
        pair["receive_job"] = pair.pop("decoder_job")
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            row["sync"] = row.pop("bounded")
            row["receive"] = row.pop("decoder")
    return dict(
        crop=384,
        depth=12,
        world_size=16,
        cpu_job=9372,
        quality_job=jobs.pop(),
        train_seed=42,
        checkpoint_step=400,
        checkpoints=2,
        evaluations=len(QUEUE),
        targets=len(panel.quality.PANEL),
        rollouts=5,
        seeds=panel.SEEDS,
        pairs=[pair],
        **({"zip16_bounded": True, "reference_job": JOBS[0]} if bounded else {}),
        **({"decoder_first": True} if record["training"].get("decoder_first") else {}),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("root", type=Path)
    one = commands.add_parser("score")
    one.add_argument("side", choices=tuple(panel.ARMS))
    one.add_argument("seed", type=int, choices=panel.SEEDS)
    emit = commands.add_parser("export")
    for command in (prep, one, emit):
        command.allow_abbrev = False
        command.add_argument("--zip16-bounded", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    out = Path.cwd()
    name = (
        args.root.name
        if args.action == "prepare"
        else panel.graph.read(out / "manifest.json")["campaign"]
    )
    src = panel.campaign(out, name) / "candidate/src"
    require(
        Path(panel.quality.__file__).resolve()
        == src / "scripts/openbind/profiling/quality.py",
        "Expected archived evaluator",
    )
    if args.action == "prepare":
        for _, side, seed in prepare(out, args.root, bounded=args.zip16_bounded):
            print(side, seed)
    elif args.action == "score":
        score(out, args.side, args.seed, bounded=args.zip16_bounded)
    else:
        result = export(out, bounded=args.zip16_bounded)
        print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("Two-host ZIP panel verification failed")
