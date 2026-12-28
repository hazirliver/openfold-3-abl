"""Check two 384-token reuse endpoints with the unmodified baseline evaluator.

Prepare, score and export from an independent zip-eval sibling using
PYTHONPATH=<campaign>/baseline/src. Input and output always use role
order. A negative delta means the reuse score was lower than the control.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from scripts.openbind.profiling import zip_suffix
from scripts.openbind.summarize import require

if __package__:
    from scripts.openbind.profiling import zip_quality as panel
else:
    import zip_quality as panel

READER = "ab026039ce4d73ef5ae1be43afb78cf42bbb8c6920c9d521277642adb0866639"
OVERLAY = "83deffcd4627e57e7ead4105488f57d745698019439b4049b119386ec71f946d"
PATCH = "8128b92e8b700bf60a9c74f9054f8412f6a2f5e87cf82818724aa75718c57856"
CONTROL = "f0036bbbc4c7fe15d919603d9d59ec73bdac05f5d4a5164e1a5569a36121c5f4"
TRIAL = "16977ecc46079397fa0455499ccd725638c604571d254d989225739b11662884"
QUEUE = [slot for slot in panel.QUEUE if slot[0] == 1]
META = dict(
    crop=384,
    depth=12,
    world_size=8,
    matched_samples=1600,
    cpu_job=9330,
    reuse_smoke_job=9604,
    reuse_receiver_384=True,
    reuse_gc=True,
)
matches = panel.zip_results.matches


def binding(out):
    """Verify role order, sources and the worker's fixed selection on every call."""
    config = out / "config"
    name, control, trial, digest, control_sha, trial_sha = config.read_text().split()
    root = panel.campaign(out, name)
    src = root / "baseline/src"
    tools = src / "scripts/openbind/profiling"
    require(
        config.resolve() == config
        and all(re.fullmatch("[1-9][0-9]{0,9}", s) for s in (control, trial))
        and min(int(control), int(trial)) > META["reuse_smoke_job"]
        and control != trial
        and all(panel.graph.digest(v) for v in (control_sha, trial_sha))
        and not (root / "plan.json").is_symlink()
        and digest == panel.digest(root / "plan.json")
        and Path(zip_suffix.__file__).resolve() == tools / "zip_suffix.py"
        and panel.digest(zip_suffix.__file__) == READER
        and panel.digest(tools / "zip_reuse_pair.py") == OVERLAY
        and Path(panel.quality.__file__).resolve() == tools / "quality.py"
        and panel.digest(panel.quality.__file__) == panel.EVALUATOR
        and panel.digest(src / "docs/research/baseline.py") == panel.CONFIG,
        "Wrong reuse endpoints, reader or evaluator",
    )
    plan = panel.graph.read(root / "plan.json")
    reverse = int(trial) < int(control)
    require(
        plan.get("eager_reuse_384") is True
        and plan.get("suffix_receiver_384") is True
        and (
            plan.get("suffix_first") is True if reverse else "suffix_first" not in plan
        )
        and "suffix_gc_sha256" in plan
        and "suffix_counts_sha256" in plan
        and plan["patch_sha256"] == PATCH
        and plan["manifests"]["baseline/core"] == CONTROL
        and plan["manifests"]["candidate/core"] == TRIAL,
        "Changed reuse training plan",
    )
    return root, dict(
        campaign=name,
        analysis_job=max(int(control), int(trial)),
        pairs=[
            dict(
                baseline=dict(job=int(control), checkpoint=control_sha),
                candidate=dict(job=int(trial), checkpoint=trial_sha),
            )
        ],
        plan=digest,
        config=panel.digest(config),
        driver=panel.digest(__file__),
        runner=panel.digest(panel.__file__),
        reader=panel.digest(panel.zip_results.__file__),
        reuse_reader=READER,
        reuse_overlay=OVERLAY,
        **({"reuse_first": True} if reverse else {}),
    )


def manifest(out):
    root, record = binding(out)
    pair = record["pairs"][0]
    # The staged reader rechecks the source trees, hardware, ordered draws,
    # dispatch, delivery, collection schedule and per-update reuse counts.
    report = zip_suffix.extract(root, pair["baseline"]["job"], pair["candidate"]["job"])
    expected = dict(META, timed_updates=180)
    if "reuse_first" in record:
        expected["reuse_first"] = True
    require(
        report.keys() == expected.keys() | {"baseline", "candidate", "comparison"}
        and matches({k: report[k] for k in expected}, expected),
        "Wrong reuse comparison or job order",
    )
    files, receipts = [], {}
    for side, endpoint in pair.items():
        job = endpoint["job"]
        arm = report[side]
        active = int(side == "candidate")
        required = dict(
            job=job,
            retained_blocks=0,
            first_batch_attention=434,
            first_batch_cueq_attention=376,
            first_batch_cueq_multiply=328,
            first_batch_preparations=active,
            preparations=1600 * active,
        )
        counts = arm["gen2"]
        require(
            matches({k: arm[k] for k in required}, required)
            and counts["total"] >= counts["explicit"] == 128
            and counts["residual"] == 0
            and arm["receiver"]["warmup"]["deliveries"] == 160
            and arm["receiver"]["timed"]["deliveries"] == 1440,
            "Wrong dispatch, delivery or collection coverage",
        )
        run, actual = panel.endpoint(root, 1, side, job)
        checkpoint = run / "checkpoints/last.ckpt"
        require(
            matches(actual, endpoint)
            and run == root / side / f"runs/compare-cueq-384-{job}"
            and not (run / "verified.json").is_symlink(),
            "Changed verified checkpoint",
        )
        with checkpoint.open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest()
                == actual["checkpoint"],
                "Checkpoint bytes changed",
            )
        files.append(checkpoint)
        attempt, _ = panel.graph.receipt_paths(root, side, "clean-1", str(job))
        receipts[side] = [
            panel.digest(attempt / f"rank-{rank}/{name}.json")
            for rank in range(8)
            for name in ("receiver", "resource-check", "gc-counts", "reuse-counts")
        ]
    require(not files[0].samefile(files[1]), "Aliased checkpoints")
    return dict(record, training=report, receipts=receipts)


def prepare(out):
    record = manifest(out)
    (out / "round-1").mkdir()
    with (out / "manifest.json").open("x") as stream:
        json.dump(record, stream, sort_keys=True, allow_nan=False)
    for _, side, seed in QUEUE:
        print(side, seed)


def score(out, side, seed):
    root, expected = binding(out)
    record = panel.graph.read(out / "manifest.json")
    require(
        type(seed) is int
        and (1, side, seed) in QUEUE
        and not (out / "manifest.json").is_symlink()
        and record.keys() == expected.keys() | {"training", "receipts"}
        and matches({k: record[k] for k in expected}, expected)
        and Path(os.environ["STAGE"]) == root.parents[1],
        "Changed selection or scoring request",
    )
    panel.score(out, 1, side, seed)


def export(out):
    record = panel.graph.read(out / "manifest.json")
    require(
        not (out / "manifest.json").is_symlink() and matches(record, manifest(out)),
        "Training or scoring inputs changed",
    )
    for filename in ("checked.json", "scores.json"):
        require(
            set(out.rglob(filename))
            == {panel.folder(out, *slot) / filename for slot in QUEUE},
            "Missing or extra evaluation evidence",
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
            "Invalid evaluation receipt",
        )
        jobs.add(job)
    require(len(jobs) == 1, "Mixed evaluation jobs")
    result = panel.summarize(out / "round-1", 1, record["pairs"][0])
    result["control_job"] = result.pop("bounded_job")
    result["reuse_job"] = result.pop("decoder_job")
    for row in (result["selection"], result["rmsd"], *result["per_seed"]):
        row["control"] = row.pop("bounded")
        row["reuse"] = row.pop("decoder")
    return dict(
        **META,
        quality_job=jobs.pop(),
        train_seed=42,
        checkpoint_step=400,
        checkpoints=2,
        evaluations=len(QUEUE),
        targets=len(panel.quality.PANEL),
        rollouts=5,
        seeds=panel.SEEDS,
        pairs=[result],
        **({"reuse_first": True} if "reuse_first" in record else {}),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare")
    one = commands.add_parser("score")
    one.add_argument("side", choices=tuple(panel.ARMS))
    one.add_argument("seed", type=int, choices=panel.SEEDS)
    commands.add_parser("export")
    args = parser.parse_args()
    os.umask(0o077)
    out = Path.cwd()
    if args.action == "prepare":
        prepare(out)
    elif args.action == "score":
        score(out, args.side, args.seed)
    else:
        print(json.dumps(export(out), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("Reuse panel verification failed")
