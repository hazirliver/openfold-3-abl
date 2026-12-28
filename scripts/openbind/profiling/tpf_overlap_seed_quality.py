"""Stage the concurrent seed-43 checkpoint panel with EMPTY_DIR CAMPAIGN TIMING.json.

The generated scripts/openbind/profiling/tpf_overlap_seed_quality.sh supports
dry|check|submit CAMPAIGN WORKER or read CAMPAIGN zip-eval-XXXXXXXX JOB.
Pipe the readback to this module with --validate JOB TIMING.json.
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import fmean
from types import FunctionType

from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import tpf_dual_seed_quality as dual
from scripts.openbind.profiling import tpf_overlap_seed_stage as training
from scripts.openbind.profiling.hopper_checks import expect, finite, require, unique
from scripts.openbind.profiling.hopper_scorecard import close
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.profiling.tpf_overlap_quality import CLOCKS

TOOLS, NEW = dual.TOOLS, "tpf_overlap_seed_quality"
SCRIPT = TOOLS / (NEW + ".sh")
TEMPLATE = "9636bdf32f0bcd6e00a9da0df769420019aa8cb1fd10241c9367d9b00031d92a"


def qualification(report):
    jobs = dual.qualification(report)
    require(10059 < jobs[0] < jobs[1])
    return jobs


def validate(result, report, job):
    original, tiles = qualification(report)
    require(type(job) is int and tiles < job < 10**9)
    seeds = list(range(5))
    score = dict(original=finite, tiles=finite, delta=finite)
    expect(
        result,
        dict(
            crop=768,
            depth=8,
            world_size=8,
            train_seed=43,
            parent_job=training.PARENT,
            audit384_job=9634,
            audit_job=9635,
            reference_job=original,
            dispatch_reference=9310,
            smoke_job=9799,
            background_delivery=True,
            quality_job=job,
            checkpoint_step=400,
            checkpoints=2,
            evaluations=10,
            targets=4,
            rollouts=5,
            seeds=seeds,
            pairs=[
                dict(
                    round=1,
                    original_job=original,
                    tiles_job=tiles,
                    selection=score,
                    rmsd=score,
                    per_seed=[dict(seed=i, **score) for i in seeds],
                )
            ],
        ),
    )
    (row,) = result["pairs"]
    for point in (row["selection"], row["rmsd"], *row["per_seed"]):
        a, b = point["original"], point["tiles"]
        require(
            min(a, b) >= 0
            and (point is row["rmsd"] or max(a, b) <= 1)
            and point["delta"] == b - a
        )
    for key in score:
        close(row["selection"][key], fmean(s[key] for s in row["per_seed"]))
    return result


def _adapt(text):
    for old, new in (
        (dual.NEW, NEW),
        (dual.training.PLAN, training.PLAN),
        (dual.training.SNAPSHOT, training.SNAPSHOT),
        (f"== {dual.training.PARENT} <", f"== {training.PARENT} <"),
        ("9835 < original", "10059 < original"),
        ("9835 < jobs[0]", "10059 < jobs[0]"),
    ):
        text = text.replace(old, new)
    return text


def _driver(text):
    source = replace_once(
        _adapt(dual.driver(text)),
        'timer=panel.digest(attempt / "joint-seconds.json") if trial else None,',
        f"startup=[panel.digest(attempt / k) for k in {CLOCKS!r}] if trial else None,",
    )
    compile(source, NEW + ".py", "exec")
    return source


def _launcher(text, campaign, jobs, stamp):
    source = replace_once(
        _adapt(dual.launcher(text, campaign, jobs, stamp)),
        'pin(attempt/"joint-seconds.json")',
        f"for filename in {CLOCKS!r}: pin(attempt/filename)",
    )
    return replace_once(source, "== 69 ]]", "== 78 ]]")


def build(root, campaign, report):
    # Keep the audited seed-43 panel, including its two checkpoint byte checks.
    # Only the private trial's startup receipts change after pair.extract.
    require(audit._digest(Path(dual.__file__)) == TEMPLATE and len(CLOCKS) == 10)
    env = dict(
        vars(dual),
        NEW=NEW,
        qualification=qualification,
        adapt=lambda text: _adapt(dual.adapt(text)),
        driver=_driver,
        launcher=_launcher,
    )
    return FunctionType(dual.build.__code__, env)(root, campaign, report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--validate", type=int, metavar="JOB")
    cli.add_argument("directory", nargs="?", type=Path)
    cli.add_argument("campaign", nargs="?")
    cli.add_argument("timing", type=Path)
    args = cli.parse_args()
    report = audit._load(args.timing.absolute())
    if args.validate is not None:
        if args.directory or args.campaign:
            cli.error("Use --validate JOB TIMING.json")
        result = json.load(sys.stdin, object_pairs_hook=unique)
        print(
            json.dumps(
                validate(result, report, args.validate), indent=2, allow_nan=False
            )
        )
    else:
        if not args.directory or not args.campaign:
            cli.error("Expected EMPTY_DIR CAMPAIGN TIMING.json")
        print(build(args.directory, args.campaign, report))


if __name__ == "__main__":
    main()
