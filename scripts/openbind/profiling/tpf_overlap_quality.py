"""Stage the concurrent dual checkpoint panel from EMPTY_DIR CAMPAIGN TIMING.json.

In EMPTY_DIR use bash scripts/openbind/profiling/tpf_overlap_quality.sh
dry|check|submit CAMPAIGN WORKER or read CAMPAIGN zip-eval-XXXXXXXX JOB.
Pipe that export to this module with --validate JOB TIMING.json.
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import fmean
from types import FunctionType, SimpleNamespace

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import tpf_dual_quality as dual
from scripts.openbind.profiling import tpf_overlap_pair as pair
from scripts.openbind.profiling.hopper_checks import expect, finite, require, unique
from scripts.openbind.profiling.stack_seed_stage import replace_once

TOOLS, NEW = dual.TOOLS, "tpf_overlap_quality"
SCRIPT = TOOLS / (NEW + ".sh")
TEMPLATE = "aaa47d0dcbf201dde030e047c3fee0ace623b40ec9a8d45f479651ce25d78a0f"
CLOCKS = (
    "startup.json",
    "concurrent-build.json",
    *(f"rank-{i}/startup.json" for i in range(8)),
)


def qualification(report):
    require(
        type(report) is dict
        and all(type(report.get(k)) is dict and "job" in report[k] for k in pair.ROLES)
    )
    jobs = tuple(report[k]["job"] for k in pair.ROLES)
    pair.validate(report, jobs)
    return jobs


def validate(result, report, job):
    original, tiles = qualification(report)
    require(type(job) is int and job > original > tiles)
    if (original, tiles) == (10058, 10057):
        from scripts.openbind.profiling.tpf_dual_power import digest

        require(
            job == 10059
            and digest(result)
            == "94ad458af6fd1fcf1406dd8174a638298394852915d5799cd0e8defb88bbfd4e"
        )
    seeds = list(range(5))
    score = dict(original=finite, tiles=finite, delta=finite)
    expect(
        result,
        dict(
            crop=768,
            depth=8,
            world_size=8,
            reference_job=9310,
            smoke_job=9799,
            train_seed=42,
            quality_job=job,
            checkpoint_step=400,
            background_delivery=True,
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
    for k in score:
        pair.metrics.card.close(
            row["selection"][k], fmean(s[k] for s in row["per_seed"])
        )
    return result


def _driver(source, pins):
    # The pinned pair.extract validates gate order, CPU masks and both builds.
    # Bind the exact clock bytes to each score as well as the final readback.
    return replace_once(
        dual.driver(source, pins),
        'timer=panel.digest(attempt / "joint-seconds.json") if slot else None,',
        f"startup=[panel.digest(attempt / k) for k in {CLOCKS!r}] if slot else None,",
    )


def _launcher(source, pins, stamp):
    text = dual.launcher(source, pins, stamp)
    text = replace_once(
        text,
        'pin(attempt/"joint-seconds.json")',
        f"for filename in {CLOCKS!r}: pin(attempt/filename)",
    )
    return replace_once(text, "== 55 ]]", f"== {54 + len(CLOCKS)} ]]")


def _prior():
    pair.previous.prior()
    pair.audit.prior()


def stage(root, campaign, report, trial=None):
    """Reuse the pinned panel in private globals. A test double disables SSH."""
    require(rerun.sha(audit._file(Path(dual.__file__))) == TEMPLATE)
    qualification(report)
    timing = SimpleNamespace(
        SMOKE=pair.previous.SMOKE,
        UPSTREAM=pair.previous.UPSTREAM,
        TIMING=pair.previous.TIMING,
        prefix=pair.previous.prefix,
        PLAN=pair.PLAN,
        HELPERS=pair.HELPERS,
        scratch=pair,
        prior=_prior,
        snapshot=pair.snapshot,
        validate=pair.validate,
    )
    # Preserve the original scheduler, helper pins and both checkpoint hashes.
    env = dict(vars(dual), timing=timing, NEW=NEW, driver=_driver, launcher=_launcher)
    env["snapshot"] = FunctionType(dual.snapshot.__code__, env)
    build = FunctionType(dual.stage.__code__, env)
    return build(root, campaign, report, trial)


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
        print(stage(args.directory, args.campaign, report))


if __name__ == "__main__":
    main()
