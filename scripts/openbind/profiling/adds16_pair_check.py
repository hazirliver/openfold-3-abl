"""Validate numeric 16-rank evidence for the ordered additions comparison.

Pass ORIGINAL_JOB FUSED_JOB in logical order. The fused job ran first.
Use --blocks TIMING.json to check the corresponding timing blocks on stdin.
"""

import argparse
import json
import sys
from pathlib import Path

from scripts.openbind.profiling import index16_pair_check as base
from scripts.openbind.profiling import paired_blocks
from scripts.openbind.profiling.hopper_checks import expect, require, unique

ROLES = ("original", "fused")


def schema(jobs):
    require(
        len(jobs) == 2
        and all(type(x) is int for x in jobs)
        and 9953 < jobs[1] < jobs[0] < 10**9
    )
    # The 9888/9889 control has the same compiler, delivery and 9007 schedule.
    reference = base.schema()
    del reference["index_smoke_job"]
    reference.update(additions_smoke_job=9953, trial_first=True)
    for old, name, job in zip(base.ROLES, ROLES, jobs, strict=True):
        arm = reference.pop(old)
        del arm["first_index_calls"]
        arm["job"] = job
        arm["coverage"] = dict(
            ranks=16,
            updates=200,
            rank_updates=3200,
            forward=76800,
            recompute=76800,
            original=0,
            strided=0,
            contiguous=0,
            fused=0,
        )
        arm["coverage"][name] = 153600
        arm["preclip"]["count"] = 3200
        for k, n in (("warmup", 320), ("timed", 2880)):
            arm["receiver"][k]["deliveries"] = n
        reference[name] = arm
    reference["comparison"].update(matched_replay_ranks=16, lr_updates=200)
    return reference


def validate(record, jobs):
    expect(record, schema(jobs))
    base.measurements(record, jobs, roles=ROLES)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs=2, type=int, metavar="JOB")
    parser.add_argument("--blocks", type=Path, metavar="TIMING")
    args = parser.parse_args()
    row = json.load(sys.stdin, object_pairs_hook=unique)
    if args.blocks:
        paired_blocks.verify(row, validate(base.card.read(args.blocks), args.jobs))
    else:
        validate(row, args.jobs)
    print(json.dumps(row, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
