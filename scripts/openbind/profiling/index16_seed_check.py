"""Validate numeric 16-rank indexing evidence for the independent training seed.

Pass CONTROL_JOB INDEXED_JOB in logical order. The indexed job ran first.
Use --blocks TIMING.json to check the corresponding timing blocks on stdin.
"""

import argparse
import json
import sys
from pathlib import Path

from scripts.openbind.profiling import index16_pair_check as base
from scripts.openbind.profiling import index16_seed_pair as pair
from scripts.openbind.profiling import paired_blocks
from scripts.openbind.profiling.hopper_checks import expect, require, unique


def schema(jobs):
    require(
        len(jobs) == 2
        and all(type(x) is int for x in jobs)
        and 9891 < jobs[1] < jobs[0] < 10**9
    )
    helpers = pair.evidence()
    reference = base.schema()
    for field in ("reference_job", "same_reference_placement"):
        del reference[field]
    reference.update(
        train_seed=43,
        parent_job=8529,
        audit384_job=8502,
        audit_job=9673,
        schedule_job=9130,
        smoke_job=9695,
        index_smoke_job=9891,
        same_pair_placement=True,
    )
    for i, (name, job) in enumerate(zip(base.ROLES, jobs, strict=True)):
        reference[name].update(
            job=job,
            first_index_calls=helpers * i,
            first_batch_checks=helpers * i // 2,
            first_index_splits=helpers,
            first_index_groups=helpers // 2,
            first_index_completed=1,
            timed_valid_tokens=1623053,
        )
        reference[name]["preclip"]["count"] = 3200
        for k, n in (("warmup", 320), ("timed", 2880)):
            reference[name]["receiver"][k]["deliveries"] = n
    reference["comparison"].update(matched_replay_ranks=16, lr_updates=200)
    return reference


def validate(record, jobs):
    expect(record, schema(jobs))
    return base.measurements(record, jobs)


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
