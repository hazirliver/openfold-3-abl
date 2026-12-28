"""Validate indexed and fused optimizer timing or its twelve paired blocks.

Pass COMPILED_JOB BATCHED_JOB and read timing JSON on stdin. With --blocks
TIMING.json read the corresponding block export on stdin instead.
"""

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_adds_check as common
from scripts.openbind.profiling import index_optimizer_pair as pair
from scripts.openbind.profiling.hopper_checks import expect, require

ROLES = ("compiled", "batched")


def schema(jobs):
    # The receiver, input workload, loss and checkpoint schema match the
    # previous indexed comparison. Here both arms use its fused branch.
    require(
        tuple(jobs) == card.INDEX_OPTIMIZER.jobs
        and card.INDEX_OPTIMIZER.roles == ROLES
        and type(pair.JOB) is int
        and 9968 < pair.JOB < jobs[0]
    )
    record = common.schema(jobs)
    del record["smoke_job"]
    record["optimizer_smoke_job"] = pair.JOB
    fused = record["fused"]["coverage"]
    for i, role in enumerate(ROLES):
        arm = record.pop(common.ROLES[i])
        record[role] = arm | dict(first_clip_calls=i, coverage=fused)
    return record


def validate(record, jobs):
    expect(record, schema(jobs))
    return common.validate_metrics(record, jobs, ROLES)


if __name__ == "__main__":
    common.read_cli(validate, __doc__)
