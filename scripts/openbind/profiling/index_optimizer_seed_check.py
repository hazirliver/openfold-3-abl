"""Validate seed-43 timing or paired blocks in COMPILED_JOB BATCHED_JOB order."""

from scripts.openbind.profiling import index_optimizer_check as first
from scripts.openbind.profiling.hopper_checks import expect, require

ROLES = first.ROLES


def schema(jobs):
    require(
        len(jobs) == 2
        and all(type(n) is int for n in jobs)
        and 10036 < jobs[1] < jobs[0] < 10**9
    )
    record = first.schema((10012, 10013))
    record.update(
        train_seed=43,
        parent_job=9662,
        audit384_job=9634,
        audit_job=9635,
        dispatch_reference=9310,
        reference_job=jobs[0],
        trial_first=True,
    )
    for role, job in zip(ROLES, jobs, strict=True):
        record[role].update(
            job=job,
            first_index_groups=12,
            first_index_completed=1,
            first_index_splits=24,
            first_index_calls=24,
            first_batch_checks=12,
            timed_valid_tokens=820614,
        )
    return record


def validate(record, jobs):
    expect(record, schema(jobs))
    return first.common.validate_metrics(record, jobs, ROLES)


if __name__ == "__main__":
    first.common.read_cli(validate, __doc__)
