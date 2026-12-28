"""Verify board timing and power for the batched-first seed-43 optimizer pair.

After timing and blocks are saved, pipe --emit to PYTHONPATH=candidate/src
python3 -BS - in repeat-H11LoxFL. Verify two independent exports using
--candidate-digest before binding MATRIX. Run --check and --report on stdin.
"""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import index_optimizer_power as first
from scripts.openbind.profiling import index_optimizer_seed_check as timing
from scripts.openbind.profiling import index_optimizer_seed_launch as launch
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import tpf_dual_power as boards
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.stack_seed_stage import replace_once

SPEC = first.card.SEED_INDEX_OPTIMIZER
CAMPAIGN = "repeat-H11LoxFL"
JOBS = SPEC.jobs
ROLES = SPEC.roles
STEM = SPEC.timing.removesuffix("-pair")
LAUNCHER = "93a662f7ccf31a49c84885062560151bcc3ab79161529a238e13c2adeac220cd"
READER = "be41515541425590d383e06587da8fc36a2289a5ecaf5abcac26d298ea27a585"
HELPERS = "32e10dc9b3d8c874c5beb57fffec7f15c8e60e845f4cbbfbfce0c75f49cb6672"
MATRIX = "e55dcf6d4433eab1bb18e504f080ad83204eb8b80741846cdb22e5ab5144a99e"


def validate(record, jobs):
    require(tuple(jobs) == JOBS and timing.ROLES == ROLES == first.ROLES)
    return timing.validate(record, JOBS)


@contextmanager
def adapter():
    """Use the same sampling windows, joins and checks with the 9662 schedule."""
    require(
        len(boards.DRAWS43) == 200
        and list(map(int, audit.SCHEDULE[200:])) == boards.DRAWS43
    )
    trial = SimpleNamespace(
        PLAN=launch.PLAN,
        READER=first.trial.READER,
        REPORT=READER,
        HELPERS=HELPERS,
        index=SimpleNamespace(live=SimpleNamespace(LAUNCH=LAUNCHER)),
        evidence=first.trial.evidence,
    )
    with (
        patch.multiple(
            first,
            CAMPAIGN=CAMPAIGN,
            JOBS=JOBS,
            STEM=STEM,
            MATRIX=MATRIX,
            timing=SimpleNamespace(validate=validate),
            trial=trial,
        ),
        patch.object(boards, "DRAWS", boards.DRAWS43),
    ):
        yield


def emit():
    with adapter():
        return first.emit()


def check(data, *, candidate=False):
    with adapter():
        return first.check(data, candidate=candidate)


def by_draw(data, recycles=None):
    with adapter():
        return first.by_draw(data, recycles)


def report(data):
    with adapter():
        text = first.report(data)
        group = first.by_draw(data)
    a, b = (group[k] for k in ROLES)
    return replace_once(
        text,
        "ran in that order on the same eight H100s with seed 42 and "
        "depth-eight delivery.",
        "compares the same eight H100s with seed 43 and depth-eight delivery. "
        "Batched ran first. The 200 updates matched 1,600 rank draws. Power "
        "and timing cover the final 180 updates. Batching changed GPU activity "
        f"by {b['active'] - a['active']:+.2f} percentage points and mean power "
        f"by {b['watts'] - a['watts']:+.1f} W/GPU. Positive time savings favor "
        "batching.",
    )


def main():
    first.run_cli(__doc__, emit, check, report, compact=True)


if __name__ == "__main__":
    main()
