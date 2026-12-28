"""Time the unchanged truncated-normal initializer in one private rank.

Enter observe(rank) after rank_clock._imports and before installing the outer
model timer. Call result() inside this context after the pilot returns. The
inside time is part of details_ns.model. Only integer totals leave the rank.
"""

from contextlib import contextmanager
from functools import wraps
from threading import get_ident
from time import perf_counter_ns
from unittest.mock import patch

FIELDS = ("calls", "numel", "elapsed_ns")
COUNTS = tuple(prefix + k for prefix in ("", "outside_") for k in FIELDS)


def require(ok):
    if not ok:
        raise ValueError("Invalid initializer clock evidence")


def _check(row, rank):
    require(
        type(rank) is int
        and rank in range(8)
        and type(row) is dict
        and row.keys() == set(COUNTS) | {"rank", "version"}
        and all(type(v) is int for v in row.values())
        and row["version"] == 1
        and row["rank"] == rank
        and 0 < row["calls"] <= row["numel"]
        and row["elapsed_ns"] > 0
    )
    calls, numel, elapsed = (row["outside_" + k] for k in FIELDS)
    require(calls == numel == elapsed == 0 or (0 < calls <= numel and elapsed > 0))
    return row


def validate(row, rank, clock):
    """Check one rank against its full five-update replay clock."""
    from scripts.openbind.profiling import rank_clock

    _check(row, rank)
    rank_clock.validate(clock, rank, stop=10)
    model = clock["details_ns"]["model"]
    require(
        row["elapsed_ns"] <= model
        and row["outside_elapsed_ns"] <= clock["elapsed_ns"] - model
    )
    return row


def verify(rows, clocks):
    """Require the same number and volume of calls on all eight ranks."""
    require(type(rows) is type(clocks) is list and len(rows) == len(clocks) == 8)
    counts = set()
    for rank, row in enumerate(rows):
        validate(row, rank, clocks[rank])
        counts.add(
            (row["calls"], row["numel"], row["outside_calls"], row["outside_numel"])
        )
    require(len(counts) == 1)
    return rows


def _targets():
    from openfold3.core.model.primitives import initialization
    from openfold3.entry_points.experiment_runner import TrainingExperimentRunner

    return TrainingExperimentRunner.lightning_module, initialization


class _Observer:
    def __init__(self, rank):
        self.rank = rank
        self.row = dict.fromkeys(COUNTS, 0)
        self.owner = get_ident()
        self.active = self.valid = True
        self.constructing = self.measuring = self.completed = False

    def result(self):
        require(
            self.active
            and self.valid
            and self.completed
            and not self.constructing
            and not self.measuring
            and get_ident() == self.owner
        )
        return _check(dict(version=1, rank=self.rank, **self.row), self.rank)


@contextmanager
def observe(rank):
    """Wrap only the cached-property miss and its initializer's module binding."""
    require(type(rank) is int and rank in range(8))
    descriptor, module = _targets()
    original = module.trunc_normal_init_
    construct = descriptor.func
    require(not getattr(original, "_rank_clock_init", False))
    observer = _Observer(rank)

    @wraps(construct)
    def model(*args, **kwargs):
        observer.valid &= (
            not observer.constructing
            and not observer.completed
            and get_ident() == observer.owner
        )
        observer.constructing = True
        try:
            result = construct(*args, **kwargs)
            observer.completed = True
            return result
        finally:
            observer.constructing = False

    @wraps(original)
    def measure(*args, **kwargs):
        observer.valid &= not observer.measuring and get_ident() == observer.owner
        prefix = "" if observer.constructing else "outside_"
        size = (args[0] if args else kwargs["weights"]).numel()
        observer.measuring = True
        try:
            start = perf_counter_ns()
            result = original(*args, **kwargs)
            elapsed = perf_counter_ns() - start
        except BaseException:
            observer.valid = False
            raise
        finally:
            observer.measuring = False
        observer.row[prefix + "calls"] += 1
        observer.row[prefix + "numel"] += size
        observer.row[prefix + "elapsed_ns"] += elapsed
        return result

    measure._rank_clock_init = True
    with (
        patch.object(descriptor, "func", model),
        patch.object(module, "trunc_normal_init_", measure),
    ):
        try:
            yield observer
        finally:
            observer.active = False
