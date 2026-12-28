"""Record one aggregate coverage row per update on a dedicated phase probe."""

import json
from contextlib import contextmanager

from scripts.openbind.profiling import compile_chunk as chunks
from scripts.openbind.profiling import tile_coverage


def check(test):
    if not test:
        raise ValueError("Invalid coverage diagnostic")


def validate(payload, rank, heights=None):
    check(
        type(rank) is int
        and 0 <= rank < 8
        and type(payload) is dict
        and payload.keys() == {"rank", "steps"}
        and type(payload["rank"]) is int
        and payload["rank"] == rank
        and type(payload["steps"]) is list
        and len(payload["steps"]) == 44
        and (heights is None or len(heights) == 44)
    )
    result = []
    for i, row in enumerate(payload["steps"]):
        check(
            type(row) is dict
            and row.keys() == {"step", "calls", "coverage"}
            and type(row["step"]) is int
            and row["step"] == 201 + i
            and type(row["calls"]) is int
            and row["calls"] == 32
        )
        data = row["coverage"]
        check(type(data) is dict and "height" in data)
        height = data["height"] if heights is None else heights[i]
        result.append(tile_coverage.validate(data, height))
    return result


def identity(reference):
    # Scalar metadata only. Never extend the lifetime of the reference arrays.
    return id(reference), tuple(
        (id(t), t.data_ptr(), t._version, tuple(t.shape), t.stride())
        for t in reference[1:3]
    )


@contextmanager
def record(rank, directory):
    check(type(rank) is int and 0 <= rank < 8 and chunks._active is None)
    tracker = chunks._Tracker
    call, finish = tracker.call, tracker.finish_step
    key, counts, rows = None, None, []

    def observed(self, expression, x, reference, eps):
        nonlocal key, counts
        check(
            self.rank == rank
            and not self.smoke
            and self is chunks._active
            and 201 + len(rows) == self.next_step <= 244
            and 0 <= self.calls < 32
            and reference[1].device == x.device
        )
        if self.calls == 0:
            check(key is None)
            key = identity(reference)
            before = chunks._rng(x.device)
            counts = tile_coverage.observe(reference)
            check(chunks._rng(x.device) == before)
        check(identity(reference) == key and x.shape[-2] == counts["height"])
        # The original checkpoint may stop early, so check before entering it.
        return call(self, expression, x, reference, eps)

    def checked(self, step):
        nonlocal key, counts
        check(key is not None and self.rank == rank and self.calls == 32)
        row = finish(self, step)
        check(counts["height"] == row["height"])
        rows.append(dict(step=step, calls=row["calls"], coverage=counts))
        key = counts = None
        return row

    tracker.call, tracker.finish_step = observed, checked
    try:
        yield
    finally:
        tracker.call, tracker.finish_step = call, finish
    payload = dict(rank=rank, steps=rows)
    validate(payload, rank)
    check(key is None)
    with (directory / "tile-counts.json").open("x") as stream:
        json.dump(payload, stream, allow_nan=False)
