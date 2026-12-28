"""Observe trainer-process cyclic collections without changing GC policy.

Install once at train start, call boundary(step, time) with each trainer
boundary's monotonic_ns stamp, then finish() at the final boundary. On early
exit call remove(). No events are written or materialized as dicts while
the observer is attached. Process CPU includes other threads.
"""

import gc
import os
from array import array
from bisect import bisect_left
from time import monotonic_ns, process_time_ns

_CAPACITY = 65_536
_WIDTH = 6
_HEADER = {"rank", "first", "last", "start", "end", "count", "capacity"}
_EVENT = {
    "rank",
    "step",
    "start",
    "end",
    "cpu",
    "generation",
    "collected",
    "uncollectable",
}


def _config(rank, first, last, capacity):
    if (
        any(type(v) is not int for v in (rank, first, last, capacity))
        or rank < 0
        or not 1 <= first <= last
        or not 1 <= capacity <= _CAPACITY
    ):
        raise ValueError("Invalid trainer GC window or capacity")


def install(rank, first=201, last=400, capacity=_CAPACITY):
    """Observe only this process, including its other Python threads."""
    _config(rank, first, last, capacity)
    return _Recorder(rank, first, last, capacity)


class _Recorder:
    def __init__(self, rank, first, last, capacity):
        self.rank, self.first, self.last = rank, first, last
        self._pid = os.getpid()
        self._capacity = capacity
        # Avoid retaining GC-tracked objects per collection (~3 MiB fixed).
        self._data = array("Q", [0]) * (_WIDTH * capacity)
        self._count = 0
        self._pending = self._failed = False
        self._bounds = []
        self._hook = self._record
        self._start = monotonic_ns()
        gc.callbacks.append(self._hook)

    def _record(self, phase, info):
        if os.getpid() != self._pid or self._failed:
            return
        try:
            data = self._data
            i = self._count * _WIDTH
            if phase == "start" and not self._pending and i < len(data):
                self._pending = True
                data[i + 3] = info["generation"]
                data[i + 2] = process_time_ns()
                data[i] = monotonic_ns()
            elif (
                phase == "stop" and self._pending and info["generation"] == data[i + 3]
            ):
                data[i + 1] = monotonic_ns()
                data[i + 2] = process_time_ns() - data[i + 2]
                data[i + 4] = info["collected"]
                data[i + 5] = info["uncollectable"]
                self._count += 1
                self._pending = False
            else:
                self._failed = True
        except Exception:
            # CPython suppresses callback exceptions. Fail closed at finish.
            self._failed = True

    def _active(self):
        if (
            os.getpid() != self._pid
            or self._hook is None
            or not any(cb is self._hook for cb in gc.callbacks)
        ):
            raise ValueError("Missing or inherited trainer GC callback")

    def boundary(self, step, time):
        self._active()
        previous = self._bounds[-1] if self._bounds else self._start
        if (
            type(step) is not int
            or step != self.first + len(self._bounds)
            or step > self.last
            or type(time) is not int
            or not previous < time <= monotonic_ns()
        ):
            raise ValueError("Invalid trainer GC boundary")
        self._bounds.append(time)

    def remove(self):
        """Detach just our callback. Safe to repeat on exception paths."""
        if self._hook is not None:
            for i, callback in enumerate(gc.callbacks):
                if callback is self._hook:
                    del gc.callbacks[i]
                    break
            self._hook = None
            self._data = None

    def finish(self):
        """Detach and return validated, JSON-safe rows through the last boundary."""
        try:
            self._active()
            data = self._data
        finally:
            self.remove()
        if (
            self._failed
            or self._pending
            or len(self._bounds) != self.last - self.first + 1
        ):
            raise ValueError("Incomplete or overflowing trainer GC trace")
        events = []
        for i in range(0, self._count * _WIDTH, _WIDTH):
            start, end, cpu, gen, collected, uncollectable = data[i : i + _WIDTH]
            # A GC after a timestamp but before the boundary callback belongs
            # to the next update. Exclude work after the final timestamp.
            if start > self._bounds[-1]:
                break
            events.append(
                dict(
                    rank=self.rank,
                    step=self.first + bisect_left(self._bounds, start),
                    start=start,
                    end=end,
                    cpu=cpu,
                    generation=gen,
                    collected=collected,
                    uncollectable=uncollectable,
                )
            )
        payload = dict(
            rank=self.rank,
            first=self.first,
            last=self.last,
            start=self._start,
            end=self._bounds[-1],
            boundaries=self._bounds,
            capacity=self._capacity,
            count=len(events),
            events=events,
        )
        validate(payload, self.rank, self.first, self.last)
        return payload


def validate(payload, rank, first=201, last=400):
    """Check coverage, pairing and assignment to updates. Return event rows."""
    if (
        not isinstance(payload, dict)
        or payload.keys() != _HEADER | {"boundaries", "events"}
        or any(type(payload[k]) is not int for k in _HEADER)
    ):
        raise ValueError("Malformed trainer GC header")
    _config(rank, first, last, payload["capacity"])
    bounds, rows = payload["boundaries"], payload["events"]
    if (
        (payload["rank"], payload["first"], payload["last"]) != (rank, first, last)
        or not isinstance(bounds, list)
        or len(bounds) != last - first + 1
        or payload["start"] < 0
        or any(type(t) is not int for t in bounds)
        or bounds[0] <= payload["start"]
        or bounds[-1] != payload["end"]
        or any(a >= b for a, b in zip(bounds, bounds[1:]))
        or not isinstance(rows, list)
        or len(rows) != payload["count"]
        or len(rows) > payload["capacity"]
    ):
        raise ValueError("Invalid trainer GC coverage")
    previous = payload["start"]
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.keys() != _EVENT
            or any(type(v) is not int or v < 0 for v in row.values())
            or row["rank"] != rank
            or row["generation"] > 2
            or not previous <= row["start"] <= row["end"] <= payload["end"]
            or row["step"] != first + bisect_left(bounds, row["start"])
        ):
            raise ValueError("Invalid trainer GC event")
        previous = row["end"]
    return rows
