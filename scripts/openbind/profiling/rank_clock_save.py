"""Passive detail for one rank-zero Lightning local checkpoint publication.

Install inside _Clock.checkpoint after both opener hooks, only for the save.

    self.save_probe = scope.enter_context(rank_clock_save.observe(self, opener))

After the fit, validate(clock.save_probe.receipt, clock.receipt). Offsets are
relative to the end of dump. Write and commit brackets enclose the existing
timers, whose exact inner durations are copied for cross-checking. The two
metadata lookups have their own bracket before commit. Device equality alone
cannot prove which implementation of shutil.move ran.
"""

import io
import os
import stat
from contextlib import contextmanager
from functools import wraps
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import rank_clock

BOUNDARIES = (
    "serialize_start_ns",
    "serialize_end_ns",
    "write_start_ns",
    "write_end_ns",
    "stat_start_ns",
    "stat_end_ns",
    "commit_start_ns",
    "commit_end_ns",
)
FIELDS = set(BOUNDARIES) | {
    "version",
    "bytes",
    "same_device",
    "serialize_ns",
    "write_ns",
    "commit_ns",
    "save_ns",
}


def _require(condition):
    if not condition:
        raise ValueError("Invalid rank zero save evidence")


def validate(row, clock):
    """Check one anonymous numeric receipt against the completed rank-zero fit."""
    _require(type(clock) is dict)
    rank_clock.validate(clock, 0, stop=clock.get("stop"))
    _require(
        type(row) is dict
        and row.keys() == FIELDS
        and all(type(x) is int and x >= 0 for x in row.values())
        and row["version"] == 1
        and row["same_device"] in (0, 1)
        and 0 < row["bytes"] < 2**63
        and row["save_ns"] == clock["phases_ns"]["save"]
        and row["write_ns"] == clock["details_ns"]["write"]
        and row["commit_ns"] == clock["details_ns"]["commit"]
    )
    offsets = [row[key] for key in BOUNDARIES]
    _require(
        offsets == sorted(offsets)
        and offsets[-1] <= row["save_ns"]
        and 0
        < row["serialize_ns"]
        == row["serialize_end_ns"] - row["serialize_start_ns"]
        and row["write_ns"] <= row["write_end_ns"] - row["write_start_ns"]
        and row["stat_start_ns"] < row["stat_end_ns"]
        and row["commit_ns"] <= row["commit_end_ns"] - row["commit_start_ns"]
    )
    return row


def _devices(file, size):
    temporary = os.stat(file.temp)
    destination = os.stat(os.path.dirname(file.path) or ".")
    _require(
        stat.S_ISREG(temporary.st_mode)
        and temporary.st_size == size
        and stat.S_ISDIR(destination.st_mode)
    )
    return int(temporary.st_dev == destination.st_dev)


@contextmanager
def observe(clock, opener):
    """Scope wrappers to the private process. Defer evidence errors past barriers."""
    import torch

    _require(type(clock.rank) is int and clock.rank == 0)
    probe = SimpleNamespace(receipt=None)
    save, write, commit = torch.save, opener.write, opener.commit
    events = []
    origin = size = same_device = writer = None
    valid = True

    def mark(name):
        events.append((name, rank_clock.perf_counter_ns()))

    @wraps(save)
    def serialize(*args, **kwargs):
        nonlocal origin, size, valid
        buffer = args[1] if len(args) > 1 else kwargs.get("f")
        origin = clock.previous
        valid &= "dump" in clock.phases and "save" not in clock.phases
        mark("serialize_start_ns")
        result = save(*args, **kwargs)
        mark("serialize_end_ns")
        if type(buffer) is io.BytesIO and not buffer.closed:
            # The ZIP writer leaves its cursor at EOF. Never export a view
            # of the buffer or ask BytesIO for another copy of its contents.
            size = buffer.tell()
        else:
            valid = False
        return result

    @wraps(write)
    def writing(file, *args, **kwargs):
        nonlocal writer, valid
        writer = file
        mark("write_start_ns")
        result = write(file, *args, **kwargs)
        mark("write_end_ns")
        valid &= (
            len(args) == 1
            and type(args[0]) is bytes
            and type(result) is int
            and result == len(args[0]) == size
        )
        return result

    @wraps(commit)
    def committing(file, *args, **kwargs):
        nonlocal same_device, valid
        valid &= file is writer
        mark("stat_start_ns")
        try:
            same_device = _devices(file, size)
        except (OSError, TypeError, AttributeError, ValueError):
            # A failed observation must never skip publication or its barrier.
            valid = False
        mark("stat_end_ns")
        mark("commit_start_ns")
        result = commit(file, *args, **kwargs)
        mark("commit_end_ns")
        return result

    with (
        patch.object(torch, "save", serialize),
        patch.object(opener, "write", writing),
        patch.object(opener, "commit", committing),
    ):
        yield probe

    if valid and tuple(name for name, _ in events) == BOUNDARIES:
        offsets = {name: t - origin for name, t in events}
        probe.receipt = dict(
            version=1,
            bytes=size,
            same_device=same_device,
            serialize_ns=offsets["serialize_end_ns"] - offsets["serialize_start_ns"],
            write_ns=clock.details.get("write"),
            commit_ns=clock.details.get("commit"),
            save_ns=clock.phases.get("save"),
            **offsets,
        )
