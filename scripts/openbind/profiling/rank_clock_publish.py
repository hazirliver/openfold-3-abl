"""One private eight-rank replay save, measured on the host clock.

Wrap pilot_rank.main with observe(rank, trial, run_dir). Read probe.result()
only after successful exit. The total brackets Trainer.save_checkpoint and
includes its barrier. Rank-zero atomic time sits inside the pre-barrier time.
Serialization and storage are disjoint parts of the atomic call. Lightning's
later last.ckpt link and link barrier run unchanged outside these brackets.
The caller checks the link and the checkpoint independently.
"""

import io
import os
import stat
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from scripts.openbind.profiling import rank_clock_local_save as local_save

TARGET = "1-10.ckpt"
CONTROL = ("write_ns", "exit_ns", "commit_ns")
COMMON = {
    "version",
    "rank",
    "world",
    "trial",
    "step",
    "saves",
    "barriers",
    "total_ns",
    "before_barrier_ns",
    "barrier_ns",
    "after_barrier_ns",
}


def require(ok):
    if not ok:
        raise ValueError("Invalid private checkpoint publication")


def _identity(rank, trial):
    require(type(rank) is int and rank in range(8) and type(trial) is bool)


def validate(row, rank, trial):
    """Validate a numeric receipt with the standard library alone."""
    _identity(rank, trial)
    group = "local" if trial else "control"
    fields = COMMON if rank else COMMON | {"bytes", "atomic_ns", "serialize_ns", group}
    require(
        type(row) is dict
        and row.keys() == fields
        and row["trial"] is trial
        and all(
            type(row[k]) is int and 0 <= row[k] < 2**63
            for k in fields - {group, "trial"}
        )
        and row["version"] == row["saves"] == row["barriers"] == 1
        and row["rank"] == rank
        and row["world"] == 8
        and row["step"] == 10
        and row["before_barrier_ns"] > 0
        and row["barrier_ns"] > 0
        and row["total_ns"]
        == row["before_barrier_ns"] + row["barrier_ns"] + row["after_barrier_ns"]
    )
    if not rank:
        if trial:
            detail = local_save.validate(row["local"])
            require(detail["bytes"] == row["bytes"])
            storage = detail["total_ns"]
        else:
            detail = row["control"]
            require(
                type(detail) is dict
                and detail.keys() == set(CONTROL)
                and all(type(v) is int and v > 0 for v in detail.values())
            )
            storage = sum(detail.values())
        require(
            row["bytes"] > 0
            and row["serialize_ns"] > 0
            and row["serialize_ns"] + storage
            <= row["atomic_ns"]
            <= row["before_barrier_ns"]
        )
    return row


def _private(path):
    info = path.lstat()
    require(
        path.is_absolute()
        and path.resolve(strict=True) == path
        and stat.S_ISDIR(info.st_mode)
        and stat.S_IMODE(info.st_mode) == 0o700
        and info.st_uid == os.geteuid()
    )
    return info


def _pilot():
    from scripts.openbind import pilot_rank

    return pilot_rank


def _imports():
    # Keep the pilot's import order after backend configuration.
    from pytorch_lightning.callbacks import ModelCheckpoint  # noqa: F401

    from openfold3.entry_points.experiment_runner import TrainingExperimentRunner  # noqa: F401
    from openfold3.entry_points.validator import TrainingExperimentConfig  # noqa: F401
    from scripts.openbind.dispatch import DispatchCounts  # noqa: F401
    from scripts.openbind.metrics import UpdateMetrics  # noqa: F401
    from scripts.openbind.replay import EpochReplay  # noqa: F401

    # isort: split
    import torch
    from fsspec.implementations.local import LocalFileOpener
    from lightning_fabric.plugins.io import torch_io
    from pytorch_lightning import Trainer, __version__

    require(__version__ == "2.6.1")
    return Trainer, torch_io, torch, LocalFileOpener


class _Probe:
    def __init__(self, rank, trial, run_dir):
        self.rank, self.trial = rank, trial
        self.run = Path(run_dir)
        require(os.fspath(run_dir) == str(self.run))
        self.run_stat = _private(self.run)
        self.folder = self.run / "checkpoints"
        self.target = self.folder / TARGET
        self.folder_stat = None
        if os.path.lexists(self.folder):
            self._fresh()
        self.events = []
        self.saves = 0
        self.size = self.writer = self.local = self.receipt = None
        self.valid = True

    def _fresh(self):
        require(os.path.samestat(self.run_stat, _private(self.run)))
        info = _private(self.folder)
        if self.folder_stat is not None:
            require(os.path.samestat(self.folder_stat, info))
        self.folder_stat = info
        require(not any(self.folder.iterdir()))

    def mark(self, key):
        self.events.append((key, perf_counter_ns()))

    def _control(self, scope, opener):
        # The local opener forwards __exit__ directly to its buffered file.
        # Timing opener.close would miss that flush.
        write, leave, commit = opener.write, opener.__exit__, opener.commit

        @wraps(write)
        def writing(file, data):
            self.writer = id(file)
            require(file.path == str(self.target) and file.autocommit is False)
            self.mark("write")
            count = write(file, data)
            self.mark("written")
            self.valid &= (
                type(data) is bytes
                and type(count) is int
                and count == len(data) == self.size
            )
            return count

        @wraps(leave)
        def exiting(file, *args):
            self.mark("exit")
            result = leave(file, *args)
            self.mark("exited")
            self.valid &= (
                self.writer == id(file) and file.closed and args == (None, None, None)
            )
            return result

        @wraps(commit)
        def committing(file):
            require(id(file) == self.writer and file.path == str(self.target))
            self._fresh()
            self.mark("commit")
            result = commit(file)
            self.mark("committed")
            return result

        for name, fn in (
            ("write", writing),
            ("__exit__", exiting),
            ("commit", committing),
        ):
            scope.enter_context(patch.object(opener, name, fn))

    def _atomic(self, original, torch, opener, checkpoint, filepath):
        require(
            self.rank == 0
            and os.fspath(filepath) == str(self.target)
            and [key for key, _ in self.events] == ["start"]
        )
        self._fresh()
        save = torch.save

        @wraps(save)
        def serialize(obj, buffer):
            self.mark("serialize")
            result = save(obj, buffer)
            self.mark("serialized")
            self.valid &= obj is checkpoint and type(buffer) is io.BytesIO
            self.size = buffer.tell()
            return result

        def direct(obj, path):
            buffer = io.BytesIO()
            torch.save(obj, buffer)
            self.local = local_save.publish(self.folder, path, data=buffer.getvalue())

        with ExitStack() as scope:
            scope.enter_context(patch.object(torch, "save", serialize))
            if not self.trial:
                self._control(scope, opener)
            emit = direct if self.trial else original
            self.mark("atomic")
            result = emit(checkpoint, filepath)
            self.mark("published")
            return result

    def install(self, stack, trainer_cls, torch_io, torch, opener):
        original, atomic = trainer_cls.save_checkpoint, torch_io._atomic_save

        @wraps(atomic)
        def publish(checkpoint, filepath):
            return self._atomic(atomic, torch, opener, checkpoint, filepath)

        @wraps(original)
        def timed(trainer, filepath, weights_only=None, storage_options=None):
            self.saves += 1
            require(
                self.saves == 1
                and os.fspath(filepath) == str(self.target)
                and trainer.global_rank == self.rank
                and trainer.world_size == 8
                and trainer.global_step == 10
                and (weights_only is None or weights_only is False)
                and storage_options is None
            )
            if self.rank == 0 and os.path.lexists(self.folder):
                self._fresh()
            barrier = trainer.strategy.barrier

            @wraps(barrier)
            def sync(*args, **kwargs):
                self.valid &= args == ("Trainer.save_checkpoint",) and not kwargs
                self.mark("barrier")
                result = barrier(*args, **kwargs)
                self.mark("synced")
                return result

            with (
                patch.object(trainer.strategy, "barrier", sync),
                patch.object(torch_io, "_atomic_save", publish),
            ):
                self.mark("start")
                result = original(trainer, filepath, weights_only, storage_options)
                self.mark("end")
                return result

        stack.enter_context(patch.object(trainer_cls, "save_checkpoint", timed))

    def finish(self):
        # Defer timing validation until the original save and barrier finish.
        expected = ["start"]
        if not self.rank:
            expected.extend(("atomic", "serialize", "serialized"))
            if not self.trial:
                expected.extend(
                    ("write", "written", "exit", "exited", "commit", "committed")
                )
            expected.append("published")
        expected.extend(("barrier", "synced", "end"))
        require(self.valid and [k for k, _ in self.events] == expected)
        t = dict(self.events)
        require(list(t.values()) == sorted(t.values()))
        row = dict(
            version=1,
            rank=self.rank,
            trial=self.trial,
            world=8,
            step=10,
            saves=self.saves,
            barriers=1,
            total_ns=t["end"] - t["start"],
            before_barrier_ns=t["barrier"] - t["start"],
            barrier_ns=t["synced"] - t["barrier"],
            after_barrier_ns=t["end"] - t["synced"],
        )
        if not self.rank:
            row.update(
                bytes=self.size,
                atomic_ns=t["published"] - t["atomic"],
                serialize_ns=t["serialized"] - t["serialize"],
            )
            if self.trial:
                row["local"] = self.local
            else:
                row["control"] = dict(
                    write_ns=t["written"] - t["write"],
                    exit_ns=t["exited"] - t["exit"],
                    commit_ns=t["committed"] - t["commit"],
                )
        self.receipt = validate(row, self.rank, self.trial)

    def result(self):
        require(self.receipt is not None)
        return self.receipt


@contextmanager
def observe(rank, trial, run_dir):
    """Patch one private process after backend setup, undoing every binding."""
    _identity(rank, trial)
    probe = _Probe(rank, trial, run_dir)
    pilot = _pilot()
    setup = pilot._configure_torch_backend
    require(not getattr(setup, "_publish_probe", False))
    configured = False
    with ExitStack() as stack:

        @wraps(setup)
        def configure(*args, **kwargs):
            nonlocal configured
            require(not configured)
            configured = True
            result = setup(*args, **kwargs)
            probe.install(stack, *_imports())
            return result

        configure._publish_probe = True
        stack.enter_context(patch.object(pilot, "_configure_torch_backend", configure))
        yield probe
    probe.finish()
