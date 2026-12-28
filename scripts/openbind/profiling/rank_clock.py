"""Opt-in, single-fit host timer for a private Lightning 2.6.1 rank process.

    with rank_clock.observe(rank, stop=400) as clock:
        from scripts.openbind import pilot_rank
        clock.attach(pilot_rank)
        pilot_rank.main(config)
    # Only now publish clock.receipt to rank-R/rank-clock.json.

Use stop=10 for the 8-rank replay from step 5 instead of the full 200 to 400.

No timer calls a barrier, touches a tensor or writes a file. The phases form
one contiguous partition of host time. Details are nested in their named
parent phases and must never be added to them. The epoch is bracketed at
entry to the metric callbacks, so retain the original trainer throughput.
"""

import json
import stat
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

PHASES = (
    "entry_imports",
    "backend",
    "framework_imports",
    "prepare_fit",
    "prepare_restore",
    "read_checkpoint",
    "restore_modules",
    "strategy_setup",
    "restore_training_state",
    "prepare_epoch",
    "epoch",
    "finish_epoch",
    "dump",
    "save",
    "save_barrier",
    "prepare_link",
    "link",
    "link_barrier",
    "finish_train",
    "teardown",
    "finish_fit",
    "return",
)
DETAILS = {
    "prepare_fit": ("model", "trainer", "runner_setup"),
    "save": ("write", "commit"),
}


def require(ok):
    if not ok:
        raise ValueError("Invalid rank clock evidence")


def validate(payload, rank, *, stop=400):
    """Require a complete successful fit. Only rank zero writes the file."""
    fields = {"version", "rank", "world", "start", "stop", "elapsed_ns"}
    require(
        type(payload) is dict
        and payload.keys() == fields | {"phases_ns", "details_ns"}
        and all(type(payload[k]) is int for k in fields)
        and type(stop) is int
        and stop in (10, 400)
        and payload["stop"] == stop == 2 * payload["start"]
        and payload["version"] == 1
        and payload["world"] in ((8,) if stop == 10 else (8, 16))
        and type(rank) is int
        and rank == payload["rank"] in range(payload["world"])
    )
    phases, details = payload["phases_ns"], payload["details_ns"]
    groups = {k: v for k, v in DETAILS.items() if k != "save" or rank == 0}
    require(
        type(phases) is type(details) is dict
        and phases.keys() == set(PHASES)
        and details.keys() == {label for names in groups.values() for label in names}
        and all(type(n) is int and n >= 0 for n in phases.values())
        and all(type(n) is int and n > 0 for n in details.values())
        and 0 < phases["epoch"] < sum(phases.values()) == payload["elapsed_ns"]
        and payload["elapsed_ns"] <= 24 * 3600 * 10**9
        and all(
            sum(details[k] for k in keys) <= phases[p] for p, keys in groups.items()
        )
    )
    return payload


def read(folder, world, *, stop=400):
    """Return only validated duration records, in rank order."""
    try:
        folder = Path(folder).absolute()
        require(type(world) is int and world in (8, 16))
        files = [folder / f"rank-{r}/rank-clock.json" for r in range(world)]
        require(set(folder.glob("rank-*/rank-clock.json")) == set(files))
        rows = []
        for rank, path in enumerate(files):
            info = path.lstat()
            require(
                stat.S_ISREG(info.st_mode)
                and info.st_size < 8192
                and path.resolve(strict=True) == path
            )
            row = validate(json.loads(path.read_bytes()), rank, stop=stop)
            require(row["world"] == world)
            rows.append(row)
        return rows
    except (KeyError, OSError, RuntimeError, TypeError, ValueError):
        raise ValueError("Invalid rank clock evidence") from None


def _imports():
    # Preserve the pilot's heavy import order after backend configuration.
    from pytorch_lightning.callbacks import ModelCheckpoint

    from openfold3.entry_points.experiment_runner import TrainingExperimentRunner
    from openfold3.entry_points.validator import TrainingExperimentConfig  # noqa: F401
    from scripts.openbind.dispatch import DispatchCounts  # noqa: F401
    from scripts.openbind.metrics import UpdateMetrics
    from scripts.openbind.replay import EpochReplay  # noqa: F401

    # isort: split
    from fsspec.implementations.local import LocalFileOpener
    from pytorch_lightning import Trainer, __version__
    from pytorch_lightning.trainer.connectors.checkpoint_connector import (
        _CheckpointConnector,
    )

    require(__version__ == "2.6.1")
    return (
        TrainingExperimentRunner,
        Trainer,
        _CheckpointConnector,
        UpdateMetrics,
        ModelCheckpoint,
        LocalFileOpener,
    )


class _Clock:
    def __init__(self, stack, rank, stop):
        self.stack, self.rank, self.stop = stack, rank, stop
        self.phases, self.details = {}, {}
        self.start = self.previous = perf_counter_ns()
        self.world = self.receipt = None
        self.valid = True
        self.breakdown = False

    def mark(self, phase):
        now = perf_counter_ns()
        # Fail on exit so an unexpected callback sequence never skips an
        # original save or leaves another rank waiting at a barrier.
        self.valid &= phase not in self.phases
        self.phases[phase] = now - self.previous
        self.previous = now

    def hook(self, owner, name, before=None, after=None, *, detail=None, stack=None):
        original = getattr(owner, name)

        @wraps(original)
        def timed(*args, **kwargs):
            if before:
                self.mark(before)
            if detail:
                start = perf_counter_ns()
            result = original(*args, **kwargs)
            if detail:
                self.valid &= detail not in self.details
                self.details[detail] = perf_counter_ns() - start
            if after:
                self.mark(after)
            return result

        (stack or self.stack).enter_context(patch.object(owner, name, timed))

    def attach(self, pilot_rank):
        original = pilot_rank._configure_torch_backend

        @wraps(original)
        def configure(*args, **kwargs):
            self.mark("entry_imports")
            result = original(*args, **kwargs)
            self.mark("backend")
            targets = _imports()
            self.mark("framework_imports")
            if self.breakdown:
                from scripts.openbind.profiling import rank_clock_init

                require(self.stop == 10)
                self.init_probe = self.stack.enter_context(
                    rank_clock_init.observe(self.rank)
                )
            self.install(*targets)
            return result

        self.stack.enter_context(
            patch.object(pilot_rank, "_configure_torch_backend", configure)
        )

    def install(self, runner, trainer, connector, metrics, checkpoint, opener):
        # Time existing cached-property misses without forcing lazy access.
        self.hook(runner.lightning_module, "func", detail="model")
        self.hook(runner.trainer, "func", detail="trainer")
        self.hook(runner, "setup", detail="runner_setup")
        self.hook(trainer, "fit", "prepare_fit", "finish_fit")
        self.hook(
            connector,
            "_restore_modules_and_callbacks",
            "prepare_restore",
            "restore_modules",
        )
        self.hook(connector, "resume_start", after="read_checkpoint")
        self.hook(connector, "restore_training_state", before="strategy_setup")
        self.hook(connector, "resume_end", after="restore_training_state")
        epoch_start = metrics.on_train_epoch_start

        @wraps(epoch_start)
        def start(callback, trainer, *args, **kwargs):
            self.mark("prepare_epoch")
            self.world = trainer.world_size
            self.valid &= (
                trainer.global_rank == self.rank
                and trainer.global_step == self.stop // 2
                and trainer.current_epoch == 1
                and trainer.max_epochs == 2
            )
            return epoch_start(callback, trainer, *args, **kwargs)

        self.stack.enter_context(patch.object(metrics, "on_train_epoch_start", start))
        self.hook(metrics, "on_train_epoch_end", before="epoch")
        self.hook(trainer, "_teardown", "finish_train", "teardown")
        self.checkpoint(trainer, "save_checkpoint", opener, link=False)
        self.checkpoint(checkpoint, "_link_checkpoint", opener, link=True)

    def checkpoint(self, owner, name, opener, *, link):
        original = getattr(owner, name)
        label = "link" if link else "save"

        @wraps(original)
        def timed(trainer, *args, **kwargs):
            self.mark("prepare_link" if link else "finish_epoch")
            self.valid &= (
                trainer.world_size == self.world
                and trainer.global_rank == self.rank
                and trainer.global_step == self.stop
            )
            # Observe the existing barrier only within its owning call. In
            # particular, never wrap DDP collectives during the epoch.
            with ExitStack() as scope:
                self.hook(
                    trainer.strategy, "barrier", label, label + "_barrier", stack=scope
                )
                if not link:
                    self.hook(
                        trainer._checkpoint_connector,
                        "dump_checkpoint",
                        after="dump",
                        stack=scope,
                    )
                    if self.rank == 0:
                        # fsspec writes a temp file, then commits with shutil.move.
                        for method in DETAILS["save"]:
                            self.hook(opener, method, detail=method, stack=scope)
                        if self.breakdown:
                            from scripts.openbind.profiling import rank_clock_save

                            self.save_probe = scope.enter_context(
                                rank_clock_save.observe(self, opener)
                            )
                return original(trainer, *args, **kwargs)

        self.stack.enter_context(
            patch.object(owner, name, staticmethod(timed) if link else timed)
        )


@contextmanager
def observe(rank, *, stop=400):
    """Scope all patches to one private rank process, including on failure."""
    require(type(stop) is int and stop in (10, 400))
    require(type(rank) is int and rank in range(8 if stop == 10 else 16))
    with ExitStack() as stack:
        clock = _Clock(stack, rank, stop)
        yield clock
        clock.mark("return")
    require(clock.valid and tuple(clock.phases) == PHASES)
    clock.receipt = validate(
        dict(
            version=1,
            rank=rank,
            world=clock.world,
            start=stop // 2,
            stop=stop,
            elapsed_ns=clock.previous - clock.start,
            phases_ns=clock.phases,
            details_ns=clock.details,
        ),
        rank,
        stop=stop,
    )
