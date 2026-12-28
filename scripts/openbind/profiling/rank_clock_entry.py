"""Private entry fingerprints for one eight-rank replay from step 5 to step 10.

Wrap pilot_rank.main with observe(rank), then call probe.result() after exit.
The CPU snapshot precedes the datamodule's pop. The second snapshot observes
the actual model argument after placement and zero_grad. Hashes are private
evidence for comparing like boundaries across runs. Device reads affect timing.
"""

from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch


def require(ok):
    if not ok:
        raise ValueError("Invalid replay entry observation")


def _pilot():
    from scripts.openbind import pilot_rank

    return pilot_rank


def _imports():
    # Preserve pilot_rank.main's heavy import order after backend setup.
    from pytorch_lightning.callbacks import ModelCheckpoint  # noqa: F401

    from openfold3.entry_points.experiment_runner import TrainingExperimentRunner  # noqa: F401
    from openfold3.entry_points.validator import TrainingExperimentConfig  # noqa: F401
    from scripts.openbind.dispatch import DispatchCounts  # noqa: F401
    from scripts.openbind.metrics import UpdateMetrics
    from scripts.openbind.replay import EpochReplay  # noqa: F401

    # isort: split
    from scripts.openbind.profiling import rank_clock_state as state

    return UpdateMetrics, state


def _batch(batch):
    require(
        isinstance(batch, dict)
        and "token_mask" in batch
        and batch["token_mask"].shape == (1, 384)
    )
    return batch["token_mask"].device


class _Probe:
    def __init__(self, rank, restart=None, boundary=False, reduce=False, stable=False):
        self.rank = rank
        self.restart = restart
        self.use_boundary = boundary
        self.boundary = None
        self.use_reduce = reduce
        self.reduction = None
        self.use_stable = stable
        self.stabilizer = None
        self.draws = []
        self.pending = self.state = None
        self.started = self.ended = self.ready = False

    def _check(self, trainer, module):
        require(
            trainer.num_nodes == 1
            and trainer.world_size == 8
            and trainer.local_rank == trainer.global_rank == self.rank
            and trainer.global_step == 5 + len(self.draws)
            and trainer.current_epoch == 1
            and trainer.max_epochs == 2
            and trainer.strategy.root_device == module.device
            and module.device.type == "cuda"
            and module.device.index == self.rank
            and module.training
            and module.model.training
            and module.per_sample_grad_clipping
            and not module.automatic_optimization
        )

    def _epoch(self, scope, state, trainer, module):
        self._check(trainer, module)
        require(not self.started)
        self.started = True
        data = trainer.datamodule
        transfer = data.transfer_batch_to_device

        @wraps(transfer)
        def cpu(batch, device, dataloader_idx):
            self._check(trainer, module)
            require(
                self.pending is None
                and len(self.draws) < 5
                and dataloader_idx == 0
                and device == module.device
                and _batch(batch).type == "cpu"
            )
            before = state.random_state(trainer, module)
            fp = state.fingerprint(batch)
            require(state.random_state(trainer, module) == before)
            moved = transfer(batch, device, dataloader_idx)
            require(_batch(moved) == module.device)
            self.pending = fp
            return moved

        def entry(model, args, kwargs):
            self._check(trainer, module)
            require(
                model is module.model
                and self.pending is not None
                and len(args) == 1
                and not kwargs
                and _batch(args[0]) == module.device
                and module.ema.device == module.grad_manager.device == module.device
                and module.grad_manager.accum_count == 0
                and all(p.grad is None for p in model.parameters())
            )
            before = state.random_state(trainer, module)
            if not self.draws:
                self.state = state.training_state(trainer, module)
            fp = state.fingerprint(args[0])
            require(state.random_state(trainer, module) == before)
            self.draws.append(
                dict(
                    step=trainer.global_step + 1,
                    cpu=self.pending,
                    device=fp,
                    rng=before,
                )
            )
            if self.restart is not None:
                self.restart.before_forward(self.state, self.draws[-1])
            self.pending = None

        scope.enter_context(patch.object(data, "transfer_batch_to_device", cpu))
        handle = module.model.register_forward_pre_hook(entry, with_kwargs=True)
        scope.callback(handle.remove)
        if self.use_boundary:
            from scripts.openbind.profiling import rank_clock_boundary

            self.boundary = scope.enter_context(
                rank_clock_boundary.observe(module, state)
            )
            if self.use_reduce:
                # Capture the unmodified forward before replaying any reductions.
                from scripts.openbind.profiling import rank_clock_reduce

                self.reduction = scope.enter_context(rank_clock_reduce.observe(module))
            elif self.use_stable:
                from scripts.openbind.profiling import rank_clock_stable

                self.stabilizer = scope.enter_context(rank_clock_stable.observe(module))

    def install(self, stack, metrics, state):
        if self.restart is not None:
            self.restart.install(stack, state)
        start = metrics.on_train_epoch_start
        end = metrics.on_train_epoch_end
        scope = stack.enter_context(ExitStack())

        @wraps(start)
        def begin(callback, trainer, pl_module):
            result = start(callback, trainer, pl_module)
            self._epoch(scope, state, trainer, pl_module)
            return result

        @wraps(end)
        def finish(callback, trainer, pl_module):
            self._check(trainer, pl_module)
            require(
                self.started
                and not self.ended
                and self.pending is None
                and self.state is not None
                and len(self.draws) == 5
            )
            scope.close()
            result = end(callback, trainer, pl_module)
            self.ended = True
            return result

        stack.enter_context(patch.object(metrics, "on_train_epoch_start", begin))
        stack.enter_context(patch.object(metrics, "on_train_epoch_end", finish))

    def result(self):
        require(self.ready)
        return dict(rank=self.rank, state=self.state, draws=self.draws)

    def boundary_result(self):
        require(self.ready and self.boundary is not None)
        return self.boundary.result()

    def reduce_result(self):
        require(self.ready and self.reduction is not None)
        return self.reduction.result()

    def stable_result(self):
        require(self.ready and self.stabilizer is not None)
        return self.stabilizer.result()


@contextmanager
def observe(rank, *, restart=None, boundary=False, reduce=False, stable=False):
    """Patch a single private pilot process and always remove its hooks."""
    require(type(rank) is int and rank in range(8))
    require(type(boundary) is bool and (not boundary or restart is None))
    require(type(reduce) is bool and (not reduce or boundary))
    require(type(stable) is bool and (not stable or (boundary and not reduce)))
    pilot = _pilot()
    setup = pilot._configure_torch_backend
    require(not getattr(setup, "_entry_probe", False))
    probe = _Probe(rank, restart, boundary, reduce, stable)
    with ExitStack() as stack:
        configured = False

        @wraps(setup)
        def configure(*args, **kwargs):
            nonlocal configured
            require(not configured)
            configured = True
            result = setup(*args, **kwargs)
            probe.install(stack, *_imports())
            return result

        configure._entry_probe = True
        stack.enter_context(patch.object(pilot, "_configure_torch_backend", configure))
        yield probe
        require(probe.ended)
    probe.ready = True
