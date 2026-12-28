"""Opt-in background IPC receipt for a single PyTorch 2.10 training loader.

Wrap the trainer call in training_prefix(rank) and call probe.attach(trainer)
in on_fit_start. The training iterator exists by on_train_start. Read
probe.receipt() after 44 updates or pass count=200 for a full epoch. Only
the short prefix accepts an extra delivery to stop before update 245. That
delivery is checked and omitted. Sampling and refill stay with the loader.
Negative ready_minus_request_ns indicates a batch ready ahead of demand.
"""

import random
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from multiprocessing import current_process
from queue import Empty, Queue
from threading import current_thread, main_thread
from time import perf_counter_ns
from unittest.mock import patch


def require(ok):
    if not ok:
        raise ValueError("Unexpected background loader handoff")


@dataclass(slots=True)
class _Ready:
    ordinal: int
    data: dict
    thread: object
    ready_ns: int


@dataclass(slots=True)
class _Envelope:
    """Picklable, neither a mapping nor a sequence, so no recursive pinning."""

    ordinal: int
    data: dict

    def pin_memory(self):
        # The PyTorch result thread has already received all storage handles.
        # Keep this callback free of CUDA and tensor operations.
        return _Ready(self.ordinal, self.data, current_thread(), perf_counter_ns())


@dataclass(slots=True)
class _Collate:
    original: object
    ordinal: int = 0

    def __call__(self, samples):
        batch = self.original(samples)
        require(type(batch) is dict)
        self.ordinal += 1
        return _Envelope(self.ordinal, batch)


def _ordinary_cpu(data):
    """Inspect tensors on the consuming thread only. Leave CPU metadata alone."""
    import torch

    if isinstance(data, torch.Tensor):
        require(data.device.type == "cpu" and not data.is_pinned())
        return 1
    if isinstance(data, dict):
        data = data.values()
    elif not isinstance(data, (tuple, list)):
        return 0
    return sum(_ordinary_cpu(x) for x in data)


def validate(row, count):
    """Check delivery evidence offline. No device, process or sample IDs."""
    require(type(count) is int and count in (44, 200))
    require(
        type(row) is dict and row.keys() == {"batches", "prefetch", "threaded", "draws"}
    )
    require(type(row["batches"]) is int and row["batches"] == count)
    require(type(row["prefetch"]) is int and row["prefetch"] == 8)
    require(
        row["threaded"] is True
        and type(row["draws"]) is list
        and len(row["draws"]) == count
    )
    for i, draw in enumerate(row["draws"], 1):
        require(
            type(draw) is dict
            and draw.keys()
            == {"ordinal", "wait_ns", "ready_minus_request_ns", "cpu_unpinned"}
        )
        require(all(type(v) is int for v in draw.values()))
        require(draw["ordinal"] == i and draw["cpu_unpinned"] > 0)
        require(
            draw["wait_ns"] >= 0 and draw["ready_minus_request_ns"] <= draw["wait_ns"]
        )


class _Check:
    def __init__(self, collate):
        self.collate = collate
        self.thread = None
        self.last_ready = 0
        self.draws = []

    def owns(self, iterator):
        return getattr(iterator, "_collate_fn", None) is self.collate

    def fetch(self, iterator, original):
        """Run the ordinary _next_data including its usual refill and shutdown."""
        require(self.owns(iterator))
        require(
            iterator._pin_memory is True
            and iterator._pin_memory_device == "cuda"
            and isinstance(iterator._data_queue, Queue)
            and iterator._data_queue is not iterator._worker_result_queue
        )
        request = perf_counter_ns()
        ready = original(iterator)
        received = perf_counter_ns()
        thread = iterator._pin_memory_thread
        ordinal = len(self.draws) + 1
        require(
            type(ready) is _Ready
            and type(ready.data) is dict
            and type(ready.ordinal) is int
            and ready.ordinal == iterator._rcvd_idx == ordinal
            and thread is ready.thread
            and thread is not current_thread()
            and thread.is_alive()
            and (self.thread is None or thread is self.thread)
            and self.last_ready <= ready.ready_ns <= received
        )
        tensors = _ordinary_cpu(ready.data)
        require(tensors > 0)
        self.thread = thread
        self.last_ready = ready.ready_ns
        self.draws.append(
            dict(
                ordinal=ordinal,
                wait_ns=received - request,
                ready_minus_request_ns=ready.ready_ns - request,
                cpu_unpinned=tensors,
            )
        )
        return ready.data

    def receipt(self, count):
        require(type(count) is int and count in (44, 200) and len(self.draws) >= count)
        row = dict(
            batches=count,
            prefetch=8,
            threaded=True,
            draws=[r.copy() for r in self.draws[:count]],
        )
        validate(row, count)
        return row


def _outside_capture(torch):
    require(
        torch.cuda.is_initialized() and not torch.cuda.is_current_stream_capturing()
    )


@contextmanager
def install(loader):
    """Change this loader only, keeping worker init, sampler and generator intact."""
    import torch

    require(str(torch.__version__).startswith("2.10."))
    require(
        isinstance(loader, torch.utils.data.DataLoader)
        and loader.batch_size == loader.num_workers == 1
        and loader.prefetch_factor == 8
        and loader.in_order is True
        and loader.persistent_workers is False
        and loader.pin_memory is False
        and not loader.pin_memory_device
        and loader.multiprocessing_context is not None
        and loader.multiprocessing_context.get_start_method() == "forkserver"
        and isinstance(loader.generator, torch.Generator)
        and loader.generator is not torch.default_generator
        and callable(loader.worker_init_fn)
        and callable(loader.collate_fn)
    )
    _outside_capture(torch)
    original = loader.collate_fn
    loader.collate_fn = _Collate(original)
    loader.pin_memory = True
    try:
        yield _Check(loader.collate_fn)
    finally:
        loader.collate_fn = original
        loader.pin_memory = False


@contextmanager
def startup_guard():
    """Require unchanged process RNGs on an isolated, already initialized device."""
    import numpy as np
    import torch

    def state():
        _outside_capture(torch)
        alg, keys, pos, cached, value = np.random.get_state()
        return (
            random.getstate(),
            (alg, keys.tobytes(), pos, cached, value),
            torch.get_rng_state().numpy().tobytes(),
            torch.get_num_threads(),
            torch.cuda.current_device(),
            torch.cuda.get_rng_state().numpy().tobytes(),
        )

    before = state()
    yield
    require(before == state())


def _training_types():
    from openfold3.core.data.framework.data_module import (
        DatasetMode,
        OF3DistributedSampler,
        openfold_batch_collator,
    )

    return DatasetMode.train, OF3DistributedSampler, openfold_batch_collator


def _shutdown(iterator):
    # A prefix stops before StopIteration. Use the native ordering (receiver
    # first), even on error, without relying on cyclic garbage collection.
    iterator._shutdown_workers()
    if hasattr(iterator, "_pin_memory_thread"):
        require(not iterator._pin_memory_thread.is_alive())
        # Release storage in any unread local results. Never fetch an extra
        # batch from the worker or call _try_put_index during shutdown.
        while True:
            try:
                iterator._data_queue.get_nowait()
            except Empty:
                break


class _TrainingPrefix:
    def __init__(self, rank, stack, count):
        self.rank = rank
        self.stack = stack
        self.count = count
        self.attached = self.created = False
        self.check = None

    def attach(self, trainer):
        """Attach once, before Lightning requests this module's train loader."""
        import torch

        _outside_capture(torch)
        require(
            self.stack is not None
            and not self.attached
            and trainer.num_nodes == 1
            and trainer.num_devices == trainer.world_size == 8
            and trainer.global_rank == trainer.local_rank == self.rank
            and trainer.train_dataloader is None
            and torch.cuda.current_device() == self.rank
        )
        train, sampler_type, collate = _training_types()
        data = trainer.datamodule
        configs = data.multi_dataset_config.get_config_for_mode(train).configs
        require(
            data.trainer is trainer
            and data.epoch_len == 1600
            and data.data_seed == 42
            and len(configs) == 1
            and configs[0].crop.token_crop.token_budget == 768
            and "train_dataloader" not in vars(data)
        )
        original = data.train_dataloader

        def training_loader():
            require(
                not self.created and data.next_epoch == 1 and train in data.generators
            )
            self.created = True
            # EpochReplay installs the restored generator before loader creation.
            generator = data.generators[train]
            with startup_guard():
                require(isinstance(generator, torch.Generator))
                restored = generator.get_state()
                loader = original()
                require(torch.equal(generator.get_state(), restored))
            sampler = loader.sampler
            require(
                loader.dataset is data.datasets_by_mode[train] is sampler.dataset
                and isinstance(sampler, sampler_type)
                and sampler.rank == self.rank
                and sampler.num_replicas == 8
                and sampler.seed == 42
                and sampler.epoch == 1
                and loader.batch_sampler.sampler is sampler
                and len(loader) == 200
                and loader.collate_fn is collate
                and loader.generator is generator
            )
            create = loader._get_iterator
            init = loader.worker_init_fn

            def construct():
                require(
                    self.check is None
                    and trainer.train_dataloader is loader
                    and loader.sampler is sampler
                    and loader.batch_sampler.sampler is sampler
                    and loader.generator is data.generators[train] is generator
                    and torch.equal(generator.get_state(), restored)
                    and loader.collate_fn is collate
                    and loader.worker_init_fn is init
                )
                # Only the iterator takes the wrapped collator and pin flag.
                # Restore the public loader immediately after construction.
                with install(loader) as check, startup_guard():
                    self.check = check
                    shadow = torch.Generator().set_state(generator.get_state())
                    seed = (
                        torch.empty((), dtype=torch.int64)
                        .random_(generator=shadow)
                        .item()
                    )
                    iterator = create()
                    self.stack.callback(_shutdown, iterator)
                    require(
                        check.owns(iterator)
                        and iterator._base_seed == seed
                        and torch.equal(generator.get_state(), shadow.get_state())
                        and iterator._index_sampler is loader.batch_sampler
                        and iterator._pin_memory
                        and iterator._pin_memory_thread.is_alive()
                    )

                def receive():
                    require(current_thread() is main_thread())
                    if self.count == 200 and len(check.draws) == 200:
                        # A normal consumer may call next() again to detect EOF.
                        # Leave StopIteration and worker shutdown to PyTorch.
                        require(iterator._rcvd_idx == iterator._send_idx == 200)
                        type(iterator)._next_data(iterator)
                        raise ValueError("Unexpected delivery after the training epoch")
                    require(len(check.draws) < (45 if self.count == 44 else 200))
                    # EpochReplay restores global RNGs between construction and
                    # first fetch. Check each operation separately. Resolve the
                    # class method now so later phase markers still see each wait.
                    with startup_guard() if not check.draws else nullcontext():
                        batch = check.fetch(iterator, type(iterator)._next_data)
                        mask = batch["token_mask"]
                        require(mask.shape == (1, 768) and mask.is_shared())
                    return batch

                self.stack.enter_context(patch.object(iterator, "_next_data", receive))
                return iterator

            # Lightning records every setattr during its loader request for
            # possible reconstruction. Keep this process-local closure out
            # of those records and attach it to this one instance only.
            require("_get_iterator" not in vars(loader))
            vars(loader)["_get_iterator"] = construct
            self.stack.callback(vars(loader).pop, "_get_iterator")
            return loader

        self.stack.enter_context(
            patch.object(data, "train_dataloader", training_loader)
        )
        self.attached = True

    def receipt(self):
        allowed = (44, 45) if self.count == 44 else (200,)
        require(self.check is not None and len(self.check.draws) in allowed)
        return self.check.receipt(self.count)


@contextmanager
def training_prefix(rank, count=44):
    """Scope 44 or 200 updates of one 768-token loader to the trainer process."""
    require(
        type(rank) is int
        and 0 <= rank < 8
        and type(count) is int
        and count in (44, 200)
        and current_thread() is main_thread()
        and current_process().name == "MainProcess"
    )
    with ExitStack() as stack:
        state = _TrainingPrefix(rank, stack, count)
        try:
            yield state
            state.receipt()
        finally:
            state.stack = None


def usage(step):
    """Observe Linux host limits and trainer usage at selected boundaries."""
    import os
    import resource

    shm = os.statvfs("/dev/shm")
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    return dict(
        step=step,
        fds=len(os.listdir("/proc/self/fd")),
        fd_limit=soft,
        shared_free=shm.f_bavail * shm.f_frsize,
        shared_total=shm.f_blocks * shm.f_frsize,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def check_record(row, rank, count=44):
    require(
        type(rank) is int
        and 0 <= rank < 8
        and type(row) is dict
        and row.keys() == {"rank", "resources", "deliveries"}
        and type(row["rank"]) is int
        and row["rank"] == rank
    )
    validate(row["deliveries"], count)
    validate_resources(row["resources"], count)


def validate_resources(rows, count=44):
    """Check snapshots at first, last warmup and final update for either arm."""
    require(type(count) is int and count in (44, 200))
    require(type(rows) is list and len(rows) == 3)
    for step, data in zip((201, 220, 200 + count), rows, strict=True):
        require(
            type(data) is dict
            and data.keys()
            == {"step", "fds", "fd_limit", "shared_free", "shared_total", "peak_kib"}
            and all(type(x) is int for x in data.values())
            and data["step"] == step
            and data["fds"] > 0
            and (data["fd_limit"] == -1 or data["fds"] < data["fd_limit"])
            and 0 < data["shared_free"] <= data["shared_total"]
            and data["peak_kib"] > 0
        )


def prefix_stats(attempt, count=44):
    """Aggregate 20 warmup and 24 or 180 timed deliveries per rank."""
    import json
    from statistics import fmean, median, quantiles

    files = [attempt / f"rank-{i}/receiver.json" for i in range(8)]
    require(sorted(attempt.glob("rank-*/receiver.json")) == files)
    rows = []
    for rank, path in enumerate(files):
        require(not path.is_symlink() and not path.parent.is_symlink())
        row = json.loads(path.read_bytes())
        check_record(row, rank, count)
        rows.append(row)

    def window(a, b):
        draws = [d for r in rows for d in r["deliveries"]["draws"][a:b]]
        wait = [d["wait_ns"] / 1e6 for d in draws]
        offset = [d["ready_minus_request_ns"] / 1e6 for d in draws]
        return dict(
            deliveries=len(draws),
            unpinned=sum(d["cpu_unpinned"] for d in draws),
            ready=sum(x <= 0 for x in offset),
            wait_ms=fmean(wait),
            median_wait_ms=median(wait),
            p95_wait_ms=quantiles(wait, n=20, method="inclusive")[-1],
            median_ready_minus_request_ms=median(offset),
            max_wait_ms=max(wait),
        )

    snapshots = [x for r in rows for x in r["resources"]]
    limits = [x["fd_limit"] for x in snapshots if x["fd_limit"] != -1]
    return dict(
        warmup=window(0, 20),
        timed=window(20, count),
        max_open_fds=max(x["fds"] for x in snapshots),
        min_fd_limit=min(limits, default=None),
        min_free_shm_gib=min(x["shared_free"] for x in snapshots) / 2**30,
        peak_trainer_gib=max(x["peak_kib"] for x in snapshots) / 2**20,
    )
