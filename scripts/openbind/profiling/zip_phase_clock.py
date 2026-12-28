"""Private stream and host spans in a one-node 384-token retention comparison.

Wrap the ordinary zip_gc_clean_rank.measure call in observe(). The existing
metrics callback drains at 220 and 400. Both anchors follow that callback.
A timed interval starts with the preceding update's EMA, then the caller's
receiver path. CUDA spans include submission gaps and waits. They cannot
identify how much GPU computation was active inside a span.

The stock schema has no rank or device field. Rank is bound by the private
rank-N directory. Verify placement, monitor clocks and training identity
separately before aggregating. Never publish absolute timestamps.
"""

import json
from contextlib import ExitStack, contextmanager
from functools import wraps
from itertools import groupby
from pathlib import Path
from threading import get_ident
from unittest.mock import patch

from scripts.openbind.profiling import phase_clock as clock

require = clock.require
FIRST, LAST = 221, 400
STEPS = range(FIRST, LAST + 1)
LABELS = clock.LABELS | clock.AUX_LABELS | {"gc_collect"}
NAME = "phase-clock.json"
CYCLE = ("template", "msa_module", "pairformer_stack")
BEFORE = ("ema", "wait", "transfer", "run_trunk")
AFTER = (
    "_rollout",
    "sample_diffusion",
    "aux_heads",
    "aux_embedding",
    "post_rollout",
    "_train_diffusion",
    "loss",
    "backward",
    "clip_and_accumulate",
    "_sync_and_average_grads",
    "adam",
    "reset_accumulator",
)
PARENT = {
    **dict.fromkeys(CYCLE, "run_trunk"),
    "sample_diffusion": "_rollout",
    "aux_heads": "_rollout",
    "aux_embedding": "aux_heads",
}


@contextmanager
def window():
    """Use with other private readers that refer to phase_clock dynamically."""
    with patch.multiple(clock, LAST=LAST, LABELS=LABELS):
        yield


def cycles(record):
    return [
        sum(s["label"] == "pairformer_stack" for s in spans)
        for _, spans in groupby(record["spans"], key=lambda s: s["step"])
    ]


def validate(record):
    with window():
        clock.validate(record)
    groups = groupby(record["spans"], key=lambda s: s["step"])
    for step, (actual, spans) in zip(STEPS, groups, strict=True):
        require(step == actual)
        labels = []
        active = []
        for row in spans:
            a, b = row["host_ns"]
            require(a < b)
            while active and active[-1]["host_ns"][1] <= a:
                active.pop()
            require(
                PARENT.get(row["label"]) == (active[-1]["label"] if active else None)
            )
            active.append(row)
            labels.append(row["label"])
        n = labels.count("pairformer_stack")
        drains = 2 if step == LAST else int((step - 220) % 12 == 0)
        require(
            1 <= n <= 4
            and tuple(labels) == BEFORE + CYCLE * n + AFTER + ("gc_collect",) * drains
        )
    return record


def _unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs))
    return result


def _directory(attempt, rank):
    require(type(rank) is int and rank in range(8))
    directory = Path(attempt) / f"rank-{rank}"
    require(directory.is_dir() and directory.resolve() == directory.absolute())
    return directory


def read(attempt, rank):
    path = _directory(attempt, rank) / NAME
    require(not path.is_symlink() and path.is_file())
    return validate(json.loads(path.read_bytes(), object_pairs_hook=_unique))


def check(attempt):
    attempt = Path(attempt)
    paths = [_directory(attempt, r) / NAME for r in range(8)]
    require(sorted(attempt.glob("rank-*/phase-clock*.json")) == paths)
    ranks = [read(attempt, r) for r in range(8)]
    first = cycles(ranks[0])
    require(
        all(cycles(r) == first for r in ranks[1:])
        and len({(r["start_ns"][0], r["end_ns"][0]) for r in ranks}) == 8
    )
    return ranks


class _DrainedClock(clock.Clock):
    """Use the callback's existing warmup synchronization as our device drain."""

    def __init__(self, device):
        import torch

        self.cuda = torch.cuda
        self.device = device
        self.stream = self.cuda.current_stream(device)
        self.rows = []
        self.active = []
        self.closed = False
        self.start, self.anchor = self._calibrate()


class _Collector:
    """Proxy only the scheduler module's gc name, leaving global gc intact."""

    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)


def _targets(trainer, module):
    from openfold3.projects.of3_all_atom import model as all_atom
    from scripts.openbind.profiling import zip_gc_clean_rank as scheduled

    # Lightning 2.6.1 creates the sized loader before training. Its one active
    # iterator already has the receiver's instance-specific _next_data. Wrapping
    # the outside keeps CUDA event submission out of the receiver's CPU timer.
    (iterator,) = trainer.fit_loop._combined_loader._iterator.iterators
    require("_next_data" in vars(iterator) and iterator._pin_memory_thread.is_alive())
    (optimizer,) = trainer.optimizers
    m = module.model
    yield iterator, "_next_data", "wait"
    yield trainer.datamodule, "transfer_batch_to_device", "transfer"
    yield m, "run_trunk", "run_trunk"
    yield m.template_embedder, "forward", "template"
    for name in ("msa_module", "pairformer_stack", "sample_diffusion", "aux_heads"):
        yield getattr(m, name), "forward", name
    yield m.aux_heads.pairformer_embedding, "forward", "aux_embedding"
    yield all_atom, "safe_multi_chain_permutation_alignment", "post_rollout"
    for name in ("_rollout", "_train_diffusion"):
        yield m, name, name
    yield module.loss, "forward", "loss"
    yield module, "manual_backward", "backward"
    for name in ("clip_and_accumulate", "_sync_and_average_grads", "reset_accumulator"):
        yield module.grad_manager, name, name
    yield optimizer, "step", "adam"
    yield module.ema, "update", "ema"
    yield scheduled, "gc", "gc_collect"


@contextmanager
def observe(metrics, rank, directory):
    """Install outside both Metrics subclasses and restore bindings on all exits."""
    directory = Path(directory)
    require(
        type(rank) is int
        and rank in range(8)
        and directory.name == f"rank-{rank}"
        and not directory.is_symlink()
    )
    owner = get_ident()
    timer = record = None
    step = 200
    recycles = []
    bindings = ExitStack()

    def bind(obj, name, label):
        if label == "gc_collect":
            proxy = _Collector(obj.gc)
            bindings.enter_context(patch.object(obj, name, proxy))
            obj, name = proxy, "collect"
        original = getattr(obj, name)

        @wraps(original)
        def measured(*args, **kwargs):
            if timer is None:
                return original(*args, **kwargs)
            require(get_ident() == owner)
            with timer.span(step + 1, label):
                return original(*args, **kwargs)

        if label == "wait":
            # On failure the receiver may have already removed its binding.
            def restore():
                if vars(obj).get(name) is measured:
                    setattr(obj, name, original)

            bindings.callback(restore)
            setattr(obj, name, measured)
        else:
            bindings.enter_context(patch.object(obj, name, measured))

    class Metrics(metrics.UpdateMetrics):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            nonlocal step, timer, record
            require(
                get_ident() == owner
                and self.step == step
                and trainer.global_step == step + 1 == batch_idx + 201 <= LAST
            )
            if step >= FIRST - 1:
                (sample,) = self.microbatches
                n = sample["recycles"]
                require(type(n) is int and 0 <= n <= 3)
                recycles.append(n)
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
            step += 1
            require(self.step == step)
            if step == 219:
                require(
                    trainer.world_size == 8
                    and trainer.global_rank == trainer.local_rank == rank
                    and self.cuda
                    and self.warmup == 20
                    and self.epoch_start == 200
                )
                for target in _targets(trainer, pl_module):
                    bind(*target)
            elif step == 220:
                timer = _DrainedClock(self.device)
            elif step == LAST:
                require(trainer.is_last_batch)
                record = timer.finish()
                timer = None
                bindings.close()

    with window(), patch.object(metrics, "UpdateMetrics", Metrics), bindings:
        yield
    require(step == LAST and record is not None)
    validate(record)
    require([n - 1 for n in cycles(record)] == recycles)
    require(_directory(directory.parent, rank) == directory)
    with (directory / NAME).open("x") as stream:
        json.dump(record, stream, allow_nan=False, separators=(",", ":"))
