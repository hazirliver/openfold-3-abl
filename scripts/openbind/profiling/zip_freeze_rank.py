"""D12 scheduled deliveries with a temporary, process-wide frozen generation.

Both arms drain at 220, every 12 updates and twice at 400. Only the trial
freezes after the warmup drain and thaws before the final drains. Samples
precede the existing metrics boundary. No CUDA events or extra device waits.
"""

import gc
import json
import os
from time import perf_counter_ns
from unittest.mock import patch

from scripts.openbind.profiling import zip_gc_clean_rank as clean

_FIELDS = {
    "step",
    "before",
    "after",
    "transition_ns",
    "gen2_before",
    "gen2_after",
    "rss_bytes",
    "peak_allocated_bytes",
    "peak_reserved_bytes",
}


def _require(ok):
    if not ok:
        raise ValueError("Invalid scheduled freeze measurement")


def validate(data, rank, freeze):
    """Reconstruct gc-counts.json for an exact comparison with that receipt."""
    _require(
        type(rank) is int
        and rank in range(8)
        and type(freeze) is bool
        and type(data) is dict
        and data.keys() == {"rank", "freeze", "rows"}
        and type(data["rank"]) is int
        and data["rank"] == rank
        and data["freeze"] is freeze
        and type(data["rows"]) is list
        and len(data["rows"]) == len(clean.POINTS)
    )
    gen2 = frozen = allocated = reserved = 0
    counts = []
    for step, row in zip(clean.POINTS, data["rows"], strict=True):
        n = clean.count(step, True)
        _require(
            type(row) is dict
            and row.keys() == _FIELDS | {"collect_ns", "collected"}
            and all(type(row[k]) is int and row[k] >= 0 for k in _FIELDS)
            and row["step"] == step
            and all(
                type(row[k]) is list and len(row[k]) == n
                for k in ("collect_ns", "collected")
            )
            and all(type(v) is int and v > 0 for v in row["collect_ns"])
            and all(type(v) is int and v >= 0 for v in row["collected"])
            and gen2 <= row["gen2_before"] <= row["gen2_after"] - n
            and row["rss_bytes"] > 0
            and 0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"]
            and row["peak_allocated_bytes"] >= allocated
            and row["peak_reserved_bytes"] >= reserved
            and (row["transition_ns"] > 0) == (freeze and step in (220, 400))
        )
        # Refcount deallocation can shrink the permanent generation.
        before, after = row["before"], row["after"]
        _require(
            (before > 0) == (freeze and step > 220)
            and (after > 0) == (freeze and step < 400)
            and before <= frozen
            and (step == 220 or after <= before)
        )
        gen2, frozen = row["gen2_after"], after
        allocated, reserved = row["peak_allocated_bytes"], row["peak_reserved_bytes"]
        counts.append([step, gen2, *row["collected"]])
    original = dict(
        rank=rank, scheduled=True, thresholds=list(clean.THRESHOLDS), counts=counts
    )
    _require(clean.validate(original, rank, True)["residual"] == 0)
    return original


def _policy():
    _require(
        gc.isenabled() and gc.get_threshold() == clean.THRESHOLDS and not gc.garbage
    )
    return gc.get_freeze_count()


def _memory(device):
    import torch

    with open("/proc/self/statm", "rb") as stat:
        rss = int(stat.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    return dict(
        rss_bytes=rss,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
    )


def measure(path, rank, directory, scheduled, metrics, pilot, *, freeze):
    _require(
        type(rank) is int
        and rank in range(8)
        and scheduled is True
        and type(freeze) is bool
        and _policy() == 0
    )
    rows = []
    owned = False

    def sample(step, device):
        nonlocal owned
        before = _policy()
        _require(
            (before > 0) == owned == (freeze and step > 220)
            and (not rows or before <= rows[-1]["after"])
        )
        gen2 = gc.get_stats()[2]["collections"]
        transition = 0
        if freeze and step == 400:
            start = perf_counter_ns()
            gc.unfreeze()
            transition = perf_counter_ns() - start
            _require(gc.get_freeze_count() == 0)
            owned = False

        durations, collected = [], []
        for _ in range(clean.count(step, True)):
            start = perf_counter_ns()
            freed = gc.collect(2)
            durations.append(perf_counter_ns() - start)
            collected.append(freed)

        if freeze and step == 220:
            _require(_policy() == 0)
            # Own cleanup even if freeze raises after changing the GC state.
            owned = True
            start = perf_counter_ns()
            gc.freeze()
            transition = perf_counter_ns() - start
        after = _policy()
        _require((after > 0) == owned and (step == 220 or after <= before))
        rows.append(
            dict(
                step=step,
                before=before,
                after=after,
                transition_ns=transition,
                collect_ns=durations,
                collected=collected,
                gen2_before=gen2,
                gen2_after=gc.get_stats()[2]["collections"],
                **_memory(device),
            )
        )

    class Metrics(metrics.UpdateMetrics):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            step = trainer.global_step
            if step in clean.POINTS:
                _require(
                    step == self.step + 1 == batch_idx + 201 == 220 + 12 * len(rows)
                )
                sample(step, self.device)
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)

    try:
        with patch.object(metrics, "UpdateMetrics", Metrics):
            clean.receive_rank.run(
                path,
                rank,
                "candidate-receive",
                directory,
                metrics,
                pilot,
                clean.queue_thread,
            )
    finally:
        if owned and gc.get_freeze_count():
            gc.unfreeze()
            _require(gc.get_freeze_count() == 0)
    _require(not owned and _policy() == 0)
    data = dict(rank=rank, freeze=freeze, rows=rows)
    original = validate(data, rank, freeze)
    for name, payload in (("gc-counts", original), ("freeze-counts", data)):
        with (directory / f"{name}.json").open("x") as stream:
            json.dump(payload, stream, allow_nan=False)
