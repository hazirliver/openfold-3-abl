"""Memory at gradient reduction boundaries for a 1×8 or 2×4 five-update prefix.

Each rank flushes its pre-call record before entering a potentially failing
operation. Post-call samples reflect host return, without a device fence.
Peak counters are cumulative. The difference between device use and PyTorch
reservations includes contexts and other allocations as well as NCCL.

Run with the attempt directory and GPUs per node to validate a completed capture.
Only hook installation requires the training environment.
"""

import json
import sys
from contextlib import suppress
from functools import wraps
from pathlib import Path
from threading import get_ident
from time import monotonic_ns
from unittest.mock import patch

_FILE = "reduce-memory.jsonl"
_ELEMENTS = 368_293_788
_PARAMETERS = 4_147
_EXPECTED = (
    ("sum1", "torch.int64", 1, 8),
    ("sum2", "torch.int64", _PARAMETERS, 8),
    ("flatten", "torch.float32", _ELEMENTS, 4),
    ("sum3", "torch.float32", _ELEMENTS, 4),
)
_COUNTERS = (
    "free_bytes",
    "total_bytes",
    "allocated_bytes",
    "peak_allocated_bytes",
    "reserved_bytes",
    "peak_reserved_bytes",
)


def release_once(cuda, device, path):
    """Diagnostic only. On 201 make room before the first large collective."""
    free = cuda.mem_get_info(device)[0]
    reserved = cuda.memory_reserved(device)
    allocated = cuda.memory_allocated(device)
    trigger = free < 8 * 2**30
    started = monotonic_ns()
    if trigger:
        cuda.empty_cache()
    elapsed = monotonic_ns() - started
    with path.open("x") as stream:
        json.dump(
            dict(
                free_bytes=free,
                reserved_bytes=reserved,
                allocated_bytes=allocated,
                triggered=trigger,
                elapsed_ns=elapsed,
            ),
            stream,
        )
    if cuda.mem_get_info(device)[0] < 4 * 2**30:
        raise RuntimeError("Insufficient free memory after first-sum cache check")


def install(pl_module, trainer, out, per_node=4, release=False):
    """Wrap existing markers for this rank without copying or retaining tensors."""
    import torch

    from openfold3.core.utils import grad_manager

    manager = pl_module.grad_manager
    original = manager._sync_and_average_grads
    strategy = trainer.strategy
    rank = int(trainer.global_rank)
    device = torch.cuda.current_device()
    if (
        per_node not in (4, 8)
        or trainer.world_size != 8
        or trainer.local_rank != device
        or device != rank % per_node
    ):
        raise ValueError("Expected eight block-ordered ranks on one or two nodes")
    path = Path(out) / _FILE
    path.touch(exist_ok=False)

    @wraps(original)
    def observed(*args, **kwargs):
        step = int(trainer.global_step) + 1
        if not 201 <= step <= 205:
            raise ValueError("Reduction probe outside the five-update prefix")
        owner = get_ident()
        reduce = strategy.reduce
        flatten = grad_manager._flatten_dense_tensors
        sums = 0
        op = "sync"
        identity = dict(rank=rank, device=device, step=step)

        def sample(phase, values):
            first = values[0]
            if any(t.dtype != first.dtype or t.get_device() != device for t in values):
                raise ValueError("Unexpected gradient payload dtype or device")
            elements = sum(t.numel() for t in values)
            free, total = torch.cuda.mem_get_info(device)
            row = dict(
                **identity,
                op=op,
                phase=phase,
                tensors=len(values),
                dtype=str(first.dtype),
                elements=elements,
                payload_bytes=elements * first.element_size(),
                free_bytes=free,
                total_bytes=total,
                allocated_bytes=torch.cuda.memory_allocated(device),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                reserved_bytes=torch.cuda.memory_reserved(device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            )
            stream.write(json.dumps(row, allow_nan=False) + "\n")

        @wraps(reduce)
        def traced_reduce(value, *, reduce_op):
            nonlocal sums, op
            if get_ident() != owner:
                return reduce(value, reduce_op=reduce_op)
            sums += 1
            op = f"sum{sums}"
            if reduce_op != torch.distributed.ReduceOp.SUM:
                raise ValueError("Expected SUM inside gradient averaging")
            if release and step == 201 and sums == 3:
                if value.numel() != _ELEMENTS or str(value.dtype) != "torch.float32":
                    raise ValueError("Unexpected first large SUM")
                release_once(torch.cuda, device, path.with_name("cache-release.json"))
            sample("pre", (value,))
            result = reduce(value, reduce_op=reduce_op)
            sample("post", (result,))
            return result

        @wraps(flatten)
        def traced_flatten(values):
            nonlocal op
            if get_ident() != owner:
                return flatten(values)
            op = "flatten"
            sample("pre", values)
            result = flatten(values)
            sample("post", (result,))
            return result

        with path.open("a", buffering=1) as stream:
            try:
                with (
                    patch.object(strategy, "reduce", traced_reduce),
                    patch.object(
                        grad_manager, "_flatten_dense_tensors", traced_flatten
                    ),
                ):
                    return original(*args, **kwargs)
            except BaseException as exc:
                # A failed CUDA context may reject even memory queries. Keep
                # the last successful counters and propagate the original error.
                with suppress(OSError):
                    failure = dict(
                        **identity, op=op, phase="error", error=type(exc).__name__
                    )
                    stream.write(json.dumps(failure) + "\n")
                raise

    manager._sync_and_average_grads = observed


def validate(attempt, per_node=4, release=False):
    """Require 8 ordered, complete rank logs and return a portable summary."""
    if per_node not in (4, 8):
        raise ValueError("Expected four or eight local ranks")
    root = Path(attempt)
    files = [root / f"rank-{rank}" / _FILE for rank in range(8)]
    if set(root.glob(f"rank-*/{_FILE}")) != set(files):
        raise ValueError("Expected one reduction memory log per rank")
    events = []
    for rank, path in enumerate(files):
        lines = path.read_text().splitlines()
        if len(lines) != 40:
            raise ValueError(f"Incomplete reduction memory log for rank {rank}")
        total = None
        peak = reserved_peak = 0
        for index, line in enumerate(lines):
            row = json.loads(line)
            step = 201 + index // 8
            op, dtype, elements, width = _EXPECTED[index % 8 // 2]
            phase = ("pre", "post")[index % 2]
            where = f"rank {rank} step {step} {phase} {op}"
            expected = dict(
                rank=rank,
                device=rank % per_node,
                step=step,
                op=op,
                phase=phase,
                tensors=_PARAMETERS if (op, phase) == ("flatten", "pre") else 1,
                dtype=dtype,
                elements=elements,
                payload_bytes=elements * width,
            )
            if (
                not isinstance(row, dict)
                or row.keys() != expected.keys() | set(_COUNTERS)
                or any(
                    type(row[k]) is not type(v) or row[k] != v
                    for k, v in expected.items()
                )
                or any(type(row[k]) is not int for k in _COUNTERS)
            ):
                raise ValueError(f"Invalid reduction event at {where}")
            if total is None:
                total = row["total_bytes"]
            allocated, reserved = row["allocated_bytes"], row["reserved_bytes"]
            if not (
                row["total_bytes"] == total
                and 0 <= row["free_bytes"] <= total
                and 0 < allocated <= reserved <= total
                and max(allocated, peak)
                <= row["peak_allocated_bytes"]
                <= row["peak_reserved_bytes"]
                <= total
                and max(reserved, reserved_peak) <= row["peak_reserved_bytes"]
            ):
                raise ValueError(f"Invalid device memory counters at {where}")
            peak = row["peak_allocated_bytes"]
            reserved_peak = row["peak_reserved_bytes"]
            events.append(row)
    pre_sum3 = [r for r in events if r["op"] == "sum3" and r["phase"] == "pre"]
    result = dict(
        ranks=len(files),
        per_node=per_node,
        first=201,
        last=205,
        updates=len(pre_sum3),
        events=len(events),
        sums=3 * len(pre_sum3),
        flat_elements=_ELEMENTS,
        flat_bytes=4 * _ELEMENTS,
        peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in events),
        peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in events),
        min_free_bytes=min(r["free_bytes"] for r in events),
        pre_sum3_min_free=min(pre_sum3, key=lambda r: r["free_bytes"]),
        first_sum3=[r for r in pre_sum3 if r["step"] == 201],
        max_outside_estimate_bytes=max(
            r["total_bytes"] - r["free_bytes"] - r["reserved_bytes"] for r in events
        ),
    )
    receipt_files = [p.with_name("cache-release.json") for p in files]
    if set(root.glob("rank-*/cache-release.json")) != (
        set(receipt_files) if release else set()
    ):
        raise ValueError("Unexpected cache release coverage")
    if release:
        result["cache_release"] = []
        for path, after in zip(receipt_files, result["first_sum3"], strict=True):
            before = json.loads(path.read_bytes())
            fields = {"free_bytes", "allocated_bytes", "reserved_bytes", "elapsed_ns"}
            if not (
                isinstance(before, dict)
                and before.keys() == fields | {"triggered"}
                and all(type(before[k]) is int and before[k] >= 0 for k in fields)
                and before["triggered"] is (before["free_bytes"] < 8 * 2**30)
                and before["free_bytes"] <= after["total_bytes"]
                and before["allocated_bytes"] == after["allocated_bytes"]
                and after["reserved_bytes"]
                <= before["reserved_bytes"]
                <= after["total_bytes"]
                and after["free_bytes"] >= 4 * 2**30
            ):
                raise ValueError("Invalid cache release record")
            result["cache_release"].append(before)
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            validate(sys.argv[1], int(sys.argv[2]), "--release-first" in sys.argv[3:]),
            indent=2,
        )
    )
