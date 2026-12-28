"""Observe one gradient sync during the 768 attention retention diagnostic.

The six allocator readings bracket host calls. They do not fence CUDA or
measure device completion. Peak counters are cumulative. The samples cannot
rule out a smaller amount of free HBM between host observations.
"""

import inspect
from contextlib import ExitStack
from functools import wraps
from threading import get_ident
from unittest.mock import patch

from scripts.openbind.profiling import tpf_slot_observer as slots

# Stock GradManager and the three payloads in the 768 reduction probe (9148).
MANAGER = "03b9f887b203a9841a248346bfd4bf80e58d716dc4d8389b7c955cb6c484aeca"
SYNC = "_sync_and_average_grads"
PARAMETERS = 4_147
ELEMENTS = 368_293_788
POINTS = tuple(f"sum{i}_{phase}" for i in (1, 2, 3) for phase in ("pre", "post"))
FIELDS = ("free", "allocated", "reserved", "peak_allocated", "peak_reserved")
FIXED = dict(
    version=1,
    parameters=PARAMETERS,
    flat_elements=ELEMENTS,
    flat_bytes=4 * ELEMENTS,
    reductions=3,
    memory_samples=6,
    alloc_retries=0,
    ooms=0,
)


def require(ok):
    if not ok:
        raise ValueError("Invalid gradient collective observation")


def _check(values, total, peak, capacity):
    free, used, reserved, high, limit = values
    require(
        75 * slots.GIB <= total <= 81 * slots.GIB
        and slots.HEADROOM <= free <= total - reserved
        and FIXED["flat_bytes"] <= used <= reserved
        and max(used, peak) <= high <= limit
        and max(reserved, capacity) <= limit <= total - slots.HEADROOM
    )


def _keys(point):
    return [f"{point}_{field}_bytes" for field in FIELDS]


def validate(proof):
    """Validate the anonymous integer-only receipt without importing torch."""
    expected = FIXED.keys() | {
        "total_bytes",
        "min_free_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
        *(k for p in POINTS for k in _keys(p)),
    }
    require(
        type(proof) is dict
        and proof.keys() == expected
        and all(type(v) is int for v in proof.values())
        and all(proof[k] == v for k, v in FIXED.items())
    )
    minimum = total = proof["total_bytes"]
    peak = capacity = 0
    for point in POINTS:
        values = [proof[k] for k in _keys(point)]
        _check(values, total, peak, capacity)
        minimum = min(minimum, values[0])
        peak, capacity = values[-2:]
    require(
        proof["min_free_bytes"] == minimum
        and proof["peak_allocated_bytes"] == peak
        and proof["peak_reserved_bytes"] == capacity
    )
    return proof


def _bound(instance, name):
    # Preserve the instance marker installed by trace_rank.instrument.
    call = getattr(instance, name)
    bound = inspect.unwrap(call, stop=inspect.ismethod)
    require(
        inspect.ismethod(bound)
        and bound.__self__ is instance
        and bound.__func__ is getattr(type(instance), name)
        and not getattr(call, "_slot_observed", False)
    )
    return call


class _Probe:
    def __init__(self, manager, strategy, device):
        import torch

        self.hooks = ExitStack()
        self.device = device
        self.row = dict(FIXED)
        self.started = self.done = self.closed = False
        self.samples = 0
        owner = get_ident()
        original = _bound(manager, SYNC)
        reduce = _bound(strategy, "reduce")

        @wraps(original)
        def observed():
            try:
                # The manager moves to the device inside the first training step.
                require(
                    get_ident() == owner
                    and not self.started
                    and not self.closed
                    and manager._trainer.strategy is strategy
                    and strategy.reduce == reduce
                    and manager.device == device
                    and torch.cuda.current_device() == device.index
                )
                self.started = True
                params = manager._params_to_update.values()
                require(
                    len(params) == len({id(p) for p in params}) == PARAMETERS
                    and all(
                        isinstance(p, torch.nn.Parameter)
                        and p.requires_grad
                        and p.device == device
                        and p.dtype == torch.float32
                        for p in params
                    )
                )
                elements = sum(p.numel() for p in params)
                require(elements == ELEMENTS)
                payloads = (
                    ((), torch.int64),
                    ((len(params),), torch.int64),
                    ((elements,), torch.float32),
                )

                def tensor(value, shape, dtype):
                    require(
                        isinstance(value, torch.Tensor)
                        and value.device == device
                        and value.dtype == dtype
                        and value.shape == shape
                        and value.layout == torch.strided
                        and value.is_contiguous()
                        and not value.requires_grad
                    )

                @wraps(reduce)
                def measure(value, *, reduce_op):
                    require(
                        get_ident() == owner
                        and not self.closed
                        and self.samples in (0, 2, 4)
                        and reduce_op == torch.distributed.ReduceOp.SUM
                        and not torch.is_grad_enabled()
                        and torch.cuda.current_device() == device.index
                    )
                    shape, dtype = payloads[self.samples // 2]
                    tensor(value, shape, dtype)
                    self.sample()
                    result = reduce(value, reduce_op=reduce_op)
                    self.sample()
                    tensor(result, shape, dtype)
                    return result

                with patch.object(strategy, "reduce", measure):
                    result = original()
                    require(strategy.reduce is measure and self.samples == 6)
                self.done = True
                return result
            except BaseException:
                self.remove()
                raise

        observed._slot_observed = True
        self.hooks.enter_context(patch.object(manager, SYNC, observed))

    def sample(self):
        sample = slots._memory(self.device)
        require(len(sample) == 8 and all(type(v) is int for v in sample))
        free, total, used, reserved, peak, capacity, retries, ooms = sample
        row = self.row
        require(retries == ooms == 0 and total == row.setdefault("total_bytes", total))
        values = (free, used, reserved, peak, capacity)
        _check(
            values,
            total,
            row.get("peak_allocated_bytes", 0),
            row.get("peak_reserved_bytes", 0),
        )
        row.update(zip(_keys(POINTS[self.samples]), values, strict=True))
        row.update(
            min_free_bytes=min(row.get("min_free_bytes", free), free),
            peak_allocated_bytes=peak,
            peak_reserved_bytes=capacity,
        )
        self.samples += 1

    def remove(self):
        self.closed = True
        self.hooks.close()

    def close(self):
        try:
            require(self.done and not self.closed)
            return validate(self.row)
        finally:
            self.remove()


def install(manager, strategy, device):
    """Attach to one manager for one rank and update. Remove on abort."""
    import torch
    from pytorch_lightning.strategies import DDPStrategy

    from openfold3.core.utils import grad_manager

    slots._pin(grad_manager, MANAGER)
    require(
        type(manager) is grad_manager.PerSampleGradManager
        and type(strategy) is DDPStrategy
        and manager._trainer.strategy is strategy
        and manager._trainer.world_size == 8
        and torch.__version__ == "2.10.0+cu128"
        and isinstance(device, torch.device)
        and device.type == "cuda"
        and device.index
        == torch.cuda.current_device()
        == manager._trainer.global_rank
        == manager._trainer.local_rank
        in range(8)
        and torch.cuda.get_device_capability(device) == (9, 0)
        and torch.cuda.get_device_name(device) == "NVIDIA H100 80GB HBM3"
    )
    return _Probe(manager, strategy, device)
