"""Validate the five-update efficient-attention smoke on each trainer rank.

Count entries to the backend-restricted helper. Checkpoint recomputation can
stop before its return. Only detached copies of one forward per update survive
until batch end, where the stock and efficient VJPs run outside checkpointing.
"""

import math
from functools import wraps
from importlib import import_module
from inspect import unwrap
from unittest.mock import patch

TENSORS = ("output", "query", "key", "value", "bias")
LIMIT = 0.002


def require(ok):
    if not ok:
        raise ValueError("Invalid efficient attention smoke evidence")


def _validate_row(row, rank, step):
    counts = dict(
        rank=rank,
        step=step,
        forward=24,
        recompute=24,
        efficient=48,
        sampled=1,
        vjp_forward=1,
        vjp_backward=1,
        rng_equal=1,
    )
    require(
        type(row) is dict
        and row.keys() == counts.keys() | {"relative_l2", "max_abs"}
        and all(type(row[k]) is int and row[k] == v for k, v in counts.items())
    )
    for field in ("relative_l2", "max_abs"):
        values = row[field]
        require(
            type(values) is dict
            and values.keys() == set(TENSORS)
            and all(
                type(v) is float and math.isfinite(v) and v >= 0
                for v in values.values()
            )
        )
    for name in TENSORS:
        error = row["relative_l2"][name]
        require((error == 0) == (row["max_abs"][name] == 0))
        if error > LIMIT:
            raise ValueError(f"SDPA {name} relative L2 {error:.6g} exceeded {LIMIT}")


def validate(rows, rank):
    """Validate only the anonymous scalar receipts. No torch import required."""
    require(
        type(rank) is int and rank in range(8) and type(rows) is list and len(rows) == 5
    )
    for step, row in enumerate(rows, 201):
        _validate_row(row, rank, step)


def _inputs(module, args):
    import torch

    # The pinned layout guard checks all five shapes, strides, devices, dtypes
    # and grad flags. The nested FP32 AMP region can keep autocast enabled.
    require(
        args[0].is_cuda
        and module._shared_sdpa_layout(*args)
        and (
            not torch.is_autocast_enabled("cuda")
            or torch.get_autocast_dtype("cuda") == torch.float32
        )
        and torch.get_float32_matmul_precision() == "high"
    )


def _output(y, query):
    import torch

    require(
        y.requires_grad
        and y.grad_fn is not None
        and y.shape == query.shape
        and y.dtype == query.dtype == torch.float32
        and y.device == query.device
    )


def _rng(device):
    import torch

    states = [torch.get_rng_state()]
    if device.type == "cuda":
        states.append(torch.cuda.get_rng_state(device))
    return tuple(bytes(t.tolist()) for t in states)


def _ops():
    from torch import ops

    return (
        ops.aten._scaled_dot_product_efficient_attention.default,
        ops.aten._scaled_dot_product_efficient_attention_backward.default,
    )


def _errors(expected, actual):
    import torch

    relative, maximum = {}, {}
    for k, x, y in zip(TENSORS, expected, actual, strict=True):
        require(
            x.shape == y.shape
            and x.device == y.device
            and x.dtype == y.dtype == torch.float32
        )
        size = torch.linalg.vector_norm(x, dtype=torch.float64).item()
        require(math.isfinite(size) and size > 0)
        delta = x - y
        relative[k] = torch.linalg.vector_norm(delta, dtype=torch.float64).item() / size
        maximum[k] = delta.abs_().amax().item()
    return dict(relative_l2=relative, max_abs=maximum)


def _compare(sample, efficient, stock):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    args, live = sample
    device = live.device
    fwd, bwd = _ops()

    class Backend(TorchDispatchMode):
        forward = backward = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            self.forward += int(func is fwd)
            self.backward += int(func is bwd)
            return result

    def vjp(fn, dy):
        q, k, v, mask, bias = [x.detach() for x in args]
        leaves = (q, k, v, bias)
        for x in leaves:
            x.requires_grad_()
        y = fn(q, k, v, mask, bias)
        _output(y, q)
        return y.detach(), *torch.autograd.grad(y, leaves, dy)

    def reference(q, k, v, mask, bias):
        return stock(q, k, v, [mask, bias], use_high_precision=True, training=False)

    # A private generator avoids resetting the trainer's global stream. Fork
    # additionally restores CPU and current-device state on any failed check.
    with (
        torch.random.fork_rng(devices=[device.index] if live.is_cuda else []),
        torch.enable_grad(),
        torch.autocast(device.type, enabled=False),
    ):
        before = _rng(device)
        generator = torch.Generator(device=device).manual_seed(42)
        dy = torch.randn(
            live.shape, device=device, dtype=live.dtype, generator=generator
        )
        # Run the larger reference first so only its four gradients and output
        # overlap the smaller efficient backward. Neither graph is retained.
        expected = vjp(reference, dy)
        require(_rng(device) == before)
        backend = Backend()
        with backend:
            actual = vjp(efficient, dy)
        require(
            backend.forward == backend.backward == 1
            and torch.equal(actual[0], live)
            and _rng(device) == before
        )
        errors = _errors(expected, (live, *actual[1:]))
    return dict(
        sampled=1,
        vjp_forward=backend.forward,
        vjp_backward=backend.backward,
        rng_equal=1,
        **errors,
    )


class Observer:
    def __init__(self, module, rank):
        import torch

        require(type(rank) is int and rank in range(8))
        self.rank = rank
        self.next_step = 201
        self.forward = self.recompute = self.efficient = 0
        self.sample = None
        self.original = module._efficient_sdpa
        require(not getattr(self.original, "_sdpa_observed", False))
        # Skip any first-batch counting or marker wrappers on detached replays.
        self.stock = unwrap(module._attention)

        @wraps(self.original)
        def checked(query, key, value, mask, bias):
            args = (query, key, value, mask, bias)
            require(torch.is_grad_enabled() and self.next_step <= 205)
            _inputs(module, args)
            self.efficient += 1
            forward = torch._C._current_graph_task_id() < 0
            if forward:
                self.forward += 1
            else:
                self.recompute += 1
            # The pinned inner helper enables only EFFICIENT_ATTENTION.
            # Count before invoking it. Do not catch checkpoint early-stop.
            before = _rng(query.device)
            try:
                result = self.original(*args)
            finally:
                require(_rng(query.device) == before)
            _output(result, query)
            if forward and self.forward == 1:
                self.sample = (
                    tuple(x.detach().clone() for x in args),
                    result.detach().clone(),
                )
            return result

        checked._sdpa_observed = True
        self.hook = patch.object(module, "_efficient_sdpa", checked)
        self.hook.start()

    def finish_step(self, step):
        import torch

        require(
            self.hook is not None
            and type(step) is int
            and step == self.next_step <= 205
            and self.forward == self.recompute == 24
            and self.sample is not None
            and torch._C._current_graph_task_id() < 0
        )
        sample, self.sample = self.sample, None
        row = dict(
            rank=self.rank,
            step=step,
            forward=self.forward,
            recompute=self.recompute,
            efficient=self.efficient,
            **_compare(sample, self.original, self.stock),
        )
        _validate_row(row, self.rank, step)
        self.forward = self.recompute = self.efficient = 0
        self.next_step += 1
        return row

    def remove(self):
        self.sample = None
        if self.hook is not None:
            self.hook.stop()
            self.hook = None


def install(rank):
    return Observer(import_module("openfold3.core.model.primitives.attention"), rank)
