"""Check two efficient attention calls per update using live upstream gradients.

Only the first and one rotating forward result get tensor hooks. Detached
copies survive until batch end for local VJPs outside checkpointing. These
checks compare two implementations at the same inputs and incoming gradient.
They do not compare the gradients of two independently trained models.
"""

import math
from functools import wraps
from importlib import import_module
from inspect import unwrap
from unittest.mock import patch

from scripts.openbind.profiling import verify_bias_sdpa as base

TENSORS, LIMIT, require = base.TENSORS, base.LIMIT, base.require


def positions(rank, step):
    """One-based forward positions. The 40 draws cycle over positions 2 to 24."""
    require(
        type(rank) is int
        and rank in range(8)
        and type(step) is int
        and step in range(201, 206)
    )
    return 1, 2 + ((step - 201) * 8 + rank) % 23


def _validate_row(row, rank, step):
    counts = dict(
        rank=rank,
        step=step,
        forward=24,
        recompute=24,
        efficient=48,
        sampled=2,
        vjp_forward=2,
        vjp_backward=2,
        rng_equal=1,
    )
    require(
        type(row) is dict
        and row.keys() == counts.keys() | {"samples"}
        and all(type(row[k]) is int and row[k] == n for k, n in counts.items())
        and type(row["samples"]) is list
        and len(row["samples"]) == 2
    )
    for position, sample in zip(positions(rank, step), row["samples"], strict=True):
        require(
            type(sample) is dict
            and sample.keys()
            == {"position", "dy_l2", "output_equal", "relative_l2", "max_abs"}
            and type(sample["position"]) is int
            and sample["position"] == position
            and type(sample["output_equal"]) is int
            and sample["output_equal"] == 1
            and type(sample["dy_l2"]) is float
            and math.isfinite(sample["dy_l2"])
            and sample["dy_l2"] > 0
        )
        for field in ("relative_l2", "max_abs"):
            values = sample[field]
            require(
                type(values) is dict
                and values.keys() == set(TENSORS)
                and all(
                    type(x) is float and math.isfinite(x) and x >= 0
                    for x in values.values()
                )
            )
        for name in TENSORS:
            error = sample["relative_l2"][name]
            maximum = sample["max_abs"][name]
            require((error == 0) == (maximum == 0))
            if error > LIMIT:
                raise ValueError(
                    f"SDPA rank {rank} step {step} position {position} {name} "
                    f"relative L2 {error:.9g} exceeded {LIMIT}, "
                    f"max abs {maximum:.9g}, upstream L2 {sample['dy_l2']:.9g}"
                )


def validate(rows, rank):
    """Validate the anonymous five-step proof using only the standard library."""
    require(type(rows) is list and len(rows) == 5)
    for step, row in enumerate(rows, 201):
        _validate_row(row, rank, step)


class _Sample:
    def __init__(self, args, result):
        self.args = tuple(x.detach().clone() for x in args)
        self.live = result.detach().clone()
        self.dy = None

    def capture(self, dy):
        import torch

        require(
            self.dy is None
            and torch._C._current_graph_task_id() >= 0
            and dy.device == self.live.device
            and dy.dtype == self.live.dtype
            and dy.shape == self.live.shape
            and dy.layout == torch.strided
        )
        # Returning None preserves the original gradient and its layout.
        self.dy = dy.detach().clone()


def _compare(sample, efficient, stock):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    live, dy = sample.live, sample.dy
    require(dy is not None and not dy.requires_grad and dy.grad_fn is None)
    device = live.device
    fwd, bwd = base._ops()

    class Backend(TorchDispatchMode):
        forward = backward = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            self.forward += int(func is fwd)
            self.backward += int(func is bwd)
            return result

    def vjp(fn):
        q, k, v, mask, bias = [x.detach() for x in sample.args]
        leaves = (q, k, v, bias)
        for x in leaves:
            x.requires_grad_()
        y = fn(q, k, v, mask, bias)
        base._output(y, q)
        return y.detach(), *torch.autograd.grad(y, leaves, dy)

    def reference(q, k, v, mask, bias):
        return stock(q, k, v, [mask, bias], use_high_precision=True, training=False)

    with (
        torch.random.fork_rng(devices=[device.index] if live.is_cuda else []),
        torch.enable_grad(),
        torch.autocast(device.type, enabled=False),
    ):
        before = base._rng(device)
        norm = torch.linalg.vector_norm(dy, dtype=torch.float64).item()
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError(f"Invalid SDPA upstream L2 {norm:.9g}")
        expected = vjp(reference)
        require(base._rng(device) == before)
        backend = Backend()
        with backend:
            actual = vjp(efficient)
        require(backend.forward == backend.backward == 1)
        require(torch.equal(actual[0], live))
        errors = base._errors(expected, (live, *actual[1:]))
        require(base._rng(device) == before)
    return dict(dy_l2=norm, output_equal=1, **errors), backend.forward, backend.backward


class Observer:
    def __init__(self, module, rank):
        import torch

        self.rank, self.next_step = rank, 201
        self.selected = positions(rank, self.next_step)
        self.forward = self.recompute = self.efficient = 0
        self.samples, self.handles = {}, []
        self.original = module._efficient_sdpa
        require(not getattr(self.original, "_sdpa_observed", False))
        self.stock = unwrap(module._attention)

        @wraps(self.original)
        def checked(query, key, value, mask, bias):
            args = (query, key, value, mask, bias)
            require(torch.is_grad_enabled() and self.next_step <= 205)
            base._inputs(module, args)
            self.efficient += 1
            forward = torch._C._current_graph_task_id() < 0
            if forward:
                self.forward += 1
            else:
                self.recompute += 1
            # Count entries before a possible non-reentrant checkpoint stop.
            before = base._rng(query.device)
            try:
                result = self.original(*args)
            finally:
                require(base._rng(query.device) == before)
            base._output(result, query)
            if forward and self.forward in self.selected:
                sample = self.samples[self.forward] = _Sample(args, result)
                self.handles.append(result.register_hook(sample.capture))
            return result

        checked._sdpa_observed = True
        self.hook = patch.object(module, "_efficient_sdpa", checked)
        self.hook.start()

    def _unhook(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def finish_step(self, step):
        import torch

        self._unhook()
        samples, self.samples = self.samples, {}
        require(
            self.hook is not None
            and type(step) is int
            and step == self.next_step <= 205
            and self.forward == self.recompute == 24
            and self.efficient == 48
            and tuple(samples) == self.selected
            and torch._C._current_graph_task_id() < 0
        )
        results = []
        forwards = backwards = 0
        for position in self.selected:
            try:
                stats, fwd, bwd = _compare(
                    samples.pop(position), self.original, self.stock
                )
            except ValueError as exc:
                raise ValueError(
                    f"SDPA rank {self.rank} step {step} position {position} {exc}"
                ) from None
            forwards += fwd
            backwards += bwd
            results.append(dict(position=position, **stats))
        row = dict(
            rank=self.rank,
            step=step,
            forward=self.forward,
            recompute=self.recompute,
            efficient=self.efficient,
            sampled=len(results),
            vjp_forward=forwards,
            vjp_backward=backwards,
            rng_equal=1,
            samples=results,
        )
        _validate_row(row, self.rank, step)
        self.forward = self.recompute = self.efficient = 0
        self.next_step += 1
        if self.next_step <= 205:
            self.selected = positions(self.rank, self.next_step)
        return row

    def remove(self):
        self._unhook()
        self.samples.clear()
        if self.hook is not None:
            self.hook.stop()
            self.hook = None


def install(rank):
    return Observer(import_module("openfold3.core.model.primitives.attention"), rank)
