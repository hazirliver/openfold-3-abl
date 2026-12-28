"""Rank-local verification for a single-sample-per-update grad-foreach smoke.

Install after the rank's instrumentation. The independent stock reference
temporarily copies gradients and accumulators (~2.75 GiB for OF3 at FP32).
It synchronizes locally and belongs outside throughput measurements.
"""

import math
from functools import wraps

import torch


def _bytes(t):
    return t.contiguous().reshape(-1).view(torch.uint8)


def _same(actual, expected):
    if actual is None or (actual.shape, actual.dtype, actual.device) != (
        expected.shape,
        expected.dtype,
        expected.device,
    ):
        raise AssertionError("Gradient or accumulator metadata changed")
    return (_bytes(actual) == _bytes(expected)).all()


def _reference(manager, disabled):
    """Reproduce the two stock norm reductions in parameter registration order."""
    params = manager._params_to_update
    if not params or params.keys() != manager.grad_accumulator.keys():
        raise AssertionError("Incomplete gradient accumulator")
    if manager.accum_count or manager.parameter_participation_counts:
        raise AssertionError("Expected one sample per update and a fresh accumulator")
    enabled = [k for k in params if k not in disabled]
    active = [k for k in enabled if params[k].grad is not None]
    coef = None
    clipped = 0
    if active and manager.max_grad_norm is not None:
        norms = [
            torch.linalg.vector_norm(params[k].grad.float(), ord=2) for k in active
        ]
        norm = torch.linalg.vector_norm(torch.stack(norms), ord=2)
        limit = manager._max_norm_tensor
        coef = limit / torch.maximum(norm, limit)
        if not math.isfinite(norm.item()) or not math.isfinite(coef.item()):
            raise AssertionError("Nonfinite gradient norm or scale")
        clipped = int(coef.item() < 1)

    grads = {
        k: p.grad.detach().clone() if p.grad is not None else None
        for k, p in params.items()
    }
    accum = {k: g.detach().clone() for k, g in manager.grad_accumulator.items()}
    for k in active:
        if coef is not None:
            grads[k].mul_(coef.to(params[k].dtype))
        accum[k].add_(grads[k])
    counts = dict.fromkeys(active, 1)
    stats = dict(
        parameters=len(params),
        elements=sum(p.numel() for p in params.values()),
        active=len(active),
        disabled=len(params) - len(enabled),
        missing=len(enabled) - len(active),
        clipped=clipped,
    )
    return grads, accum, counts, stats


def _verify_clip(manager, grads, accum, counts):
    params = manager._params_to_update
    if params.keys() != grads.keys() or manager.grad_accumulator.keys() != accum.keys():
        raise AssertionError("Parameter or accumulator keys changed")
    if manager.accum_count != 1 or manager.parameter_participation_counts != counts:
        raise AssertionError("Incorrect per-sample participation")
    flags = []
    for k, p in params.items():
        if grads[k] is not None:
            flags.append(_same(p.grad, grads[k]))
        elif p.grad is not None:
            raise AssertionError("Previously missing gradient became active")
        flags.append(_same(manager.grad_accumulator[k], accum[k]))
    if not torch.stack(flags).all().item():
        raise AssertionError("Clipped gradient or accumulated bytes differ from stock")


def _verify_reset(manager):
    if manager.accum_count or manager.parameter_participation_counts:
        raise AssertionError("Participation retained after reset")
    params = manager._params_to_update
    if manager.grad_accumulator.keys() != params.keys():
        raise AssertionError("Reset changed accumulator keys")
    flags = []
    for k, g in manager.grad_accumulator.items():
        p = params[k]
        if (g.shape, g.dtype, g.device) != (p.shape, p.dtype, p.device):
            raise AssertionError("Reset changed accumulator metadata")
        flags.append((_bytes(g) == 0).all())
    if not torch.stack(flags).all().item():
        raise AssertionError("Nonzero accumulator bytes after reset")


def install(pl_module, trainer):
    """Return an integer-only receipt list. Append only after verified reset."""
    manager = pl_module.grad_manager
    clip = manager.clip_and_accumulate
    reset = manager.reset_accumulator
    if getattr(clip, "_verify_grad_foreach", False):
        raise RuntimeError("Gradient verification already installed")
    pending = None
    receipts = []

    @wraps(clip)
    @torch.no_grad()
    def checked_clip(logging_info=None, disabled_params=None):
        nonlocal pending
        if pending is not None:
            raise AssertionError("Missing reset before the next sample")
        step = int(trainer.global_step) + 1
        grads, accum, counts, stats = _reference(manager, disabled_params or set())
        result = clip(logging_info=logging_info, disabled_params=disabled_params)
        _verify_clip(manager, grads, accum, counts)
        pending = dict(rank=int(trainer.global_rank), step=step, **stats)
        return result

    @wraps(reset)
    @torch.no_grad()
    def checked_reset():
        nonlocal pending
        row, pending = pending, None
        result = reset()
        # The runner also resets on exceptions before the optimizer step.
        # Let that cleanup proceed without issuing a success receipt.
        if row is not None and row["step"] == int(trainer.global_step):
            _verify_reset(manager)
            receipts.append(dict(**row, reset=1, exact=1))
        return result

    checked_clip._verify_grad_foreach = True
    manager.clip_and_accumulate = checked_clip
    manager.reset_accumulator = checked_reset
    return receipts
