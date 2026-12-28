"""Check real averaged gradients during a short candidate trace.

Install after the rank's normal instrumentation. This adds one flat FP32 copy
and reference arithmetic for each update, so keep it out of timing runs.
"""

from functools import wraps
from unittest.mock import patch

import torch


def _verify(params, sums):
    """Compare one parameter at a time using stock active-count division."""
    n = len(params)
    elements = sum(p.numel() for p in params)
    if not n or not sums or sums[0].ndim != 0 or sums[0].dtype != torch.int64:
        raise AssertionError("Expected a scalar sample count and trainable parameters")
    samples = int(sums[0].item())
    if samples == 0 and len(sums) == 1:
        # Stock exits after the first SUM, clearing any stale gradients.
        counts = [0] * n
    elif samples > 0 and len(sums) == 3:
        active, flat = sums[1:]
        if (
            active.shape != (n,)
            or active.dtype != torch.int64
            or flat.shape != (elements,)
            or flat.dtype != torch.float32
        ):
            raise AssertionError("Unexpected active counts or flattened gradient")
        counts = active.tolist()
        if min(counts) < 0 or max(counts) > samples:
            raise AssertionError("Invalid global participation count")
    else:
        raise AssertionError("Unexpected gradient reduction sequence")

    matches = []
    offset = 0
    for i, (p, count) in enumerate(zip(params, counts, strict=True)):
        grad = p.grad
        if grad is None or grad.shape != p.shape or grad.dtype != p.dtype:
            raise AssertionError(f"Invalid optimizer gradient at index {i}")
        if count:
            # Match stock's out-of-place division by the 0-D device tensor
            # followed by a copy to the parameter's gradient dtype.
            summed = flat.narrow(0, offset, p.numel()).view_as(p)
            expected = (summed / active[i]).to(dtype=grad.dtype)
            matches.append((grad == expected).all() & torch.isfinite(expected).all())
        else:
            matches.append((grad == 0).all())
        offset += p.numel()
    # Only the comparison flags leave the device. Reject nonfinite values too.
    flags = torch.stack(matches).tolist()
    if not all(flags):
        raise AssertionError(f"Gradient mismatch at index {flags.index(False)}")
    zero = counts.count(0)
    full = counts.count(samples) if samples else 0
    return dict(
        parameters=n,
        elements=elements,
        samples=samples,
        zero=zero,
        sparse=n - zero - full,
        full=full,
        reductions=len(sums),
        exact=1,
    )


def install(pl_module, trainer):
    """Return a list receiving one integer-only receipt per verified update."""
    manager = pl_module.grad_manager
    original = manager._sync_and_average_grads
    receipts = []

    @wraps(original)
    @torch.no_grad()
    def verified():
        step = int(trainer.global_step) + 1
        rank = int(trainer.global_rank)
        strategy = trainer.strategy
        reduce = strategy.reduce
        params = [p for _, p in sorted(manager._params_to_update.items())]
        sums = []

        @wraps(reduce)
        def observe(value, *, reduce_op):
            if reduce_op != torch.distributed.ReduceOp.SUM or len(sums) >= 3:
                raise AssertionError("Unexpected gradient collective")
            result = reduce(value, reduce_op=reduce_op)
            # The candidate divides the last result in place. Snapshot the
            # actual return on the same stream before giving it to the caller.
            sums.append(result.detach().clone())
            return result

        with patch.object(strategy, "reduce", observe):
            result = original()
        receipts.append(dict(rank=rank, step=step, **_verify(params, sums)))
        return result

    manager._sync_and_average_grads = verified
    return receipts
