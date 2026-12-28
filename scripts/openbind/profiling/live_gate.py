"""Instrument the 48 trunk pair transitions in one private training trial.

Compare the BF16 activation and both input derivatives on the actual first
update, then count forward, recompute and backward calls at every update.
The reference products use exactly the incoming gradient and do not run
a second model forward or change the training randomness.
"""

from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

BLOCKS = 48


def require(predicate):
    if not predicate:
        raise ValueError("Unexpected live BF16 gate dispatch")


def validate(rows, recycles=None):
    require(len(rows) == 200 and (recycles is None or len(recycles) == 200))
    for i, row in enumerate(rows):
        require(
            row["step"] == 201 + i
            and type(row["passes"]) is int
            and 2 <= row["passes"] <= 5
            and row["backwards"] == BLOCKS
            and row["forward_checks"] == (BLOCKS * row["passes"] if not i else 0)
            and row["backward_checks"] == (BLOCKS if not i else 0)
        )
        if recycles is not None:
            require(row["passes"] == 2 + recycles[i])
    require(sum(r["passes"] for r in rows) == 687)


def install(stack, model, rows):
    import torch

    from scripts.openbind.profiling.gate_precise import Gate

    counts = [0] * BLOCKS
    backwards = 0
    checked = [0, 0]

    class Verified(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, b):
            result = Gate.forward(ctx, a, b)
            if not rows:
                expected = torch.nn.functional.silu(a) * b
                require(
                    torch.equal(expected.view(torch.int16), result.view(torch.int16))
                )
                checked[0] += 1
            return result

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, upstream):
            nonlocal backwards
            # A checkpoint's saved tensors can only be unpacked once.
            if not rows:
                a, b = ctx.saved_tensors
                saved = SimpleNamespace(saved_tensors=(a, b))
                da, db = Gate.backward(saved, upstream)
                grad = torch.ops.aten.silu_backward.default(upstream * b, a)
                require(torch.equal(grad.view(torch.int16), da.view(torch.int16)))
                other = upstream * torch.nn.functional.silu(a)
                require(torch.equal(other.view(torch.int16), db.view(torch.int16)))
                checked[1] += 1
            else:
                da, db = Gate.backward(ctx, upstream)
            backwards += 1
            return da, db

    def gate(module, index, x, use_kernel=False):
        require(not use_kernel and x.shape[-1] == 128 and x.numel() == 768 * 768 * 128)
        counts[index] += 1
        return Verified.apply(module.linear_a(x), module.linear_b(x))

    blocks = model.pairformer_stack.blocks
    require(len(blocks) == BLOCKS)
    for i, block in enumerate(blocks):
        module = block.pair_stack.pair_transition.swiglu
        require(module.c_in == 128 and module.c_out == 512)
        stack.enter_context(patch.object(module, "forward", partial(gate, module, i)))

    def finish(step):
        nonlocal backwards
        require(
            step == 201 + len(rows) and len(set(counts)) == 1 and backwards == BLOCKS
        )
        rows.append(
            dict(
                step=step,
                passes=counts[0],
                backwards=backwards,
                forward_checks=checked[0],
                backward_checks=checked[1],
            )
        )
        counts[:] = [0] * BLOCKS
        checked[:] = [0, 0]
        backwards = 0

    return finish
