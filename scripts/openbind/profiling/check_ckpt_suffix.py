"""CPU parity check for ckpt-suffix.patch on a clean checkout.

Run python -B -m scripts.openbind.profiling.check_ckpt_suffix. The stack sees
the real 384-token guard. Each block computes on eight synthetic tokens with
native CPU kernels and pads its outputs. GPU dispatch, peak memory and timings
must be checked separately with the real cuEq workload.
"""

import importlib.util
import io
import json
import shutil
import subprocess
import tempfile
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from openfold3.core.model.latent import pairformer as stock


def candidate():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "openfold3/core/model/latent/pairformer.py"
        path.parent.mkdir(parents=True)
        shutil.copyfile(stock.__file__, path)
        delta = Path(__file__).resolve().with_name("ckpt-suffix.patch")
        subprocess.run(["git", "apply", delta], cwd=tmp, check=True)
        spec = importlib.util.spec_from_file_location("ckpt_suffix", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


class TinyBlock(nn.Module):
    """Limit cubic CPU operations while preserving checkpoint boundaries."""

    def __init__(self, block):
        super().__init__()
        self.block = block
        self.calls = 0

    def forward(self, s, z, single_mask, pair_mask, **options):
        self.calls += 1
        pad = s.shape[-2] - 8
        options["use_cueq_triangle_kernels"] = False
        s, z = self.block(
            s[:, :8],
            z[:, :8, :8],
            single_mask=single_mask[:, :8],
            pair_mask=pair_mask[:, :8, :8],
            **options,
        )
        return F.pad(s, (0, 0, 0, pad)), F.pad(z, (0, 0, 0, pad, 0, pad))


def fixture():
    stack = stock.PairFormerStack(
        c_s=8,
        c_z=4,
        c_hidden_pair_bias=4,
        no_heads_pair_bias=2,
        c_hidden_mul=4,
        c_hidden_pair_att=2,
        no_heads_pair=2,
        no_blocks=48,
        transition_type="swiglu",
        transition_n=2,
        pair_dropout=0.25,
        fuse_projection_weights=False,
        blocks_per_ckpt=1,
        inf=1e5,
        use_reentrant=False,
    )
    stack.blocks = nn.ModuleList(TinyBlock(block) for block in stack.blocks)
    # Avoid zero-initialized output projections hiding a dropout mismatch.
    with torch.no_grad():
        for weight in stack.parameters():
            weight.uniform_(-0.25, 0.25)
    return stack.train()


def inputs(n, seed):
    generator = torch.Generator().manual_seed(seed)
    s = torch.randn(1, n, 8, generator=generator, requires_grad=True)
    z = torch.randn(1, n, n, 4, generator=generator, requires_grad=True)
    mask = torch.zeros(1, n)
    mask[:, :7] = 1
    return s, z, mask, mask.unsqueeze(-1) * mask.unsqueeze(-2)


def trial(module, stack, tensors, seed, retained):
    for block in stack.blocks:
        block.calls = 0
    torch.random.default_generator.manual_seed(seed)
    before = torch.get_rng_state()
    stdout = io.StringIO()
    with redirect_stdout(stdout):
        s, z = module.PairFormerStack.forward(
            stack, *tensors, use_cueq_triangle_kernels=True
        )
        after = torch.get_rng_state()
        loss = s.square().mean() + z.square().mean()
        grads = torch.autograd.grad(loss, (*tensors[:2], *stack.parameters()))
    if torch.equal(before, after) or not torch.equal(after, torch.get_rng_state()):
        raise AssertionError("Expected dropout and RNG-preserving recomputation")
    if [b.calls for b in stack.blocks] != [2] * (48 - retained) + [1] * retained:
        raise AssertionError("Unexpected block recomputation count")
    if not all(grad.count_nonzero() for grad in grads[:2]):
        raise AssertionError("Expected gradients for both inputs")
    return (s.detach(), z.detach(), *grads, after), stdout.getvalue()


def exact(left, right):
    for a, b in zip(left, right, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype or not torch.isfinite(a).all():
            raise AssertionError("Invalid output or gradient")
        aa, bb = (x.contiguous().reshape(-1).view(torch.uint8) for x in (a, b))
        if not torch.equal(aa, bb):
            raise AssertionError("Outputs, gradients or RNG differ")


def fallback(module, stack):
    """Check the original single-call schedule outside the candidate scope."""
    blocks = stack.blocks
    tests = (
        dict(training=False),
        dict(grad=False),
        dict(tokens=320),
        dict(tokens=640),
        dict(cueq=False),
        dict(count=4),
        dict(chunk=2),
        dict(chunk=None),
        dict(reentrant=True),
    )
    for case in tests:
        grad = case.get("grad", True)
        stack.train(case.get("training", True))
        stack.blocks = blocks[: case.get("count", 48)]
        stack.blocks_per_ckpt = case.get("chunk", 1)
        stack.use_reentrant = case.get("reentrant", False)
        data = inputs(case.get("tokens", 384), 19)
        with (
            torch.set_grad_enabled(grad),
            patch.object(
                module, "checkpoint_blocks", return_value=data[:2]
            ) as dispatch,
        ):
            module.PairFormerStack.forward(
                stack, *data, use_cueq_triangle_kernels=case.get("cueq", True)
            )
        dispatch.assert_called_once()
        args, kwargs = dispatch.call_args
        if (
            len(args[0]) != len(stack.blocks)
            or kwargs["blocks_per_ckpt"] != (stack.blocks_per_ckpt if grad else None)
            or kwargs["use_reentrant"] != stack.use_reentrant
        ):
            raise AssertionError("Fallback schedule changed")
    return len(tests)


def main():
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(43)
    module = candidate()
    stack = fixture()
    marker = "OF3_CKPT_SUFFIX rank=0 tokens=384 blocks=48 checkpointed=32 retained=16\n"
    for i, seed in enumerate((137, 982)):
        data = inputs(384, seed)
        reference, stock_text = trial(stock, stack, data, seed, 0)
        actual, candidate_text = trial(module, stack, data, seed, 16)
        exact(reference, actual)
        if stock_text or candidate_text != (marker if i == 0 else ""):
            raise AssertionError("Dispatch marker missing or repeated")
    cases = fallback(module, stack)
    print(
        json.dumps(
            dict(
                device="cpu",
                active_tokens=8,
                blocks=48,
                cases=2,
                stock_recomputed=48,
                candidate_recomputed=32,
                parameter_gradients=len(actual) - 5,
                byte_exact=True,
                rng_exact=True,
                fallback_cases=cases,
            )
        )
    )


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="CUDA is not available.*")
        main()
