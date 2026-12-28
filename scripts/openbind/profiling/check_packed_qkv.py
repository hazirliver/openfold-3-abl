"""Exercise packed-qkv.patch without changing the checkout.

Run this module in the OF3 environment from a clean stock checkout.
    python -m scripts.openbind.profiling.check_packed_qkv
    python -m scripts.openbind.profiling.check_packed_qkv --hopper --tokens 384

The CPU test supplies a PyTorch reference attention body through the actual
OF3 Turbo adapter. The Hopper test requires the real TPF provider on both
sides. Neither is a training speed measurement.
"""

import argparse
import importlib.util
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from openfold3.core.model.layers.triangular_attention import TriangleAttention
from scripts.openbind import turbo


def candidate_class():
    """Load only the candidate triangle module, with ordinary stock imports."""
    here = Path(__file__).resolve()
    rel = Path("openfold3/core/model/layers/triangular_attention.py")
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / rel
        target.parent.mkdir(parents=True)
        shutil.copyfile(here.parents[3] / rel, target)
        subprocess.run(
            ["git", "apply", str(here.with_name("packed-qkv.patch"))],
            cwd=directory,
            check=True,
        )
        spec = importlib.util.spec_from_file_location("packed_triangle", target)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.TriangleAttention


class ReferenceAttention:
    @staticmethod
    def is_triangle_attention_supported(*args):
        return True, ""

    @staticmethod
    def turbo_attention(q, k, v, res_mask, pair_bias):
        # Use float32 for scores and fully masked rows in the CPU reference.
        with torch.autocast("cpu", enabled=False):
            logits = (q.float() @ k.float().transpose(-1, -2)) / q.shape[-1] ** 0.5
            probability = (logits + res_mask + pair_bias).softmax(dim=-1)
            out = probability @ v.float()
        return out.transpose(-2, -3).contiguous().to(q.dtype)


def compare(candidate, n, starting, device, mixed, provider):
    stock = TriangleAttention(128, 32, 4, starting=starting).to(device)
    with torch.no_grad():
        # The stock output and gate initializers can hide a broken projection.
        for p in stock.parameters():
            if p.ndim == 2:
                p.normal_(std=0.08)
    packed = candidate(128, 32, 4, starting=starting).to(device)
    packed.load_state_dict(stock.state_dict(), strict=True)
    if tuple(dict(packed.named_parameters())) != tuple(dict(stock.named_parameters())):
        raise AssertionError("Changed optimizer parameter order")
    x = torch.randn(1, n, n, 128, device=device, requires_grad=True)
    mask = torch.ones(1, n, n, device=device)
    mask[..., -4:] = 0
    mask[:, -4:] = 0
    upstream = torch.randn_like(x) * mask[..., None]
    called = []
    # install() matches only the stock class identity. The patched module
    # here comes from a temporary import, so bind the same wrapper directly.
    for module in (stock, packed):
        module.mha.forward = turbo._attention(module.mha, provider, called.append)

    def evaluate(module):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=mixed):
            output = module(x, mask, transpose_bias=not starting)
        gradients = torch.autograd.grad(output, (x, *module.parameters()), upstream)
        return (output.detach() * mask[..., None], *gradients)

    reference = evaluate(stock)
    projection = packed.mha._packed_qkv

    def check_layout(source):
        result = projection(source)
        for tensor in result:
            if tensor.shape != (1, n, 4, n, 32) or not tensor.is_contiguous():
                raise AssertionError("Invalid QKV kernel layout")
        return result

    with patch.object(packed.mha, "_packed_qkv", wraps=check_layout) as spy:
        actual = evaluate(packed)
        spy.assert_called_once()
        # Scaled calls, cross attention and eval must continue to use stock paths.
        with torch.no_grad():
            for scaled, source in ((True, x), (False, x.clone())):
                torch.testing.assert_close(
                    packed.mha._prep_qkv(x, source, scaled),
                    stock.mha._prep_qkv(x, source, scaled),
                )
            packed.eval()
            torch.testing.assert_close(
                packed.mha._prep_qkv(x, x, False),
                stock.mha._prep_qkv(x, x, False),
            )
        spy.assert_called_once()
    if called != ["turbo_attention"] * 2:
        raise AssertionError(f"Unexpected dispatch {called}")
    errors = {}
    for key, a, b in zip(
        ("output", "input", *dict(stock.named_parameters())),
        reference,
        actual,
        strict=True,
    ):
        norm = a.float().norm()
        if not torch.isfinite(norm) or norm == 0 or not torch.isfinite(b).all():
            raise AssertionError(f"Invalid value in {key}")
        errors[key] = ((a.float() - b.float()).norm() / norm).item()
    print(json.dumps(dict(tokens=n, starting=starting, bf16=mixed, relative_l2=errors)))
    # Broad smoke guard. Real-input comparisons remain necessary.
    if max(errors.values()) > (0.02 if mixed else 1e-5):
        raise AssertionError("Unexpected projection error")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true")
    parser.add_argument("--tokens", type=int)
    args = parser.parse_args()
    if args.tokens is not None and args.tokens <= 4:
        parser.error("--tokens must exceed four masked positions")
    torch.manual_seed(42)
    torch.set_num_threads(1)
    candidate = candidate_class()
    if args.hopper:
        import turbopairformer as api

        if api.__version__ != "0.1.3.post1" or torch.cuda.get_device_capability() != (
            9,
            0,
        ):
            raise RuntimeError("Use the qualified TPF 0.1.3.post1 Hopper runtime")
        torch.set_float32_matmul_precision("high")
    for start in (True, False):
        if args.hopper:
            compare(candidate, args.tokens or 128, start, "cuda", True, api)
        else:
            for mixed in (False, True):
                compare(
                    candidate,
                    args.tokens or 16,
                    start,
                    "cpu",
                    mixed,
                    ReferenceAttention,
                )


if __name__ == "__main__":
    main()
