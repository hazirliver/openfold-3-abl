"""Compare the TPF FP32 fallback and cuEq on one confidence attention pair.

Run with --hopper --tokens 640 for H100. With no arguments, simulate dispatch
and both attention bodies on CPU with a small input. No compile or training.
"""

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
import turbopairformer as api
from torch.utils.checkpoint import checkpoint

from openfold3.core.model.heads import prediction_heads as stock
from openfold3.core.model.primitives import attention
from openfold3.projects.of3_all_atom.config.model_config import model_config
from scripts.openbind import turbo

ARMS = ["native", "hybrid"]
ORIENTATIONS = ("tri_att_start", "tri_att_end")


def candidate():
    here = Path(__file__).resolve()
    rel = Path("openfold3/core/model/heads/prediction_heads.py")
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / rel
        target.parent.mkdir(parents=True)
        shutil.copyfile(here.parents[3] / rel, target)
        subprocess.run(
            ["git", "apply", str(here.with_name("hybrid-attn.patch"))],
            cwd=directory,
            check=True,
        )
        spec = importlib.util.spec_from_file_location("hybrid_heads", target)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def build(source, device, calls):
    # Instantiate the real confidence head to exercise hook placement. Use
    # just its first pair of attention layers, shared row dropout and residuals.
    with patch.dict(os.environ, OF3_TRIANGLE_BACKEND="turbo"):
        head = source.PairformerEmbedding(
            **model_config.architecture.heads.pairformer_embedding
        )
    pair = head.pairformer_stack.blocks[0].pair_stack.train().to(device)
    for name in ORIENTATIONS:
        mha = getattr(pair, name).mha
        mha.forward = turbo._attention(mha, api, lambda event: calls.update([event]))
    if pair.ps_dropout_row_layer.r != 0.25:
        raise ValueError("Unexpected confidence dropout")
    return pair


def cpu_body(q, k, v, biases, scale):
    # Exercise the actual cuEq dispatch branch without GPU or cuEq calls.
    if scale != 1 / math.sqrt(32):
        raise ValueError("Incorrect query scale")
    q /= math.sqrt(32)
    return attention._attention(q, k, v, biases).transpose(-2, -3)


def routing_checks(source, pair):
    layer = pair.tri_att_start
    x = SimpleNamespace(
        is_cuda=True, dtype=torch.float32, shape=(1, 640, 640, 128), ndim=4
    )
    use = source._confidence_fp32_route
    if not use(layer, x, {}):
        raise AssertionError("Missed FP32 confidence case")
    for mode in (
        "use_lma",
        "chunk_size",
        "inplace_safe",
        "use_triton_triangle_kernels",
        "use_cueq_triangle_kernels",
        "use_deepspeed_evo_attention",
    ):
        if use(layer, x, {mode: True}):
            raise AssertionError("Conflicting dispatch")
    layer.eval()
    if use(layer, x, {}):
        raise AssertionError("Inference must remain unchanged")
    layer.train()
    with (
        patch.object(torch, "is_autocast_enabled", return_value=True),
        patch.object(torch, "get_autocast_dtype", return_value=torch.bfloat16),
    ):
        if use(layer, x, {}):
            raise AssertionError("BF16 autocast must stay on TPF")
    x.dtype = torch.bfloat16
    if use(layer, x, {}):
        raise AssertionError("BF16 inputs must stay on TPF")


def parameters(pair):
    return {
        name: p
        for name, p in pair.named_parameters()
        if name.split(".")[0] in ORIENTATIONS
    }


def forward(pair, x, mask):
    # Match the confidence branch inside mixed-precision training. The
    # non-reentrant checkpoint replays both orientations in backward.
    with (
        torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda),
        torch.autocast("cuda", torch.float32, enabled=x.is_cuda),
    ):
        return checkpoint(
            pair.tri_att_start_end,
            x,
            None,
            mask,
            False,
            False,
            use_reentrant=False,
        )


def rng_state(gpu):
    return (torch.get_rng_state(), torch.cuda.get_rng_state() if gpu else None)


def evaluate(pair, calls, hybrid, x, mask, upstream):
    params = parameters(pair)
    biases, outputs = {}, {}
    calls.clear()
    cueq = attention._cueq_triangle_attn

    def checked(q, k, v, biases, scale):
        if any(t.dtype != torch.float32 for t in (q, k, v, *biases)):
            raise ValueError("Expected FP32 input, mask and bias")
        if x.is_cuda:
            from cuequivariance_ops_torch.triangle_attention import _should_use_tf32

            if not _should_use_tf32(q):
                raise ValueError("Expected high matmul precision with TF32 enabled")
        calls.update(["cueq"])
        return cueq(q, k, v, biases, scale=scale)

    def observe(name):
        def hook(module, args, kwargs):
            biases.setdefault(name + ".bias", kwargs["biases"][1])

        return hook

    def output(name):
        def hook(module, args, result):
            outputs.setdefault(name + ".output", result.detach())

        return hook

    with ExitStack() as stack:
        stack.enter_context(patch.object(attention, "_cueq_triangle_attn", checked))
        for name in ORIENTATIONS:
            layer = getattr(pair, name)
            stack.callback(
                layer.mha.register_forward_pre_hook(
                    observe(name), with_kwargs=True
                ).remove
            )
            stack.callback(layer.register_forward_hook(output(name)).remove)
        torch.manual_seed(43)
        y = forward(pair, x, mask)
        if len(outputs) != 2 or len(biases) != 2:
            raise AssertionError("Missing attention output or bias")
        inputs = dict(input=x, **biases, **params)
        grads = torch.autograd.grad(y, tuple(inputs.values()), upstream)
    expected = "cueq" if hybrid else "turbo_attention_fallback"
    if calls != {expected: 4}:
        raise AssertionError("Expected two attention calls plus checkpoint replay")
    result = dict(zip(inputs, grads, strict=True))
    result["full_output"] = y.detach()
    for name, tensor in dict(outputs, output=y.detach()).items():
        result[name] = tensor * mask[..., None]
    if any(
        t.dtype != torch.float32 or not torch.isfinite(t).all() for t in result.values()
    ):
        raise ValueError("Nonfinite or non-FP32 outputs or gradients")
    return result, rng_state(x.is_cuda)


def errors(reference, other):
    torch.testing.assert_close(reference[1], other[1], atol=0, rtol=0)
    a, b = reference[0], other[0]
    if a.keys() != b.keys():
        raise AssertionError("Missing gradients")
    relative = {}
    for name, value in a.items():
        norm = value.norm().item()
        if not math.isfinite(norm) or norm == 0:
            raise ValueError("Degenerate reference")
        relative[name] = (value - b[name]).norm().item() / norm
    return relative


def measure(pairs, x, mask, upstream):
    args = {arm: (x, *parameters(pair).values()) for arm, pair in pairs.items()}
    rows = []
    for i in range(10):
        order = ARMS if i % 2 == 0 else ARMS[::-1]
        times, peaks, states = {}, {}, []
        for arm in order:
            torch.manual_seed(44 + i)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = perf_counter()
            y = forward(pairs[arm], x, mask)
            grads = torch.autograd.grad(y, args[arm], upstream)
            torch.cuda.synchronize()
            times[arm] = 1000 * (perf_counter() - start)
            peaks[arm] = (torch.cuda.max_memory_allocated() - base) / 2**20
            states.append(rng_state(True))
            del y, grads
        torch.testing.assert_close(*states, atol=0, rtol=0)
        rows.append(
            dict(
                seed=44 + i,
                warmup=i < 2,
                order=order,
                wall_ms=times,
                extra_peak_mib=peaks,
            )
        )
    measured = rows[2:]
    return dict(
        samples=rows,
        median_wall_ms={a: median(r["wall_ms"][a] for r in measured) for a in ARMS},
        max_extra_peak_mib={
            a: max(r["extra_peak_mib"][a] for r in measured) for a in ARMS
        },
        median_paired_speedup=median(
            r["wall_ms"]["native"] / r["wall_ms"]["hybrid"] for r in measured
        ),
    )


def run(n, gpu):
    device = "cuda" if gpu else "cpu"
    source = candidate()
    calls = Counter()
    native = build(stock, device, calls)
    hybrid = build(source, device, calls)
    routing_checks(source, hybrid)
    with torch.no_grad():
        for p in parameters(native).values():
            if p.ndim == 2:
                p.normal_(std=0.08)
    hybrid.load_state_dict(native.state_dict(), strict=True)
    if list(parameters(native)) != list(parameters(hybrid)):
        raise AssertionError("Changed parameter order")
    x = torch.randn(1, n, n, 128, device=device, requires_grad=True)
    valid = torch.ones(1, n, device=device)
    valid[:, -4:] = 0
    mask = valid[:, :, None] * valid[:, None, :]
    upstream = torch.randn_like(x) * mask[..., None]
    with ExitStack() as stack:
        if not gpu:
            # Verify actual CPU fallback first, then simulate only the GPU guard
            # and cuEq body. Neither the simulation nor its timing is published.
            if source._confidence_fp32_route(hybrid.tri_att_start, x, {}):
                raise AssertionError("Routed CPU input to cuEq")
            stack.enter_context(
                patch.object(source, "_confidence_fp32_route", return_value=True)
            )
            stack.enter_context(patch.object(attention, "cueq_is_installed", True))
            stack.enter_context(
                patch.object(
                    attention, "cueq_would_fall_back", return_value=False, create=True
                )
            )
            stack.enter_context(
                patch.object(attention, "_cueq_triangle_attn", cpu_body)
            )
        reference = evaluate(native, calls, False, x, mask, upstream)
        repeat = errors(reference, evaluate(native, calls, False, x, mask, upstream))
        result = errors(reference, evaluate(hybrid, calls, True, x, mask, upstream))
        del reference
    # Fully padded rows do not enter the upstream gradient. Expose the
    # unmasked residual difference separately as well as all valid outputs.
    limit = 0.02 if gpu else 0.0
    if any(
        not math.isfinite(v) or v < 0 or (k != "full_output" and v > limit)
        for row in (repeat, result)
        for k, v in row.items()
    ):
        raise ValueError("Exceeded synthetic numerical smoke guard")
    data = dict(
        scope="checkpointed confidence triangle attention pair",
        tokens=n,
        device=torch.cuda.get_device_name() if gpu else "cpu",
        torch=torch.__version__,
        matmul=torch.get_float32_matmul_precision(),
        simulated=not gpu,
        dropout=0.25,
        rng_equal=True,
        dispatch=dict(turbo_attention_fallback=4, cueq=4),
        native_repeat_l2=repeat,
        relative_l2=result,
    )
    if gpu:
        data.update(measure(dict(native=native, hybrid=hybrid), x, mask, upstream))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true")
    parser.add_argument("--tokens", type=int, choices=(128, 384, 640, 768))
    args = parser.parse_args()
    if not args.hopper and args.tokens is not None:
        parser.error("Use --tokens only with --hopper")
    if args.hopper:
        from openfold3.entry_points.import_utils import _configure_torch_backend

        _configure_torch_backend()
        torch.cuda.set_device(0)
        if (
            torch.cuda.get_device_capability() != (9, 0)
            or api.__version__ != "0.1.3.post1"
        ):
            parser.error("Expected TPF 0.1.3.post1 on Hopper")
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    n = (args.tokens or 640) if args.hopper else 16
    print(json.dumps(run(n, args.hopper), allow_nan=False))


if __name__ == "__main__":
    main()
