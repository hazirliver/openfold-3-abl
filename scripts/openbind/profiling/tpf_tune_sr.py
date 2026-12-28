"""Compare wheel, rebuilt stock and bounded-index TPF backward on one H100.

Run as a module with the verified attention.pt capture. Redirect stderr only to
the private job log. Optional --profile stock or --profile bounded brackets one
replay for Nsight instead of collecting timings.

The installed Apache-2.0 CUDA source stays in the private runtime. Scratch
copies retain the original header and the candidate carries a change notice.
The wheel's LICENSE and NOTICE accompany the installation. This script exports
only measurements and build identifiers, with no CUDA source or binaries.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import re
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from statistics import median
from unittest.mock import patch

SOURCE = "turbopairformer_triangle_dq_dbias.cu"
STOCK = "94a621875e72833592e2990635725d01ccf334ca766980f4491ef2f759bf6db9"
BOUNDED = "ec989341ceeee58364a6ea7655ddc847d6f997348244c5e55c80e64b8a1b3245"
WHEEL = "e0d6a608780f013c15ce1e5fb0bba5ffac5a41c780e78c4377cf763b3346a037"
NVCC = "/usr/local/cuda/bin/nvcc"
ENTRY = "turbopairformer_triangle_sr_backward_out"
LABELS = ("output", "dq", "dk", "dv", "dbias")
ARMS = ("wheel", "stock", "bounded")
ORDERS = tuple(
    order[i:] + order[:i]
    for order in (ARMS, ("wheel", "bounded", "stock"))
    for i in range(3)
)
WARMUPS = 4
TRIOS = 24
INSERT = (
    b"\n  // Modified locally for the OF3 replay. Make the launch bound explicit."
    b"\n  static_assert(kThreadsWg == 256);"
    b"\n  const int tid = int(threadIdx.x & (kThreadsWg - 1u));"
)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def transform(source):
    """Constrain the index range in the SR leaf only. The CTA has 256 threads."""
    if hashlib.sha256(source).hexdigest() != STOCK:
        raise ValueError("Unexpected TPF source")
    start = source.index(b"void turbopairformer_sr_leaf_kernel(")
    end = source.index(b"\n}\n", start)
    leaf = source[start:end]
    if (
        source.count(b"<<<grid, kThreadsWg, kSharedBytesSr, stream>>>") != 1
        or leaf.count(b"threadIdx.x") != 7
    ):
        raise ValueError("Unexpected SR launch or thread indexing")
    leaf = leaf.replace(b"threadIdx.x", b"tid")
    pos = leaf.index(b"\n  const int lane_id =")
    result = source[:start] + leaf[:pos] + INSERT + leaf[pos:] + source[end:]
    if hashlib.sha256(result).hexdigest() != BOUNDED:
        raise ValueError("Unexpected transformed source")
    return result


def compile_module(folder, arm, source, torch):
    """Build both variants with the same worker toolkit and Torch ABI."""
    name = f"_of3_sr_{arm}"
    binary = folder / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    torch_root = Path(torch.__file__).resolve().parent
    include = torch_root / "include"
    (folder / SOURCE).write_bytes(source)
    print(f"Building {arm}", file=sys.stderr, flush=True)
    subprocess.run(
        [
            NVCC,
            "--shared",
            # Avoid emitting a generic sm_90 image without WGMMA support.
            "-gencode=arch=compute_90a,code=sm_90a",
            "-O3",
            "-lineinfo",
            "-std=c++17",
            # Both builds use std::numeric_limits in device constexpr expressions.
            "--expt-relaxed-constexpr",
            "-Xcompiler=-fPIC,-fvisibility=hidden",
            "-Xptxas=-v",
            f"-DTORCH_EXTENSION_NAME={name}",
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
            f"-I{sysconfig.get_path('include')}",
            f"-I{include}",
            f"-I{include / 'torch/csrc/api/include'}",
            SOURCE,
            f"-L{torch_root / 'lib'}",
            "-lc10",
            "-lc10_cuda",
            "-ltorch_cpu",
            "-ltorch_cuda",
            "-ltorch",
            "-ltorch_python",
            "-o",
            binary.name,
        ],
        cwd=folder,
        stdout=sys.stderr,
        stderr=sys.stderr,
        check=True,
    )
    spec = importlib.util.spec_from_file_location(name, binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if Path(module.__file__) != binary or not callable(getattr(module, ENTRY)):
        raise ValueError("Wrong rebuilt extension")
    return module


def build(folder, torch, sr):
    wheel = sr.load_extension()
    if digest(wheel.__file__) != WHEEL:
        raise ValueError("Unexpected wheel extension")
    original = Path(sr.__file__).with_name(SOURCE).read_bytes()
    bounded = transform(original)
    version = subprocess.check_output([NVCC, "--version"], text=True)
    match = re.search(r"\bV(\d+\.\d+\.\d+)\b", version)
    if not match:
        raise ValueError("Unknown nvcc version")
    modules = dict(wheel=wheel)
    for arm, source in (("stock", original), ("bounded", bounded)):
        scratch = folder / arm
        scratch.mkdir()
        modules[arm] = compile_module(scratch, arm, source, torch)
    hashes = {arm: digest(module.__file__) for arm, module in modules.items()}
    if len(set(hashes.values())) != 3:
        raise ValueError("Expected three distinct binaries")
    return modules, dict(
        arch="sm_90a",
        nvcc=match[1],
        cxx11_abi=torch.compiled_with_cxx11_abi(),
        source_sha256=dict(stock=STOCK, bounded=BOUNDED),
        binary_sha256=hashes,
    )


def exact(reference, candidate):
    """Require finite, byte-identical values even for signed zeros."""
    import torch

    for name, a, b in zip(LABELS, reference, candidate, strict=True):
        if (
            a.shape != b.shape
            or a.dtype != b.dtype
            or not torch.isfinite(a).all()
            or not torch.count_nonzero(a)
            or not torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )
        ):
            raise ValueError(f"Nonfinite, degenerate or changed {name}")


def evaluate(sr, module, forward, backward, n):
    """Confirm the selected extension actually writes the four SR gradients."""
    launch = getattr(module, ENTRY)
    calls = 0

    def observe(*args):
        nonlocal calls
        if args[0].shape != (1, n, 4, n, 32) or args[-3] != n:
            raise ValueError("Unexpected SR shape or query stripe")
        for output in args[8:12]:
            output.fill_(float("nan"))
        calls += 1
        return launch(*args)

    with patch.object(sr, "_EXTENSION", module), patch.object(module, ENTRY, observe):
        y = forward()
        values = (y.detach(), *backward(y))
    if calls != 1:
        raise ValueError("Expected one SR backward dispatch")
    return values


def measure(torch, sr, modules, forward, backward):
    start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    samples = {arm: [] for arm in ARMS}
    orders = []
    for i in range(-WARMUPS, TRIOS):
        order = ORDERS[i % len(ORDERS)]
        if i >= 0:
            orders.append(order)
        for arm in order:
            with patch.object(sr, "_EXTENSION", modules[arm]):
                if sr.load_extension() is not modules[arm]:
                    raise ValueError("SR dispatch changed")
                start.record()
                y = forward()
                middle.record()
                grads = backward(y)
                end.record()
                end.synchronize()
                elapsed = [
                    start.elapsed_time(middle),
                    middle.elapsed_time(end),
                    start.elapsed_time(end),
                ]
                del y, grads
            if not all(math.isfinite(x) and x > 0 for x in elapsed):
                raise ValueError("Invalid CUDA timing")
            if i >= 0:
                samples[arm].append(elapsed)
    return dict(
        warmup_trios=WARMUPS,
        orders=orders,
        columns_ms=["forward", "backward", "total"],
        samples_ms=samples,
        median_ms={
            arm: [median(column) for column in zip(*rows, strict=True)]
            for arm, rows in samples.items()
        },
        median_paired_speedup={
            f"bounded_vs_{arm}": [
                median(
                    a[j] / b[j]
                    for a, b in zip(samples[arm], samples["bounded"], strict=True)
                )
                for j in range(3)
            ]
            for arm in ("wheel", "stock")
        },
    )


def profile_once(torch, sr, module, forward, backward):
    with patch.object(sr, "_EXTENSION", module):
        for _ in range(WARMUPS):
            backward(forward())
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        try:
            with torch.cuda.nvtx.range("forward"):
                y = forward()
            with torch.cuda.nvtx.range("backward"):
                grads = backward(y)
            torch.cuda.synchronize()
        finally:
            torch.cuda.cudart().cudaProfilerStop()
        return (y.detach(), *grads)


def run(case, folder, profile):
    import torch
    import turbopairformer as api
    from turbopairformer import _triangle_attention as attention
    from turbopairformer import triangle_dq_dbias as sr

    from scripts.openbind.profiling.hopper_attention import tensors

    q, k, v, mask, bias = tensors(case)
    n = q.shape[1]
    if api.__version__ != "0.1.3.post1" or not attention.distributed_execution_flag(
        "TURBOPAIRFORMER_SR_SHADOW"
    ):
        raise ValueError("Expected TPF 0.1.3.post1 with shadow delta")
    if not api.is_triangle_attention_supported(q, k, v, mask, bias)[0]:
        raise ValueError("Unsupported attention capture")

    def forward():
        with torch.autocast("cuda", torch.bfloat16, enabled=case["amp"]):
            return api.turbo_attention(q, k, v, res_mask=mask, pair_bias=bias)

    def backward(y):
        return torch.autograd.grad(y, (q, k, v, bias), case["grad"])

    modules, provenance = build(folder, torch, sr)
    reference = evaluate(sr, modules["wheel"], forward, backward, n)
    for arm in ARMS:
        exact(reference, evaluate(sr, modules[arm], forward, backward, n))
    torch.cuda.synchronize()
    data = dict(
        crop=n,
        step=case["step"],
        tpf=api.__version__,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        build=provenance,
        exact_bitwise_parity=LABELS,
        sr_dispatch_verified=ARMS,
    )
    if profile:
        exact(reference, profile_once(torch, sr, modules[profile], forward, backward))
        data["profile"] = profile
    else:
        del reference
        data["timings"] = measure(torch, sr, modules, forward, backward)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--profile", choices=("stock", "bounded"))
    args = parser.parse_args()
    import torch

    from openfold3.entry_points.import_utils import _configure_torch_backend

    _configure_torch_backend()
    torch.cuda.set_device(0)
    if (
        torch.cuda.get_device_capability() != (9, 0)
        or "H100" not in torch.cuda.get_device_name()
    ):
        raise ValueError("Use the qualified H100 runtime")
    torch.set_float32_matmul_precision("high")
    with args.capture.open("rb") as f, tempfile.TemporaryDirectory() as scratch:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
        f.seek(0)
        case = torch.load(f, weights_only=True, map_location="cuda:0")
        data = run(case, Path(scratch).resolve(), args.profile)
    print(json.dumps(dict(input_sha256=sha, **data), allow_nan=False))


if __name__ == "__main__":
    main()
