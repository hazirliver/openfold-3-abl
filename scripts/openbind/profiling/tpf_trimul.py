"""Detached H100 comparison of a width-128 output projection.

No datasets or captures. Only the output entry changes. The input projection,
batched contraction, and reverse pass always use the installed implementations.
"""

import itertools
import json
import math
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import tpf_trimul_variant as variant
from scripts.openbind.profiling import tpf_tune_sr as sr

CUDA = "turbopairformer_trimul_cuda.cu"
ENTRY = "trimul_out_fwd"
WHEEL = "ef60e0fdc3e88e20c1cc6b149ff5886a495b94e49f3faf146e83a973a5df8222"
PYTHON = "4e3de35fc0d94012f0c132ee3df8b9c274780e55784da77f5a9aba0b3fe4d499"
TOOL = "/usr/local/cuda/bin/cuobjdump"
ARMS = ("wheel", "stock", "wide")
ORDERS = [list(order) for order in itertools.permutations(ARMS)] * 4
COLUMNS = ["output_saved", "output_only", "forward", "forward_backward"]
SIDE, WIDTH = 768, 128
ROWS = SIDE**2
PROTOCOL = dict(
    crop=SIDE,
    width=WIDTH,
    grid=[264, 1, 1],
    threads=256,
    shared_bytes=105472,
    gpu="NVIDIA H100 80GB HBM3",
    torch="2.10.0+cu128",
    seed=9359,
    arch="sm_90a",
    sources=dict(stock=variant.SOURCE, wide=variant.VARIANT, python=PYTHON),
    warmup=6,
    orders=ORDERS,
    columns_ms=COLUMNS,
    checks=dict(
        orientations=2,
        output_modes=2,
        saved=21,
        gradients=11,
        finite=True,
        bitwise=True,
        rng_unchanged=True,
    ),
)


def require(ok):
    if not ok:
        raise ValueError("Invalid detached output projection evidence")


def machine(dump, usage, arm):
    require(set(re.findall(r"(?m)^arch\s*=\s*(\S+)", dump)) == {"sm_90a"})
    kernel = variant.KERNEL if arm == "wide" else "trimul_out_fwd_kernel"
    parts = re.split(r"(?m)^\s*Function : (\S+)\s*$", dump)
    (i,) = [i for i in range(1, len(parts), 2) if kernel in parts[i]]
    name, body = parts[i : i + 2]
    (regs,) = re.findall(
        r"Function "
        + re.escape(name)
        + r":\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)",
        usage,
    )
    return dict(
        zip(
            ("registers", "stack", "static_shared", "local"),
            map(int, regs),
            strict=True,
        ),
        **{
            op: len(re.findall(r"\b" + op + r"\b", body))
            for op in ("HMMA", "LDL", "STL", "LDGSTS", "HGMMA")
        },
    )


def compile_all(torch, root, ext, original):
    require(sr.digest(ext.__file__) == WHEEL)
    modules = {"wheel": ext}
    sources = {"stock": original, "wide": variant.apply(original.decode()).encode()}
    tools = {}
    for key, tool in (("nvcc", sr.NVCC), ("cuobjdump", TOOL)):
        version = subprocess.check_output([tool, "--version"], text=True, timeout=30)
        tools[key] = re.search(r"\bV(\d+\.\d+\.\d+)\b", version)[1]
    with patch.object(sr, "ENTRY", ENTRY), patch.object(sr, "SOURCE", CUDA):
        for arm, source in sources.items():
            folder = root / arm
            folder.mkdir()
            modules[arm] = sr.compile_module(folder, arm, source, torch)
    rows, hashes = {}, {}
    for arm, module in modules.items():
        hashes[arm] = sr.digest(module.__file__)
        dump, usage = (
            subprocess.check_output(
                [TOOL, flag, module.__file__], text=True, timeout=60
            )
            for flag in ("--dump-sass", "--dump-resource-usage")
        )
        rows[arm] = machine(dump, usage, arm)
    return modules, dict(binary_sha256=hashes, tools=tools, machine=rows)


def summary(samples):
    pairs = {}
    for arm in ("wheel", "stock"):
        gaps = [
            [a - b for a, b in zip(x, y, strict=True)]
            for x, y in zip(samples[arm], samples["wide"], strict=True)
        ]
        cols = list(zip(*gaps, strict=True))
        pairs[arm] = dict(
            median_saved_us=[1000 * median(c) for c in cols],
            wins=[sum(t > 0 for t in c) for c in cols],
        )
    return dict(
        paired=pairs,
        median_ms={
            k: list(map(median, zip(*v, strict=True))) for k, v in samples.items()
        },
    )


def validate(row):
    require(
        type(row) is dict
        and row.keys()
        == PROTOCOL.keys()
        | {"tools", "machine", "samples_ms", "binary_sha256", "paired", "median_ms"}
    )

    def same(a, b):
        return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(
            b, sort_keys=True, allow_nan=False
        )

    require(same({k: row[k] for k in PROTOCOL}, PROTOCOL))
    tools = row["tools"]
    require(
        tools.keys() == {"nvcc", "cuobjdump"}
        and all(re.fullmatch(r"\d+\.\d+\.\d+", v) for v in tools.values())
    )
    for k in ("machine", "samples_ms", "binary_sha256"):
        require(set(row[k]) == set(ARMS))
    hashes = row["binary_sha256"]
    require(
        hashes["wheel"] == WHEEL
        and len(set(hashes.values())) == 3
        and all(re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values())
    )
    samples = row["samples_ms"]
    for arm in ARMS:
        m = row["machine"][arm]
        require(
            m.keys()
            == {
                "registers",
                "stack",
                "static_shared",
                "local",
                "HMMA",
                "LDL",
                "STL",
                "LDGSTS",
                "HGMMA",
            }
            and all(type(x) is int and x >= 0 for x in m.values())
            and 0 < m["registers"] <= 255
            and m["HMMA"] > 0
            and m["HGMMA"] == 0
        )
        if arm == "wheel":
            require(
                [m[k] for k in ("registers", "stack", "HMMA", "LDL", "STL")]
                == [128, 272, 156, 62, 61]
            )
        require(len(samples[arm]) == len(ORDERS))
        for times in samples[arm]:
            require(
                len(times) == len(COLUMNS)
                and all(type(v) is float and math.isfinite(v) and v > 0 for v in times)
                and times[-1] > times[-2]
            )
    for k, v in summary(samples).items():
        require(same(row[k], v))
    return row


def inputs(torch):
    generator = torch.Generator(device="cuda").manual_seed(PROTOCOL["seed"])

    def normal(*shape, bf=False):
        return torch.randn(
            *shape,
            device="cuda",
            generator=generator,
            dtype=torch.bfloat16 if bf else torch.float32,
        )

    shape = (1, SIDE, SIDE, WIDTH)
    z = normal(*shape, bf=True)
    mask = (normal(*shape[:-1]) > -1).float()
    weights = [normal(WIDTH, WIDTH) * 0.08 for _ in range(6)]
    scales = [normal(WIDTH) * 0.1 + s for s in (1, 0, 1, 0)]
    return (z, mask, *weights, *scales), normal(*shape, bf=True)


def equal_bits(torch, actual, expected):
    for x, y in zip(actual, expected, strict=True):
        require(
            x.shape == y.shape
            and x.stride() == y.stride()
            and x.dtype == y.dtype
            and x.device == y.device
            and torch.isfinite(x).all().item()
            and torch.equal(
                x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
            )
        )


def run(torch, op, modules):
    wheel = modules["wheel"]
    values, dy = inputs(torch)
    original = [(x.data_ptr(), x._version) for x in (*values, dy)]
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    dispatch = {
        k: SimpleNamespace(
            trimul_in_fwd=wheel.trimul_in_fwd, trimul_out_fwd=m.trimul_out_fwd
        )
        for k, m in modules.items()
    }

    def forward(arm, outgoing):
        return op._trimul_forward_impl(dispatch[arm], *values, outgoing, True)

    def backward(fwd):
        grads = op._trimul_backward_impl(wheel, dy, *fwd[1:])
        require(len(grads) == 13 and grads[1] is None and grads[-1] is None)
        return (grads[0], *grads[2:-1])

    def standalone(fwd):
        saved = fwd[1]
        require(len(saved) == 21)
        return (
            saved[6].view(WIDTH, ROWS),
            values[7],
            saved[3],
            *values[10:12],
            1,
            ROWS,
            WIDTH,
            WIDTH,
        )

    for outgoing in (False, True):
        reference = forward("wheel", outgoing)
        gradients = backward(reference)
        args = standalone(reference)
        plain = wheel.trimul_out_fwd(*args, False)
        require(len(plain) == 4 and all(t.numel() == 0 for t in plain[1:]))
        for arm in ARMS:
            candidate = forward(arm, outgoing)
            require(candidate[2:] == reference[2:])
            equal_bits(
                torch, (candidate[0], *candidate[1]), (reference[0], *reference[1])
            )
            equal_bits(torch, backward(candidate), gradients)
            equal_bits(torch, modules[arm].trimul_out_fwd(*args, False), plain)
            del candidate
        del gradients, reference, plain

    # Use the same incoming and outgoing examples across each balanced trio.
    examples = [standalone(forward("wheel", d)) for d in (False, True)]
    samples = {k: [] for k in ARMS}
    ticks = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    for tick in ticks:
        tick.record()
    torch.cuda.synchronize()
    for i, order in enumerate(ORDERS[:6] + ORDERS):
        direction = bool((i // 6) % 2)
        args = examples[direction]
        for arm in order:
            launch = modules[arm].trimul_out_fwd
            ticks[0].record()
            launch(*args, True)
            ticks[1].record()
            launch(*args, False)
            ticks[2].record()
            fwd = forward(arm, direction)
            ticks[3].record()
            backward(fwd)
            ticks[4].record()
            ticks[4].synchronize()
            if i >= 6:
                samples[arm].append(
                    [
                        ticks[a].elapsed_time(ticks[b])
                        for a, b in ((0, 1), (1, 2), (2, 3), (2, 4))
                    ]
                )
            del fwd
    require(original == [(x.data_ptr(), x._version) for x in (*values, dy)])
    require(
        torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state())
    )
    return samples


def main(base):
    import torch
    from turbopairformer import _trimul as op

    require(base.is_dir() and not base.is_symlink())
    torch.cuda.set_device(0)
    require(
        torch.cuda.device_count() == 1
        and torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_properties(0).multi_processor_count == 132
        and torch.cuda.get_device_name() == PROTOCOL["gpu"]
        and torch.__version__ == PROTOCOL["torch"]
        and sr.digest(op.__file__) == PYTHON
    )
    wheel = op._get_ext()
    original = Path(op.__file__).with_name(CUDA).read_bytes()
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        modules, build = compile_all(torch, Path(tmp).resolve(), wheel, original)
        samples = run(torch, op, modules)
        return validate(
            dict(**PROTOCOL, **build, samples_ms=samples, **summary(samples))
        )


if __name__ == "__main__":
    require(len(sys.argv) == 2)
    signal.alarm(1080)
    print(json.dumps(main(Path(sys.argv[1])), allow_nan=False))
