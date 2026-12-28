"""Compare wheel, stock rebuild, and warpgroup PV using capture 8138.

Swap only the forward entry so all three arms retain the wheel's packing
and backward. Require bitwise parity before ordinary CUDA event timing.
"""

import hashlib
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
from unittest.mock import patch

from scripts.openbind.profiling import hopper_checks as checks
from scripts.openbind.profiling import tpf_pv_variant as variant
from scripts.openbind.profiling import tpf_replay_cache as cache
from scripts.openbind.profiling import tpf_tune_sr as sr

require = checks.require
SOURCE = "turbopairformer_triangle_forward.cu"
SYMBOL = "turbopairformer_triangle_forward_tma_kernelILi32ELb1ELb1ELb1ELb1EEE"
ARMS = ("wheel", "stock", "pv")
ORDERS = [list(p) for p in itertools.permutations(ARMS)] * 4
PROTOCOL = dict(
    input_sha256=cache.CAPTURE,
    crop=768,
    step=236,
    gpu=checks.GPU,
    torch=checks.TORCH,
    tpf="0.1.3.post1",
    extensions=cache.PINS,
    arch="sm_90a",
    source_sha256=dict(stock=variant.STOCK, pv=variant.VARIANT),
    grid=[12, 4, 768],
    threads=128,
    exact=[*sr.LABELS, "lse", "shadow"],
    warmup_trios=4,
    orders=ORDERS,
    columns_ms=["forward", "backward", "total"],
)
TOOL = "/usr/local/cuda/bin/cuobjdump"


def disassembly(dump, usage):
    require(set(re.findall(r"(?m)^arch\s*=\s*(\S+)", dump)) == {"sm_90a"})
    parts = re.split(r"(?m)^\s*Function : (\S+)\s*$", dump)
    names = [i for i in range(1, len(parts), 2) if SYMBOL in parts[i]]
    require(len(names) == 1)
    i = names[0]
    body = parts[i + 1]
    records = re.findall(
        r"Function "
        + re.escape(parts[i])
        + r":\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)",
        usage,
    )
    require(len(records) == 1)
    regs, stack, shared, local = map(int, records[0])
    return dict(
        registers=regs,
        stack_bytes=stack,
        static_shared=shared,
        local=local,
        qk=body.count("HGMMA.64x64x16.F32.BF16"),
        pv_warpgroup=body.count("HGMMA.64x32x16.F32.BF16"),
        pv_warp=body.count("HMMA.16816.F32.BF16"),
        tma=body.count("UTMALDG."),
        ldsm_t=body.count("LDSM.16.MT88.2"),
        local_ops=len(re.findall(r"\b(?:LDL|STL)\b", body)),
    )


def verify_machine(arm, row):
    require(
        arm in ARMS and type(row) is dict and all(type(n) is int for n in row.values())
    )
    regs = row.get("registers", 0)
    require(
        0 < regs <= 255
        and row
        == dict(
            registers=regs,
            stack_bytes=0,
            static_shared=2048,
            local=0,
            qk=2,
            pv_warpgroup=4 if arm == "pv" else 0,
            pv_warp=0 if arm == "pv" else 16,
            tma=6,
            ldsm_t=0 if arm == "pv" else 16,
            local_ops=0,
        )
    )


def compile_arms(torch, attention, root):
    wheel = attention._forward_extension()
    original = Path(attention.__file__).with_name(SOURCE).read_bytes()
    candidate = variant.transform(original)
    tools = {}
    for name, tool in (("nvcc", sr.NVCC), ("cuobjdump", TOOL)):
        version = subprocess.check_output([tool, "--version"], text=True, timeout=20)
        tools[name] = re.search(r"\bV(\d+\.\d+\.\d+)\b", version)[1]
    binaries = {}
    modules = {"wheel": wheel}
    # Same scratch builder and Torch ABI as the backward studies.
    with patch.object(sr, "SOURCE", SOURCE), patch.object(sr, "ENTRY", cache.ENTRY):
        for arm, source in (("stock", original), ("pv", candidate)):
            folder = root / arm
            folder.mkdir()
            modules[arm] = sr.compile_module(folder, arm, source, torch)
    machine = {}
    for arm, module in modules.items():
        binaries[arm] = sr.digest(module.__file__)
        machine[arm] = disassembly(
            *(
                subprocess.check_output(
                    [TOOL, flag, module.__file__], text=True, timeout=180
                )
                for flag in ("--dump-sass", "--dump-resource-usage")
            )
        )
        verify_machine(arm, machine[arm])
    require(len(set(binaries.values())) == 3)
    return modules, dict(binary_sha256=binaries, tools=tools, machine=machine)


def inputs_ok(torch, args):
    # A contiguous view can have an offset and miss the aligned bias arm.
    n = 768
    q = (1, n, 4, n, 32)
    out = (1, n, n, 4, 32)
    shapes = (q, q, q, (1, n, 1, 1, n), (1, 1, 4, n, n), out, q[:-1], out)
    require(len(args) == 8 and not torch.is_grad_enabled())
    for i, (t, shape) in enumerate(zip(args, shapes, strict=True)):
        require(
            t.shape == shape
            and t.device == torch.device("cuda", 0)
            and t.is_contiguous()
            and t.data_ptr() % 16 == 0
            and t.dtype == (torch.float32 if i in (3, 6) else torch.bfloat16)
        )


def summarize(samples):
    result = {}
    for arm in ("wheel", "stock"):
        saving = [
            [a - b for a, b in zip(x, y, strict=True)]
            for x, y in zip(samples[arm], samples["pv"], strict=True)
        ]
        result[arm] = dict(
            median_saved_ms=[median(v) for v in zip(*saving, strict=True)],
            wins=[sum(n > 0 for n in v) for v in zip(*saving, strict=True)],
        )
    return result


def validate(row):
    require(
        type(row) is dict
        and row.keys()
        == PROTOCOL.keys()
        | {
            "binary_sha256",
            "tools",
            "machine",
            "samples_ms",
            "paired",
            "median_ms",
            "launches",
        }
    )
    fixed = {k: row[k] for k in PROTOCOL}
    require(json.dumps(fixed, sort_keys=True) == json.dumps(PROTOCOL, sort_keys=True))
    require(
        set(row["tools"]) == {"nvcc", "cuobjdump"}
        and all(re.fullmatch(r"\d+\.\d+\.\d+", s) for s in row["tools"].values())
    )
    for key in ("machine", "binary_sha256", "samples_ms", "launches"):
        require(set(row[key]) == set(ARMS))
    hashes = row["binary_sha256"]
    require(
        hashes["wheel"] == cache.PINS["forward"]
        and len(set(hashes.values())) == 3
        and all(re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values())
    )
    samples = row["samples_ms"]
    for arm in ARMS:
        verify_machine(arm, row["machine"][arm])
        require(type(row["launches"][arm]) is int and row["launches"][arm] == 29)
        require(len(samples[arm]) == len(ORDERS))
        for times in samples[arm]:
            require(
                len(times) == 3
                and all(checks.positive(x) for x in times)
                and math.isclose(sum(times[:2]), times[2], abs_tol=0.002)
            )
    expected = {arm: list(map(median, zip(*samples[arm], strict=True))) for arm in ARMS}
    require(row["median_ms"] == expected and row["paired"] == summarize(samples))
    return row


def run(torch, case, root):
    import turbopairformer as api
    from turbopairformer import _triangle_attention as attention
    from turbopairformer import triangle_dq_dbias as backward

    from scripts.openbind.profiling.hopper_attention import tensors

    inputs = tensors(case)
    dy = case["grad"]
    require(inputs[0].shape[1] == 768 and api.__version__ == PROTOCOL["tpf"])
    require(api.is_triangle_attention_supported(*inputs)[0])
    require(attention.distributed_execution_flag("TURBOPAIRFORMER_SR_SHADOW"))
    wheel = attention._forward_extension()
    grad = backward.load_extension()
    require(
        dict(
            adapter=sr.digest(attention.__file__),
            forward=sr.digest(wheel.__file__),
            delta=sr.digest(attention._delta_extension().__file__),
            backward=sr.digest(grad.__file__),
        )
        == cache.PINS
    )
    modules, build = compile_arms(torch, attention, root)
    launches = dict.fromkeys(ARMS, 0)
    original = cache.signature((*inputs, dy))
    cpu, device = torch.get_rng_state(), torch.cuda.get_rng_state()

    def forward():
        q, k, v, mask, bias = inputs
        with torch.autocast("cuda", torch.bfloat16, enabled=case["amp"]):
            return api.turbo_attention(q, k, v, res_mask=mask, pair_bias=bias)

    def gradients(y):
        return torch.autograd.grad(y, (*inputs[:3], inputs[4]), dy)

    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]

    def once(arm, verify):
        launch = getattr(modules[arm], cache.ENTRY)
        aux = []

        def observe(*args):
            inputs_ok(torch, args)
            if verify:
                for dst in args[5:]:
                    dst.fill_(float("nan"))
                aux.extend(t.detach() for t in args[6:])
            launches[arm] += 1
            return launch(*args)

        with patch.object(wheel, cache.ENTRY, observe):
            if verify:
                values = sr.evaluate(backward, grad, forward, gradients, 768)
                require(len(aux) == 2 and all(torch.isfinite(t).all() for t in aux))
                return (*values, *aux)
            start, mid, end = events
            start.record()
            y = forward()
            mid.record()
            gradients(y)
            end.record()
            end.synchronize()
            return [
                start.elapsed_time(mid),
                mid.elapsed_time(end),
                start.elapsed_time(end),
            ]

    reference = once("wheel", True)
    sr.exact(reference[:5], reference[:5])
    for arm in ("stock", "pv"):
        cache.identical(reference, once(arm, True))
    del reference
    samples = {k: [] for k in ARMS}
    for i, order in enumerate(ORDERS[:4] + ORDERS):
        for arm in order:
            times = once(arm, False)
            if i >= 4:
                samples[arm].append(times)
    require(original == cache.signature((*inputs, dy)))
    require(
        torch.equal(cpu, torch.get_rng_state())
        and torch.equal(device, torch.cuda.get_rng_state())
    )
    return validate(
        dict(
            **PROTOCOL,
            **build,
            samples_ms=samples,
            launches=launches,
            paired=summarize(samples),
            median_ms={
                k: list(map(median, zip(*v, strict=True))) for k, v in samples.items()
            },
        )
    )


def main(path):
    import torch

    from openfold3.entry_points.import_utils import _configure_torch_backend

    _configure_torch_backend()
    torch.cuda.set_device(0)
    require(
        torch.cuda.device_count() == 1
        and torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_name() == checks.GPU
        and torch.__version__ == checks.TORCH
    )
    torch.set_float32_matmul_precision("high")
    with path.open("rb") as stream, tempfile.TemporaryDirectory() as scratch:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == cache.CAPTURE)
        stream.seek(0)
        case = torch.load(stream, weights_only=True, map_location="cuda:0")
        return run(torch, case, Path(scratch).resolve())


if __name__ == "__main__":
    require(len(sys.argv) == 2)
    signal.alarm(1550)
    print(json.dumps(main(Path(sys.argv[1])), allow_nan=False))
