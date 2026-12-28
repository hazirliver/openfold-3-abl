"""Replay 8138 on one H100 with only the SR backward extension swapped.

Infer the four leaf grids from the checked SR launch arguments and pinned
launcher. Driver occupancy is a residency limit for the selected cubin,
not a measurement of achieved occupancy. LDL/STL are static instruction
counts. Only the two private rebuilds have ptxas spill diagnostics.
"""

import ctypes as ct
import hashlib
import itertools
import json
import math
import re
import signal
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr
from pathlib import Path
from statistics import median
from unittest.mock import patch

from scripts.openbind.profiling import hopper_checks as checks
from scripts.openbind.profiling import tpf_dkv_variant as variant
from scripts.openbind.profiling import tpf_replay_cache as cache
from scripts.openbind.profiling import tpf_tune_sr as sr

require = checks.require
TOOL = "/usr/local/cuda/bin/cuobjdump"
SYMBOL = "turbopairformer_sr_leaf_kernelILi32ELb1ELb1EEE"
ADAPTER = "b372c266f76cace790fa12a849f5e1768bc7c6c2769f9707dfbd4bd017da54cb"
ARMS = ("wheel", "stock", "dkv")
ORDERS = [list(p) for p in itertools.permutations(ARMS)] * 4
SHARED = 110848
THREADS = 256
PLAN = (768, 56, 1)
PROTOCOL = dict(
    input_sha256=cache.CAPTURE,
    crop=768,
    step=236,
    gpu=checks.GPU,
    torch=checks.TORCH,
    tpf="0.1.3.post1",
    extensions=cache.PINS,
    sr_adapter_sha256=ADAPTER,
    arch="sm_90a",
    source_sha256=dict(stock=variant.STOCK, dkv=variant.VARIANT),
    query_span=768,
    resident_leaves=56,
    batch_chunk=1,
    grid=[[12, 4, n] for n in (56, 56, 56, 24)],
    threads=THREADS,
    dynamic_shared_bytes=SHARED,
    exact=[*sr.LABELS, "lse", "shadow", "dbias_fp32"],
    rng_equal=True,
    warmup_trios=4,
    orders=ORDERS,
    columns_ms=["forward", "backward", "total"],
)


def disassembly(dump, usage):
    """Resolve the unique full-wave HeadDim=32, grid-z, outer-equal leaf."""
    require(set(re.findall(r"(?m)^arch\s*=\s*(\S+)", dump)) == {"sm_90a"})
    parts = re.split(r"(?m)^\s*Function : (\S+)\s*$", dump)
    selected = [i for i in range(1, len(parts), 2) if SYMBOL in parts[i]]
    require(len(selected) == 1)
    i = selected[0]
    symbol, body = parts[i : i + 2]
    records = re.findall(
        r"Function "
        + re.escape(symbol)
        + r":\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)",
        usage,
    )
    require(len(records) == 1)
    regs, stack, shared, local = map(int, records[0])
    groups = re.findall(
        r"WARPGROUP\.ARRIVE(.*?)WARPGROUP\.DEPBAR\.LE\s+\w+,\s+0x0\b",
        body,
        re.S,
    )
    require(
        len(groups) == body.count("WARPGROUP.ARRIVE") == body.count("WARPGROUP.DEPBAR")
        and all(g.count("HGMMA.") == 4 for g in groups)
    )
    return symbol, dict(
        registers=regs,
        stack_bytes=stack,
        static_shared=shared,
        local=local,
        hgmma=body.count("HGMMA.64x32x16.F32.BF16"),
        hmma=body.count("HMMA.16816.F32.BF16"),
        ldsm_t=body.count("LDSM.16.MT88.2"),
        ldsm=body.count("LDSM.16.M88.4"),
        transposed_per_group=[g.count(".tnspB") for g in groups],
        local_loads=len(re.findall(r"\bLDL\b", body)),
        local_stores=len(re.findall(r"\bSTL\b", body)),
    )


def spills(log, symbol, row):
    """Use the matching entry only, including when nvcc emitted other kernels."""
    records = re.findall(
        r"Function properties for\s+"
        + re.escape(symbol)
        + r"\s+(\d+) bytes stack frame, (\d+) bytes spill stores, "
        + r"(\d+) bytes spill loads",
        log,
    )
    require(len(records) == 1)
    stack, stores, loads = map(int, records[0])
    require(stack == row["stack_bytes"])
    return dict(spill_store_bytes=stores, spill_load_bytes=loads)


def occupancy(driver, cubin, symbol, row):
    """Query the extracted image in the current CUDA context without launching it."""
    module, function = ct.c_void_p(), ct.c_void_p()
    require(driver.cuModuleLoad(ct.byref(module), bytes(cubin)) == 0)
    try:
        require(
            driver.cuModuleGetFunction(ct.byref(function), module, symbol.encode()) == 0
        )
        # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES as in launch_sr.
        require(driver.cuFuncSetAttribute(function, 8, SHARED) == 0)

        def attribute(key):
            value = ct.c_int()
            require(driver.cuFuncGetAttribute(ct.byref(value), key, function) == 0)
            return value.value

        # Keep cubin shared bytes separate from the driver view, which may
        # exclude the 1 KiB reserved by the system on Hopper.
        require(attribute(4) == row["registers"])
        active = ct.c_int()
        require(
            driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                ct.byref(active), function, THREADS, ct.c_size_t(SHARED)
            )
            == 0
        )
        return dict(max_blocks_per_sm=active.value, driver_static_shared=attribute(1))
    finally:
        require(driver.cuModuleUnload(module) == 0)


def verify_machine(arm, row):
    require(arm in ARMS and type(row) is dict)
    changed = arm == "dkv"
    keys = {"registers", "stack_bytes", "local_loads", "local_stores"}
    if arm != "wheel":
        keys.update(("spill_load_bytes", "spill_store_bytes"))
    require(keys <= row.keys())
    varying = {k: row[k] for k in keys}
    require(
        all(type(v) is int and 0 <= v <= 2**20 for v in varying.values())
        and 0 < row["registers"] <= 128
        and row["stack_bytes"] % 4 == 0
        and type(row.get("driver_static_shared")) is int
        and row["driver_static_shared"] in (0, 1024)
        and (
            arm != "wheel"
            or varying
            == dict(registers=128, stack_bytes=32, local_loads=5, local_stores=5)
        )
    )
    expected = dict(
        **varying,
        static_shared=1024,
        driver_static_shared=row["driver_static_shared"],
        local=0,
        hgmma=16 if changed else 8,
        hmma=16 if changed else 48,
        ldsm_t=16 if changed else 48,
        ldsm=4,
        transposed_per_group=[0, 4, 0, 4] if changed else [0, 0],
        max_blocks_per_sm=2,
    )
    require(json.dumps(row, sort_keys=True) == json.dumps(expected, sort_keys=True))


def compile_arms(torch, backward, root):
    original = Path(backward.__file__).with_name(sr.SOURCE).read_bytes()
    candidate = variant.transform(original)
    modules = {"wheel": backward.load_extension()}
    tools = {}
    for name, tool in (("nvcc", sr.NVCC), ("cuobjdump", TOOL)):
        version = subprocess.check_output([tool, "--version"], text=True, timeout=20)
        tools[name] = re.search(r"\bV(\d+\.\d+\.\d+)\b", version)[1]
    driver = ct.CDLL("libcuda.so.1")
    hashes, machine = {}, {}
    for arm, source in zip(ARMS, (None, original, candidate), strict=True):
        folder = root / arm
        folder.mkdir()
        if source is not None:
            with tempfile.TemporaryFile(mode="w+") as log, redirect_stderr(log):
                modules[arm] = sr.compile_module(folder, arm, source, torch)
                log.seek(0)
                compiler = log.read()
        binary = modules[arm].__file__
        hashes[arm] = sr.digest(binary)
        symbol, row = disassembly(
            *(
                subprocess.check_output([TOOL, flag, binary], text=True, timeout=180)
                for flag in ("--dump-sass", "--dump-resource-usage")
            )
        )
        if source is not None:
            row.update(spills(compiler, symbol, row))
        subprocess.run(
            [TOOL, "--extract-elf", "all", binary],
            cwd=folder,
            timeout=60,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        (cubin,) = folder.glob("*.cubin")
        row.update(occupancy(driver, cubin, symbol, row))
        verify_machine(arm, row)
        machine[arm] = row
    require(len(set(hashes.values())) == 3 and hashes["wheel"] == sr.WHEEL)
    return modules, dict(binary_sha256=hashes, tools=tools, machine=machine)


def inputs_ok(torch, args):
    """Check SR launch plan, all dense inputs, gradient buffers and workspaces."""
    n = 768
    q = (1, n, 4, n, 32)
    stats = (n * 4 * n,)
    bias = (1, 1, 4, n, n)
    shapes = (
        q,
        q,
        q,
        (1, n, n, 4, 32),
        stats,
        stats,
        (1, n, 1, 1, n),
        bias,
        q,
        q,
        q,
        bias,
        (56 * 4 * n * n,),
        (12, n, 4, n, 32),
        (0,),
        (0,),
    )
    require(
        not torch.is_grad_enabled()
        and len(args) == 19
        and all(type(n) is int for n in args[-3:])
        and args[-3:] == PLAN
    )
    for i, (t, shape) in enumerate(zip(args[:16], shapes, strict=True)):
        require(
            t.device == torch.device("cuda", 0)
            and t.dtype
            == (torch.float32 if i in (4, 5, 6, 11, 14, 15) else torch.bfloat16)
            and t.shape == shape
            and t.is_contiguous()
            and t.data_ptr() % 16 == 0
        )


def summarize(samples):
    result = {}
    for arm in ARMS[:2]:
        saving = [
            [a - b for a, b in zip(x, y, strict=True)]
            for x, y in zip(samples[arm], samples["dkv"], strict=True)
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
        type(row["tools"]) is dict
        and set(row["tools"]) == {"nvcc", "cuobjdump"}
        and all(
            type(v) is str and re.fullmatch(r"\d+\.\d+\.\d+", v)
            for v in row["tools"].values()
        )
    )
    for key in ("machine", "binary_sha256", "samples_ms", "launches"):
        require(type(row[key]) is dict and set(row[key]) == set(ARMS))
    hashes = row["binary_sha256"]
    require(
        hashes["wheel"] == cache.PINS["backward"]
        and all(
            type(v) is str and re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values()
        )
        and len(set(hashes.values())) == 3
    )
    samples = row["samples_ms"]
    for arm in ARMS:
        verify_machine(arm, row["machine"][arm])
        require(type(row["launches"][arm]) is int and row["launches"][arm] == 29)
        require(type(samples[arm]) is list and len(samples[arm]) == len(ORDERS))
        for times in samples[arm]:
            require(
                type(times) is list
                and len(times) == 3
                and all(checks.positive(x) for x in times)
                and math.isclose(sum(times[:2]), times[2], abs_tol=0.002)
            )
    medians = {arm: list(map(median, zip(*samples[arm], strict=True))) for arm in ARMS}
    for k, expected in (("median_ms", medians), ("paired", summarize(samples))):
        require(
            json.dumps(row[k], sort_keys=True) == json.dumps(expected, sort_keys=True)
        )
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
    require(
        sr.digest(backward.__file__) == ADAPTER
        and dict(
            adapter=sr.digest(attention.__file__),
            forward=sr.digest(wheel.__file__),
            delta=sr.digest(attention._delta_extension().__file__),
            backward=sr.digest(backward.load_extension().__file__),
        )
        == cache.PINS
    )
    modules, build = compile_arms(torch, backward, root)
    launches = dict.fromkeys(ARMS, 0)
    original = cache.signature((*inputs, dy))
    cpu, device = torch.get_rng_state(), torch.cuda.get_rng_state()
    forward = getattr(wheel, cache.ENTRY)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]

    def unchanged():
        require(original == cache.signature((*inputs, dy)))
        require(
            torch.equal(cpu, torch.get_rng_state())
            and torch.equal(device, torch.cuda.get_rng_state())
        )

    def once(arm, verify):
        module = modules[arm]
        launch = getattr(module, sr.ENTRY)
        aux = []
        before = launches[arm]
        forwards = 0

        def observe_forward(*args):
            nonlocal forwards
            forwards += 1
            if verify:
                for dst in args[5:]:
                    dst.fill_(float("nan"))
                aux.extend(t.detach() for t in args[6:])
            return forward(*args)

        def observe_backward(*args):
            require(args[-3:] == PLAN)
            if verify:
                inputs_ok(torch, args)
                for dst in args[8:12]:
                    dst.fill_(float("nan"))
                aux.append(args[11].detach())
            launches[arm] += 1
            return launch(*args)

        with (
            patch.object(backward, "_EXTENSION", module),
            patch.object(module, sr.ENTRY, observe_backward),
            patch.object(wheel, cache.ENTRY, observe_forward),
        ):
            require(backward.load_extension() is module)
            q, k, v, mask, bias = inputs
            start, mid, end = events
            if not verify:
                start.record()
            with torch.autocast("cuda", torch.bfloat16, enabled=case["amp"]):
                y = api.turbo_attention(q, k, v, res_mask=mask, pair_bias=bias)
            if not verify:
                mid.record()
            grads = torch.autograd.grad(y, (q, k, v, bias), dy)
            if not verify:
                end.record()
                end.synchronize()
            require(forwards == 1 and launches[arm] == before + 1)
            if verify:
                require(len(aux) == 3 and all(torch.isfinite(t).all() for t in aux))
                unchanged()
                return (y.detach(), *grads, *aux)
            return [
                start.elapsed_time(mid),
                mid.elapsed_time(end),
                start.elapsed_time(end),
            ]

    reference = once("wheel", True)
    sr.exact(reference[:5], reference[:5])
    for arm in ARMS[1:]:
        cache.identical(reference, once(arm, True))
    del reference
    samples = {k: [] for k in ARMS}
    for i, order in enumerate(ORDERS[:4] + ORDERS):
        for arm in order:
            times = once(arm, False)
            if i >= 4:
                samples[arm].append(times)
    unchanged()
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
