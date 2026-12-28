"""Four-way H100 replay of 8138 using the exact checks and timer from 9549.

The two modified arms use one PV binary. Their difference includes both
statistics staging and the wider scratch pitch of 9420. Residency is the
driver limit for each selected cubin, not achieved hardware utilization.
"""

import ctypes as ct
import itertools
import json
import math
import re
import signal
import subprocess
import sys
import tempfile
from contextlib import ExitStack, redirect_stderr
from pathlib import Path
from statistics import median
from unittest.mock import patch

from scripts.openbind.profiling import tpf_dkv as dkv
from scripts.openbind.profiling import tpf_dkv_stats as stats
from scripts.openbind.profiling import tpf_pv as pv
from scripts.openbind.profiling import tpf_tune_sr as sr

require = dkv.require
ROUTES = {
    "wheel": ["wheel", "wheel"],
    "stock": ["stock", "stock"],
    "pv_dkv": ["pv", "dkv"],
    "joint": ["pv", "joint"],
}
ARMS = tuple(ROUTES)
# Every consecutive quartet puts each arm in every slot once, including warmup.
ORDERS = [
    list(order[i:] + order[:i])
    for tail in itertools.permutations(ARMS[1:])
    for order in [(ARMS[0], *tail)]
    for i in range(4)
]
STATS_SYMBOL = dkv.SYMBOL.replace("kernelI", "kernel_statsI")
# shared_bytes_tma<32,true> and the two SR launchers.
FWD_SHARED = (64 * 40 + 4 * 64 * 32 + 2 * 64 * 64) * 2 + 2 * 64 * 4
STATS_SHARED = 109 * 1024
PROTOCOL = dict(
    dkv.PROTOCOL,
    modules=ROUTES,
    grid=dict(forward=pv.PROTOCOL["grid"], backward=dkv.PROTOCOL["grid"]),
    threads=dict(forward=128, backward=256),
    dynamic_shared_bytes=dict(
        forward=FWD_SHARED, backward=dkv.SHARED, joint=STATS_SHARED
    ),
    source_sha256=dict(
        forward=pv.PROTOCOL["source_sha256"],
        backward=dict(dkv.PROTOCOL["source_sha256"], joint=stats.VARIANT),
    ),
    orders=ORDERS,
    warmup_rounds=4,
)
del PROTOCOL["warmup_trios"]
DIRECTIONS = dict(forward=pv.ARMS, backward=(*dkv.ARMS, "joint"))


def verify_machine(direction, key, row):
    require(type(row) is dict and key in DIRECTIONS[direction])
    if direction == "forward":
        extra = dict(driver_static_shared=1024, max_blocks_per_sm=5)
        if key != "wheel":
            extra.update(spill_load_bytes=0, spill_store_bytes=0)
        require(all(type(row.get(k)) is int and row[k] == v for k, v in extra.items()))
        pv.verify_machine(key, {k: v for k, v in row.items() if k not in extra})
    else:
        if key == "joint":
            # The same 16 HGMMA sites use two extra 1 KiB FP32 arrays.
            require(
                type(row.get("static_shared"))
                is type(row.get("driver_static_shared"))
                is int
                and row["static_shared"] == 3072
                and row["driver_static_shared"] == 2048
            )
            row = dict(row, static_shared=1024, driver_static_shared=0)
            key = "dkv"
        with patch.object(dkv, "ARMS", DIRECTIONS["backward"][:-1]):
            dkv.verify_machine(key, row)


def inspect_binary(driver, folder, binary, direction, key, log):
    def dump(flag):
        return subprocess.check_output([dkv.TOOL, flag, binary], text=True, timeout=180)

    sass, usage = dump("--dump-sass"), dump("--dump-resource-usage")
    if direction == "forward":
        row = pv.disassembly(sass, usage)
        (symbol,) = [
            s for s in re.findall(r"Function (\S+):\s+REG:", usage) if pv.SYMBOL in s
        ]
        dynamic = FWD_SHARED
    else:
        staged = key == "joint"
        with patch.object(dkv, "SYMBOL", STATS_SYMBOL if staged else dkv.SYMBOL):
            symbol, row = dkv.disassembly(sass, usage)
        dynamic = STATS_SHARED if staged else dkv.SHARED
    if key != "wheel":
        row.update(dkv.spills(log, symbol, row))
    subprocess.run(
        [dkv.TOOL, "--extract-elf", "all", binary],
        cwd=folder,
        timeout=60,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    (cubin,) = folder.glob("*.cubin")
    with patch.multiple(dkv, THREADS=PROTOCOL["threads"][direction], SHARED=dynamic):
        row.update(dkv.occupancy(driver, cubin, symbol, row))
    verify_machine(direction, key, row)
    return row


def build(torch, attention, backward, root):
    """Separate module names avoid loading a stock binary for the wrong direction."""
    driver = ct.CDLL("libcuda.so.1")
    tools = {}
    for key, tool in (("nvcc", sr.NVCC), ("cuobjdump", dkv.TOOL)):
        text = subprocess.check_output([tool, "--version"], text=True, timeout=20)
        tools[key] = re.search(r"\bV(\d+\.\d+\.\d+)\b", text)[1]
    modules, hashes, machine = {}, {}, {}
    for direction in DIRECTIONS:
        if direction == "forward":
            wheel = attention._forward_extension()
            name, entry = pv.SOURCE, pv.cache.ENTRY
            stock = Path(attention.__file__).with_name(name).read_bytes()
            sources = dict(stock=stock, pv=pv.variant.transform(stock))
        else:
            wheel = backward.load_extension()
            name, entry = sr.SOURCE, sr.ENTRY
            stock = Path(backward.__file__).with_name(name).read_bytes()
            sources = dict(
                stock=stock,
                dkv=dkv.variant.transform(stock),
                joint=stats.transform(stock),
            )
        modules[direction] = {"wheel": wheel}
        hashes[direction], machine[direction] = {}, {}
        for key in DIRECTIONS[direction]:
            stem = f"{direction}_{key}"
            folder = root / stem
            folder.mkdir()
            text = None
            if key != "wheel":
                with (
                    patch.multiple(sr, SOURCE=name, ENTRY=entry),
                    tempfile.TemporaryFile(mode="w+") as log,
                    redirect_stderr(log),
                ):
                    modules[direction][key] = sr.compile_module(
                        folder, stem, sources[key], torch
                    )
                    log.seek(0)
                    text = log.read()
            binary = modules[direction][key].__file__
            hashes[direction][key] = sr.digest(binary)
            machine[direction][key] = inspect_binary(
                driver, folder, binary, direction, key, text
            )
    evidence = dict(tools=tools, binary_sha256=hashes, machine=machine)
    verify_build(evidence)
    return modules, evidence


def verify_build(data):
    tools = data["tools"]
    require(
        type(tools) is dict
        and set(tools) == {"nvcc", "cuobjdump"}
        and all(
            type(v) is str and re.fullmatch(r"\d+\.\d+\.\d+", v) for v in tools.values()
        )
    )
    for label in ("binary_sha256", "machine"):
        require(type(data[label]) is dict and data[label].keys() == DIRECTIONS.keys())
        for direction, keys in DIRECTIONS.items():
            block = data[label][direction]
            require(type(block) is dict and set(block) == set(keys))
    seen = set()
    for direction, keys in DIRECTIONS.items():
        hashes = data["binary_sha256"][direction]
        require(hashes["wheel"] == dkv.cache.PINS[direction])
        for key in keys:
            h = hashes[key]
            require(
                type(h) is str and re.fullmatch("[0-9a-f]{64}", h) and h not in seen
            )
            seen.add(h)
            verify_machine(direction, key, data["machine"][direction][key])


def summarize(samples):
    paired = {}
    for ref in ARMS[:-1]:
        saving = [
            [a - b for a, b in zip(x, y, strict=True)]
            for x, y in zip(samples[ref], samples["joint"], strict=True)
        ]
        paired[ref] = dict(
            median_saved_ms=[median(v) for v in zip(*saving, strict=True)],
            wins=[sum(n > 0 for n in v) for v in zip(*saving, strict=True)],
        )
    return paired


def validate(row):
    require(
        type(row) is dict
        and row.keys()
        == PROTOCOL.keys()
        | {
            "tools",
            "binary_sha256",
            "machine",
            "forward_launches",
            "launches",
            "samples_ms",
            "paired",
            "median_ms",
        }
    )

    def same(x, y):
        require(json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True))

    same({k: row[k] for k in PROTOCOL}, PROTOCOL)
    verify_build(row)
    for label in ("forward_launches", "launches"):
        same(row[label], dict.fromkeys(ARMS, 29))
    samples = row["samples_ms"]
    require(type(samples) is dict and set(samples) == set(ARMS))
    for rows in samples.values():
        require(type(rows) is list and len(rows) == len(ORDERS))
        for times in rows:
            require(
                type(times) is list
                and len(times) == 3
                and all(dkv.checks.positive(x) for x in times)
                and math.isclose(sum(times[:2]), times[2], abs_tol=0.002)
            )
    same(row["paired"], summarize(samples))
    same(
        row["median_ms"],
        {k: list(map(median, zip(*v, strict=True))) for k, v in samples.items()},
    )
    return row


def bind(stack, torch, backward, modules):
    """Route the wheel's shadow entry using the SR module selected by its timer."""
    forwards = {
        key: getattr(m, pv.cache.ENTRY) for key, m in modules["forward"].items()
    }
    active = {arm: modules["backward"][b] for arm, (_, b) in ROUTES.items()}
    names = {id(m): arm for arm, m in active.items()}
    require(len(names) == 4 and len({id(f) for f in forwards.values()}) == 3)
    counts = dict.fromkeys(ARMS, 0)

    def forward(*args):
        arm = names[id(backward.load_extension())]
        # Check alignment in the parity pass and every timed call, as in 9531.
        pv.inputs_ok(torch, args)
        counts[arm] += 1
        return forwards[ROUTES[arm][0]](*args)

    stack.enter_context(
        patch.object(modules["forward"]["wheel"], pv.cache.ENTRY, forward)
    )
    return active, counts


def main(path):
    # One private process. Keep 9549's tensor byte comparisons, RNG checks,
    # SR plan checks, timers, capture digest and single-device guards intact.
    with ExitStack() as stack:

        def compile_arms(torch, backward, root):
            from turbopairformer import _triangle_attention as attention

            modules, evidence = build(torch, attention, backward, root)
            active, counts = bind(stack, torch, backward, modules)
            return active, dict(evidence, forward_launches=counts)

        stack.enter_context(
            patch.multiple(
                dkv,
                ARMS=ARMS,
                ORDERS=ORDERS,
                PROTOCOL=PROTOCOL,
                compile_arms=compile_arms,
                summarize=summarize,
                validate=validate,
            )
        )
        return dkv.main(path)


if __name__ == "__main__":
    require(len(sys.argv) == 2)
    signal.alarm(1550)
    print(json.dumps(main(Path(sys.argv[1])), allow_nan=False))
