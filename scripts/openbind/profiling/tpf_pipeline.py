"""Two SM90a load scheduling experiments on the checked width-32 call.

A third K/V/bias slot allows two-tile lookahead. Separately, a fifth warp
owns the TMA submissions. The existing four consumer warps do the same
WGMMA, mask, online normalization and PV work, including all rounding.
Each variant uses a private translation unit and one pinned launch shape.
"""

import ctypes
import hashlib
import json
import math
import signal
import sys
import tempfile
from contextlib import ExitStack, redirect_stderr
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import tpf_joint as joint

pv, sr, dkv, require = joint.pv, joint.sr, joint.dkv, joint.require
ARMS = ("wheel", "joint", "three", "producer")
ORDERS = [[ARMS[joint.ARMS.index(a)] for a in seq] for seq in joint.ORDERS]
PINS = dict(
    joint=pv.variant.VARIANT,
    backward=joint.stats.VARIANT,
    three="40cffd59d5dac3ddb798531220cee96fee436f58955a1475d5718b0ae825abc8",
    producer="4aa7a2f0a6b2afea9afc8ea77a8b8063d2eb2898859ebc4c37cbdb6484a75d51",
)
THREADS = dict(joint=128, three=128, producer=160)
SHARED = dict(joint=38400, three=54784, producer=38400)


def once(src, old, new):
    require(src.count(old) == 1)
    return src.replace(old, new)


def three_stages(body):
    """The mask keeps its original two slots. Only TMA storage grows."""
    for prefix in ("k", "v", "bias"):
        name = prefix + "_load_barriers"
        body = once(body, name + "[2];", name + "[3];")
        line = f"mbarrier_init(&{name}[1], 1);"
        body = once(
            body, line + "\n", line + f"\n        mbarrier_init(&{name}[2], 1);\n"
        )
    require(body.count(" + 2 * kKVTileElements;") == 2)
    body = body.replace(" + 2 * kKVTileElements;", " + 3 * kKVTileElements;")
    body = once(
        body, "BiasTma ? 2 * kBiasTileElements", "BiasTma ? 3 * kBiasTileElements"
    )
    body = once(
        body,
        "4 * kBlockN * HeadDim + (BiasTma ? 2 * kBlockM",
        "6 * kBlockN * HeadDim + (BiasTma ? 3 * kBlockM",
    )
    body = once(
        body,
        "prefetch_bias_tile(0, 0);",
        """prefetch_bias_tile(0, 0);
    if (key_tile_count > 1) {
        prefetch_k_tile(1, 1);
        prefetch_v_tile(1, 1);
        prefetch_bias_tile(1, 1);
    }""",
    )
    body = once(
        body,
        "const int buffer_slot = key_tile_index & 1;",
        """const int mask_slot = key_tile_index & 1;
        const int buffer_slot = key_tile_index % 3;""",
    )
    body = once(body, "(key_tile_index >> 1) & 1;", "(key_tile_index / 3) & 1;")
    body = once(
        body,
        "shared_mask_buffers + buffer_slot * kBlockN",
        "shared_mask_buffers + mask_slot * kBlockN",
    )
    body = once(
        body,
        "shared_mask_buffers[(buffer_slot ^ 1)",
        "shared_mask_buffers[(mask_slot ^ 1)",
    )
    body = once(
        body,
        "if (has_next_key_tile) {\n            prefetch_k_tile(",
        "if (key_tile_index + 2 < key_tile_count) {\n            prefetch_k_tile(",
    )
    args = "key_tile_index + 1, buffer_slot ^ 1"
    require(body.count(args) == 3)
    return body.replace(args, "key_tile_index + 2, (key_tile_index + 2) % 3")


def producer_warp(body):
    """Use a single uniform CTA barrier per tile across all five warps."""
    body = once(
        body,
        "__launch_bounds__(kThreads) void turbopairformer_triangle_forward_tma_kernel",
        "__launch_bounds__(kThreads + kWarpSize) void "
        "turbopairformer_triangle_forward_tma_kernel",
    )
    body = once(
        body,
        "<<<grid, kThreads, shared_memory_bytes, stream>>>(\n            k_map",
        "<<<grid, kThreads + kWarpSize, shared_memory_bytes, stream>>>("
        "\n            k_map",
    )
    head, mark, tail = body.partition("// These helpers submit asynchronous copies")
    require(mark and tail.count("if (threadIdx.x == 0) {") >= 3)
    head = once(
        head,
        "element_index < kRowsPerWarp * HeadDim;",
        "warp_id < 4 && element_index < kRowsPerWarp * HeadDim;",
    )
    head = once(
        head,
        "channel_chunk < HeadDim / 16;",
        "warp_id < 4 && channel_chunk < HeadDim / 16;",
    )
    helpers, loop = tail.split(
        "// Start the first transfers before entering the key loop."
    )
    require(helpers.count("if (threadIdx.x == 0) {") == 3)
    helpers = helpers.replace(
        "if (threadIdx.x == 0) {", "if (threadIdx.x == kThreads) {"
    )
    begin = loop.index("        // Load the next K/V tiles")
    end = loop.index("        wgmma_wait_zero();", begin)
    loads = loop[begin:end]
    require(loads.count("prefetch_") == 3)
    loop = loop[:begin] + loop[end:]
    start = "        // Prefetch the next mask value"
    loop = once(
        loop,
        start,
        "        if (warp_id == 4) {\n" + loads + "        } else {\n" + start,
    )
    barrier = "        __syncthreads();  // Finish all reads"
    loop = once(loop, barrier, "        }\n" + barrier)
    final = "    // C. Finish after every key tile"
    loop = once(loop, final, "    if (warp_id == 4) return;\n" + final)
    return head + mark + helpers + loop


def transform(src, arm):
    require(hashlib.sha256(src).hexdigest() == PINS["joint"])
    if arm == "joint":
        return src
    before, mark, body = src.decode().partition("// Forward path 2:")
    require(mark and arm in ("three", "producer"))
    update = three_stages if arm == "three" else producer_warp
    return (before + mark + update(body)).encode()


def check_forward(arm, row):
    if arm == "joint":
        joint.verify_machine("forward", "pv", row)
        return
    require(
        arm in ("producer", "three")
        and row["driver_static_shared"] == 1024
        and row["static_shared"] == 2048
        and 0 < row["registers"] <= 255
        and row["max_blocks_per_sm"] > 0
        and row["qk"] == 2
        and row["pv_warpgroup"] == 4
        and row["pv_warp"] == 0
        and row["tma"] >= 3
        and all(type(v) is int and v >= 0 for v in row.values())
    )


def build(stack, torch, backward, root):
    from turbopairformer import _triangle_attention as attention

    driver = ctypes.CDLL("libcuda.so.1")

    def compile_one(label, src):
        require(hashlib.sha256(src).hexdigest() == PINS[label])
        folder = root / label
        folder.mkdir()
        forward = label != "backward"
        name, entry = (pv.SOURCE, pv.cache.ENTRY) if forward else (sr.SOURCE, sr.ENTRY)
        with (
            patch.multiple(sr, SOURCE=name, ENTRY=entry),
            tempfile.TemporaryFile(mode="w+") as log,
            redirect_stderr(log),
        ):
            impl = sr.compile_module(folder, "schedule_" + label, src, torch)
            log.seek(0)
            messages = log.read()
        if forward:

            def check(direction, key, stats):
                require((direction, key) == ("forward", "pv"))
                check_forward(label, stats)

            with (
                patch.object(joint, "FWD_SHARED", SHARED[label]),
                patch.dict(joint.PROTOCOL["threads"], forward=THREADS[label]),
                patch.object(joint, "verify_machine", check)
                if label != "joint"
                else ExitStack(),
            ):
                stats = joint.inspect_binary(
                    driver, folder, impl.__file__, "forward", "pv", messages
                )
        else:
            stats = joint.inspect_binary(
                driver, folder, impl.__file__, "backward", "joint", messages
            )
        return impl, stats

    src = pv.variant.transform(
        Path(attention.__file__).with_name(pv.SOURCE).read_bytes()
    )
    base = joint.stats.transform(
        Path(backward.__file__).with_name(sr.SOURCE).read_bytes()
    )
    kernel, bm = compile_one("backward", base)
    wheel = attention._forward_extension()
    dispatch = dict(wheel=getattr(wheel, pv.cache.ENTRY))
    modules = dict(wheel=backward.load_extension())
    machines = {}
    for arm in ARMS[1:]:
        impl, machines[arm] = compile_one(arm, transform(src, arm))
        dispatch[arm] = getattr(impl, pv.cache.ENTRY)
        modules[arm] = SimpleNamespace(**{sr.ENTRY: getattr(kernel, sr.ENTRY)})
    names = {id(m): k for k, m in modules.items()}
    forwards = dict.fromkeys(ARMS, 0)

    def route(*args):
        arm = names[id(backward.load_extension())]
        pv.inputs_ok(torch, args)
        forwards[arm] += 1
        return dispatch[arm](*args)

    stack.enter_context(patch.object(wheel, pv.cache.ENTRY, route))
    return modules, dict(
        forward_machine=machines, backward_machine=bm, forwards=forwards
    )


def summarize(samples):
    result = {}
    for arm in ARMS:
        if arm == "joint":
            continue
        pairs = list(zip(samples["joint"], samples[arm], strict=True))
        savings = [[a[i] - b[i] for a, b in pairs] for i in range(3)]
        result[arm] = dict(
            saved_ms=list(map(median, savings)),
            faster=[sum(x > 0 for x in group) for group in savings],
        )
    return result


PROTOCOL = dict(
    source=PINS,
    input_sha256=pv.cache.CAPTURE,
    tpf="0.1.3.post1",
    threads=THREADS,
    dynamic_shared_bytes=SHARED,
    orders=ORDERS,
)


def validate(row):
    require(all(row[k] == v for k, v in PROTOCOL.items()))
    for key in ("launches", "forwards"):
        require(row[key] == dict.fromkeys(ARMS, 29))
    require(set(row["forward_machine"]) == set(ARMS[1:]))
    for k, machine in row["forward_machine"].items():
        check_forward(k, machine)
    joint.verify_machine("backward", "joint", row["backward_machine"])
    samples = row["samples_ms"]
    require(set(samples) == set(ARMS) and row["paired"] == summarize(samples))
    for k, values in samples.items():
        require(
            len(values) == 24
            and row["median_ms"][k] == list(map(median, zip(*values, strict=True)))
        )
        for f, b, total in values:
            require(all(math.isfinite(t) and t > 0 for t in (f, b, total)))
            require(math.isclose(f + b, total, abs_tol=0.002))
    return row


def main(path):
    with ExitStack() as stack:

        def compile_arms(*args):
            return build(stack, *args)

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
    signal.alarm(1580)
    require(len(sys.argv) == 2)
    print(json.dumps(main(Path(sys.argv[1])), allow_nan=False))
