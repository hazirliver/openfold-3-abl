"""Identity-only softmax history rescaling, with a separate census kernel.

One captured 768 call on SM90a. The diagnostic binary counts rows, warps
and whole warp groups by key tile. Timed modules contain no counters and
share the tuned backward. All arithmetic on non-identity scales is unchanged.
"""

import ctypes
import hashlib
import itertools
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

dkv, pv, sr, require = joint.dkv, joint.pv, joint.sr, joint.require
ARMS = ("wheel", "joint", "lane", "warp")
ORDERS = [list(r) for r in itertools.permutations(ARMS)]
PINS = {
    "joint": "2e29b0904d7da31a478a63b81fb29ef7fbb92aff29838a8ac47e1a60e6100c3e",
    "lane": "4ed909b1bf139c65726c1e92f94199863b68b81ab55e9fa510714a521bf06841",
    "warp": "88938204ea3ba0a545e9047666d71653a70aa8b8fbd6c47b202249a5e001bbcd",
    "census": "9033fc5cfbe2ae36d5a1b6b4b7339307e6efcb773099ba8871ab950c9f5fcf2c",
    "backward": "684f03f8239de1f25bed557859d5cb8fccc2c550dcf0d89cdf544ddc40dfe5b9",
}
COUNTERS = """
// Count each row once despite four lanes sharing the running maximum.
__device__ unsigned int of3_tiles[12][7] = {};
"""
OBSERVE = """
        const bool pair_same = history_scale[0] == 1.0f && history_scale[1] == 1.0f;
        const bool warp_same = __all_sync(0xffffffffu, pair_same);
        const int group_matches = __syncthreads_count(pair_same);
        if (key_tile_index < 12) {
            auto* counters = of3_tiles[key_tile_index];
            if (lane_id % 4 == 0) {
                const unsigned int count = (history_scale[0] == 1.0f)
                                         + (history_scale[1] == 1.0f);
                atomicAdd(counters, 2u);
                atomicAdd(counters + 1, count);
                atomicAdd(counters + 2, static_cast<unsigned int>(pair_same));
                atomicAdd(counters + 5, unchanged);
                atomicAdd(counters + 6, empty_rows);
            }
            if (lane_id == 0 && warp_same) atomicAdd(counters + 3, 1u);
            if (threadIdx.x == 0 && group_matches == 128) atomicAdd(counters + 4, 1u);
        }
"""
EXPORT = """
    module.def("census", []() {
        unsigned int host[12][7];
        TORCH_CHECK(cudaDeviceSynchronize() == cudaSuccess, "Census launch failed");
        TORCH_CHECK(cudaMemcpyFromSymbol(host, of3_tiles, sizeof(host)) == cudaSuccess,
                    "Census copy failed");
        pybind11::list result;
        for (const auto& tile : host) {
            pybind11::list counts;
            for (const auto n : tile) counts.append(n);
            result.append(counts);
        }
        return result;
    });"""


def once(text, anchor, value):
    require(text.count(anchor) == 1)
    return text.replace(anchor, value)


def transform(src, arm):
    """Edit only the TMA specialization's history scaling, leaving PV intact."""
    require(arm in (*ARMS[1:], "census"))
    if arm == "joint":
        return src
    code, mark, tail = src.decode().rpartition("// Stage 4: update the maximum")
    require(mark and code.count(mark) == 1)
    start = tail.index("#pragma unroll", tail.index("running_weight_sum[row_slot] *="))
    finish = tail.index("        // Stage 5:", start)
    scale = tail[start:finish]
    require(scale.count("output_accumulators[") == 2 and scale.count("*=") == 2)
    if arm == "census":
        code = once(code, "namespace {", "namespace {\n" + COUNTERS)
        tail = once(tail, scale, OBSERVE + scale)
        head = "        float history_scale[2];"
        tail = once(
            tail, head, head + "\n        unsigned int unchanged = 0, empty_rows = 0;"
        )
        update = "            running_row_max[row_slot] = updated_row_max;"
        tail = once(
            tail,
            update,
            """            unchanged += updated_row_max == running_row_max[row_slot];
            empty_rows += updated_row_max == -std::numeric_limits<float>::infinity();
"""
            + update,
        )
        export = "PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {"
        tail = once(tail, export, export + EXPORT)
    else:
        predicate = "history_scale[0] != 1.0f || history_scale[1] != 1.0f"
        if arm == "warp":
            predicate = f"__any_sync(0xffffffffu, {predicate})"
        tail = once(
            tail, scale, "        if (" + predicate + ") {\n" + scale + "        }\n"
        )
    return (code + mark + tail).encode()


def census(rows):
    require(len(rows) == 12)
    total = 768 * 768 * 4
    for n, same, pair, warp, group, unchanged, empty in rows:
        require(
            n == total
            and 0 <= group * 64 <= warp * 16 <= pair * 2 <= same <= n
            and 0 <= empty <= unchanged <= n
            and unchanged - empty <= same
            and all(
                type(x) is int for x in (n, same, pair, warp, group, unchanged, empty)
            )
        )
    # At first tile there is no prior finite maximum.
    require(rows[0][1:5] == [0] * 4)
    return dict(
        by_key_tile=rows,
        columns=[
            "rows",
            "unit_scale",
            "unit_pairs",
            "unit_warps",
            "unit_groups",
            "unchanged_max",
            "empty_rows",
        ],
        fraction=[
            sum(r[i] for r in rows) * scale / (total * 12)
            for i, scale in enumerate([1, 1, 2, 16, 64, 1, 1])
        ],
    )


def summarize(samples):
    results = {}
    for arm in ARMS:
        if arm == "joint":
            continue
        pairs = list(zip(samples["joint"], samples[arm], strict=True))
        changes = [[x[i] - y[i] for x, y in pairs] for i in range(3)]
        results[arm] = dict(
            saved_ms=list(map(median, changes)),
            faster=[sum(x > 0 for x in col) for col in changes],
        )
    return results


def validate(row):
    require(row["source"] == PINS and row["input_sha256"] == pv.cache.CAPTURE)
    require(row["orders"] == ORDERS and row["tpf"] == "0.1.3.post1")
    require(row["census"] == census(row["census"]["by_key_tile"]))
    for k in ("launches", "forwards"):
        require(row[k] == dict.fromkeys(ARMS, 29))
    require(set(row["forward_machine"]) == set(ARMS[1:]))
    for stats in row["forward_machine"].values():
        joint.verify_machine("forward", "pv", stats)
    joint.verify_machine("backward", "joint", row["backward_machine"])
    samples = row["samples_ms"]
    require(set(samples) == set(ARMS) and row["paired"] == summarize(samples))
    for arm, trials in samples.items():
        require(len(trials) == len(ORDERS))
        require(row["median_ms"][arm] == list(map(median, zip(*trials, strict=True))))
        for a, b, t in trials:
            require(all(math.isfinite(x) and x > 0 for x in (a, b, t)))
            require(math.isclose(a + b, t, abs_tol=0.002))
    return row


def build(stack, torch, backward, root):
    from turbopairformer import _triangle_attention as attention

    driver = ctypes.CDLL("libcuda.so.1")

    def module(label, src):
        forward = label != "backward"
        direction, key = ("forward", "pv") if forward else ("backward", "joint")
        name, entry = (pv.SOURCE, pv.cache.ENTRY) if forward else (sr.SOURCE, sr.ENTRY)
        require(hashlib.sha256(src).hexdigest() == PINS[label])
        folder = root / label
        folder.mkdir()
        with (
            patch.multiple(sr, SOURCE=name, ENTRY=entry),
            tempfile.TemporaryFile(mode="w+") as log,
            redirect_stderr(log),
        ):
            impl = sr.compile_module(folder, "scale_" + label, src, torch)
            log.seek(0)
            messages = log.read()
        stats = None
        if label != "census":
            stats = joint.inspect_binary(
                driver, folder, impl.__file__, direction, key, messages
            )
        return impl, stats

    src = pv.variant.transform(
        Path(attention.__file__).with_name(pv.SOURCE).read_bytes()
    )
    base = joint.stats.transform(
        Path(backward.__file__).with_name(sr.SOURCE).read_bytes()
    )
    kernel, bm = module("backward", base)
    probe, _ = module("census", transform(src, "census"))
    wheel = attention._forward_extension()
    dispatch = dict(wheel=getattr(wheel, pv.cache.ENTRY))
    modules = dict(wheel=backward.load_extension())
    machines = {}
    for arm in ARMS[1:]:
        impl, machines[arm] = module(arm, transform(src, arm))
        dispatch[arm] = getattr(impl, pv.cache.ENTRY)
        modules[arm] = SimpleNamespace(**{sr.ENTRY: getattr(kernel, sr.ENTRY)})
    names = {id(m): k for k, m in modules.items()}
    forwards = dict.fromkeys(ARMS, 0)
    counts = {}

    def route(*args):
        arm = names[id(backward.load_extension())]
        pv.inputs_ok(torch, args)
        forwards[arm] += 1
        out = dispatch[arm](*args)
        if arm == "joint" and forwards[arm] == 1:
            # Outside event timing, compare output, LSE and shadow residual.
            scratch = tuple(torch.full_like(t, float("nan")) for t in args[5:])
            getattr(probe, pv.cache.ENTRY)(*args[:5], *scratch)
            pv.cache.identical(args[5:], scratch)
            counts.update(census(probe.census()))
        return out

    stack.enter_context(patch.object(wheel, pv.cache.ENTRY, route))
    return modules, dict(
        forward_machine=machines, backward_machine=bm, forwards=forwards, census=counts
    )


def main(path):
    protocol = dict(
        input_sha256=pv.cache.CAPTURE, tpf="0.1.3.post1", source=PINS, orders=ORDERS
    )
    with ExitStack() as stack:

        def compile_arms(*args):
            return build(stack, *args)

        stack.enter_context(
            patch.multiple(
                dkv,
                ARMS=ARMS,
                ORDERS=ORDERS,
                PROTOCOL=protocol,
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
