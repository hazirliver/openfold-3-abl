"""Schedule an existing ordered dQ reduction as completed planes become available.

Only for a private 8138 replay. A single binary supplies the unchanged
reduction, a serial split and four bounded split launches on another stream.
The dQ producer stores disjoint groups of four outer planes per leaf. Each
group includes every key block and every query row for this exact layout.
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

dkv, sr, pv, require = joint.dkv, joint.sr, joint.pv, joint.require
MODES = dict(
    joint=-1, serial=0, stream16=16, stream64=64, stream256=256, stream1024=1024
)
ARMS = ("wheel", *MODES)
ORDERS = [
    arms[i:] + arms[:i]
    for arms in (ARMS, ARMS[::-1], ARMS, ARMS[::-1])
    for i in range(len(ARMS))
]
PIN = "ecef971fb73ead15d1811a2d9d10b03e8e77e07d7aadb3c0fc75e83a118f91ac"

HEADER = """// Modified for a single-device OF3 scheduling replay.
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
static thread_local int of3_dq_blocks = -1;
static thread_local int of3_dq_parts = 0;
"""
SETUP = """  TORCH_CHECK(HeadDim == 32 && io_head_dim == 32 && batch == 1 &&
              batch_chunk == 1 && heads == 4 && outer_count == 768 &&
              sequence == 768 && query_span == 768 &&
              resident_leaves == 56 && key_blocks == 12 && kOuterLeaf == 4,
              "Expected dense 8138 backward plan");
  of3_dq_parts = 0;
  const auto primary = at::cuda::getCurrentCUDAStream();
  const auto auxiliary =
      of3_dq_blocks > 0 ? at::cuda::getStreamFromPool(false) : primary;
  TORCH_CHECK(stream == primary.stream() &&
              (of3_dq_blocks <= 0 || auxiliary.stream() != stream),
              "Unexpected reduction stream");
  at::cuda::CUDAEvent written, consumed;
"""
WAVE = """
        if (of3_dq_blocks >= 0) {
          const int64_t per_leaf = int64_t(kOuterLeaf) * heads * sequence * io_head_dim;
          const int64_t base = leaf_base * per_leaf, n = wave_leaves * per_leaf;
          const int64_t stride = int64_t(total_planes) * heads * sequence * io_head_dim;
          TORCH_CHECK(query_base == 0 && query_rows == sequence && base + n <= stride &&
                      out_dq.numel() == stride && n % 8 == 0, "Bad reduction slab");
          if (of3_dq_blocks > 0) {
            written.record(primary);
            written.block(auxiliary);
          }
          const unsigned int blocks = of3_dq_blocks > 0 ? of3_dq_blocks :
              static_cast<unsigned int>(positive_ceil_div(n / 8, 256));
          turbopairformer_sr_dq_reduce_kernel<<<blocks, 256, 0, auxiliary.stream()>>>(
              reinterpret_cast<const __nv_bfloat16*>(dq_partials.data_ptr()) + base,
              reinterpret_cast<__nv_bfloat16*>(out_dq.data_ptr()) + base, n, stride,
              key_blocks, attention_scale);
          TORCH_CHECK(cudaGetLastError() == cudaSuccess, "Wave reduction failed");
          ++of3_dq_parts;
        }"""
JOIN = """  if (of3_dq_blocks >= 0) {
    if (of3_dq_blocks > 0) {
      consumed.record(auxiliary);
      consumed.block(primary);
    }
    TORCH_CHECK(of3_dq_parts == 4, "Missing reduction wave");
    return;
  }
"""
EXPOSE = """
  module.def("set_blocks", [](int blocks) { of3_dq_blocks = blocks; });
  module.def("parts", []() { return of3_dq_parts; });"""


def transform(source):
    text = joint.stats.transform(source).decode()
    leaf = (
        "        TORCH_CHECK(cudaGetLastError() == cudaSuccess, "
        '"TurboPairFormer SR leaf launch failed");'
    )
    setup = "  set_sr_leaf_shared_memory<HeadDim, true>(kSharedBytesSr);"
    tail = "  const int64_t output_elements = out_dq.numel();"
    export = "PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {"
    for old, new in (
        ("#include <ATen/cuda/CUDAContext.h>\n", HEADER),
        (setup, SETUP + setup),
        (leaf, leaf + WAVE),
        (tail, JOIN + tail),
        (export, export + EXPOSE),
    ):
        require(text.count(old) == 1)
        text = text.replace(old, new)
    return text.encode()


def summarize(samples):
    result = {}
    for arm in ARMS:
        if arm == "joint":
            continue
        pairs = list(zip(samples["joint"], samples[arm], strict=True))
        delta = [[a[i] - b[i] for a, b in pairs] for i in range(3)]
        result[arm] = dict(
            saved_ms=list(map(median, delta)),
            faster=[sum(v > 0 for v in col) for col in delta],
        )
    return result


def validate(row):
    require(row["input_sha256"] == pv.cache.CAPTURE and row["source"] == PIN)
    require(row["modes"] == MODES and row["orders"] == [list(r) for r in ORDERS])
    for key in ("launches", "forwards"):
        require(row[key] == dict.fromkeys(ARMS, len(ORDERS) + 5))
    joint.verify_machine("forward", "pv", row["forward_machine"])
    joint.verify_machine("backward", "joint", row["backward_machine"])
    require(
        row["parts"]
        == {k: int(v >= 0) * 4 * (len(ORDERS) + 5) for k, v in MODES.items()}
    )
    samples = row["samples_ms"]
    require(set(samples) == set(ARMS) and row["paired"] == summarize(samples))
    for arm, trials in samples.items():
        require(
            len(trials) == len(ORDERS)
            and row["median_ms"][arm] == list(map(median, zip(*trials, strict=True)))
        )
        for values in trials:
            require(
                len(values) == 3 and all(math.isfinite(v) and v > 0 for v in values)
            )
            require(math.isclose(sum(values[:2]), values[2], abs_tol=0.002))
    return row


def build(stack, torch, backward, root):
    from turbopairformer import _triangle_attention as attention

    driver = ctypes.CDLL("libcuda.so.1")

    def module(direction, key, source, name, entry):
        folder = root / direction
        folder.mkdir()
        with (
            patch.multiple(sr, SOURCE=name, ENTRY=entry),
            tempfile.TemporaryFile(mode="w+") as log,
            redirect_stderr(log),
        ):
            loaded = sr.compile_module(folder, direction + "_" + key, source, torch)
            log.seek(0)
            text = log.read()
        machine = joint.inspect_binary(
            driver, folder, loaded.__file__, direction, key, text
        )
        return loaded, machine

    src = transform(Path(backward.__file__).with_name(sr.SOURCE).read_bytes())
    require(hashlib.sha256(src).hexdigest() == PIN)
    fwd = pv.variant.transform(
        Path(attention.__file__).with_name(pv.SOURCE).read_bytes()
    )
    forward, fm = module("forward", "pv", fwd, pv.SOURCE, pv.cache.ENTRY)
    kernel, bm = module("backward", "joint", src, sr.SOURCE, sr.ENTRY)
    original = attention._forward_extension()
    reference = getattr(original, pv.cache.ENTRY)
    tuned = getattr(forward, pv.cache.ENTRY)
    parts = dict.fromkeys(MODES, 0)
    forwards = dict.fromkeys(ARMS, 0)

    def bind(arm, blocks):
        def run(*args):
            kernel.set_blocks(blocks)
            out = getattr(kernel, sr.ENTRY)(*args)
            n = kernel.parts()
            require(n == (4 if blocks >= 0 else 0))
            parts[arm] += n
            return out

        return SimpleNamespace(**{sr.ENTRY: run})

    modules = dict(wheel=backward.load_extension())
    modules.update({k: bind(k, v) for k, v in MODES.items()})
    names = {id(m): k for k, m in modules.items()}

    def route(*args):
        arm = names[id(backward.load_extension())]
        pv.inputs_ok(torch, args)
        forwards[arm] += 1
        return (reference if arm == "wheel" else tuned)(*args)

    stack.enter_context(patch.object(original, pv.cache.ENTRY, route))
    return modules, dict(
        forward_machine=fm, backward_machine=bm, parts=parts, forwards=forwards
    )


def main(path):
    protocol = dict(
        input_sha256=pv.cache.CAPTURE,
        tpf="0.1.3.post1",
        source=PIN,
        orders=[list(r) for r in ORDERS],
        modes=MODES,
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
    signal.alarm(1400)
    require(len(sys.argv) == 2)
    print(json.dumps(main(Path(sys.argv[1])), allow_nan=False))
