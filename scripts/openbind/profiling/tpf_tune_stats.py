"""Replay 8138 on one H100 with FP32 row statistics staged beside Q/dO.

Only the private rebuild gets an additional leaf for this exact replay.
The original source, pitch, and all original kernels remain intact. Compare
the combined 68-word pitch and staged reads with the wheel and stock rebuild.
These timings alone cannot separate the effects of padding and staging.
"""

import argparse
import hashlib
import json
import signal
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import tpf_tune_banks as banks
from scripts.openbind.profiling import tpf_tune_sr as sr

CAPTURE = banks.CAPTURE
STATS = "41ce711b727fdbad2120628c928a1c96a62f488626d1c7686fd0d7156ca126b9"
EVIDENCE = dict(
    scratch_words=[65, 68],
    stats_bytes=2048,
    dynamic_shared_bytes=111616,
    min_ctas_per_sm=2,
    stats_copy_bytes=16,
    leaf_waves=[56, 56, 56, 24],
)

_LEAF = b"turbopairformer_sr_leaf_kernel"
_VARIANT = _LEAF + b"_stats"
_DECL = b"""
  // Modified locally for the OF3 replay. Keep the two statistics in FP32.
  static_assert(HeadDim == 32 && TaskInGridZ && OuterEqSeq);
  static_assert(kSrQueryTile == 32 && kOuterLeaf == 4 && kThreadsWg == 256);
  __shared__ __align__(16) float of3_lse[2][4][32];
  __shared__ __align__(16) float of3_delta[2][4][32];
"""

# The first 128 threads already load Q/dO. Warp four moves four words per
# lane per array. Both transfers precede the existing per-thread commit,
# wait and block barrier. The next iteration writes the opposite parity.
_STAGE = b"""
    if (warp_id == 4) {
      const int stats_slot = lane_id >> 3;
      const int stats_col = (lane_id & 7) * 4;
      const int64_t src = (slot_plane(stats_slot) * heads + head) * sequence
                          + query_start + stats_col;
      sr_cp_async_16(
          reinterpret_cast<__nv_bfloat16*>(&of3_lse[parity][stats_slot][stats_col]),
          reinterpret_cast<const __nv_bfloat16*>(logsumexp + src));
      sr_cp_async_16(
          reinterpret_cast<__nv_bfloat16*>(&of3_delta[parity][stats_slot][stats_col]),
          reinterpret_cast<const __nv_bfloat16*>(delta + src));
    }
"""

# A contiguous view may still have a nonzero storage offset. Check both
# base pointers on every dispatch. Query starts advance by 32 FP32 words.
# Check the compiled kernel's occupancy once, during the parity pass.
_GUARD = b"""
  TORCH_CHECK(HeadDim == 32 && io_head_dim == 32 && heads == 4 && sequence == 768);
  TORCH_CHECK(outer_eq && batch == 1 && batch_chunk == 1 && query_span == 768);
  TORCH_CHECK(leaves == 192 && resident_leaves == 56);
  TORCH_CHECK(logsumexp.device() == q.device() && delta.device() == q.device());
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(logsumexp.data_ptr()) % 16 == 0);
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(delta.data_ptr()) % 16 == 0);
  static constexpr int kStatsShared = 109 * 1024;
  TORCH_CHECK(kSharedBytesSr + 2 * 32 * (68 - kSrTreeStride) * 4 == kStatsShared);
  static const bool checked = []() {
    auto leaf = turbopairformer_sr_leaf_kernel_stats<32, true, true>;
    TORCH_CHECK(cudaFuncSetAttribute(leaf, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     kStatsShared) == cudaSuccess);
    cudaFuncAttributes attr{};
    TORCH_CHECK(cudaFuncGetAttributes(&attr, leaf) == cudaSuccess);
    TORCH_CHECK(attr.sharedSizeBytes == 2048 && attr.numRegs <= 128);
    int active = 0;
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, leaf, kThreadsWg, kStatsShared) == cudaSuccess && active >= 2);
    return true;
  }();
  TORCH_CHECK(checked);
  int stats_waves = 0;
"""
_WAVE = b"""
        TORCH_CHECK(batch_base == 0 && active_batch == 1 && query_base == 0);
        TORCH_CHECK(query_rows == 768 && task_in_grid_z && grid.x == 12 && grid.y == 4);
        TORCH_CHECK(stats_waves < 4 && leaf_base == 56 * stats_waves);
        TORCH_CHECK(wave_leaves == (stats_waves == 3 ? 24 : 56));
        TORCH_CHECK(grid.z == static_cast<unsigned int>(wave_leaves));
"""


def _once(text, before, after):
    if text.count(before) != 1:
        raise ValueError("Unexpected SR source structure")
    return text.replace(before, after, 1)


def _generate(source):
    # Verify the exact stock and 9413 source pins before borrowing its pitch.
    banks.transform(source)
    start = source.rindex(b"template <", 0, source.index(b"void " + _LEAF))
    end = source.index(b"\n}\n", start) + 3
    leaf = _once(source[start:end], _LEAF, _VARIANT)
    # Scope the wider pitch to the new specialization. Never patch the
    # namespace-level declaration used by the untouched library paths.
    body = leaf.index(b"\n", leaf.index(b"float attention_scale) {"))
    leaf = leaf[:body] + _DECL + banks.PADDED + leaf[body:]
    commit = b"    sr_cp_async_commit();"
    leaf = _once(leaf, commit, _STAGE + commit)
    for marker in (
        b"const int64_t stats_base =",
        b"const int query = query_start",
        b"const int64_t stats =",
    ):
        (line,) = (line for line in leaf.splitlines(keepends=True) if marker in line)
        leaf = _once(leaf, line, b"")
    for source_name, array in ((b"logsumexp", b"of3_lse"), (b"delta", b"of3_delta")):
        leaf = _once(
            leaf, source_name + b"[stats]", array + b"[parity][slot][query_in_tile]"
        )

    # Borrow the launch argument list. Leave all library kernels and the
    # split path intact. The private SR loop has no fallback launcher.
    launch = source.index(
        b"  " + _LEAF + b"<", source.index(b"void launch_sr_leaf_kernel(")
    )
    call = source[launch : source.index(b"\n}\n", launch) + 1]
    call = _once(
        call, _LEAF + b"<HeadDim, TaskInZ, OuterEq>", _VARIANT + b"<32, true, true>"
    )
    call = _once(call, b"kSharedBytesSr", b"kStatsShared")
    loop = source.index(b"void launch_sr(")
    stop = source.index(b"\n}\n", loop)
    body = source[loop:stop]
    guard = body.index(b"  set_sr_leaf_shared_memory<")
    first = body.index(b"        const auto launch_leaf =")
    last = body.index(b"        TORCH_CHECK(cudaGetLastError()", first)
    check = body.index(b"  const int64_t output_elements", last)
    body = (
        body[:guard]
        + _GUARD
        + body[guard:first]
        + _WAVE
        + call
        + b"        ++stats_waves;\n"
        + body[last:check]
        + b"  TORCH_CHECK(stats_waves == 4);\n"
        + body[check:]
    )
    return source[:end] + b"\n" + leaf + source[end:loop] + body + source[stop:]


def transform(source):
    changed = _generate(source)
    if hashlib.sha256(changed).hexdigest() != STATS:
        raise ValueError("Unexpected staged SR specialization")
    return changed


def _labels(value):
    """Name the harness's third slot consistently in profile and timing mode."""
    if isinstance(value, dict):
        return {_labels(k): _labels(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_labels(item) for item in value]
    if isinstance(value, str) and value in (
        "bounded",
        "bounded_vs_stock",
        "bounded_vs_wheel",
    ):
        return value.replace("bounded", "stats")
    return value


def run(torch, case, folder, profile=None):
    if (
        case["step"] != 236
        or case["args"][0].shape != (1, 768, 4, 768, 32)
        or profile not in (None, "stock", "stats")
    ):
        raise ValueError("Expected the 768-token capture and a known variant")
    before = torch.get_rng_state(), torch.cuda.get_rng_state()
    with patch.multiple(sr, transform=transform, BOUNDED=STATS):
        data = sr.run(case, folder, "bounded" if profile == "stats" else profile)
    after = torch.get_rng_state(), torch.cuda.get_rng_state()
    if not all(torch.equal(a, b) for a, b in zip(before, after, strict=True)):
        raise ValueError("Replay changed CPU or CUDA RNG state")
    if (
        data["build"]["source_sha256"] != dict(stock=sr.STOCK, bounded=STATS)
        or data["build"]["binary_sha256"]["wheel"] != sr.WHEEL
        or data["sr_dispatch_verified"] != sr.ARMS
        or data["exact_bitwise_parity"] != sr.LABELS
    ):
        raise ValueError("Unexpected SR build or missing parity evidence")
    return dict(**_labels(data), rng_unchanged=True, **EVIDENCE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--profile", choices=("stock", "stats"))
    args = parser.parse_args()
    signal.alarm(540)
    try:
        import torch

        from openfold3.entry_points.import_utils import _configure_torch_backend

        _configure_torch_backend()
        torch.cuda.set_device(0)
        if (
            torch.cuda.device_count() != 1
            or torch.cuda.get_device_capability() != (9, 0)
            or torch.cuda.get_device_name() != "NVIDIA H100 80GB HBM3"
            or torch.__version__ != "2.10.0+cu128"
        ):
            raise ValueError("Use the qualified H100 runtime")
        torch.set_float32_matmul_precision("high")
        with args.capture.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != CAPTURE:
                raise ValueError("Expected the verified capture from job 8138")
            stream.seek(0)
            case = torch.load(stream, weights_only=True, map_location="cuda:0")
        with tempfile.TemporaryDirectory() as scratch:
            data = run(torch, case, Path(scratch).resolve(), args.profile)
        print(json.dumps(dict(input_sha256=CAPTURE, **data), allow_nan=False))
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
