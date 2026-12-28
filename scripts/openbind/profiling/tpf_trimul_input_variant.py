"""Generate the isolated SM90a trimul input trial from a pinned wheel string.

One block owns all 128 output channels of 64 rows. The 16 warps share a
single normalization of each row and keep the stock per-warp 32 x 80 GEMM.
The original wheel, contraction, output and backward paths stay untouched.
"""

import hashlib

SOURCE = "3f9eb2165f3603d3a9569225b28cc7715a0f714499eb19845b2e5d7c6e543056"
VARIANT = "c07669f97e4af6946e9a8e574806474061de2a63c3ef0c72973f2aad2f026210"
KERNEL = "of3_trimul_in_fwd_128_kernel"
SHARED = 228352
_STOCK = "trimul_in_fwd_kernel"
_START = "__global__ void __launch_bounds__(256, 2) " + _STOCK
_WRAPPER = "std::vector<torch::Tensor> trimul_in_fwd("
_GUARD = """  TORCH_CHECK(B == 1 && NN == 768L * 768L && C == 128 && H == 128,
              op, " requires a single 768-token pair grid with width 128");
"""
_STORAGE = """  constexpr long rows = 768L * 768L, NN = rows;
  constexpr int C = 128, H = 128, input_row_stride = 136;
  extern __shared__ bf16 shared_storage[];
  bf16* shared_weights = shared_storage;
  bf16* shared_normalized_input = shared_weights + 640 * input_row_stride;
  bf16* shared_a_tile = shared_normalized_input + 64 * input_row_stride;
  bf16* shared_b_tile = shared_a_tile + 128 * 72;
"""
_WEIGHTS = """      const int projection = rem >> 4;
      const float* matrix = projection == 0 ? w_ap : projection == 1 ? w_ag
                          : projection == 2 ? w_bp : projection == 3 ? w_bg : w_g;
      const float* src = matrix + (wcg * 16 + (rem & 15)) * C + q * 8;
"""
_GATE = """
      // Four lanes own two groups of eight BF16 logits for each row.
      // Exchange pairs with the neighboring lane, then store in row order.
      const int k = lane_id & 3;
      const int col = warp_column_group * 16 + 8 * (k & 1) + 2 * (k & 2);
#pragma unroll
      for (int part = 0; part < 2; ++part) {
        unsigned lo = logits[part][0], hi = logits[part][1];
        unsigned other = __shfl_xor_sync(FULL, (k & 1) ? lo : hi, 1);
        uint2 packed = (k & 1) ? make_uint2(other, hi) : make_uint2(lo, other);
        *reinterpret_cast<uint2*>(gate_out + (row_lo + 8 * part) * H + col) = packed;
      }"""
_STORE = """    // E. The host guard guarantees full 64-row tiles in one batch.
#pragma unroll
    for (int id = thread_id; id < 128 * 8; id += 512) {
      int h = id >> 3, r = (id & 7) * 8;
      long addr = h * NN + row0 + r;
      *reinterpret_cast<uint4*>(a_out + addr) =
          *reinterpret_cast<const uint4*>(shared_a_tile + h * 72 + r);
      *reinterpret_cast<uint4*>(b_out + addr) =
          *reinterpret_cast<const uint4*>(shared_b_tile + h * 72 + r);
    }
"""
_BYTES = f"""  constexpr int shared_bytes =
      ((640 + 64) * 136 + 2 * 128 * 72) * sizeof(bf16);
  static_assert(shared_bytes == {SHARED});
"""


def _replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError("Ambiguous trimul input anchor")
    return text.replace(old, new)


def _region(text, start, end, replacement):
    left = text.index(start)
    right = text.index(end, left)
    return text[:left] + replacement + text[right:]


def _kernel(body):
    body = _replace(
        body,
        _START,
        "// Modified for OF3 replay: two warps per 16 channels and 64 rows.\n"
        "__global__ void __launch_bounds__(512, 1) " + KERNEL,
    )
    body = _replace(
        body,
        "    long rows,\n    long NN,\n    int C,\n    int H,",
        "    long /*rows*/,\n    long /*NN*/,\n    int /*C*/,\n    int /*H*/,",
    )
    body = _region(body, "  // Shared layout:", "\n  const int thread_id", _STORAGE)
    body = _replace(body, "  const int channel_slice = blockIdx.x;\n", "")
    body = _region(body, "    const float* wsrc[5]", "    int chunks_per_col", "")
    body = _region(body, "      const float* src =", "      union {", _WEIGHTS)
    body = _replace(
        body, "160 * chunks_per_col; i += 256", "640 * chunks_per_col; i += 512"
    )
    # Preserve row arithmetic and the exact warp reduction tree. Each warp
    # now owns four complete input rows, once across all channel groups.
    body = _replace(body, "tile * 128", "tile * 64", 2)
    body = _replace(body, "Only channel slice 0 writes", "The owning warp writes")
    body = _replace(body, "Load all 16 rows", "Load all four rows")
    body = _replace(body, "uint2 raw[16]", "uint2 raw[4]")
    body = _replace(body, "it < 16", "it < 4", 2)
    body = _replace(body, "warp_id * 16 + it", "warp_id * 4 + it", 2)
    body = _replace(body, "channel_slice == 0 && ", "", 2)
    body = _replace(
        body,
        "warp_id & 3, warp_column_group = warp_id >> 2",
        "warp_id & 1, warp_column_group = warp_id >> 1",
    )
    # The old shared plane for the final logits would exceed the shared
    # budget. Pack the two original scalar conversions without extra rounding.
    body = _replace(body, "to BF16 in shared staging", "to BF16")
    body = _replace(
        body, "channel_in_slice * 136 + r_lo", "channel_in_slice * 72 + r_lo", 4
    )
    loop = "#pragma unroll\n      for (int jp = 0; jp < 2; ++jp)"
    body = _replace(body, loop, "      unsigned logits[2][2] = {};\n" + loop)
    for part, row in enumerate(("r_lo", "(r_lo + 8)")):
        cast = f"__float2bfloat16(g{part})"
        body = _replace(
            body,
            f"shared_gate_logits[{row} * 40 + channel_in_slice] = {cast};",
            f"logits[{part}][jp] |= (unsigned)__bfloat16_as_ushort({cast})"
            " << (16 * q);",
        )
    close = "\n    }\n\n    __syncthreads();  // S2:"
    body = _replace(body, close, _GATE + close)
    return _region(body, "    // E. Write A/B", "    // The next iteration", _STORE)


def _host(wrapper):
    check = "  check_channels(C, H, op);\n"
    wrapper = _replace(wrapper, check, check + _GUARD)
    wrapper = _replace(wrapper, "(rows + 127) / 128", "rows / 64")
    wrapper = _region(wrapper, "  int input_row_stride", "  int device =", _BYTES)
    wrapper = _replace(wrapper, "kTrimulInMaxDynamicSharedBytes", "shared_bytes", 2)
    wrapper = _replace(wrapper, "int S = H / 32;", "int S = 1;")
    wrapper = _replace(wrapper, "(long)(2 * sm_count) / S", "(long)sm_count")
    wrapper = _replace(wrapper, _STOCK, KERNEL, 2)
    return _replace(wrapper, "dim3(256)", "dim3(512)")


def _generate(source):
    if type(source) is not str or hashlib.sha256(source.encode()).hexdigest() != SOURCE:
        raise ValueError("Expected the pinned TPF trimul source")
    start = source.index(_START)
    host = source.index(_WRAPPER, start)
    end = source.index("\n}\n", host)
    return (
        source[:start]
        + _kernel(source[start:host])
        + _host(source[host:end])
        + source[end:]
    )


def apply(source: str) -> str:
    """Return the deterministic detached input variant after checking both pins."""
    trial = _generate(source)
    if hashlib.sha256(trial.encode()).hexdigest() != VARIANT:
        raise ValueError("Unexpected trimul input variant digest")
    return trial
