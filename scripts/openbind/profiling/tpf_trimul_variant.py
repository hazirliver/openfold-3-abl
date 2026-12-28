"""Build the 768-token width-128 output projection for a detached TPF replay.

Transform a private source string only. The caller checks SM90a disassembly,
all returned tensors and downstream gradients before timing the specialization.
"""

import hashlib

SOURCE = "3f9eb2165f3603d3a9569225b28cc7715a0f714499eb19845b2e5d7c6e543056"
VARIANT = "ca04126d204ed5a43b3830e011d34737141ad852306d3feaeacb836708cac12e"
KERNEL = "of3_trimul_out_fwd_128_kernel"
_STOCK = "trimul_out_fwd_kernel"
_START = "__global__ void __launch_bounds__(256, 2) " + _STOCK
_WRAPPER = "std::vector<torch::Tensor> trimul_out_fwd("
_NOTICE = "// Modified for isolated OF3 replay on full width-128 tiles.\n"
_GUARD = """  TORCH_CHECK(B == 1 && NN == 768L * 768L && C == 128 && H == 128,
              op, " requires a single 768-token pair grid with width 128");
"""


def _once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Ambiguous trimul output source anchor")
    return text.replace(old, new)


def _generate(source):
    if type(source) is not str or hashlib.sha256(source.encode()).hexdigest() != SOURCE:
        raise ValueError("Expected the pinned TPF trimul source")
    start = source.index(_START)
    host = source.index(_WRAPPER, start)
    end = source.index("\n}\n", host)
    body = _once(source[start:host], _STOCK, KERNEL)
    # Keep the argument ABI. The guarded host wrapper fixes these dimensions.
    body = _once(
        body,
        "    long rows,\n    long NN,\n    int C,\n    int H,",
        "    long /*rows*/,\n    long /*NN*/,\n    int /*C*/,\n    int /*H*/,",
    )
    shared = "  extern __shared__ bf16 shared_storage[];"
    body = _once(
        body,
        shared,
        "  constexpr long rows = 768L * 768L, NN = rows;\n"
        "  constexpr int C = 128, H = 128;\n" + shared,
    )
    # The index alternates between 0 and 1. Express that same shared offset
    # directly so neither pointer needs a dynamically indexed local array.
    table = body.index("  bf16* shared_input_buffers[2]")
    body = body[:table] + body[body.index("  bf16* shared_weights", table) :]
    for index in ("buf", "current_buffer"):
        body = _once(
            body,
            f"shared_input_buffers[{index}]",
            f"shared_storage + {index} * H * position_stride",
        )

    # The stock generic GEMM indexes the same accumulator with runtime bounds.
    # Keep just the original eight K steps, four column pairs and MMA order.
    body = _once(
        body,
        "    auto gemm_all = [&](int ksteps, int ntp) {",
        "    {\n      constexpr int ksteps = 8, ntp = 4;\n#pragma unroll",
    )
    tail = body.index("    };\n    if (C == 128 && H == 128)")
    body = body[:tail] + "    }\n\n" + body[body.index("    // F.", tail) :]
    for loop in ("for (int jp = 0; jp < ntp;", "for (int j = 0; j < 8; ++j) {"):
        body = _once(body, "        " + loop, "#pragma unroll\n        " + loop)

    wrapper = source[host:end]
    anchor = "  check_channels(C, H, op);\n"
    wrapper = _once(wrapper, anchor, anchor + _GUARD)
    for suffix in (", cudaFuncAttribute", "<<<"):
        wrapper = _once(wrapper, _STOCK + suffix, KERNEL + suffix)
    return source[:start] + _NOTICE + body + wrapper + source[end:]


def apply(source: str) -> str:
    """Return a pinned source for scratch compilation, rejecting any drift."""
    trial = _generate(source)
    if hashlib.sha256(trial.encode()).hexdigest() != VARIANT:
        raise ValueError("Unexpected trimul output variant digest")
    return trial
