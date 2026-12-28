"""Generate a private SM90a PV trial from the pinned forward translation unit.

Use transform on bytes from the unmodified wheel. Build only in scratch and
discard the result to revert. No installation, dispatch or I/O happens here.
The runner must enforce the full-tile, bias-TMA 768 case and compare output,
LSE and shadow bytes. Matching the fragment order cannot prove GPU parity.
"""

import hashlib

STOCK = "1dd3881e4ee05b451eb44e0bade615f1208f9bda72713f91dcb6ff34265f7965"
VARIANT = "2e29b0904d7da31a478a63b81fb29ef7fbb92aff29838a8ac47e1a60e6100c3e"
_NOTICE = (
    b"// Modified for an isolated OF3 replay: SM90a width-32 TMA PV uses RS WGMMA.\n"
)
_SETUP = b"""
        constexpr bool of3_use_pv = HeadDim == 32 && TileMajorGrid &&
                                    NoPartialTiles && OuterEqSeq && BiasTma;
        static_assert(kThreads == 128 && kBlockM == 64 && kBlockN == 64);
        uint32_t of3_p[4][4];
"""
_SAVE = b"""
            if constexpr (of3_use_pv) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    of3_p[key_chunk][i] = weight_fragment[i];
            } else {
"""
_SUBMIT = b"""            }
        }
        if constexpr (of3_use_pv) {
            of3_pv_rs(output_accumulators, of3_p, shared_v_tile);
        }
"""
_WAIT = b"""        if constexpr (of3_use_pv) {
            wgmma_wait_zero();
        }
"""


def _operands(offset, size):
    return "{" + ",".join(f"%{offset + i}" for i in range(size)) + "}"


def _helper():
    # Per-thread D order is four adjacent m16n8 fragments, each ordered as
    # two columns for row r followed by the same two columns for row r+8.
    # Retain every accumulator including the history on the first instruction.
    outputs = ",\n          ".join(
        f'"+f"(d[{i // 4}].values[{i % 4}])' for i in range(16)
    )
    inputs = ",\n          ".join(
        [f'"r"(p[{i // 4}][{i % 4}])' for i in range(16)]
        + [f'"l"(base + {64 * i}ULL)' for i in range(4)]
    )
    ops = "\n".join(
        f'        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 '
        f'{_operands(0, 16)}, {_operands(16 + 4 * i, 4)}, %{32 + i}, keep, 1, 1, 1;\\n"'
        for i in range(4)
    )
    # One asm block makes all 16 packed A registers and all history values
    # inputs to the fence. No scalar access to D before the caller's wait.
    return f"""
__device__ __forceinline__ void of3_pv_rs(
    Accumulator (&d)[4], const uint32_t (&p)[4][4], const __nv_bfloat16* v) {{
    // V is [key, channel] in the original 64B swizzle, MN-major (transB=1).
    // One swizzle width covers all 32 channels. LBO unused, SBO = 8 rows.
    // Base alignment is 1024B. Each 16-row step advances 64 descriptor units.
    const uint64_t base = (2ULL << 62) | (32ULL << 32) | (shared_u32(v) >> 4);
    asm volatile(
        "{{\\n"
        ".reg .pred keep;\\n"
        "setp.ne.u32 keep, 1, 0;\\n"
        "wgmma.fence.sync.aligned;\\n"
{ops}
        "wgmma.commit_group.sync.aligned;\\n"
        "}}\\n"
        : {outputs}
        : {inputs}
        : "memory");
}}

""".encode("ascii")


def _generate(source):
    if type(source) is not bytes or hashlib.sha256(source).hexdigest() != STOCK:
        raise ValueError("Expected the pinned TPF forward source")
    notice = source.index(b"\n") + 1
    helper = source.index(b"// Forward path 2:")
    stage = source.index(b"// Stage 5:", helper)
    setup = source.index(b"#pragma unroll", stage)
    save = source.index(b"#pragma unroll", source.index(b"weight_fragment[3]", setup))
    end = source.index(b"\n        }\n#pragma unroll", save) + 1
    wait = source.index(b"        // Publish the prefetched mask", end)
    # The fallback keeps the existing loop. The new path saves only packed
    # weights, retaining the scalar FP32 denominator and every BF16 rounding.
    return (
        source[:notice]
        + _NOTICE
        + source[notice:helper]
        + _helper()
        + source[helper:setup]
        + _SETUP
        + source[setup:save]
        + _SAVE
        + source[save:end]
        + _SUBMIT
        + source[end + len(b"        }\n") : wait]
        + _WAIT
        + source[wait:]
    )


def transform(source: bytes) -> bytes:
    changed = _generate(source)
    if hashlib.sha256(changed).hexdigest() != VARIANT:
        raise ValueError("Unexpected TPF PV trial digest")
    return changed
