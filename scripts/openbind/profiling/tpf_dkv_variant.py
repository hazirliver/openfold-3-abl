"""Private SM90a replay of register/shared-memory dK and dV in stage G.

Transform bytes from the pinned TPF wheel into scratch build input. There
are no file, import-time CUDA, installation or launcher changes. Enforce
the full 768 case and its four SR waves in the runner. Compare all backward
outputs with the wheel and a source rebuild before using any timing result.
"""

import hashlib

STOCK = "94a621875e72833592e2990635725d01ccf334ca766980f4491ef2f759bf6db9"
VARIANT = "68edecbce95232c134e095b942fc07c7d02eca7ee5cb6802587d0b8b4784a350"
_NOTICE = b"// Modified for an isolated OF3 replay: width-32 SR dK/dV use RS WGMMA.\n"
_START = b"""      if constexpr (HeadDim == 32 && TaskInGridZ && OuterEqSeq) {
        static_assert(kThreadsWg == 256 && kSlotsPerWarpgroup == 2);
        static_assert(kSrKeyBlock == 64 && kSrQueryTile == 32 && kOuterLeaf == 4);
        of3_dkv_rs(dv_accumulators[local_slot], dk_accumulators[local_slot],
                   packed_probabilities, packed_score_gradients,
                   shared_d_output_tile, shared_q_tile);
      } else {
"""
_END = b"      }\n"


def _regs(offset, count):
    return "{" + ",".join(f"%{offset + i}" for i in range(count)) + "}"


def _helper():
    # The 16 FP32 registers of each accumulator are four m16n8 fragments
    # in ascending output column order. Keep the incoming value even for
    # the first query chunk so the original FP32 continuation still works.
    outs = [
        f'"+f"({name}[{i // 4}].values[{i % 4}])'
        for name in ("dv", "dk")
        for i in range(16)
    ]
    # Two BF16 pairs per m16n8 score fragment. For each 16-query chunk
    # consume column c, halves 0 and 1, then column c+1, halves 0 and 1.
    ins = [f'"r"({name}[{i // 2}][{i % 2}])' for name in ("p", "ds") for i in range(8)]
    ops = []
    for chunk in range(2):
        for branch, desc in enumerate(("do_base", "q_base")):
            a = _regs(32 + 8 * branch + 4 * chunk, 4)
            b = 32 + len(ins)
            d = _regs(16 * branch, 16)
            ins.append(f'"l"({desc} + {64 * chunk}ULL)')
            ops.append(
                '      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 '
                f'{d}, {a}, %{b}, keep, 1, 1, 1;\\n"'
            )
    # One asm statement fences all A and D inputs after the final scalar
    # writes. Drain both products before leaving the current local slot.
    sep = ",\n        "
    newline = "\n"
    return f"""
__device__ __forceinline__ void of3_dkv_rs(
    Accumulator (&dv)[4], Accumulator (&dk)[4],
    const uint32_t (&p)[4][2], const uint32_t (&ds)[4][2],
    const __nv_bfloat16* dout, const __nv_bfloat16* q) {{
  // MN-major 64B swizzle, 8 rows per stride, 16 bytes per descriptor unit.
  // Q and dO each span 32 contiguous channels, with a 2048B slot pitch.
  constexpr uint64_t layout = (2ULL << 62) | (32ULL << 32);
  const uint64_t do_base = layout | (shared_u32(dout) >> 4);
  const uint64_t q_base = layout | (shared_u32(q) >> 4);
  asm volatile(
      "{{\\n"
      ".reg .pred keep;\\n"
      "setp.ne.u32 keep, 1, 0;\\n"
      "wgmma.fence.sync.aligned;\\n"
{newline.join(ops)}
      "wgmma.commit_group.sync.aligned;\\n"
      "wgmma.wait_group.sync.aligned 0;\\n"
      "}}\\n"
      : {sep.join(outs)}
      : {sep.join(ins)}
      : "memory");
}}

""".encode("ascii")


def _generate(source):
    if type(source) is not bytes or hashlib.sha256(source).hexdigest() != STOCK:
        raise ValueError("Expected pinned TPF SR source")
    notice = source.index(b"\n") + 1
    kernel = source.index(b"void turbopairformer_sr_leaf_kernel(")
    helper = source.rindex(b"template <", 0, kernel)
    begin = source.index(b"#pragma unroll", source.index(b"// G. dV", kernel))
    end = source.index(b"    }\n\n    // Publish the completed dBias", begin)
    return (
        source[:notice]
        + _NOTICE
        + source[notice:helper]
        + _helper()
        + source[helper:begin]
        + _START
        + source[begin:end]
        + _END
        + source[end:]
    )


def transform(source: bytes) -> bytes:
    variant = _generate(source)
    if hashlib.sha256(variant).hexdigest() != VARIANT:
        raise ValueError("Unexpected TPF dK/dV replay digest")
    return variant
