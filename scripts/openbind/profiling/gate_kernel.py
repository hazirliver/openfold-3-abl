"""Isolated producer. BF16 rounds the SiLU result before the gate multiply."""

import triton
import triton.language as tl


@triton.jit
def gate(a, b, output, scale, partial, FP8: tl.constexpr, BLOCK: tl.constexpr):
    # 768 * 768 * 512 is divisible by BLOCK. No tail or masked tile.
    pid = tl.program_id(0)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(a + index).to(tl.float32)
    y = tl.load(b + index).to(tl.float32)
    activation = (x * tl.sigmoid(x)).to(tl.bfloat16)
    product = (activation.to(tl.float32) * y).to(tl.bfloat16)
    if FP8:
        value = product.to(tl.float32)
        tl.store(partial + pid, tl.max(tl.abs(value), axis=0))
        quantized = tl.maximum(-448.0, tl.minimum(448.0, value / tl.load(scale)))
        tl.store(output + index, quantized)
    else:
        tl.store(output + index, product)
