"""Synthetic SM90 FP32 softmax over fixed (1,32,16,768,768) scores.

Compare apply(scores, mask, bias) with softmax((scores + mask) + bias, -1).
The caller chooses either projected or packed bias and pays any copy cost.
Build once with build() before timing. No model import or fallback kernel.
"""

import ctypes as ct
import subprocess
import tempfile
from functools import cache
from pathlib import Path

NVCC = "/usr/local/cuda/bin/nvcc"
KERNELS = ("strided", "contiguous", "backward")
SCORES = (1, 32, 16, 768, 768)
MASK = (1, 1, 1, 1, 768)
BIAS = (1, 1, 16, 768, 768)
CUDA = r"""
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>

constexpr int N = 768, H = 16, S = 32, W = 32;
constexpr int T = 128, HEADS = T / W, GROUP = 4;
constexpr int ITEMS = N / W, PLANE = N * N;
static_assert(S % GROUP == 0 && H % HEADS == 0 && N % T == 0);

// Match the finite FP32 path of ATen PersistentSoftmax.cuh. The eight
// remaining slots in a 1024-element row contribute -inf to max and +0 to
// sum. Do not vectorize or reassociate the per-thread reduction.
__device__ __forceinline__ float warp_sum(float total) {
    #pragma unroll
    for (int m = 16; m; m >>= 1)
        total = __fadd_rn(total, __shfl_xor_sync(0xffffffffu, total, m));
    return total;
}

__device__ __forceinline__ void row(
    const float* scores, const float* mask, const float* bias, float* out
) {
    int lane = threadIdx.x % W;
    float v[ITEMS];
    float highest = -CUDART_INF_F;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int k = lane + W * i;
        float z = __fadd_rn(__fadd_rn(scores[k], mask[k]), bias[k]);
        v[i] = z;
        highest = highest > z ? highest : z;
    }
    #pragma unroll
    for (int m = 16; m; m >>= 1) {
        float peer = __shfl_xor_sync(0xffffffffu, highest, m);
        highest = highest < peer ? peer : highest;
    }
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        v[i] = expf(__fsub_rn(v[i], highest));
        total = __fadd_rn(total, v[i]);
    }
    total = warp_sum(total);
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i)
        out[lane + W*i] = __fdiv_rn(v[i], total);
}

// Four adjacent heads, one query and four samples per CTA. Gather
// float4 per key, transpose through shared memory, reuse across samples.
__global__ void __launch_bounds__(T) strided_fwd(
    const float* scores, const float* mask, const float* bias, float* out
) {
    __shared__ float tile[HEADS][N];
    int h0 = (blockIdx.x % (H/HEADS)) * HEADS;
    int q = (blockIdx.x / (H/HEADS)) % N;
    int s0 = (blockIdx.x / ((H/HEADS)*N)) * GROUP;
    int warp = threadIdx.x / W;
    #pragma unroll
    for (int i = 0; i < N/T; ++i) {
        int k = i*T + threadIdx.x;
        float4 b = *reinterpret_cast<const float4*>(bias + (q*N+k)*H + h0);
        tile[0][k] = b.x; tile[1][k] = b.y;
        tile[2][k] = b.z; tile[3][k] = b.w;
    }
    __syncthreads();
    #pragma unroll 1
    for (int s = s0; s < s0 + GROUP; ++s) {
        int base = (s*H + h0 + warp)*PLANE + q*N;
        row(scores + base, mask, tile[warp], out + base);
    }
}

__global__ void __launch_bounds__(T) packed_fwd(
    const float* scores, const float* mask, const float* bias, float* out
) {
    int base = (blockIdx.x * HEADS + threadIdx.x / W) * N;
    row(scores + base, mask, bias + base % (H*PLANE), out + base);
}

__global__ void __launch_bounds__(T) softmax_bwd(
    const float* prob, const float* dy, float* dx
) {
    int base = (blockIdx.x * HEADS + threadIdx.x / W) * N + threadIdx.x % W;
    float p[ITEMS], g[ITEMS];
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int k = base + i*W;
        p[i] = prob[k];
        // ATen passes the rounded product to its persistent backward kernel.
        g[i] = __fmul_rn(p[i], dy[k]);
        total = __fadd_rn(total, g[i]);
    }
    total = warp_sum(total);
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i)
        dx[base+i*W] = __fmaf_rn(-p[i], total, g[i]);
}

extern "C" int describe(int which, int* info) {
    cudaFuncAttributes a{};
    cudaError_t status;
    switch (which) {
        case 0: status = cudaFuncGetAttributes(&a, strided_fwd); break;
        case 1: status = cudaFuncGetAttributes(&a, packed_fwd); break;
        case 2: status = cudaFuncGetAttributes(&a, softmax_bwd); break;
        default: return cudaErrorInvalidValue;
    }
    if (status != cudaSuccess) return status;
    info[0] = a.binaryVersion; info[1] = T; info[2] = a.numRegs;
    info[3] = int(a.localSizeBytes); info[4] = int(a.sharedSizeBytes);
    return cudaSuccess;
}

extern "C" int launch(int which, const float* x, const float* y,
                      const float* z, float* out, cudaStream_t stream) {
    constexpr int BLOCKS = S*H*N/HEADS;
    switch (which) {
        case 0: strided_fwd<<<BLOCKS/GROUP,T,0,stream>>>(x,y,z,out); break;
        case 1: packed_fwd<<<BLOCKS,T,0,stream>>>(x,y,z,out); break;
        case 2: softmax_bwd<<<BLOCKS,T,0,stream>>>(x,y,out); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
"""
_FIELDS = ("sm", "threads", "registers", "local_bytes", "shared_bytes")


def _require(ok, reason):
    if not ok:
        raise ValueError(f"Invalid synthetic bias softmax ({reason})")


def validate(row):
    """Check build evidence using only the standard library. Preserve spills."""
    _require(type(row) is dict and row.keys() == set(KERNELS), "kernel names")
    for name, attrs in row.items():
        _require(
            type(attrs) is dict
            and attrs.keys() == set(_FIELDS)
            and all(type(v) is int for v in attrs.values())
            and attrs["sm"] == 90
            and attrs["threads"] == 128
            and 1 <= attrs["registers"] <= 255
            and 0 <= attrs["local_bytes"] <= 2**20
            and attrs["shared_bytes"] == (12288 if name == "strided" else 0),
            "kernel attributes",
        )
    return row


def _check(status):
    if status:
        raise RuntimeError(f"Bias softmax CUDA status {status}")


@cache
def _load(index):
    import torch

    _require(
        torch.cuda.current_device() == index
        and torch.cuda.get_device_capability(index) == (9, 0)
        and torch.cuda.get_device_name(index) == "NVIDIA H100 80GB HBM3",
        "expected H100",
    )
    with tempfile.TemporaryDirectory(prefix="bias-softmax-") as tmp:
        path = Path(tmp)
        (path / "kernel.cu").write_text(CUDA)
        subprocess.run(
            [
                NVCC,
                "-std=c++17",
                "-O3",
                "-arch=sm_90",
                "--ftz=false",
                "--prec-div=true",
                "--prec-sqrt=true",
                "--fmad=true",
                "--cudart=static",
                "-shared",
                "-Xcompiler=-fPIC",
                "kernel.cu",
                "-o",
                "kernel.so",
            ],
            cwd=path,
            timeout=120,
            check=True,
        )
        lib = ct.CDLL(str(path / "kernel.so"))
    lib.launch.argtypes = [ct.c_int, *([ct.c_void_p] * 5)]
    lib.launch.restype = ct.c_int
    lib.describe.argtypes = [ct.c_int, ct.POINTER(ct.c_int)]
    lib.describe.restype = ct.c_int
    info = {}
    for i, name in enumerate(KERNELS):
        attrs = (ct.c_int * len(_FIELDS))()
        _check(lib.describe(i, attrs))
        info[name] = dict(zip(_FIELDS, attrs, strict=True))
    return lib, validate(info)


def build():
    """Compile and load once on this device outside timed intervals."""
    import torch

    _, stats = _load(torch.cuda.current_device())
    return {name: attrs.copy() for name, attrs in stats.items()}


def _tensor(t, ref, shape):
    import torch

    _require(
        t.device == ref.device
        and t.is_cuda
        and t.dtype == torch.float32
        and t.layout == torch.strided
        and tuple(t.shape) == shape
        and not t.is_neg()
        and not t.is_conj(),
        "device, dtype or shape",
    )


def _operand(scores):
    import torch

    _tensor(scores, scores, SCORES)
    _require(
        scores.is_contiguous() and scores.device.index == torch.cuda.current_device(),
        "score layout or current device",
    )


def _launch(which, x, y, z=None):
    import torch

    lib, _ = _load(x.device.index)
    out = torch.empty_like(x)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    _check(
        lib.launch(
            which,
            x.data_ptr(),
            y.data_ptr(),
            z.data_ptr() if z is not None else None,
            out.data_ptr(),
            stream,
        )
    )
    return out


def _forward(scores, mask, bias):
    _operand(scores)
    _tensor(mask, scores, MASK)
    _tensor(bias, scores, BIAS)
    _require(mask.is_contiguous(), "mask layout")
    if bias.is_contiguous():
        which = 1
    else:
        _require(
            bias.stride()[2:] == (1, 768 * 16, 16) and bias.data_ptr() % 16 == 0,
            "projected bias layout or float4 alignment",
        )
        which = 0
    return _launch(which, scores, mask, bias)


def _backward(prob, dy):
    _operand(prob)
    _tensor(dy, prob, SCORES)
    return _launch(2, prob, dy.contiguous())


@cache
def _operation():
    import torch

    class BiasSoftmax(torch.autograd.Function):
        @staticmethod
        def forward(ctx, scores, mask, bias):
            prob = _forward(scores, mask, bias)
            ctx.save_for_backward(prob)
            return prob

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, dy):
            (prob,) = ctx.saved_tensors
            dx = _backward(prob, dy)
            # Delegate the two broadcast reductions to native sum_to_size,
            # exactly as the original pair of additions does.
            return tuple(dx if needed else None for needed in ctx.needs_input_grad)

    return BiasSoftmax.apply


def apply(scores, mask, bias):
    return _operation()(scores, mask, bias)
