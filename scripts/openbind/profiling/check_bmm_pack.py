"""Isolated 768-token BMM layout probe on one H100, with no model imports.

Run python -B check_bmm_pack.py 768 without an external profiler. An untimed
Kineto pass compares actual GEMM names and tests for archived copy sequences.
Timing includes the same Python dispatch observer on both arms. Only the
candidate makes strided operands dense, after autocast and autograd dispatch.
The upstream gradient is synthetic and row-major. Disable checkpoint early
stop to model a downstream consumer that needs the recomputed product.
"""

import argparse
import hashlib
import json
import math
import signal
import sys
from functools import cache
from statistics import median
from time import perf_counter

GPU = "NVIDIA H100 80GB HBM3"
TORCH = "2.10.0+cu128"
N, C = 768, 128
ARMS = ("native", "packed")
WARMUP, PAIRS = 4, 20
TIMES = ("forward_ms", "backward_ms", "total_ms", "wall_ms")
COPY = ("f428dd0b489f5b42", "b6bd650f349a7a79")
GEMM = ("ff769e99b8e48d21", "a3e6542c3f0520ce")
MIXED = "6d64df327b5ffa7c"


def require(ok):
    if not ok:
        raise ValueError("Inconsistent BMM pack probe")


def metadata():
    return dict(
        version=2,
        scope="synthetic checkpointed strided BMM",
        device=GPU,
        torch=TORCH,
        tokens=N,
        seed=42,
        shape=[1, N, N, C],
        input_and_upstream_stride=[N * N * C, N * C, C, 1],
        bmm_shape=[C, N, N],
        packed_stride=[N * N, N, 1],
        tile=[32, C],
        matmul="high",
        use_reentrant=False,
        checkpoint_early_stop=False,
        first_pass_fp32=True,
        outer_autocast="bfloat16",
        inputs_unchanged=True,
        direct_reference_exact=True,
    )


def expected_calls(swapped, n=N):
    """BMM arguments before the optional pack, including actual backward casts."""
    normal, transpose = [1, n * C, C], [1, C, n * C]
    left, right = (transpose, normal) if swapped else (normal, transpose)
    return [
        dict(dtype="float32", strides=[left, right]),
        dict(dtype="float32", strides=[left, right]),
        dict(dtype="bfloat16", strides=[right, normal]),
        dict(dtype="bfloat16", strides=[normal, left]),
    ]


def flags(i):
    return dict(
        order=list(ARMS if i % 2 == 0 else reversed(ARMS)),
        warmup=i < WARMUP,
        exact=True,
        rng_unchanged=True,
    )


def summaries(samples):
    rows = samples[WARMUP:]
    gain = {}
    for k in TIMES:
        diff = [r[k]["native"] - r[k]["packed"] for r in rows]
        gain[k] = dict(
            native=median(r[k]["native"] for r in rows),
            packed=median(r[k]["packed"] for r in rows),
            paired_saved=median(diff),
            wins=sum(x > 0 for x in diff),
        )
    return dict(
        medians=gain,
        max_extra_peak_mib={a: max(r["extra_peak_mib"][a] for r in rows) for a in ARMS},
    )


def positive(x):
    return type(x) is float and math.isfinite(x) and x > 0


def validate(row):
    """Reconcile the H100-only JSON without importing PyTorch or Triton."""
    require(type(row) is dict and type(row.get("cases")) is list)
    require(len(row["cases"]) == 2)
    cases = []
    for index, case in enumerate(row["cases"]):
        require(type(case) is dict and type(case.get("pairs")) is list)
        pairs = case["pairs"]
        require(len(pairs) == WARMUP + PAIRS)
        checked = []
        for i, sample in enumerate(pairs):
            require(type(sample) is dict)
            values = flags(i)
            for name in (*TIMES, "extra_peak_mib"):
                field = sample.get(name)
                require(type(field) is dict and set(field) == set(ARMS))
                require(all(positive(v) for v in field.values()))
                values[name] = field
            for arm in ARMS:
                require(0 < values["extra_peak_mib"][arm] < 80 * 1024)
                require(
                    math.isclose(
                        values["total_ms"][arm],
                        values["forward_ms"][arm] + values["backward_ms"][arm],
                        rel_tol=1e-5,
                        abs_tol=0.005,
                    )
                )
            checked.append(values)
        captures = case.get("profile")
        require(type(captures) is list and len(captures) == 4)
        verified = []
        for j, rec in enumerate(captures):
            require(type(rec) is dict)
            # Kineto and Nsight can demangle the same symbol differently.
            # A missing exact digest match never earns an archived match.
            evidence = {}
            for name in ("copy_id_pair", "gemm_id", "mixed_id_pair", "device_fill"):
                require(type(rec.get(name)) is bool)
                evidence[name] = rec[name]
            require(j >= 2 or not evidence["mixed_id_pair"])
            for name in ("native_copy_us", "packed_copy_us"):
                require(positive(rec.get(name)))
                evidence[name] = rec[name]
            verified.append(
                dict(
                    **evidence,
                    same_gemm=True,
                    native_copies=2,
                    tile_launches=2,
                    matches_inner_ids=evidence["copy_id_pair"]
                    and evidence["gemm_id"]
                    and (j < 2 or evidence["mixed_id_pair"]),
                )
            )
        cases.append(
            dict(
                swapped=bool(index),
                calls=expected_calls(bool(index)),
                verified_packs=8,
                profile=verified,
                pairs=checked,
                **summaries(checked),
            )
        )
    expected = dict(**metadata(), cases=cases)
    require(
        json.dumps(row, sort_keys=True, allow_nan=False)
        == json.dumps(expected, sort_keys=True)
    )


@cache
def tiled_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _bmm_pack_tile(
        X,
        Y,
        SIZE: tl.constexpr,
        ROW: tl.constexpr,
        COL: tl.constexpr,
    ):
        # Read adjacent channels, write adjacent matrix columns. In the
        # swapped case schedule neighboring tiles along the shorter stride.
        pid = tl.program_id(0)
        if ROW == 128:
            i = pid % SIZE
            j = pid // SIZE * 32 + tl.arange(0, 32)
        else:
            i = pid // (SIZE // 32)
            j = pid % (SIZE // 32) * 32 + tl.arange(0, 32)
        c = tl.arange(0, 128)
        tile = tl.load(X + i * ROW + j[:, None] * COL + c[None, :])
        tl.store(Y + c[:, None] * SIZE * SIZE + i * SIZE + j[None, :], tl.trans(tile))

    return _bmm_pack_tile


def pack(x):
    import torch

    n = x.size(1)
    require(
        x.shape == (C, n, n)
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.stride() in ((1, n * C, C), (1, C, n * C))
    )
    if x.device.type == "cpu":
        return x.contiguous()
    require(x.is_cuda and n == N and x.device.index == torch.cuda.current_device())
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    tiled_kernel()[(N * N // 32,)](x, y, N, x.stride(1), x.stride(2), num_warps=4)
    return y


def same(a, b):
    import torch

    for x, y in zip(a, b, strict=True):
        require(x.dtype == y.dtype and x.shape == y.shape and x.device == y.device)
        dtype = {torch.float32: torch.int32, torch.bfloat16: torch.int16}.get(x.dtype)
        require(
            torch.equal(x.view(dtype), y.view(dtype)) if dtype else torch.equal(x, y)
        )


def observer(arm, calls, audit):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    require(arm in ARMS)

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.bmm.default:
                a, b = args
                require(a.shape == b.shape == (C, a.size(1), a.size(1)))
                require(a.dtype == b.dtype and a.device == b.device and not kwargs)
                calls.append(
                    dict(
                        dtype=str(a.dtype).removeprefix("torch."),
                        strides=[list(a.stride()), list(b.stride())],
                    )
                )
                if arm == "packed":
                    packed = pack(a), pack(b)
                    if audit:
                        require(all(x.is_contiguous() for x in packed))
                        same(args, packed)
                    args = packed
            return func(*args, **(kwargs or {}))

    return Watch()


def fixture(device, n):
    import torch

    gen = torch.Generator(device=device).manual_seed(42)
    return tuple(
        torch.randn((1, n, n, C), device=device, generator=gen, dtype=torch.float32)
        .mul_(n**-0.5)
        .requires_grad_(i < 2)
        for i in range(3)
    )


def step(data, swapped, arm, *, events=None, audit=False):
    from contextlib import nullcontext

    import torch
    from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

    x, y, upstream = data
    device = x.device.type
    calls = []

    def product(x, y):
        left, right = (0, 3, 1, 2), (0, 3, 2, 1)
        if swapped:
            left, right = right, left
        p = torch.einsum("...ij,...jk->...ik", x.permute(left), y.permute(right))
        return p.permute(0, 2, 3, 1)

    mode = observer(arm, calls, audit) if arm else nullcontext()
    with mode, torch.autocast(device, torch.bfloat16):
        if events:
            events[0].record()
        with torch.autocast(device, enabled=False), set_checkpoint_early_stop(False):
            z = checkpoint(product, x, y, use_reentrant=False, preserve_rng_state=True)
        if events:
            events[1].record()
        dx, dy = torch.autograd.grad(z, (x, y), upstream)
        if events:
            events[2].record()
    if arm:
        require(calls == expected_calls(swapped, x.size(1)))
    result = z.detach(), dx, dy
    require(all(v.shape == x.shape and v.dtype == torch.float32 for v in result))
    return result, calls


def rng(gpu):
    import torch

    return (
        (torch.get_rng_state(), torch.cuda.get_rng_state())
        if gpu
        else (torch.get_rng_state(),)
    )


def parity(data, swapped):
    import torch

    gpu = data[0].is_cuda
    before = rng(gpu)
    reference, _ = step(data, swapped, None)
    same(before, rng(gpu))
    require(
        all(
            torch.isfinite(v).all().item() and torch.count_nonzero(v).item()
            for v in reference
        )
    )
    for arm in ARMS:
        result, calls = step(data, swapped, arm, audit=True)
        same(reference, result)
        require(
            all(
                a.stride() == b.stride() for a, b in zip(reference, result, strict=True)
            )
        )
        same(before, rng(gpu))
    return calls


def digest(name):
    return hashlib.sha256(name.encode()).hexdigest()[:16]


def trace_codes(events):
    """Bounded diagnostics, with fixed labels and anonymous kernel identities."""
    labels = (
        "direct_copy_kernel_cuda",
        "_bmm_pack_tile",
        "memcpy",
        "memset",
        "nvjet_",
        "gemm",
        "cutlass::kernel",
        "cublas",
        "copy",
        "elementwise",
    )
    codes = []
    for name, _ in events[:48]:
        tag = next((str(i) for i, s in enumerate(labels) if s in name.lower()), "x")
        codes.append(f"{tag}-{digest(name)}")
    return " ".join(codes)


def lineage(native, packed):
    """Compare CUDA kernel names in memory. Never return raw profiler data."""
    groups = []
    for arm, events in zip(ARMS, (native, packed), strict=True):
        gemms = [
            i
            for i, (name, _) in enumerate(events)
            if any(
                tag in name.lower()
                for tag in ("nvjet_", "gemm", "cutlass::kernel", "cublas")
            )
        ]
        require(len(gemms) == 4)
        current = []
        for k, i in enumerate(gemms):
            # Kineto includes a separate device fill in 9387. The 9359
            # kernel table excludes fills. Accept only this event, once,
            # at the same position in both arms. Charge it to neither pack.
            fill = i > 0 and events[i - 1][0] == "Memset (Device)"
            end = i - int(fill)
            require(end >= 2 and (not k or end - gemms[k - 1] >= 3))
            names = [events[end - 2][0], events[end - 1][0]]
            key = "direct_copy_kernel_cuda" if arm == "native" else "_bmm_pack_tile"
            require(all(key in name for name in names))
            current.append(
                dict(
                    gemm=events[i][0],
                    device_fill=fill,
                    us=float(events[end - 2][1] + events[end - 1][1]),
                    copy_id_pair=all(digest(name) == COPY[k // 2] for name in names),
                    mixed_id_pair=k >= 2
                    and end >= 4
                    and all(digest(events[j][0]) == MIXED for j in (end - 4, end - 3)),
                )
            )
        groups.append(current)
    rows = []
    for i, (a, b) in enumerate(zip(*groups, strict=True)):
        require(a["device_fill"] == b["device_fill"])
        require(a["gemm"] == b["gemm"] and a["mixed_id_pair"] == b["mixed_id_pair"])
        gemm_id = digest(a["gemm"]) == GEMM[i // 2]
        rows.append(
            dict(
                same_gemm=True,
                device_fill=a["device_fill"],
                native_copies=2,
                tile_launches=2,
                native_copy_us=a["us"],
                packed_copy_us=b["us"],
                copy_id_pair=a["copy_id_pair"],
                mixed_id_pair=a["mixed_id_pair"],
                gemm_id=gemm_id,
                matches_inner_ids=a["copy_id_pair"]
                and gemm_id
                and (i < 2 or a["mixed_id_pair"]),
            )
        )
    return rows


def profile(data, swapped):
    import torch
    from torch.profiler import ProfilerActivity, profile

    traces = []
    for arm in ARMS:
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            step(data, swapped, arm)
            torch.cuda.synchronize()
        events = sorted(
            (
                e
                for e in trace.events()
                if e.device_type == torch.autograd.DeviceType.CUDA
            ),
            key=lambda e: e.time_range.start,
        )
        traces.append([(e.name, e.time_range.elapsed_us()) for e in events])
    try:
        return lineage(*traces)
    except ValueError:
        for arm, events in zip(ARMS, traces, strict=True):
            print(
                f"BMM order {int(swapped)} {arm} {trace_codes(events)}", file=sys.stderr
            )
        raise


def measure(data, swapped):
    import torch

    samples = []
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for i in range(WARMUP + PAIRS):
        row = flags(i)
        results = []
        for arm in row["order"]:
            before = rng(True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = perf_counter()
            answer, _ = step(data, swapped, arm, events=events)
            events[-1].synchronize()
            wall = (perf_counter() - start) * 1e3
            results.append(answer)
            del answer
            metrics = dict(
                wall_ms=wall,
                forward_ms=events[0].elapsed_time(events[1]),
                backward_ms=events[1].elapsed_time(events[2]),
                total_ms=events[0].elapsed_time(events[2]),
                extra_peak_mib=(torch.cuda.max_memory_allocated() - base) / 2**20,
            )
            for k, t in metrics.items():
                row.setdefault(k, {})[arm] = t
            same(before, rng(True))
        same(*results)
        samples.append(row)
    return samples


def run():
    import torch

    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("high")
    require(torch.get_float32_matmul_precision() == "high")
    require(torch.__version__ == TORCH and torch.cuda.get_device_name() == GPU)
    require(torch.cuda.get_device_capability() == (9, 0))
    data = fixture("cuda", N)
    backup = tuple(t.detach().clone() for t in data)
    cases = []
    for swapped in (False, True):
        calls = parity(data, swapped)
        captures = profile(data, swapped)
        pairs = measure(data, swapped)
        same(data, backup)
        cases.append(
            dict(
                swapped=swapped,
                calls=calls,
                verified_packs=8,
                profile=captures,
                pairs=pairs,
                **summaries(pairs),
            )
        )
    row = dict(**metadata(), cases=cases)
    validate(row)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokens", type=int, choices=[N])
    parser.parse_args()
    signal.alarm(600)
    print(json.dumps(run(), allow_nan=False), flush=True)
    signal.alarm(0)
