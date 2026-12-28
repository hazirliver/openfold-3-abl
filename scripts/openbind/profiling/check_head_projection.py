"""Synthetic 768-token BF16 Q/K/V direct-store screen for one H100.

Measure linked CUDA graphs for a forward (including three FP32 weight casts)
and its backward. The control calls the pinned TPF gather. A second graph
times that gather alone on the same producer layout, outside the pairs.
Eager allocation deltas include the returned tensors, exclude inputs and
graph pools. This isolates projections with a dense upstream gradient.
There is no attention, activation recomputation or training timing here.
"""

import argparse
import hashlib
import json
import math
import re
import signal
import subprocess
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

GPU = "NVIDIA H100 80GB HBM3"
TORCH = "2.10.0+cu128"
TPF = "0.1.3.post1"
ADAPTER = "203a8485e0ba928a8640673a00013de0be09d25b471cacfa572a520942561448"
FORWARD = "f17ba655a956f94468e70ddfa0b1bb8fad514386f2e43681d9d8e3b338b5b712"
CONFIGS = {
    "m64n64k128": (64, 64, 128, 4, 1),
    "m64n128k128": (64, 128, 128, 4, 1),
    "m128n128k64": (128, 128, 64, 8, 2),
}
NAMES = ("control", *CONFIGS)
FIELDS = ("q", "k", "v", "dx", "dwq", "dwk", "dwv")
TIMES = ("forward_ms", "backward_ms", "total_ms")
N, WARMUP, PAIRS = 768, 4, 24
ELEMENTS = N * N * 128
PACK_BYTES = 3 * ELEMENTS * 2


def require(ok):
    if not ok:
        raise ValueError("Inconsistent head projection evidence")


def positive(v):
    return type(v) is float and math.isfinite(v) and v > 0


def metadata():
    return dict(
        scope="synthetic BF16 QKV forward and backward, linked CUDA graphs",
        device=GPU,
        torch=TORCH,
        tokens=N,
        seed=42,
        samples=2,
        input_shape=[1, N, N, 128],
        weight_shape=[128, 128],
        weight_leaves_fp32=3,
        output_and_upstream_shape=[1, N, 4, N, 32],
        output_and_upstream_stride=[ELEMENTS, N * 128, N * 32, 32, 1],
        inputs_unchanged=True,
        rng_equal=True,
    )


def pack_record(ms):
    require(len(ms) == WARMUP + PAIRS and all(map(positive, ms)))
    return dict(
        tpf=TPF,
        adapter_sha256=ADAPTER,
        forward_sha256=FORWARD,
        calls_per_forward=1,
        source_stride=[ELEMENTS, N * 128, 32, 128, 1],
        distinct_buffers=6,
        exact=True,
        read_bytes=PACK_BYTES,
        written_bytes=PACK_BYTES,
        warmup=WARMUP,
        ms=ms,
        median_ms=median(ms[WARMUP:]),
    )


def schedule(name, i):
    return dict(
        warmup=i < WARMUP,
        sample=(i // 2) % 2,
        order=[name, "control"] if i % 2 else ["control", name],
    )


def summary(name, pairs, arms):
    if not (arms["control"]["exact"] and arms[name]["exact"]):
        return None
    result = {}
    for metric in TIMES:
        values = [p[metric] for p in pairs[WARMUP:]]
        deltas = [v["control"] - v[name] for v in values]
        result[metric] = dict(
            control=median(v["control"] for v in values),
            direct=median(v[name] for v in values),
            paired_saved=median(deltas),
            wins=sum(d > 0 for d in deltas),
        )
    return result


def winner(comparisons):
    scores = {}
    for name, case in comparisons.items():
        times = case["summary"]
        if times and all(
            times[k]["paired_saved"] > 0 and times[k]["wins"] > PAIRS // 2
            for k in ("forward_ms", "total_ms")
        ):
            scores[name] = times["total_ms"]["paired_saved"]
    return max(sorted(scores), key=scores.get, default=None)


def evidence(name, kernel):
    m, n, k, warps, stages = CONFIGS[name]
    regs, shared = kernel["registers"], kernel["shared_bytes"]
    require(type(regs) is int and 1 <= regs <= 255)
    require(type(shared) is int and 0 < shared <= 228 * 1024)
    return dict(
        tile=[m, n, k],
        warps=warps,
        stages=stages,
        registers=regs,
        shared_bytes=shared,
        ptx_wgmma=k // 16,
        sass_hgmma=k // 16,
        async_copy=stages > 1,
        spills=0,
        local_ops=0,
        direct_stores=3,
        pack_calls=0,
    )


def validate(row):
    """Rebuild the sanitized evidence using only the standard library."""
    try:
        return _validate(row)
    except (KeyError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError("Malformed head projection evidence") from error


def _validate(row):
    require(type(row) is dict)
    arms, comparisons = {}, {}
    for name in NAMES:
        arm = row["arms"][name]
        control = name == "control"
        require(positive(arm["setup_ms"]))
        fwd, total = arm["eager_forward_peak_bytes"], arm["eager_total_peak_bytes"]
        require(type(fwd) is int and type(total) is int)
        require((2 if control else 1) * PACK_BYTES <= fwd <= total < 8 * 2**30)
        require(total >= PACK_BYTES + 2 * ELEMENTS + 3 * 128 * 128 * 4)
        checks = 1 + (WARMUP + PAIRS) // 2 * (len(CONFIGS) if control else 1)
        mismatches, errors = arm["mismatches"], arm["max_abs"]
        for values in (mismatches, errors):
            require(type(values) is dict and set(values) == set(FIELDS))
            require(all(type(a) is list and len(a) == 2 for a in values.values()))
        for field in FIELDS:
            size = 128**2 if field.startswith("dw") else ELEMENTS
            for count, err in zip(mismatches[field], errors[field], strict=True):
                require(type(count) is int and 0 <= count <= size)
                # Signed zeros differ bitwise. Non-finite errors are encoded as null.
                require(
                    err is None or positive(err) or (type(err) is float and err == 0)
                )
                require(count or err == 0.0)
        arms[name] = dict(
            kernel=None if control else evidence(name, arm["kernel"]),
            setup_ms=arm["setup_ms"],
            eager_forward_peak_bytes=fwd,
            eager_total_peak_bytes=total,
            checks_per_sample=checks,
            mismatches=mismatches,
            max_abs=errors,
            exact=not any(any(v) for v in mismatches.values()),
        )
    require(arms["control"]["exact"])
    for name in CONFIGS:
        pairs = []
        for i, raw in enumerate(row["comparisons"][name]["pairs"]):
            pair = schedule(name, i)
            for metric in TIMES:
                ms = raw[metric]
                require(
                    set(ms) == {name, "control"} and all(map(positive, ms.values()))
                )
                pair[metric] = ms
            for arm in pair["order"]:
                require(
                    math.isclose(
                        pair["total_ms"][arm],
                        pair["forward_ms"][arm] + pair["backward_ms"][arm],
                        rel_tol=1e-5,
                        abs_tol=0.001,
                    )
                )
            pairs.append(pair)
        require(len(pairs) == WARMUP + PAIRS)
        comparisons[name] = dict(pairs=pairs, summary=summary(name, pairs, arms))
    expected = dict(
        **metadata(),
        control_pack=pack_record(row["control_pack"]["ms"]),
        arms=arms,
        comparisons=comparisons,
        selected=winner(comparisons),
    )
    require(
        json.dumps(expected, sort_keys=True, allow_nan=False)
        == json.dumps(row, sort_keys=True, allow_nan=False)
    )
    return row


def assembly(kernel, name):
    """Require BF16 warp-group Tensor Core code on the actual dispatched kernel."""
    from triton.tools.disasm import path_to_cuobjdump

    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "head.cubin"
        file.write_bytes(kernel.asm["cubin"])
        sass = subprocess.check_output(
            [path_to_cuobjdump(), "--dump-sass", str(file)], text=True, timeout=30
        )
    proof = evidence(
        name, dict(registers=kernel.n_regs, shared_bytes=kernel.metadata.shared)
    )
    ptx = kernel.asm["ptx"]
    atom = f"wgmma.mma_async.sync.aligned.m64n{CONFIGS[name][1]}k16.f32.bf16.bf16"
    require(
        ptx.count(atom) == proof["ptx_wgmma"]
        and sass.count("HGMMA") == proof["sass_hgmma"]
        and ("cp.async" in ptx) == proof["async_copy"]
        and kernel.n_spills == 0
        and not re.search(r"\b(LDL|STL)\b", sass)
    )
    return proof


def bits(t):
    import torch

    require(t.dtype in (torch.bfloat16, torch.float32))
    return t.detach().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def same(a, b):
    import torch

    return a.dtype == b.dtype and torch.equal(bits(a), bits(b))


def check_pack(views, packed, n=N):
    """Verify device copies from three swapped views to three new dense buffers."""
    import torch

    require(len(views) == len(packed) == 3)
    require(len({t.untyped_storage().data_ptr() for t in (*views, *packed)}) == 6)
    for source, dest in zip(views, packed, strict=True):
        require(
            source.shape == dest.shape == (1, n, 4, n, 32)
            and source.stride() == (n * n * 128, n * 128, 32, 128, 1)
            and dest.stride() == (n * n * 128, n * 128, n * 32, 32, 1)
            and source.dtype == dest.dtype == torch.bfloat16
            and source.device == dest.device == views[0].device
            and same(source.contiguous(), dest)
        )


def fixture(device, n=N):
    import torch

    generator = torch.Generator(device=device).manual_seed(42)

    def draw(*shape):
        return torch.randn(
            *shape, generator=generator, device=device, dtype=torch.float32
        )

    samples = [
        (
            draw(1, n, n, 128).bfloat16(),
            *(draw(1, n, 4, n, 32).bfloat16() for _ in range(3)),
        )
        for _ in range(2)
    ]
    weights = tuple(draw(128, 128).mul_(128**-0.5) for _ in range(3))
    return samples, weights


def observe(arm, index, actual, expected):
    """Max mismatched element count and max absolute error over repeated checks."""
    import torch

    for label, got, ref in zip(FIELDS, actual, expected, strict=True):
        require(
            got.shape == ref.shape
            and got.dtype == ref.dtype
            and got.device == ref.device
            and got.is_contiguous()
        )
        n = torch.count_nonzero(bits(got) != bits(ref)).item()
        counts, errors = arm["mismatches"][label], arm["max_abs"][label]
        counts[index] = max(counts[index], n)
        if n and errors[index] is not None:
            arm["exact"] = False
            value = (got.float() - ref.float()).abs().max().item()
            errors[index] = max(errors[index], value) if math.isfinite(value) else None


def pack_timing(stream, pack, views):
    import torch

    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
        result = tuple(v.view_as(views[0]) for v in pack(*views, N, 4, N, 32))
    start, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    for _ in range(WARMUP + PAIRS):
        for t in result:
            t.fill_(float("nan"))
        start.record()
        graph.replay()
        finish.record()
        finish.synchronize()
        times.append(start.elapsed_time(finish))
        check_pack(views, result)
    return pack_record(times)


def capture(stream, name, inputs, dy, op, pack):
    import torch

    def forward():
        if name == "control":
            return op.reference(*inputs)
        return op.project(*inputs, name)

    stream.synchronize()
    start = perf_counter()
    for _ in range(3):
        torch.autograd.grad(forward(), inputs, dy)
    stream.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = forward()
    fwd = torch.cuda.max_memory_allocated() - baseline
    grads = torch.autograd.grad(output, inputs, dy)
    total = torch.cuda.max_memory_allocated() - baseline
    del output, grads

    # Trace dispatch during capture only. Both graphs run back-to-back on
    # the same stream, with all input, output and gradient addresses live.
    fg, bg = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    kernels = []
    launch = op._launch

    def spy(x, w, out, variant):
        require(x is inputs[0] and w.dtype == torch.bfloat16 and variant == name)
        kernels.append((out.data_ptr(), launch(x, w, out, variant)))

    with (
        patch.object(op, "_launch", spy),
        patch.object(pack, "apply", wraps=pack.apply) as gather,
        torch.cuda.graph(fg, stream=stream),
    ):
        output = forward()
    if name == "control":
        require(not kernels and gather.call_count == 1)
    else:
        require(not gather.called and len(kernels) == 3)
        for t, (ptr, kernel) in zip(output, kernels, strict=True):
            require(
                ptr == t.data_ptr()
                and kernel.asm["cubin"] == kernels[0][1].asm["cubin"]
            )
    del gather
    with torch.cuda.graph(bg, stream=stream):
        grads = torch.autograd.grad(output, inputs, dy)
    returned = tuple(t.detach() for t in (*output, *grads))
    live = (*inputs, *dy, *returned)
    require(len({t.untyped_storage().data_ptr() for t in live}) == len(live))
    fg.replay()
    bg.replay()
    stream.synchronize()
    arm = dict(
        setup_ms=(perf_counter() - start) * 1000,
        kernel=assembly(kernels[0][1], name) if kernels else None,
        eager_forward_peak_bytes=fwd,
        eager_total_peak_bytes=total,
        mismatches={k: [0, 0] for k in FIELDS},
        max_abs={k: [0.0, 0.0] for k in FIELDS},
        exact=True,
    )
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for event in events:
        event.record()
    return arm, (fg, bg, events, returned)


def measure(stream):
    import torch
    import turbopairformer as api
    from turbopairformer import _triangle_attention as attention

    from scripts.openbind.profiling import head_projection as op

    require(op.CONFIGS == CONFIGS and op.SIZE == N and api.__version__ == TPF)
    for module, pin in (
        (attention, ADAPTER),
        (attention._forward_extension(), FORWARD),
    ):
        with Path(module.__file__).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == pin)
    pack = attention._PackQKV
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
    samples, original = fixture("cuda")
    x, *dy = (t.clone() for t in samples[0])
    inputs = (x.requires_grad_(), *(w.clone().requires_grad_() for w in original))

    def load(index):
        with torch.no_grad():
            for t, source in zip((x, *dy), samples[index], strict=True):
                t.copy_(source)

    def unchanged(index):
        for t, before in zip(
            (x, *dy, *inputs[1:]), (*samples[index], *original), strict=True
        ):
            require(same(t, before) and t.grad is None)
        require(
            torch.equal(torch.get_rng_state(), cpu)
            and torch.equal(torch.cuda.get_rng_state(), gpu)
        )

    expected = []
    for i in range(2):
        load(i)
        with patch.object(pack, "apply", wraps=pack.apply) as gather:
            ys = op.reference(*inputs)
        require(gather.call_count == 1 and gather.call_args.args[3:] == (N, 4, N, 32))
        views = tuple(v.detach() for v in gather.call_args.args[:3])
        check_pack(views, ys)
        if i == 0:
            control_pack = pack_timing(stream, pack.apply, views)
        values = (*ys, *torch.autograd.grad(ys, inputs, dy))
        for value in values:
            require(
                torch.isfinite(value).all().item() and torch.count_nonzero(value).item()
            )
        expected.append(tuple(t.detach() for t in values))
        unchanged(i)
        del views, gather, values, ys
    require(all(not same(a, b) for a, b in zip(*expected, strict=True)))

    arms, graphs, checks = {}, {}, {}
    for name in NAMES:
        arms[name], graphs[name] = capture(stream, name, inputs, dy, op, pack)
        unchanged(1)
        checks[name] = [0, 0]

    def replay(names, index):
        load(index)
        for name in names:
            fg, bg, events, returned = graphs[name]
            for t in returned:
                t.fill_(float("nan"))
            events[0].record()
            fg.replay()
            events[1].record()
            bg.replay()
            events[2].record()
        stream.synchronize()
        times = {k: {} for k in TIMES}
        for name in names:
            _, _, (a, b, c), returned = graphs[name]
            for key, left, right in zip(TIMES, (a, b, a), (b, c, c), strict=True):
                times[key][name] = left.elapsed_time(right)
            observe(arms[name], index, returned, expected[index])
            checks[name][index] += 1
        unchanged(index)
        return times

    for i in range(2):
        replay(NAMES, i)
    comparisons = {}
    for name in CONFIGS:
        pairs = []
        for i in range(WARMUP + PAIRS):
            pair = schedule(name, i)
            pairs.append(dict(**pair, **replay(pair["order"], pair["sample"])))
        comparisons[name] = dict(pairs=pairs, summary=summary(name, pairs, arms))
    for name, (a, b) in checks.items():
        require(a == b)
        arms[name]["checks_per_sample"] = a
    return validate(
        dict(
            **metadata(),
            control_pack=control_pack,
            arms=arms,
            comparisons=comparisons,
            selected=winner(comparisons),
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true", required=True)
    parser.add_argument("--tokens", type=int, choices=(N,), required=True)
    parser.parse_args()
    signal.alarm(540)
    import torch

    require(
        torch.__version__ == TORCH
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == GPU
        and torch.cuda.get_device_capability() == (9, 0)
    )
    stream = torch.cuda.Stream()
    with torch.enable_grad(), torch.cuda.stream(stream):
        result = measure(stream)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
