"""Run --hopper for a synthetic BF16 shape calibration on one assigned H100.

The maxima describe repeated, preallocated graph calls on these shapes only.
Minimum bytes count one read of each input and one output write. Cache reuse
and extra traffic mean this is not a measurement of physical HBM bandwidth.
Device energy includes the entire NVML interval, independent of CUDA timing.
"""

import argparse
import json
import math
import signal
from time import perf_counter_ns

GPU, TORCH = "NVIDIA H100 80GB HBM3", "2.10.0+cu128"
GRAPH_CALLS, GROUP_GRAPHS, MAX_GROUPS = 32, 4, 1024
WARM_MS, TIMED_MS = 500, 1250
EAGER_WARMUPS = 3


def require(ok):
    if not ok:
        raise ValueError("Inconsistent shape calibration")


def cases():
    result = {}
    for n in (384, 768):
        m = n * n
        for k, c in ((128, 128), (128, 512), (512, 128)):
            # The second operand is a contiguous [out, in] weight.
            result[f"mm_{n}_{k}_{c}"] = dict(
                op="mm", a=[m, k], b=[c, k], out=[m, c], flops=2 * m * k * c
            )
        square = [128, n, n]
        result[f"bmm_{n}"] = dict(
            op="bmm", a=square, b=square, out=square, flops=2 * 128 * n**3
        )
        flat = [m, 128]
        result[f"add_{n}"] = dict(op="add", a=flat, b=flat, out=flat, flops=None)
    for spec in result.values():
        spec["minimum_bytes"] = 2 * sum(math.prod(spec[k]) for k in ("a", "b", "out"))
    return result


def metadata():
    return dict(
        scope="synthetic BF16 shape calibration",
        device=GPU,
        torch=TORCH,
        seed=42,
        assignment_verified=True,
        eager_warmups=EAGER_WARMUPS,
        preflight_graphs=1,
        calls_per_graph=GRAPH_CALLS,
        graphs_per_group=GROUP_GRAPHS,
        precondition_ms=WARM_MS,
        target_ms=TIMED_MS,
        finite=True,
        bitwise_equal=True,
        inputs_unchanged=True,
        checks_per_shape=3,
        cases=cases(),
    )


def order(specs):
    return [*specs, *reversed(specs)]


def rates(spec, window):
    ms = window["cuda_ms"] / window["calls"]
    return dict(
        ms_per_call=ms,
        watts=window["energy_mj"] / window["energy_ms"],
        tflops=None if spec["flops"] is None else spec["flops"] / (ms * 1e9),
        minimum_gb_s=spec["minimum_bytes"] / (ms * 1e6),
    )


def peaks(windows):
    return dict(
        matrix_tflops=max(w["tflops"] for w in windows if w["tflops"] is not None),
        add_minimum_gb_s=max(w["minimum_gb_s"] for w in windows if w["tflops"] is None),
        window_watts=max(w["watts"] for w in windows),
    )


def duration(data, target):
    require(type(data) is dict)
    calls = data.get("calls")
    group = GRAPH_CALLS * GROUP_GRAPHS
    require(
        type(calls) is int and 0 < calls <= MAX_GROUPS * group and calls % group == 0
    )
    for key in ("cuda_ms", "wall_ms"):
        require(type(data.get(key)) is float and math.isfinite(data[key]))
    cuda, wall = data["cuda_ms"], data["wall_ms"]
    require(target <= cuda <= target + 250 and abs(wall - cuda) < 25)
    return dict(calls=calls, cuda_ms=cuda, wall_ms=wall)


def validate(row):
    """Recompute all shape rates and peaks offline with the standard library."""
    require(type(row) is dict and type(row.get("windows")) is list)
    specs = cases()
    require(len(row["windows"]) == 2 * len(specs))
    windows = []
    for name, w in zip(order(specs), row["windows"], strict=True):
        timed = duration(w, TIMED_MS)
        warm = duration(w.get("precondition"), WARM_MS)
        for key in ("activity_pct", "memory_activity_pct"):
            require(type(w.get(key)) is int and 0 <= w[key] <= 100)
        for key in ("energy_mj", "sm_mhz"):
            require(type(w.get(key)) is int and w[key] > 0)
        for key in ("energy_ms", "sample_after_ms", "limit_w"):
            require(type(w.get(key)) is float and math.isfinite(w[key]) and w[key] > 0)
        require(w["wall_ms"] <= w["energy_ms"] <= w["wall_ms"] + 25)
        require(TIMED_MS / 2 <= w["sample_after_ms"] < TIMED_MS)
        require(w["sm_mhz"] <= 3000 and w["limit_w"] <= 1000)
        if windows:
            require(w["limit_w"] == windows[0]["limit_w"])
        derived = rates(specs[name], w)
        require(0 < derived["watts"] <= 1.2 * w["limit_w"])
        windows.append(
            dict(
                case=name,
                precondition=warm,
                **timed,
                energy_mj=w["energy_mj"],
                energy_ms=w["energy_ms"],
                sample_after_ms=w["sample_after_ms"],
                sm_mhz=w["sm_mhz"],
                activity_pct=w["activity_pct"],
                memory_activity_pct=w["memory_activity_pct"],
                limit_w=w["limit_w"],
                **derived,
            )
        )
    expected = dict(**metadata(), windows=windows, observed_maxima=peaks(windows))
    require(
        json.dumps(row, sort_keys=True, allow_nan=False)
        == json.dumps(expected, sort_keys=True)
    )


def assigned(nv, uuid):
    """Match the visible Torch device to NVML, independent of CUDA ordinal."""
    key = str(uuid).removeprefix("GPU-")
    device = nv.nvmlDeviceGetHandleByUUID("GPU-" + key)
    actual = nv.nvmlDeviceGetUUID(device)
    if isinstance(actual, bytes):
        actual = actual.decode("ascii")
    require(key and actual.removeprefix("GPU-").lower() == key.lower())
    return device


def energy(nv, device, clock):
    before = clock()
    mj = nv.nvmlDeviceGetTotalEnergyConsumption(device)
    return (before + clock()) // 2, mj


def snapshot(nv, device):
    util = nv.nvmlDeviceGetUtilizationRates(device)
    return dict(
        sm_mhz=nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_SM),
        activity_pct=util.gpu,
        memory_activity_pct=util.memory,
        limit_w=nv.nvmlDeviceGetEnforcedPowerLimit(device) / 1000,
    )


def interval(graph, events, target, clock, sample=None):
    start, stop = events
    detail, elapsed = {}, 0.0
    before = clock()
    start.record()
    for i in range(1, MAX_GROUPS + 1):
        for _ in range(GROUP_GRAPHS):
            graph.replay()
        stop.record()
        if sample is not None and not detail and elapsed >= target / 2:
            # Query while the new group is queued. The elapsed time is the
            # preceding completed group boundary, not an NVML averaging period.
            detail = dict(sample_after_ms=elapsed, **sample())
        stop.synchronize()
        elapsed = start.elapsed_time(stop)
        if elapsed >= target:
            require(sample is None or detail)
            return dict(
                calls=i * GRAPH_CALLS * GROUP_GRAPHS,
                cuda_ms=elapsed,
                wall_ms=(clock() - before) / 1e6,
                **detail,
            )
    raise ValueError("Graph group bound exhausted")


def window(name, spec, graph, events, nv, device, clock=perf_counter_ns):
    warm = interval(graph, events, WARM_MS, clock)
    t0, e0 = energy(nv, device, clock)
    timed = interval(graph, events, TIMED_MS, clock, lambda: snapshot(nv, device))
    t1, e1 = energy(nv, device, clock)
    require(t1 > t0 and e1 > e0)
    result = dict(
        case=name,
        precondition=warm,
        **timed,
        energy_ms=(t1 - t0) / 1e6,
        energy_mj=e1 - e0,
    )
    result.update(rates(spec, result))
    return result


def operation(spec, generator, device):
    import torch

    def draw(shape):
        return torch.randn(
            shape, device=device, dtype=torch.bfloat16, generator=generator
        )

    a, b = draw(spec["a"]), draw(spec["b"])
    saved = (a.clone(), b.clone())
    op = {"mm": torch.mm, "bmm": torch.bmm, "add": torch.add}[spec["op"]]
    right = b.t() if spec["op"] == "mm" else b
    expected = op(a, right)
    out = torch.empty(spec["out"], device=device, dtype=torch.bfloat16)
    require(
        torch.isfinite(expected).all().item() and torch.count_nonzero(expected).item()
    )

    def call():
        op(a, right, out=out)

    def verify():
        for actual, ref in ((out, expected), (a, saved[0]), (b, saved[1])):
            require(actual.dtype == ref.dtype == torch.bfloat16)
            require(actual.shape == ref.shape and actual.is_contiguous())
            require(torch.equal(actual.view(torch.int16), ref.view(torch.int16)))
        out.fill_(float("nan"))

    for _ in range(EAGER_WARMUPS):
        call()
    out.fill_(float("nan"))
    return call, verify


def capture(spec, stream, generator):
    import torch

    call, verify = operation(spec, generator, "cuda")
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(GRAPH_CALLS):
            call()
    graph.replay()
    verify()
    return graph, verify


def run(stream, nv, device):
    import torch

    generator = torch.Generator(device="cuda").manual_seed(42)
    specs = cases()
    plans = {name: capture(spec, stream, generator) for name, spec in specs.items()}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for event in events:
        event.record()
    windows = []
    for name in order(specs):
        graph, verify = plans[name]
        stream.synchronize()
        windows.append(window(name, specs[name], graph, events, nv, device))
        verify()
    row = dict(**metadata(), windows=windows, observed_maxima=peaks(windows))
    validate(row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true", required=True)
    parser.parse_args()
    signal.alarm(180)
    import pynvml as nv
    import torch

    require(torch.__version__ == TORCH and torch.cuda.get_device_name() == GPU)
    require(torch.cuda.get_device_capability() == (9, 0))
    nv.nvmlInit()
    try:
        device = assigned(
            nv, torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
        )
        stream = torch.cuda.Stream()
        with torch.no_grad(), torch.cuda.stream(stream):
            row = run(stream, nv, device)
    finally:
        nv.nvmlShutdown()
    print(json.dumps(row, allow_nan=False), flush=True)
    signal.alarm(0)


if __name__ == "__main__":
    main()
