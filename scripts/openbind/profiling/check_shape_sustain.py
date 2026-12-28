"""Sustained single-H100 calibration with the original shape-power graphs.

Run with --hopper. Energy and power are separate NVML readings with their
own midpoint timestamps. Compare the full counter delta with a trapezoidal
average of the reported power readings. The latter can be driver-smoothed.
Clock-event counts describe sampled flags, not durations or root causes.
"""

import argparse
import json
import math
import signal
from itertools import pairwise
from time import perf_counter_ns

from scripts.openbind.profiling import check_shape_power as base

NAMES = ("mm_768_128_128", "mm_768_128_512", "bmm_768", "add_768")
WARM_MS, TIMED_MS, PERIOD_MS = 2000, 6000, 250
MASKS = dict(
    sw_power_cap=4,
    hw_slowdown=8,
    sw_thermal=32,
    hw_thermal=64,
    hw_power_brake=128,
)


def require(ok):
    if not ok:
        raise ValueError("Inconsistent sustained shape calibration")


def metadata():
    row = base.metadata()
    row.update(
        scope="sustained synthetic BF16 shape calibration",
        cases={name: row["cases"][name] for name in NAMES},
        precondition_ms=WARM_MS,
        target_ms=TIMED_MS,
        period_ms=PERIOD_MS,
        event_masks=MASKS.copy(),
    )
    return row


def result(name, spec, warm, timed, samples):
    last = samples[-1]
    energy_ms = last["energy_ns"] / 1e6
    require(
        last["energy_mj"] > 0 and timed["wall_ms"] <= energy_ms <= timed["wall_ms"] + 25
    )
    power_ns = last["power_ns"] - samples[0]["power_ns"]
    # Use integer products until the final division. The sum is twice the
    # integrated power in milliwatt-nanoseconds.
    twice = sum(
        (a["power_mw"] + b["power_mw"]) * (b["power_ns"] - a["power_ns"])
        for a, b in pairwise(samples)
    )
    w = dict(
        case=name,
        precondition=warm,
        **timed,
        energy_ms=energy_ms,
        energy_mj=last["energy_mj"],
        samples=samples,
        trapezoid_ms=power_ns / 1e6,
        trapezoid_mj=twice / 2e9,
        trapezoid_w=twice / (2000 * power_ns),
        clock_event_counts={
            key: sum(bool(s["reasons"] & mask) for s in samples)
            for key, mask in MASKS.items()
        },
    )
    w.update(base.rates(spec, w))
    w["trapezoid_minus_energy_w"] = w["trapezoid_w"] - w["watts"]
    return w


def check_samples(samples):
    require(type(samples) is list and len(samples) == 1 + TIMED_MS // PERIOD_MS)
    keys = {
        "energy_ns",
        "energy_mj",
        "power_ns",
        "power_mw",
        "sm_mhz",
        "activity_pct",
        "memory_activity_pct",
        "limit_w",
        "temp_c",
        "reasons",
    }
    for i, s in enumerate(samples):
        require(type(s) is dict and s.keys() == keys)
        require(all(type(s[k]) is int for k in keys - {"limit_w"}))
        require(type(s["limit_w"]) is float and math.isfinite(s["limit_w"]))
        require(0 < s["limit_w"] <= 1000 and 0 < s["power_mw"] <= 2_000_000)
        require(0 <= s["activity_pct"] <= 100 and 0 <= s["memory_activity_pct"] <= 100)
        require(0 < s["sm_mhz"] <= 3000 and 0 < s["temp_c"] < 130)
        require(0 <= s["reasons"] <= 0x7FF)
        require(0 <= s["energy_mj"] <= 10_000_000)
        require(0 <= s["energy_ns"] <= (TIMED_MS + 125) * 1_000_000)
        require(0 <= s["power_ns"] - s["energy_ns"] <= 10_000_000)
        offset_ms = s["energy_ns"] / 1e6 - i * PERIOD_MS
        require(-25 <= offset_ms <= 125)
        if i == 0:
            require(s["energy_ns"] == s["energy_mj"] == 0)
        else:
            prev = samples[i - 1]
            require(s["energy_mj"] >= prev["energy_mj"])
            require(s["limit_w"] == prev["limit_w"])
            for key in ("power_ns", "energy_ns"):
                require(120_000_000 <= s[key] - prev[key] <= 380_000_000)


def validate(row):
    """Rebuild the complete receipt offline, without torch or pynvml."""
    require(type(row) is dict and type(row.get("windows")) is list)
    expected = metadata()
    specs = expected["cases"]
    require(len(row["windows"]) == 2 * len(specs))
    windows = []
    for name, w in zip(base.order(specs), row["windows"], strict=True):
        timed = base.duration(w, TIMED_MS)
        warm = base.duration(w.get("precondition"), WARM_MS)
        samples = w.get("samples")
        check_samples(samples)
        limit = samples[0]["limit_w"]
        if windows:
            require(limit == windows[0]["samples"][0]["limit_w"])
        rebuilt = result(name, specs[name], warm, timed, samples)
        require(0 < rebuilt["watts"] <= 1.2 * limit)
        windows.append(rebuilt)
    expected.update(windows=windows, observed_maxima=base.peaks(windows))
    require(
        json.dumps(row, sort_keys=True, allow_nan=False)
        == json.dumps(expected, sort_keys=True)
    )


def sample(nv, device, clock):
    stamp, mj = base.energy(nv, device, clock)
    before = clock()
    mw = nv.nvmlDeviceGetPowerUsage(device)
    power_stamp = (before + clock()) // 2
    return dict(
        energy_ns=stamp,
        energy_mj=mj,
        power_ns=power_stamp,
        power_mw=mw,
        **base.snapshot(nv, device),
        temp_c=nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU),
        reasons=nv.nvmlDeviceGetCurrentClocksEventReasons(device),
    )


def window(name, spec, graph, events, nv, device, clock=perf_counter_ns):
    warm = base.interval(graph, events, WARM_MS, clock)
    samples = [sample(nv, device, clock)]
    start, stop = events
    elapsed = 0.0
    before = clock()
    start.record()
    for group in range(1, base.MAX_GROUPS + 1):
        for _ in range(base.GROUP_GRAPHS):
            graph.replay()
        stop.record()
        # Query with work queued, keeping the same synchronizations as the
        # short calibration. Reserve the final sample for the completed window.
        due = len(samples) * PERIOD_MS
        if due < TIMED_MS and elapsed >= due:
            samples.append(sample(nv, device, clock))
        stop.synchronize()
        elapsed = start.elapsed_time(stop)
        if elapsed >= TIMED_MS:
            calls = group * base.GRAPH_CALLS * base.GROUP_GRAPHS
            break
    else:
        raise ValueError("Graph group bound exhausted")
    wall_ms = (clock() - before) / 1e6
    samples.append(sample(nv, device, clock))
    timed = dict(calls=calls, cuda_ms=elapsed, wall_ms=wall_ms)
    # Remove absolute clock readings and device lifetime energy.
    t0, e0 = samples[0]["energy_ns"], samples[0]["energy_mj"]
    for s in samples:
        s["energy_ns"] -= t0
        s["power_ns"] -= t0
        s["energy_mj"] -= e0
    check_samples(samples)
    return result(name, spec, warm, timed, samples)


def prepare(stream, generator):
    """Match the original private random stream, including omitted draws."""
    import torch

    plans = {}
    for name, spec in base.cases().items():
        if name in NAMES:
            plans[name] = base.capture(spec, stream, generator)
        else:
            for key in ("a", "b"):
                torch.randn(
                    spec[key],
                    device=generator.device,
                    dtype=torch.bfloat16,
                    generator=generator,
                )
    return plans


def run(stream, nv, device):
    import torch

    row = metadata()
    specs = row["cases"]
    plans = prepare(stream, torch.Generator(device="cuda").manual_seed(row["seed"]))
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for event in events:
        event.record()
    windows = []
    for name in base.order(specs):
        graph, verify = plans[name]
        stream.synchronize()
        windows.append(window(name, specs[name], graph, events, nv, device))
        verify()
    row.update(windows=windows, observed_maxima=base.peaks(windows))
    validate(row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true", required=True)
    parser.parse_args()
    signal.alarm(210)
    import pynvml as nv
    import torch

    require(
        torch.__version__ == base.TORCH and torch.cuda.get_device_name() == base.GPU
    )
    require(torch.cuda.get_device_capability() == (9, 0))
    nv.nvmlInit()
    try:
        device = base.assigned(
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
