"""Observe host pauses and sustained H100 load during a repeat of job 9782.

Run the unmodified four-arm payload. The observer samples in its own process
at the usual phase frequency. Save relative times, power and busy fractions
only. Python collection remains enabled and its schedule is left unchanged.
"""

import gc
import json
import math
import os
import signal
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

from scripts.openbind.profiling import monitor
from scripts.openbind.profiling import tpf_stack_combo as combo
from scripts.openbind.profiling.tpf_stack import exact, require

META = dict(crop=768, source_job=9782, period_ms=100, slow_ms=100)


def _integrate(samples, duration):
    """Give each sample the interval nearest its timestamp, clipping both ends."""
    boundaries = (
        [0]
        + [(a[0] + b[0]) / 2 for a, b in zip(samples, samples[1:], strict=False)]
        + [duration]
    )
    busy = full = high = watts = 0.0
    for i, (_, gpu, w) in enumerate(samples):
        dt = boundaries[i + 1] - boundaries[i]
        busy += dt * gpu
        full += dt * (gpu == 100)
        high += dt * (gpu == 100 and w >= 630)
        watts += dt * w
    return busy, full, high, watts


def _check_window(window, row, arm, index):
    require(
        type(window) is dict and window.keys() == {"arm", "round", "samples", "gc2"}
    )
    exact([window["arm"], window["round"]], [arm, index])
    duration = row["wall_ms"]
    samples, pauses = window["samples"], window["gc2"]
    require(type(samples) is list and len(samples) >= 10 and type(pauses) is list)
    previous = 0
    for s in samples:
        require(
            type(s) is list
            and len(s) == 3
            and all(type(x) in (int, float) and math.isfinite(x) for x in s)
        )
        t, gpu, w = s
        require(
            0 < t - previous <= 350
            and t < duration
            and 0 <= gpu <= 100
            and 0 < w <= 840
        )
        previous = t
    require(duration - previous <= 350)
    previous = 0
    for pair in pauses:
        require(
            type(pair) is list
            and len(pair) == 2
            and all(type(x) in (int, float) for x in pair)
        )
        start, stop = pair
        require(previous <= start < stop <= duration)
        previous = stop


def summarize(payload, windows):
    measurements = payload["samples"]
    require(type(windows) is list and len(windows) == 4 * len(measurements))
    summary = {}
    for arm in combo.ARMS:
        rows = []
        for i, order in enumerate(combo.ORDERS):
            window = windows[4 * i + order.index(arm)]
            row = measurements[i][arm]
            _check_window(window, row, arm, i)
            if i >= combo.META["warmup_rounds"]:
                rows.append((window, row))
        duration = sum(r["wall_ms"] for _, r in rows)
        busy, full, high, watts = map(
            sum,
            zip(
                *(_integrate(w["samples"], r["wall_ms"]) for w, r in rows), strict=True
            ),
        )
        center = median(r["forward_ms"] for _, r in rows)
        slow = [w for w, r in rows if r["forward_ms"] - center >= META["slow_ms"]]
        pauses = [b - a for w, _ in rows for a, b in w["gc2"]]
        summary[arm] = dict(
            samples=sum(len(w["samples"]) for w, _ in rows),
            wall_ms=duration,
            mean_activity=busy / duration,
            full_pct=100 * full / duration,
            full_high_pct=100 * high / duration,
            gauge_w=watts / duration,
            slow_forwards=len(slow),
            slow_with_gc2=sum(bool(w["gc2"]) for w in slow),
            passes_with_gc2=sum(bool(w["gc2"]) for w, _ in rows),
            gc2_ms=sum(pauses),
        )
    return summary


def validate(data):
    require(
        type(data) is dict
        and data.keys() == META.keys() | {"payload", "windows", "summary"}
    )
    exact({k: data[k] for k in META}, META)
    combo.validate(data["payload"])
    exact(data["summary"], summarize(data["payload"], data["windows"]))
    return data


def windows(rows, stamps, samples, pauses):
    """Both power.energy() calls read the clock twice around the wall timer."""
    require(len(stamps) == len(rows) * 4 * 6 and len(pauses) % 2 == 0)
    require(all(a < b for a, b in zip(stamps, stamps[1:], strict=False)))
    require(all(a["t"] < b["t"] for a, b in zip(samples, samples[1:], strict=False)))
    require(samples[0]["t"] < stamps[0] / 1e9 and samples[-1]["t"] > stamps[-1] / 1e9)
    require(all(p.get("limit_w") == 700 for p in samples))
    require(
        all(
            event[0] == ("start" if i % 2 == 0 else "stop")
            for i, event in enumerate(pauses)
        )
    )
    bounds = []
    for i, row in enumerate(rows):
        for arm in row["order"]:
            idx = 6 * len(bounds)
            a, b = stamps[idx + 2 : idx + 4]
            require((b - a) / 1e6 == row[arm]["wall_ms"])
            log = [
                [(p["t"] * 1e9 - a) / 1e6, p["gpu"], p["watts"]]
                for p in samples
                if a < p["t"] * 1e9 < b
            ]
            gc2 = [
                [(max(a, t0) - a) / 1e6, (min(b, t1) - a) / 1e6]
                for (_, t0), (_, t1) in zip(pauses[::2], pauses[1::2], strict=True)
                if t1 > a and t0 < b
            ]
            bounds.append(dict(round=i, arm=arm, samples=log, gc2=gc2))
    return bounds


def run():
    original = combo.base.timed
    traces = []

    def collect(torch, *args):
        require(gc.isenabled() and monitor.PHASE_PERIOD == 0.1)
        stamps, pauses = [], []

        def clock():
            stamp = perf_counter_ns()
            stamps.append(stamp)
            return stamp

        def hook(phase, info):
            if info["generation"] == 2:
                pauses.append((phase, perf_counter_ns()))

        uuid = str(torch.cuda.get_device_properties(0).uuid)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                dict(
                    OF3_OBSERVE=tmp,
                    SLURM_NODEID="0",
                    SLURM_LOCALID="0",
                    RUN_KEY="candidate-phases",
                ),
            ),
        ):
            observer = monitor.Observer(uuid, 0)
            try:
                gc.callbacks.append(hook)
                try:
                    with patch.object(combo.base, "perf_counter_ns", clock):
                        rows = original(torch, *args)
                finally:
                    gc.callbacks.remove(hook)
                observer.finish()
            except BaseException:
                observer.abort()
                raise
            samples = json.loads((Path(tmp) / "gpu-00000.json").read_bytes())["samples"]
            traces.extend(windows(rows, stamps, samples, pauses))
            return rows

    with patch.object(combo.base, "timed", collect):
        payload = combo.run()
    return validate(
        dict(
            **META, payload=payload, windows=traces, summary=summarize(payload, traces)
        )
    )


if __name__ == "__main__":
    signal.alarm(600)
    try:
        print(json.dumps(run(), allow_nan=False), flush=True)
    except Exception as exc:
        frame, lines = exc.__traceback__, []
        while frame:
            if frame.tb_frame.f_globals.get("__file__") == __file__:
                lines.append(str(frame.tb_lineno))
            frame = frame.tb_next
        print(
            "Stack trace failed", type(exc).__name__, "/".join(lines), file=sys.stderr
        )
        raise SystemExit(1) from None
