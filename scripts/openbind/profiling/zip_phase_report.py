"""Aggregate one monitored 384-token retention comparison in private scratch.

Run PYTHONPATH=candidate/src python3 -BS - CONTROL TRIAL < zip_phase_report.py
from the paired campaign. The staged reader validates both training receipts.
Rank time partitions the calibrated current stream. Its duration includes CPU
submission gaps. Activity, counter readings and direct power are board-wide.
The arrival sensitivities reselect the slowest rank at every sync, holding
all other costs fixed. Do not sum them or interpret them as training gains.
"""

import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from scripts.openbind.profiling import (
    compare_runs,
    graph_depth,
    observations,
    zip_suffix,
)
from scripts.openbind.profiling import phase_energy as energy
from scripts.openbind.profiling import phase_skew as skew
from scripts.openbind.profiling import zip_phase_clock as clock

require = energy.require
STEPS = clock.STEPS
N = 8
COUNT = N * len(STEPS)


def sensor(path, rank, job, record):
    require(path.is_file() and path.resolve() == path, "Missing or linked monitor")
    gpu = json.loads(path.read_bytes(), object_pairs_hook=clock._unique)
    require(
        type(gpu) is dict
        and gpu.keys()
        == {"rank", "local", "node", "job", "device", "bounds", "samples"}
        and all(type(gpu[k]) is int for k in ("rank", "node", "local"))
        and gpu["rank"] == gpu["local"] == rank
        and gpu["node"] == 0
        and gpu["job"] == str(job)
        and re.fullmatch("[a-f0-9]{64}", gpu["device"]),
        "Incorrect monitor identity",
    )
    if rank == 0:
        # observations.device has already checked leader counters in zip_suffix.
        for sample in gpu["samples"]:
            for name in observations.HOST:
                value = sample.pop(name)
                require(
                    type(value) in (int, float) and math.isfinite(value) and value >= 0,
                    "Invalid leader counter",
                )
    telemetry = energy.Telemetry(gpu, record)
    require(telemetry.limit == 700, "Unexpected board limit")
    return gpu["device"], telemetry


def arrival(group, sizes):
    result = skew.balance(group, sizes)
    anchor = min(row[0] for row in group)
    entry = [row[1] - anchor for row in group]
    for label, item in result["phases"].items():
        durations = [
            t - (prev - anchor if label == "carry" else c[label]) / 2
            for t, (prev, _, c) in zip(entry, group, strict=True)
        ]
        impact = (max(entry) - max(durations)) / 1e6
        require(
            -1e-8 <= impact <= item["removed_ms"] + 1e-8, "Non-monotone intervention"
        )
        item["half_cost_ms"] = impact
    return result


def stalls(records, samples):
    parts = [skew.intervals(r, energy.segments) for r in records]
    windows = energy.collective_windows(records)
    steps = []
    for step, w in zip(STEPS, windows, strict=True):
        sizes = [r["valid_tokens"] for r in samples[step]]
        a = arrival([p[step] for p in parts], sizes)
        require(
            w["step"] == step
            and math.isclose(w["stream"]["arrival_spread_ms"], a["spread_ms"]),
            "Inconsistent sync arrivals",
        )
        steps.append(a)
    labels = sorted(set().union(*(s["phases"] for s in steps)))
    fields = next(iter(steps[0]["phases"].values())).keys()
    return dict(
        latest_minus_mean_ms=fmean(s["latest_minus_mean_ms"] for s in steps),
        latest_max_tokens=sum(s["max_size_on_latest"] for s in steps),
        latest_max_wait=sum(s["max_wait_on_latest"] for s in steps),
        **{
            key: {k: fmean(w[key][k] for w in windows) for k in windows[0][key]}
            for key in ("stream", "host")
        },
        phases={
            label: {
                k: fmean(s["phases"].get(label, {}).get(k, 0) for s in steps)
                for k in fields
            }
            for label in labels
        },
    )


def collections(records):
    # GC follows the optimizer. Its skew reaches the next sync, except at 400.
    durations = defaultdict(list)
    for record in records:
        for span in record["spans"]:
            if span["label"] == "gc_collect":
                lo, hi = (clock.clock.host_ns(record, t) for t in span["cuda_ms"])
                durations[span["step"]].append((hi - lo) / 1e6)
    require(
        sorted(durations) == list(range(232, 401, 12))
        and all(len(v) == (16 if step == 400 else 8) for step, v in durations.items()),
        "Missing scheduled collection",
    )
    ordinary = [v for step, d in durations.items() if step < 400 for v in d]
    return dict(
        calls=N * 16,
        scheduled_ms=fmean(ordinary),
        scheduled_max_ms=max(ordinary),
        double_tail_ms=sum(durations[400]) / N,
    )


def summary(c):
    return dict(ms_per_rank_update=c["ns"] / (COUNT * 1e6), **energy.report(c))


def profile(folder, job, records, samples, placement):
    require(len(records) == N, "Incomplete ranks")
    devices, calibration = [], []
    total, parts = Counter(), defaultdict(Counter)
    for rank, record in enumerate(records):
        device, t = sensor(folder / f"gpu-{rank:05d}.json", rank, job, record)
        devices.append(device)
        union, phases = Counter(), defaultdict(Counter)
        t.integrate(union, 0, t.end)
        for name, a, b in energy.segments(record, t.start, t.end):
            t.integrate(phases[name], a, b)
            phases[name]["segments"] += 1
        energy.reconcile(union, phases.values())
        total.update(union)
        for name, c in phases.items():
            parts[name].update(c)
        calibration.append(
            dict(
                rank=rank,
                period_ms=t.period / 1e6,
                max_gap_ms=t.max_gap / 1e6,
                drift_ms=record["drift_ns"] / 1e6,
                uncertainty_ms=record["uncertainty_ns"] / 1e6,
                seconds=t.end / 1e9,
                samples=union["samples"],
            )
        )
    require(
        len(set(devices)) == N
        and hashlib.sha256(json.dumps(devices).encode()).hexdigest() == placement,
        "GPU assignment changed",
    )
    energy.reconcile(total, parts.values())
    return dict(
        job=job,
        rank_updates=COUNT,
        limit_w=700,
        total=summary(total),
        calibration=calibration,
        gc=collections(records),
        sync=stalls(records, samples),
        phases={
            k: dict(segments=v["segments"], **summary(v))
            for k, v in sorted(parts.items())
        },
    )


def extract(root, control, trial):
    result = zip_suffix.extract(root, control, trial)
    require(
        result.get("zip_suffix_phases") is True
        and result.get("suffix_gc") is True
        and result.get("suffix_receiver_384") is True
        and result["timed_updates"] == len(STEPS)
        and result["matched_samples"] == 1600
        and result["world_size"] == N
        and result["crop"] == 384
        and result["depth"] == 12,
        "Not a phase comparison",
    )
    profiles = {}
    with clock.window():
        for side, job in zip(zip_suffix.SIDES, (control, trial), strict=True):
            attempt, run = graph_depth.receipt_paths(
                root, side, zip_suffix.KEY, str(job)
            )
            summary, samples, _, timed, _ = compare_runs.load_run(run)
            require(
                timed == list(STEPS)
                and all(len(samples[s]) == N for s in STEPS)
                and job == result[side]["job"],
                "Unexpected sample window",
            )
            folder = root / "observations" / f"{side}-{zip_suffix.KEY}"
            profiles[side] = profile(
                folder,
                job,
                clock.check(attempt),
                samples,
                summary["provenance"]["placement"],
            )
    return dict(version=1, first=221, last=400, **profiles)


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 3, "Expected control and trial jobs")
        print(json.dumps(extract(Path.cwd(), *map(int, sys.argv[1:])), allow_nan=False))
    except Exception as error:
        tb = error.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"384 phase attribution failed in {name} at line {tb.tb_lineno}")
