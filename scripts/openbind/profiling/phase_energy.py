"""Offline, anonymous attribution of a fixed eight-rank phase probe.

Time is summed across ranks. Each rank's calibrated current-stream window
includes submission gaps, waits and potentially overlapping other streams.
Board energy is interpolated from cumulative mJ at the exclusive span edges.
The counter cannot resolve short spans independently. alignment_w shifts the
edges by [-1, 0, +1] median sample on common support inside the rank window.
This is a sensitivity check, not an error bound or a per-kernel measurement.

direct_w and other gauges are time-weighted linear interpolants. NVML power
and activity can be smoothed, lagged and correlated. The exposure percentages
estimate sampled flags (limited excludes idle, power_cap is bit 2). Counts
use direct readings in half-open spans. Interior samples have one neighbor
on either side in that span. Counter counts use only complete, near-cadence
intervals inside the span. They can be noisy, even above the enforced limit.

Sustained counts use consecutive, non-overlapping windows between actual
sample times, closing at the first reading at least one second later. Each
compares counter and trapezoidal direct means over identical time bounds.
Discard partial edges and tails. The whole-rank count can include windows
crossing phase boundaries. Phase counts restart at each exclusive segment.
"""

import json
import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median

from scripts.openbind.profiling import phase_clock as clock

NS = 10**9
GAUGES = dict(
    direct_w="watts",
    activity_pct="gpu",
    memory_pct="memory",
    sm_mhz="sm_mhz",
    limited_pct="limited",
    power_cap_pct="cap",
)
POINTS = (
    "samples",
    "full_activity",
    "at_90pct",
    "full_and_90pct",
    "limited_samples",
    "power_cap_samples",
)
SHIFTS = ("early", "center", "late")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def timestamp(t):
    require(type(t) is float and 0 < t < 2**63 / NS, "Invalid monitor timestamp")
    whole = int(t)
    return whole * NS + round((t - whole) * NS)


def segments(record, start, end):
    """Partition the stream by the innermost open label, including gaps."""
    stack = []
    result = []
    cursor = 0

    def close(stop):
        nonlocal cursor
        label = stack[-1][1] if stack else "unassigned"
        require(cursor <= stop <= end, "Phase order mismatch")
        if cursor < stop:
            if result and result[-1][0] == label:
                cursor = result.pop()[1]
            result.append((label, cursor, stop))
            cursor = stop

    for span in record["spans"]:
        lo, hi = (clock.host_ns(record, t) - start for t in span["cuda_ms"])
        while stack and stack[-1][0] <= lo:
            close(stack[-1][0])
            stack.pop()
        close(lo)
        stack.append((hi, span["label"]))
    while stack:
        close(stack[-1][0])
        stack.pop()
    close(end)
    return result


def check_bounds(bounds, record):
    require(
        type(bounds) is list and len(bounds) == clock.LAST - 200 + 1,
        "Missing metric ticks",
    )
    ticks = {}
    for step, item in enumerate(bounds, 200):
        require(
            type(item) is list
            and len(item) == 2
            and type(item[0]) is int
            and item[0] == step,
            "Wrong metric step",
        )
        ticks[step] = timestamp(item[1])
    require(
        all(a < b for a, b in pairwise(ticks.values()))
        and ticks[220] <= record["start_ns"][0] <= ticks[221]
        and ticks[clock.LAST] <= record["end_ns"][0],
        "Misaligned anchor or metric tick",
    )
    labels = defaultdict(set)
    for span in record["spans"]:
        step = span["step"]
        a, b = span["host_ns"]
        require(ticks[step - 1] <= a <= b <= ticks[step], "Mismatched phase step")
        labels[step].add(span["label"])
    for step in range(clock.FIRST, clock.LAST + 1):
        require({"loss", "backward", "adam"} <= labels[step], "Missing core phase")
    return ticks


def check_sample(s):
    integers = {"mj", "temp", "gpu", "memory", "sm_mhz", "mem_mhz", "reasons"}
    numbers = {"watts", "used_gib", "limit_w"}
    require(
        type(s) is dict
        and s.keys() == integers | numbers | {"t"}
        and all(type(s[k]) is int and 0 <= s[k] < 2**64 for k in integers)
        and all(type(s[k]) in (int, float) and 0 <= s[k] <= 2000 for k in numbers)
        and 0 < s["limit_w"] <= 1000
        and s["watts"] > 0
        and max(s["gpu"], s["memory"]) <= 100
        and 0 < s["sm_mhz"] <= 3000
        and 0 < s["mem_mhz"] <= 10000
        and 0 < s["temp"] < 130
        and s["reasons"] <= 0x7FF,
        "Invalid phase sensor reading",
    )
    s["limited"] = 100 * bool(s["reasons"] & ~1)
    s["cap"] = 100 * bool(s["reasons"] & 4)


class Telemetry:
    def __init__(self, gpu, record):
        clock.validate(record)
        ticks = check_bounds(gpu["bounds"], record)
        self.start = clock.host_ns(record, 0)
        self.end = clock.host_ns(record, record["elapsed_ms"]) - self.start
        self.rows = rows = gpu["samples"]
        require(type(rows) is list and len(rows) > 2, "Missing telemetry")
        for row in rows:
            check_sample(row)
        self.limit = rows[0]["limit_w"]
        self.times = ts = [timestamp(s["t"]) - self.start for s in rows]
        require(
            all(s["limit_w"] == self.limit for s in rows)
            and all(a < b for a, b in pairwise(ts))
            and all(a["mj"] <= b["mj"] for a, b in pairwise(rows))
            and ts[0] <= ticks[200] - self.start
            and ts[-1] >= self.end,
            "Invalid counter, limit, order or coverage",
        )
        require(self.energy(self.end) > self.energy(0), "No energy increments")
        lo, hi = bisect_right(ts, 0) - 1, bisect_left(ts, self.end)
        gaps = [b - a for a, b in pairwise(ts[lo : hi + 1])]
        self.period = round(median(gaps))
        self.max_gap = max(gaps)
        require(
            80_000_000 <= self.period <= 150_000_000
            and self.max_gap <= 3 * self.period
            and self.end > 2 * self.period
            and 2 * record["uncertainty_ns"] + abs(record["drift_ns"]) <= self.period,
            "Insufficient sampling cadence or calibration",
        )

    def energy(self, t):
        """Relative mJ. Subtract the integer base before converting to float."""
        i = max(0, bisect_left(self.times, t) - 1)
        a, b = self.times[i : i + 2]
        x, y = self.rows[i]["mj"], self.rows[i + 1]["mj"]
        return (x - self.rows[0]["mj"]) + (y - x) * (t - a) / (b - a)

    def sustained(self, out, lo, hi):
        if hi - lo < NS:
            return
        ts, rows = self.times, self.rows
        start, stop = bisect_left(ts, lo), bisect_right(ts, hi)
        threshold = 0.9 * self.limit
        while start < stop:
            end = bisect_left(ts, ts[start] + NS, start + 1, stop)
            if end == stop:
                break
            duration = ts[end] - ts[start]
            counter = (rows[end]["mj"] - rows[start]["mj"]) * 1e6 / duration
            direct = math.fsum(
                (rows[i]["watts"] + rows[i + 1]["watts"]) * (ts[i + 1] - ts[i])
                for i in range(start, end)
            ) / (2 * duration)
            out["sustained_ns"] += duration
            out["sustained_intervals"] += 1
            out["sustained_counter_at_90pct"] += counter >= threshold
            out["sustained_direct_at_90pct"] += direct >= threshold
            out["sustained_both_at_90pct"] += min(counter, direct) >= threshold
            start = end

    def integrate(self, out, lo, hi):
        self.sustained(out, lo, hi)
        out["ns"] += hi - lo
        out["mj"] += self.energy(hi) - self.energy(lo)
        p = self.period
        begin, end = max(lo, p), min(hi, self.end - p)
        if begin < end:
            out["alignment_ns"] += end - begin
            for key, shift in zip(SHIFTS, (-p, 0, p), strict=True):
                out[key] += self.energy(end + shift) - self.energy(begin + shift)

        ts = self.times
        for i in range(bisect_right(ts, lo) - 1, bisect_left(ts, hi)):
            a, b = self.rows[i : i + 2]
            x, y = ts[i : i + 2]
            left, right = max(x, lo), min(y, hi)
            alpha = ((left - x) + (right - x)) / (2 * (y - x))
            for key in GAUGES.values():
                out[key] += (right - left) * (a[key] + (b[key] - a[key]) * alpha)
            if lo <= x:
                full = a["gpu"] == 100
                high = a["watts"] >= 0.9 * self.limit
                out["samples"] += 1
                out["full_activity"] += full
                out["at_90pct"] += high
                out["full_and_90pct"] += full and high
                out["limited_samples"] += bool(a["limited"])
                out["power_cap_samples"] += bool(a["cap"])
                if i > 0 and ts[i - 1] >= lo and y < hi:
                    out["interior_samples"] += 1
                    out["interior_full_and_90pct"] += full and high
                if y <= hi and 0.8 * p <= y - x <= 1.5 * p:
                    out["counter_intervals"] += 1
                    watts = (b["mj"] - a["mj"]) * 1e6 / (y - x)
                    out["counter_at_90pct"] += watts >= 0.9 * self.limit


def reconcile(total, parts):
    for key in ("ns", "alignment_ns", *POINTS):
        require(total[key] == sum(c[key] for c in parts), "Phase coverage mismatch")
    for key in ("mj", *GAUGES.values(), *SHIFTS):
        require(
            math.isclose(
                total[key], math.fsum(c[key] for c in parts), rel_tol=1e-9, abs_tol=1e-6
            ),
            "Phase integral mismatch",
        )


def report(c):
    ns = c["ns"]
    aligned = c["alignment_ns"]
    counts = (
        *POINTS,
        "interior_samples",
        "interior_full_and_90pct",
        "counter_intervals",
        "counter_at_90pct",
        "sustained_intervals",
        "sustained_counter_at_90pct",
        "sustained_direct_at_90pct",
        "sustained_both_at_90pct",
    )
    return dict(
        seconds=ns / NS,
        joules=c["mj"] / 1000,
        watts=c["mj"] * 1e6 / ns,
        **{label: c[k] / ns for label, k in GAUGES.items()},
        **{k: c[k] for k in counts},
        sustained_seconds=c["sustained_ns"] / NS,
        alignment_seconds=aligned / NS,
        alignment_w=[c[k] * 1e6 / aligned if aligned else None for k in SHIFTS],
    )


def collective_windows(records, *, per_node=8):
    """Compare one gradient-sync envelope per step on the same host clock.

    Return durations only. The common interval includes local work inside the
    wrapper. It cannot establish the cost of a collective on another stream.
    """
    require(
        type(per_node) is int and per_node in (4, 8) and len(records) == per_node,
        "Incomplete set of local ranks for sync",
    )
    steps = range(clock.FIRST, clock.LAST + 1)
    windows = {step: [] for step in steps}
    for record in records:
        spans = [
            span
            for span in record["spans"]
            if span["label"] == "_sync_and_average_grads"
        ]
        require([s["step"] for s in spans] == list(steps), "Sync coverage mismatch")
        for s in spans:
            windows[s["step"]].append(
                (s["host_ns"], [clock.host_ns(record, t) for t in s["cuda_ms"]])
            )

    def durations(pairs):
        starts, ends = zip(*pairs, strict=True)
        return dict(
            arrival_spread_ms=(max(starts) - min(starts)) / 1e6,
            exit_spread_ms=(max(ends) - min(ends)) / 1e6,
            common_ms=max(0, min(ends) - max(starts)) / 1e6,
            late_to_last_exit_ms=(max(ends) - max(starts)) / 1e6,
            shortest_ms=min(b - a for a, b in pairs) / 1e6,
            mean_ms=sum(b - a for a, b in pairs) / (per_node * 1e6),
        )

    return [
        dict(
            step=step,
            host=durations([x[0] for x in values]),
            stream=durations([x[1] for x in values]),
        )
        for step, values in windows.items()
    ]


def summarize(folder, job, *, per_node=8):
    """Join the 16 private files in observations/candidate-phases offline."""
    require(type(per_node) is int and per_node in (4, 8), "Unsupported placement")
    folder = Path(folder)
    names = {f"{tag}-{r:05d}.json" for tag in ("gpu", "phase") for r in range(8)}
    require(
        not folder.is_symlink()
        and folder.is_dir()
        and {f.name for f in folder.iterdir()} == names
        and all(f.is_file() and not f.is_symlink() for f in folder.iterdir()),
        "Missing or unexpected phase receipts",
    )
    total, phases = Counter(), defaultdict(Counter)
    ranks, devices, limits, records = [], set(), set(), []
    for rank in range(8):
        gpu, record = (
            json.loads((folder / f"{kind}-{rank:05d}.json").read_bytes())
            for kind in ("gpu", "phase")
        )
        require(
            type(gpu) is dict
            and gpu.keys()
            == {"rank", "local", "node", "job", "device", "bounds", "samples"}
            and all(type(gpu[k]) is int for k in ("rank", "local", "node"))
            and gpu["rank"] == rank
            and (gpu["node"], gpu["local"]) == divmod(rank, per_node)
            and gpu["job"] == str(job)
            and re.fullmatch("[0-9]+", gpu["job"])
            and type(gpu["device"]) is str
            and re.fullmatch("[a-f0-9]{64}", gpu["device"])
            and gpu["device"] not in devices,
            "Wrong job, rank or GPU assignment",
        )
        devices.add(gpu["device"])
        telemetry = Telemetry(gpu, record)
        records.append(record)
        limits.add(telemetry.limit)
        require(len(limits) == 1, "Inconsistent enforced power limit")
        union, parts = Counter(), defaultdict(Counter)
        telemetry.integrate(union, 0, telemetry.end)
        require(union["mj"] > 0 and union["samples"] > 0, "Empty energy window")
        for label, lo, hi in segments(record, telemetry.start, telemetry.end):
            telemetry.integrate(parts[label], lo, hi)
            parts[label]["segments"] += 1
        reconcile(union, parts.values())
        total.update(union)
        for label, values in parts.items():
            phases[label].update(values)
        ranks.append(
            dict(
                rank=rank,
                seconds=union["ns"] / NS,
                joules=union["mj"] / 1000,
                watts=union["mj"] * 1e6 / union["ns"],
                samples=union["samples"],
                drift_ms=record["drift_ns"] / 1e6,
                uncertainty_ms=record["uncertainty_ns"] / 1e6,
                median_sample_ms=telemetry.period / 1e6,
                max_sample_ms=telemetry.max_gap / 1e6,
                sampled_peak_used_gib=max(s["used_gib"] for s in gpu["samples"]),
            )
        )
    reconcile(total, phases.values())
    return dict(
        first=clock.FIRST,
        last=clock.LAST,
        rank_updates=len(ranks) * (clock.LAST - clock.FIRST + 1),
        limit_w=limits.pop(),
        nodes=8 // per_node,
        per_node=per_node,
        sync_windows=[
            dict(node=n, **window)
            for n in range(8 // per_node)
            for window in collective_windows(
                records[n * per_node : (n + 1) * per_node], per_node=per_node
            )
        ],
        ranks=ranks,
        total=report(total),
        phases={
            k: dict(segments=v["segments"], **report(v))
            for k, v in sorted(phases.items())
        },
    )


def elapsed(folder, rank, *, prefix):
    """Trainer clock for the 24 timed prefix steps, including pending device work."""
    suffix = ".jsonl.partial" if prefix else ".jsonl"
    path = folder / "metrics" / f"rank-{rank:05d}{suffix}"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    require(
        rows[0]["event"] == "start" and all(r["rank"] == rank for r in rows),
        "Wrong trainer rank",
    )
    updates = [r for r in rows if r["event"] == "update"]
    require(
        [r["step"] for r in updates] == list(range(201, 245 if prefix else 401))
        and all(
            r["finite"] is True and math.isfinite(r["seconds"]) and r["seconds"] > 0
            for r in updates
        ),
        "Incomplete trainer metrics",
    )
    peaks = {}
    for i in (0, 43):
        row = updates[i]
        a, b = row["peak_allocated_bytes"], row["peak_reserved_bytes"]
        require(
            type(a) is int and type(b) is int and 0 < a <= b <= 81 * 2**30,
            "Invalid memory high-water marks",
        )
        peaks[f"allocated_{201 + i}_gib"] = a / 2**30
        peaks[f"reserved_{201 + i}_gib"] = b / 2**30
    return (
        rows[0]["device_assignment"],
        sum(r["seconds"] for r in updates[20:44]),
        peaks,
    )


def extract(root, job):
    """Validate the committed prefix and its paired reference before aggregation."""
    from scripts.openbind.profiling import graph_depth as graph
    from scripts.openbind.profiling import rerun, suite

    require(type(job) is int and job > 0, "Invalid job")
    root = Path(root).resolve()
    plan = graph.read(root / "plan.json")
    rerun.validate_phase_probe(plan)
    graph.sources(root, plan)
    campaign = root / "candidate"
    attempt = Path((campaign / "plan/candidate-phases").read_text().strip())
    run = campaign / "runs" / f"compare-turbo-768-{job}"
    require(
        attempt.parent == campaign
        and not attempt.is_symlink()
        and (attempt / "id").read_text().strip() == str(job)
        and (root / "submission/ids").read_text().split()
        == ["candidate", "candidate-phases", str(job)]
        and (attempt / "partial-verified").is_file()
        and (attempt / "run").read_text().strip() == str(run)
        and graph.read(attempt / "prefix.json")
        == dict(first=201, last=244, ranks=8, matched=352),
        "Missing phase job verification",
    )
    reference = root.parents[1] / rerun.PHASE_PROBE_REFERENCE
    require(
        rerun.sha(reference.parents[1] / "preflight/core") == rerun.PHASE_CORE
        and graph.read(reference / "verified.json")["global_step"] == 400,
        "Wrong reference checkpoint",
    )
    calls = graph.read(reference / "dispatch.json")
    require(calls == graph.read(run / "dispatch.json"), "Dispatch changed")
    suite.check_chunks(plan, "candidate", calls, reference)
    directory = root / "observations/candidate-phases"
    result = summarize(directory, job, per_node=plan["per_node"])
    if "slot_window_sha256" in plan:
        result["slot_memory"] = suite.slot_window_proofs(plan, attempt, run)
    if "kernel_window_sha256" in plan:
        from scripts.openbind.profiling import kernel_window

        require(
            rerun.sha(Path(kernel_window.__file__)) == plan["kernel_window_sha256"],
            "Wrong kernel window",
        )
        kernel_window.reports(attempt)
        result["kernel_rank"] = 0
    if "receiver_sha256" in plan:
        from scripts.openbind.profiling import queue_thread

        require(
            rerun.sha(Path(queue_thread.__file__)) == plan["receiver_sha256"],
            "Wrong IPC observer",
        )
        result["receiver"] = queue_thread.prefix_stats(attempt)
    else:
        require(not any(attempt.glob("rank-*/receiver.json")), "Unexpected IPC records")
    total_calls = 0
    for rank, receipt in enumerate(result["ranks"]):
        file = f"chunk-{rank:05d}.json"
        rows = graph.read(run / file)
        require(rows == graph.read(reference / file)[:44], "Compiled input changed")
        total_calls += sum(row["calls"] for row in rows)
        device, seconds, peaks = elapsed(run, rank, prefix=True)
        _, clean, reference_peaks = elapsed(reference, rank, prefix=False)
        gpu = graph.read(directory / f"gpu-{rank:05d}.json")
        require(
            gpu["device"] == device
            and abs(seconds - (gpu["bounds"][-1][1] - gpu["bounds"][20][1])) < 1e-5,
            "Trainer timestamps or device differ from the observer",
        )
        receipt.update(
            trainer_seconds=seconds,
            reference_seconds=clean,
            peaks=peaks,
            reference_peaks=reference_peaks,
        )
    require(total_calls == 11264, "Incorrect call count")
    result.update(
        job=job,
        reference_job=9310,
        verified_draws=352,
        compiled_calls=total_calls,
        core_sha256=rerun.PHASE_CORE,
    )
    return result


if __name__ == "__main__":
    import sys

    try:
        print(json.dumps(extract(Path.cwd(), int(sys.argv[1])), allow_nan=False))
    except (OSError, RuntimeError, ArithmeticError, ValueError, KeyError) as err:
        # Never echo a path or the contents of a private receipt.
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"Phase verification failed in {name} at line {tb.tb_lineno}")
