"""Join pre-sync time, backward, and energy on the original 768 phase clocks.

For 9333 and 9349 use --emit in place of phase_shape --emit, followed by
--validate JOB for each local export. Without arguments print the report.
"""

import json
import math
import sys
from statistics import fmean, median

from scripts.openbind.profiling import phase_shape as shape
from scripts.openbind.profiling import stack_power_height as height
from scripts.openbind.profiling import stack_shape_budget as budget
from scripts.openbind.profiling.hopper_checks import require, unique

JOBS = (9333, 9349)
PINS = {
    9333: "a4afb47546a1743fb86bc85d2ba6e59dcd85b96bc520aea897531ef299dcf41b",
    9349: "476ffbfde07ee25f0afcb6bcd042899cc9fd98cc85face730a4655ca3cae7f52",
}
SYNC = "_sync_and_average_grads"
WRITE = (
    "    print(json.dumps(dict(proof=proof, arrivals=view, "
    "windows=windows),allow_nan=False))"
)
EXTRA = """
    require(job in (9333, 9349), "Unexpected placement")
    clocks = []
    for rank in range(8):
        gpu, record = (json.loads((folder / f"{k}-{rank:05d}.json").read_bytes())
                       for k in ("gpu", "phase"))
        meters = Telemetry(gpu, record)
        parts = segments(record, meters.start, meters.end)
        spans = [(lo, hi) for name, lo, hi in parts if name == SYNC]
        require(len(spans) == 24, "Wrong synchronization count")
        def read_interval(lo, hi):
            c = Counter()
            if lo < hi:
                meters.integrate(c, lo, hi)
            return [hi-lo, c["mj"], c["gpu"]]
        rows, begin = [], 0
        for step, (lo, hi) in enumerate(spans, 221):
            prev, entry, _ = times[rank][step]
            require((prev, entry)==(meters.start+begin, meters.start+lo),
                    "Synchronization clock mismatch")
            rows.append([read_interval(begin, lo), read_interval(lo, hi)])
            begin = hi
        clocks.append(dict(steps=rows, tail=read_interval(begin, meters.end)))
    print(json.dumps(dict(proof=proof, arrivals=view, windows=windows, clocks=clocks),
                     allow_nan=False))
"""


def emit():
    source = shape.emit()
    require(source.count(WRITE) == 1)
    return source.replace(WRITE, EXTRA)


def safe_read(path):
    require(path.is_file() and not path.is_symlink())
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def _close(a, b):
    require(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6))


def _check(rows, summary):
    duration, energy, busy = map(math.fsum, zip(*rows, strict=True))
    _close(duration / 1e9, summary["seconds"])
    _close(energy / 1000, summary["joules"])
    if "activity_pct" in summary:
        _close(busy / duration, summary["activity_pct"])


def validate(data, job, root=shape.prior.ROOT):
    require(job in JOBS and set(data) == {"proof", "arrivals", "windows", "clocks"})
    require(shape.prior.numeric(data["clocks"]))
    proof = data["proof"]
    windows = shape.check_data(
        job, {k: v for k, v in data.items() if k != "clocks"}, root
    )
    ranks = data["clocks"]
    require(len(ranks) == proof["per_node"] == 8)
    totals, syncs = [], []
    receipt = safe_read(root / height.FILE)
    require(height.digest(receipt) == height.PIN)
    heights = receipt["heights"]
    for rank, item in enumerate(ranks):
        require(set(item) == {"steps", "tail"} and len(item["steps"]) == 24)
        rows = [item["tail"]]
        for i, (before, sync) in enumerate(item["steps"]):
            row = windows[i][2][rank]
            require(
                row[0] == heights[rank][20 + i]
                and 0 < before[0] <= row[1]
                and sync[0] > 0
            )
            rows.extend([before, sync])
            syncs.append(sync)
        for ns, mj, gpu in rows:
            require(
                type(ns) is int and ns >= 0 and mj >= 0 and 0 <= gpu <= 100.000001 * ns
            )
        _check(rows, proof["ranks"][rank])
        totals.extend(rows)
    _check(totals, proof["total"])
    _check(syncs, proof["phases"][SYNC])
    for i, (_, _, rows) in enumerate(windows):
        arrivals = [r[1] for r in rows]
        exits = [
            r[1] + rank["steps"][i][1][0] for r, rank in zip(rows, ranks, strict=True)
        ]
        summary = proof["sync_windows"][i]["stream"]
        _close((max(exits) - min(exits)) / 1e6, summary["exit_spread_ms"])
        _close(max(0, min(exits) - max(arrivals)) / 1e6, summary["common_ms"])
        if i:
            prior = [
                r[1] + rank["steps"][i - 1][1][0]
                for r, rank in zip(windows[i - 1][2], ranks, strict=True)
            ]
            for r, rank, t in zip(rows, ranks, prior, strict=True):
                require(r[1] - rank["steps"][i][0][0] == t - min(prior))
    require(height.digest(data) == PINS[job])
    return data


def slopes(data):
    """Use identical weights in each regression so the watt components sum."""
    clocks = data["clocks"]
    rows = [w[2] for w in data["windows"]]

    def matrix(fn):
        return [[fn(r, i) for i in range(24)] for r in range(8)]

    def meter(r, i):
        return clocks[r]["steps"][i]

    def energy(r, i):
        (t, a, _), (u, b, _) = meter(r, i)
        return 1e6 * (a + b) / (t + u)

    def no_sync(r, i):
        (t, a, _), _ = meter(r, i)
        return 1e6 * a / t

    def activity(r, i):
        (t, _, a), (u, _, b) = meter(r, i)
        return (a + b) / (t + u)

    x = matrix(lambda r, i: rows[i][r][0])
    columns = {
        "arrival": lambda r, i: rows[i][r][1] / 1e6,
        "backward": lambda r, i: rows[i][r][2 + shape.COLUMNS.index("backward")] / 1e6,
        "sync": lambda r, i: meter(r, i)[1][0] / 1e6,
        "counter": energy,
        "before": no_sync,
        "mix": lambda r, i: energy(r, i) - no_sync(r, i),
        "activity": activity,
    }
    result = {key: height.fit(x, matrix(fn))[1] for key, fn in columns.items()}
    _close(result["counter"], result["before"] + result["mix"])
    return result


def coefficient(root):
    """Reprice the four symbols from rank zero on the five profiled updates."""
    saved = safe_read(root / "stack-compile-768-shape-budget.json")
    trace = safe_read(root / "stack-compile-768-kernels.json")
    costs = safe_read(root / "stack-compile-768-step-cost.json")
    require(budget.cost.fingerprint(trace) == budget.cost.PIN)
    budget.cost.validate(costs, trace)
    sample = safe_read(root / height.FILE)["heights"][0][32:37]
    require(sample == [2484, 3053, 5886, 10887, 4244])
    symbols = [r for r in costs["top"] if r["step_calls"] == [16] * 5]
    require([r["symbol"] for r in symbols] == saved["symbols"] == list(budget.IDS))
    work = [sum(r["step_ms"][i] for r in symbols) for i in range(5)]
    require(work == saved["observed_ms"])
    value = median(t / (n / 1000) ** 2 for t, n in zip(work, sample, strict=True))
    _close(value, saved["median_ms_per_million"])
    return value


def sensitivity(windows, cost, fraction):
    """Reselect the latest entry after a hypothetical cut on every rank."""
    require(0 <= fraction <= 1 and cost > 0)
    savings, switches = [], 0
    for _, _, rows in windows:
        old = [row[1] / 1e6 for row in rows]
        new = [
            t - fraction * cost * (row[0] / 1000) ** 2
            for row, t in zip(rows, old, strict=True)
        ]
        require(min(new) >= 0)
        switches += int(new.index(max(new)) != old.index(max(old)))
        savings.append(max(old) - max(new))
    return fmean(savings), switches


def report(root=shape.prior.ROOT):
    lines = [
        "# How gradient synchronization affects H100 power readings",
        "",
        "On the delivery run, the fitted increase was **8.20 W per 1,000 "
        "additional rows**. Excluding synchronization left **3.87 W**. "
        "The difference accounts for 53% of the slope. During synchronization "
        "the activity gauge averaged 89% while counter power averaged 150 W.",
        "",
        "Slopes per 1,000 additional compiled input rows. Each run covers 24 "
        "updates × eight GPUs. The fit subtracts board and update effects. "
        "A later sync entry leaves less time waiting for other ranks.",
        "",
        "| Job | Arrival ms | Backward ms | Sync ms | Whole W | "
        "Before sync W | Sync contribution W | Active points |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    projected = []
    scale = coefficient(root)
    for job in JOBS:
        data = validate(safe_read(root / f"stack-power-768-sync-{job}.json"), job, root)
        fit = slopes(data)
        for share in (0.50, 0.75):
            ms, switches = sensitivity(data["windows"], scale, share)
            projected.append(f"| {job} | {share:.0%} | {ms:.1f} | {switches}/24 |")
        lines.append(
            f"| {job} | " + " | ".join(f"{n:+.2f}" for n in fit.values()) + " |"
        )
    return "\n".join(
        lines
        + [
            "",
            "Each interval runs from the previous gradient sync exit to the current "
            "exit. The first begins at the clock anchor. Before-sync power excludes "
            "the final synchronization. Its difference from whole-interval power "
            "captures both the duration and intensity of sync, including local work. "
            "Counter boundaries are interpolated at about 105 ms resolution. "
            "The final optimizer tail is reconciled separately.",
            "",
            "9333 uses synchronous input. 9349 uses background delivery. Both "
            "traces include instrumentation. These associations cannot predict the "
            "gain from eliminating waiting. Recheck any speed claim on clean runs.",
            "",
            "## Projected savings after accounting for the slowest rank",
            "",
            f"The [four height-sensitive kernels](stack-compile-768-shape-budget.json) "
            f"cost a median {scale:.3f} ms per million squared-height units across "
            "five profiled steps on one GPU. Scale the estimate by each rank’s "
            "observed height squared, subtract a fraction of that cost from its "
            "entry time and find the latest rank again. This assumes full exposure, "
            "unchanged overlaps and no extra dispatch or indexing cost. Some inputs "
            "extend beyond the fit range. Treat the estimates as hypotheses.",
            "",
            "| Job | Kernel cost cut | Projected ms saved/update | Rank changed |",
            "|---|---:|---:|---:|",
            *projected,
            "",
            "[Synchronous trace](stack-power-768-sync-9333.json) · "
            "[Delivery trace](stack-power-768-sync-9349.json) · "
            "[Seven clean runs](stack-power-768-height.md)",
        ]
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--emit"]:
        print(emit())
    elif len(sys.argv) == 3 and sys.argv[1] == "--validate":
        data = validate(
            json.load(sys.stdin, object_pairs_hook=unique), int(sys.argv[2])
        )
        print(json.dumps(data, allow_nan=False, separators=(",", ":")))
    elif len(sys.argv) == 1:
        print(report())
    else:
        sys.exit("Expected --emit, --validate JOB or no option")
