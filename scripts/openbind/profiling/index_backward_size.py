"""Estimate height-dependent backward work on already verified eight-GPU runs.

Calibrate on five Nsight windows from one GPU. Predict within-update differences
on disjoint updates, reselect the last rank and show what a joint saving needs.
This offline diagnostic never changes a workload or issues training commands.
"""

import hashlib
import statistics as stats

from scripts.openbind.profiling import index_phase_report as phases
from scripts.openbind.profiling import stack_power_height as height
from scripts.openbind.profiling.hopper_checks import finite, require

ROOT = phases.audit.ROOT
PINS = {
    "step-cost": "db44527607575994a3b4f404f707022fadcafef96c59634307aedef9261fb140",
    "shape-budget": "bafe237520a873b464661745d8691f53845999e57c76e9edd0b3fe14c3110ea5",
}
# All 1,600 heights matched the validated 9310 compiled chunk receipts.
HEIGHTS = "5c4ac8a9bec8ff450ede744e34a15c8a0d6bf23523d750bbd544ee333725cba8"
TRAIN = tuple(range(233, 238))
HOLD = tuple(s for s in phases.STEPS if s not in TRAIN)
GROUP = ("copy_cast", "pointwise", "layer_norm")


def inputs():
    data = phases.audit.budget.card.read(ROOT / height.FILE)
    values = data["heights"]
    require(height.digest(data) == height.PIN and height.digest(values) == HEIGHTS)
    sizes = {step: [row[step - 201] / 1000 for row in values] for step in phases.STEPS}
    rows = []
    for key, pin in PINS.items():
        file = ROOT / f"stack-compile-768-{key}.json"
        require(hashlib.sha256(file.read_bytes()).hexdigest() == pin)
        rows.append(phases.audit.budget.card.read(file))
    return sizes, *rows


def calibrate(sizes, trace, budget):
    """Subtract actual four-kernel times at calibration, before fitting slopes."""
    x = [sizes[s][0] for s in TRAIN]
    require(
        trace["job"] == budget["trace"] == 9359
        and trace["rank"] == budget["rank"] == 0
        and [s["step"] for s in trace["steps"]] == budget["steps"] == list(TRAIN)
        and x == [2.484, 3.053, 5.886, 10.887, 4.244]
    )
    group = [v for v in trace["top"] if v["symbol"] in budget["symbols"]]
    require(len(group) == 4 and all(v["step_calls"] == [16] * 5 for v in group))
    rates, slopes = [], {}
    rows = {k: v["step_ms"].copy() for k, v in trace["families"].items()}
    for i, h in enumerate(x):
        total = sum(v[i] for v in rows.values())
        require(abs(total - trace["steps"][i]["work_ms"]) < 1e-6)
        for v in group:
            rows[v["family"]][i] -= v["step_ms"][i]
        removed = total - sum(v[i] for v in rows.values())
        require(abs(removed - budget["observed_ms"][i]) < 1e-6)
        rates.append(removed / h**2)
    for k, times in rows.items():
        slopes[k] = stats.linear_regression(x, times).slope
    q = stats.median(rates)
    require(abs(q - budget["median_ms_per_million"]) < 1e-9)
    return q, slopes


def errors(sizes, backward, q, slope):
    """Compare centered predictions with the equal-time and quadratic baselines."""
    total, residual, combined = 0.0, 0.0, 0.0
    for step in HOLD:
        x = sizes[step]
        elapsed = [n / 1e6 for n in backward[step - 221]]
        require(len(elapsed) == len(x) == 8)
        mean, first, second = (
            stats.fmean(elapsed),
            stats.fmean(x),
            stats.fmean(h**2 for h in x),
        )
        for h, ms in zip(x, elapsed, strict=True):
            delta = ms - mean
            left = delta - q * (h**2 - second)
            total += delta**2
            residual += left**2
            combined += (left - slope * (h - first)) ** 2
    require(total > 0 and residual > 0)
    return 1 - residual / total, 1 - combined / total, 1 - combined / residual


def advance(offsets, sizes, quadratic, linear):
    """Save the specified quadratic cost and linear excess over the shortest draw."""
    require(
        len(offsets) == len(sizes) == 8
        and max(offsets) == 0
        and all(type(x) is int for x in offsets)
        and all(finite(h) and h > 0 for h in sizes)
        and all(finite(x) and x >= 0 for x in (quadratic, linear))
    )
    low = min(sizes)
    return min(
        quadratic * h**2 + linear * (h - low) - dt / 1e6
        for dt, h in zip(offsets, sizes, strict=True)
    )


def report():
    sizes, trace, budget = inputs()
    q, slopes = calibrate(sizes, trace, budget)
    slope = sum(slopes.values())
    trio = sum(slopes[k] for k in GROUP)
    target = (
        phases.side("index-adds-768-pair")["fused"]["seconds_per_update"] * 1000 / 101
    )
    evidence, estimates, fraction = [], [], None
    for job in phases.audit.JOBS:
        data, offsets = phases.read(job)
        parts = errors(sizes, data["intervals_ns"]["backward"], q, slope)
        evidence.append(f"| {job} | " + " | ".join(f"{x:.1%}" for x in parts) + " |")

        def estimate(a, b, steps=phases.STEPS, *, entries=offsets):
            return stats.fmean(advance(entries[s - 221], sizes[s], a, b) for s in steps)

        estimates.append(
            f"| [{job}](index-phase-windows-{job}.json) | {estimate(q / 2, 0):.1f} "
            f"| {estimate(0, trio / 2):.1f} | {estimate(q / 2, trio / 2):.1f} "
            f"| {estimate(q / 2, trio / 2, phases.OMIT):.1f} |"
        )
        if job == 10007:
            fraction = phases.required(
                lambda f, fn=estimate: fn(q / 2, f * trio), target
            )
    require(fraction is not None)
    above = sum(max(v) > sizes[236][0] for v in sizes.values())
    below = sum(min(v) < sizes[233][0] for v in sizes.values())
    return f"""# Which backward work grows with the number of atoms?

[Job 9359](stack-compile-768-step-cost.json), rank zero, updates 233–237.
In thousands of [compiled loss rows](stack-power-768-height.json), the median
cost of [four repeated reductions](stack-compile-768-shape-budget.json)
was {q:.3f} ms per squared unit. After subtracting their actual kernel times,
remaining GPU work rose {slope:.2f} ms per additional thousand rows.
Copies and casts account for {slopes["copy_cast"]:.2f} ms of that slope,
pointwise kernels {slopes["pointwise"]:.2f} ms and layer normalization
{slopes["layer_norm"]:.2f} ms. Together that is {trio / slope:.1%}.
The families describe launch symbols. They do not identify source tensors.

## Do these rates explain differences between ranks?

These checks use the other 18 complete intervals, 222–232 and 238–244.
The three jobs repeat the same draws. Subtract the eight-rank mean at
each update from both observed backward time and predicted cost. The first
two columns give squared error reduction versus predicting equal times.
The last compares the combined prediction with the quadratic one alone.

| Job | Four reductions | Plus remaining slope | Residual error removed |
|---|---:|---:|---:|
{chr(10).join(evidence)}

## Estimated milliseconds to the last sync arrival

For each interval 222–244, move each rank earlier by its own estimated
saving, then find the last arrival again. The three families receive credit
only for work above the shortest draw in the update. The combined column
applies both reductions before choosing the last rank. The final column
omits the [unusual synchronization at 240 and its successor](index-sync-carryover.md).

| Job | Halve four reductions | Halve three families’ excess | Both | Omit 240–241 |
|---|---:|---:|---:|---:|
{chr(10).join(estimates)}

A 1% throughput gain on [9981](index-adds-768-pair.json) needs {target:.2f} ms.
If the four reductions become twice as fast, the model still needs
{fraction:.1%} of the three families’ excess in 10007 before any new overhead.
Next check for repeated copy, pointwise and normalization
sequences with the same changing shape in the archived trace.

These estimates use five calibration points. Of 23 intervals, {above} include
heights above the fitted range and {below} include heights below it.
Correlation can reflect other input properties or concurrent work. Removing
a fraction of a fitted slope may be infeasible. Time saved at sync entry
also depends on what happens after the barrier."""


if __name__ == "__main__":
    print(report())
