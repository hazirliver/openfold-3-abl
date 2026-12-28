"""Print H100 activity and power diagnostics from collected OF3 suites."""

# Markdown paragraphs and table rows use one line each.
# ruff: noqa: E501
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import fmean, median, quantiles

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.openbind.profiling import observations, suite, verify_observations
from scripts.openbind.summarize import require

BASE = (
    Path(__file__).resolve().parents[3]
    / "docs/research/profiling/observability-20261225"
)


def timed_samples(record):
    bounds = dict(record["bounds"])
    return [r for r in record["samples"] if bounds[220] <= r["t"] < bounds[400]]


def distribution(samples):
    """Power at full reported GPU activity, pooled over the rank samples."""
    watts = [s["watts"] for s in samples]
    full = [s["watts"] for s in samples if s["gpu"] == 100]
    require(len(watts) >= 2, "Need at least two timed samples")
    result = {
        "samples": len(watts),
        "p95": quantiles(watts, n=20, method="inclusive")[-1],
        "peak": max(watts),
        "full": len(full),
        "low": sum(w < 200 for w in full),
        "high": sum(w >= 500 for w in full),
    }
    if any("limit_w" in s for s in samples):
        require(
            all(
                type(s.get("limit_w")) in (float, int)
                and math.isfinite(s["limit_w"])
                and s["limit_w"] > 0
                for s in samples
            ),
            "Incomplete or invalid power limits",
        )
        ratios = [s["watts"] / s["limit_w"] for s in samples]
        result["power"] = dict(
            min_limit=min(s["limit_w"] for s in samples),
            max_limit=max(s["limit_w"] for s in samples),
            mean_fraction=fmean(ratios),
            p95_fraction=quantiles(ratios, n=20, method="inclusive")[-1],
            near_limit=sum(v >= 0.9 for v in ratios),
            full_near_limit=sum(
                v >= 0.9 and s["gpu"] == 100
                for s, v in zip(samples, ratios, strict=True)
            ),
        )
    return result


def counter_windows(records, per):
    """Compare full-activity samples with power averaged over longer windows."""
    intervals, updates, spacing, hit_rates, means = [], [], [], [], []
    for rank, record in enumerate(records):
        require(record["rank"] == rank, "Out-of-order power records")
        samples = timed_samples(record)
        # Old archives lack enforced limits. Do not infer a nominal board cap.
        limits = {s.get("limit_w") for s in samples}
        if len(limits) != 1 or None in limits:
            return None
        limit = limits.pop()
        require(
            type(limit) in (float, int)
            and math.isfinite(limit)
            and limit > 0
            and len(samples) >= 2,
            "Invalid power window",
        )
        phases, steps = observations.device(record, per)
        timed = phases[1]
        means.append(timed["joules"] / timed["seconds"])
        updates.extend(row["joules"] / row["seconds"] / limit for row in steps[20:])
        hit_rates.append(
            fmean(s["gpu"] == 100 and s["watts"] >= 0.9 * limit for s in samples)
        )
        for a, b in zip(samples, samples[1:], strict=False):
            dt = b["t"] - a["t"]
            require(dt > 0 and b["mj"] >= a["mj"], "Inconsistent energy counter")
            spacing.append(dt)
            intervals.append((b["mj"] - a["mj"]) / (1000 * dt * limit))
    require(
        len(updates) == 180 * len(records) > 0
        and all(math.isfinite(v) and v >= 0 for v in intervals + updates),
        "Missing or invalid power windows",
    )
    return dict(
        mean_w=fmean(means),
        median_spacing=median(spacing),
        min_hit=min(hit_rates),
        max_hit=max(hit_rates),
        intervals=len(intervals),
        intervals_near=sum(v >= 0.9 for v in intervals),
        updates=len(updates),
        updates_near=sum(v >= 0.9 for v in updates),
        max_update=max(updates),
    )


def share(n, total):
    return f"{n / total:.1%}" if total else "—"


def trace_row(trace, rank):
    # Busy time is the union across streams. Keep NCCL concurrent with other work.
    r = observations.trace_summary(trace, rank)
    require(
        all(
            0
            <= w["host"].get("wait", {}).get("without_recorded_gpu_ms", 0)
            <= w["no_recorded_activity_ms"] + 1e-4
            for w in trace["windows"].values()
        ),
        "Input gap exceeds recorded idle time",
    )
    busy_other = r["busy"] - 100 * r["solo"] / r["wall"]
    return (
        f"{rank} | {r['wall']:.0f} | {r['idle']:.0f} | {r['wait']:.0f} | "
        f"{r['solo']:.0f} | {r['busy']:.1f}% | {busy_other:.1f}%"
    )


def read_suite(root):
    report = json.loads((root / "comparison.json").read_text())
    plan = report["plan"]
    require(
        plan == json.loads((root / "plan.json").read_text())
        and plan.get("observe")
        and observations.fingerprints(root) == report.get("observation_sha256"),
        "Missing telemetry, mismatched plan or changed observation files",
    )
    verify_observations.verify(root)
    per = plan["per_node"]
    layout = f"{plan['nodes']}×{per} · {plan['crop']}"
    labels = dict(suite.LABELS, candidate=suite.candidate_label(plan))
    raw = root / "observations"
    power = []
    profiles = []
    for arm in plan["arms"]:
        for index in range(1, plan["pairs"] + 1):
            key = f"{arm}-{index}"
            samples = []
            gauges = []
            for rank in range(per * plan["nodes"]):
                record = json.loads((raw / key / f"gpu-{rank:05d}.json").read_text())
                require(record["rank"] == rank, "Wrong telemetry rank")
                (_, timed), _ = observations.device(record, per)
                gauges.append(timed)
                samples.extend(timed_samples(record))
            d = distribution(samples)
            gpu = fmean(g["gpu"] for g in gauges)
            watts = fmean(g["watts"] for g in gauges)
            power.append(
                f"| {layout} | {labels[arm]} · {index} | {gpu:.1f}% | {watts:.1f} | "
                f"{d['p95']:.1f} | {d['peak']:.1f} | {d['full']:,} / {d['samples']:,} | "
                f"{share(d['low'], d['full'])} | {share(d['high'], d['full'])} |"
            )
    for _, key, _ in plan.get("profiles", []):
        label = labels[key.split("-")[0]]
        payload = json.loads((raw / f"{key}.json").read_text())
        for node, trace in enumerate(payload["traces"]):
            profiles.append(f"| {layout} | {label} | {trace_row(trace, node * per)} |")
    return power, profiles


def render(roots):
    power = []
    traces = []
    for root in roots:
        rows, profiles = read_suite(root)
        power.extend(rows)
        traces.extend(profiles)
    power_rows = "\n".join(power)
    text = f"""# H100 training activity and board power

## Clean updates 221–400

Each row covers all GPUs in one run. GPU activity and mean watts use time-weighted averages per rank, then equal weight per rank. The 95th percentile and peak use pooled readings sampled about every two seconds. Brief peaks can fall between readings.

| Nodes × GPUs · crop | Arm · round | GPU active | Mean W | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{power_rows}

The last two columns divide by the number of samples reporting exactly 100% GPU activity. The power bands describe the readings and carry no pass threshold. GPU activity indicates kernel execution. The readings alone cannot distinguish math from collective waits or reveal Tensor Core throughput. Power and activity sensors can use different averaging windows.
"""
    if traces:
        trace_rows = "\n".join(traces)
        text += f"""
## Separate Nsight replays

Each row covers five EMA-to-EMA intervals at updates 233–237 on one GPU per node in the first round. Times are mean milliseconds per update. The percentages divide total recorded time in each category by total wall time.

| Nodes × GPUs · crop | Arm | Rank | Wall ms | Idle ms | Input during idle ms | NCCL alone ms | Busy | Busy excluding NCCL alone |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{trace_rows}

Busy time counts overlapping device intervals once. The last column removes only intervals where NCCL was the sole recorded activity. It retains copies, fills, recomputation and work concurrent with NCCL. Idle means the trace recorded no GPU activity. Input during idle is a subset of that interval.

These replays have instrumentation overhead and sample only the listed ranks. Use all-rank arrival times to distinguish peer waits from transport costs. Compare throughput in the clean matched runs, never by subtracting these intervals from training time.
"""
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suites", nargs="*", type=Path, help="Collected suite directories"
    )
    roots = parser.parse_args().suites
    text = render(roots or [BASE / "1x8", BASE / "2x8"])
    if not roots:
        text += """
## Reproduce the baseline

The [one-node suite](observability-20261225/1x8/comparison.md) and [two-node screen](observability-20261225/2x8/comparison.md) used global batches of eight and sixteen respectively. Only native and compiled training have paired traces here. The next hardware comparison should profile the cuEq and TurboPairFormer paths on matched inputs.

Run `python3 -B scripts/openbind/profiling/hopper_report.py` from the repository root. Pass collected suite directories as arguments to inspect other runs. The generator verifies the saved observation hashes and checks the step and trace accounting offline.
"""
    print(text, end="")
