"""Independently check the headline numbers from the portable exports."""

# Markdown prose and tables use one source line per paragraph or row.
# ruff: noqa: E501
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/h100-20261223"
EXPORTS = ROOT / "exports"
REPORT = ROOT / "independent.md"
CLEAN_IDS = {g + n for g in "ABCDEF" for n in ("123" if g < "D" else "12")}
TRACE_CASES = {
    "S01": ["N01", "N03", "N04"],
    "S02": ["N07"],
    "S03": ["N08"],
    "S04": ["N06"],
    "S05": ["N02", "N05"],
    "S06": ["N01", "N03", "N04"],
    "S07": ["N01", "N03", "N04"],
}


def read(name):
    return json.loads((EXPORTS / f"{name}.json").read_text())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def close(x, y, name, tol=1e-6):
    require(math.isclose(x, y, rel_tol=0, abs_tol=tol), f"{name}: {x} versus {y}")


def micros(v):
    raw = Decimal(str(v)) * 1_000_000
    require(raw.is_finite() and raw == int(raw), "Bad timestamp precision")
    return int(raw)


def series(row, count, name):
    stamps = [micros(x) for x in row["cumulative"]]
    require(len(stamps) == len(row["valid"]) == len(row["recycles"]) == count, name)
    before = 0
    bins = Counter()
    for end, recycle, tokens in zip(stamps, row["recycles"], row["valid"], strict=True):
        require(end > before and 0 < tokens <= row["crop"] * 8, f"Bad interval {name}")
        bins[recycle] += end - before
        before = end
    seconds = before / 1e6
    close(seconds, row["windows"][f"221-{220 + count}"], name, 5.1e-7)
    return seconds, bins


def clean():
    ids = {p.stem for p in (EXPORTS / "panel").glob("[A-F][123].json")}
    require(ids == CLEAN_IDS, f"Clean panel mismatch {sorted(ids ^ CLEAN_IDS)}")
    samples = {}
    placement = defaultdict(dict)
    tokens = {}
    cycles = read("panel/A1")["recycles"]
    require(
        Counter(cycles) == {0: 49, 1: 48, 2: 43, 3: 40}, "Unexpected recycle schedule"
    )
    for run in sorted(ids):
        x = read("panel/" + run)
        group = run[0]
        require(
            x["mode"] == "off"
            and x["stop"] == 400
            and x["recycles"] == cycles
            and x["power_w"] == [700.0],
            f"Control settings {run}",
        )
        if run[1] != "1":
            require(
                x["placement_reference"] == group + "1", f"Placement reference {run}"
            )
        width = x["crop"]
        require(
            (group < "D" and width == 384) or (group >= "D" and x["backend"] == "cueq"),
            run,
        )
        require(
            tokens.setdefault(width, x["valid"]) == x["valid"], f"Valid tokens {run}"
        )
        key = x["backend"] if width == 384 else str(width)
        require(key not in placement[group], f"Duplicate arm {key} for {group}")
        placement[group][key] = run
        seconds, bins = series(x, 180, run)
        close(seconds, x["timed_seconds"], run, 5.1e-7)
        close(seconds / 180, x["seconds_per_update"], run)
        close(1440 / seconds, x["crops_per_second"], run)
        close(sum(x["valid"]) / seconds, x["tokens_per_second"], run)
        samples[run] = (seconds, bins)
    return placement, samples


def pairs(placement, samples):
    lines = []
    expected = {}
    pooled = {}
    for label, ref, groups in (
        ("native", "cueq", "ABC"),
        ("triton", "cueq", "ABC"),
        ("768", "640", "DEF"),
    ):
        observed = []
        differences = []
        strata = []
        for g in groups:
            arm = placement[g]
            first, second = arm[ref], arm[label]
            baseline, bin_a = samples[first]
            other, bin_b = samples[second]
            # Reconcile using the ratio of crops/s, preserving the reported ordering.
            ratio = (1440 / baseline) / (1440 / other)
            parts = [(bin_b[n] - bin_a[n]) / 1e6 for n in range(4)]
            delta = sum(parts)
            close(other - baseline, delta, f"Strata {g} {label}")
            name = f"{g}-{label}"
            expected[name] = (first, second, ratio, delta, parts)
            observed.append(ratio)
            differences.append(delta)
            strata.append(parts)
        ms = 1000 * mean(differences) / 180
        by = [mean(row) for row in zip(*strata, strict=True)]
        close(sum(by), mean(differences), label)
        pooled[label] = dict(
            median=(median(observed) - 1) * 100,
            low=(min(observed) - 1) * 100,
            high=(max(observed) - 1) * 100,
            ms=1000 * median(differences) / 180,
            seconds=mean(differences),
            high_recycles=sum(by[2:]),
        )
        lines.append(
            f"| {label} | "
            + " / ".join(f"{x:.5f}" for x in observed)
            + f" | {median(observed) - 1:+.2%} | {ms:+.1f} | {pooled[label]['ms']:+.1f} |"
        )
    return expected, pooled, lines


def check_comparisons(expected, pooled):
    saved = read("comparisons")
    require(saved["pairs"].keys() == expected.keys(), "Unmatched pairs")
    for label, (ref, other, ratio, delta, parts) in expected.items():
        row = saved["pairs"][label]
        require((ref, other) == (row["reference"], row["comparison"]), label)
        close(row["seconds"], delta, label, 1.1e-6)
        close(row["ms"], delta / 0.18, label, 7e-6)
        close(row["ratio"], ratio, label, 2e-9)
        for x, y in zip(row["by_recycle"], parts, strict=True):
            close(x, y, label)
    for name, stats in pooled.items():
        for key, value in stats.items():
            close(saved["stats"][name][key], value, f"{name} {key}", 7e-6)


def clean_text(expected, pooled, lines):
    strata = []
    for name in pooled:
        group = [x for tag, x in expected.items() if tag.endswith("-" + name)]
        rows = [mean(col) for col in zip(*(x[-1] for x in group), strict=True)]
        strata.append(
            f"| {name} | "
            + " | ".join(
                f"{x:+.3f}" for x in (*rows, sum(rows[:2]), sum(rows[2:]), sum(rows))
            )
            + " |"
        )
    runs = " · ".join(f"[{k}](exports/panel/{k}.json)" for k in sorted(CLEAN_IDS))
    return f"""# Independent check of the fresh measurements

## Clean controls

I recalculated all nine contrasts from 15 clean exports linked below. Each run resumed at 200 and contributed 180 timed updates from 221 through 400, eight crops per update. The final cumulative timestamp agrees with the synchronized elapsed time to within 0.51 µs. I checked the 700 W setting, per-run throughput, valid tokens within each crop width, recycle sequence and exported placement references. The portable data record the placement checks without exposing device identifiers.

For groups A, B and C the ratio is native or Triton time divided by cuEq time at 384. It equals cuEq throughput divided by the other backend’s throughput. For D, E and F it is 768 time divided by 640 time, a **time penalty** for 768 when above one. Positive differences mean extra time in the named arm compared with cuEq 384 or cuEq 640, respectively.

| Arm | Three paired ratios in group order | Median change | Mean ms/update | Median ms/update |
|---|---|---:|---:|---:|
{chr(10).join(lines)}

Only three paired restarts inform each row. The observed extremes describe run variation. With three pairs, resampling the median has both endpoints of the observed range in the central 95% interval. These samples do not support a precise confidence bound.

### Time by recycle count

I converted each cumulative timestamp to integer microseconds, differenced consecutive boundaries and first summed within each arm and recycle count. I then subtracted paired arm totals and averaged over the three pairs. The entries are seconds per 180-update run. Parentheses give update counts. Intermediate boundaries are host observations and can include asynchronous work from adjacent updates.

| Arm | 0 (49) | 1 (48) | 2 (43) | 3 (40) | 0–1 (97) | 2–3 (83) | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(strata)}

{runs}

All paired ratios, elapsed differences, recycle totals and summary statistics reconcile with the [comparison export](exports/comparisons.json) to within the precision of the cumulative series."""


def ready():
    rows = []
    times = []
    paid = []
    control = read("panel/A1")
    for tag, mode in [("R01", "paired"), ("R02", "prefill")]:
        d = read("panel/" + tag)
        require(
            d["stop"] == 244
            and d["mode"] == mode
            and d["crop"] == 384
            and d["backend"] == "cueq",
            tag,
        )
        for field in ("valid", "recycles"):
            require(d[field] == control[field][:24], tag + " " + field)
        if mode == "prefill":
            require(d["matched"], "Unmatched ready batch pair")
        sec, _ = series(d, 24, tag)
        prime = d["prime_ms"] / 1000
        times.append(sec)
        paid.append(sec + prime)
        t = read(f"panel/{tag}-timeline")["236"]
        ranks = {r["rank"]: r for r in t["ranks"]}
        require(len(t["ranks"]) == 8 and set(ranks) == set(range(8)), tag)
        start, end = ranks[0]["wait"]
        arrivals = [r["reduce"][0][0] for r in ranks.values()]
        spread = max(arrivals) - min(arrivals)
        close(spread, t["skew"], tag, 0.002)
        rows.append(
            f"| [{tag}](exports/panel/{tag}.json) | {prime:.3f} | {sec:.3f} | {sec + prime:.3f} | {end - start:,.3f} | {spread:,.2f} |"
        )
    diff = times[0] - times[1]
    return f"""## Ready batches

[Regular delivery](exports/panel/R01-timeline.json) and [prefill](exports/panel/R02-timeline.json) used the same sequence of valid token counts and recycles as the first 24 timed updates in A1. The preparation column includes the opening barrier. Rank 0 wait and first reduction arrival spread refer to update 236.

| Run | Preparation s | 221–244 s | Sum s | Wait ms | Spread ms |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Prefill took **{diff:.2f} s less inside the window** ({diff / 24 * 1000:,.0f} ms/update) and **{paid[1] - paid[0]:.2f} s more including preparation**. This one diagnostic pair changes loader overlap. It cannot establish a production speedup or bitwise input equality."""


def replay_counters():
    with (EXPORTS / "counters.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    index = {(r["case"], r["operation"], int(r["ordinal"])): r for r in csv_rows}
    require(len(index) == len(csv_rows), "Duplicate counter rows")
    lookup = defaultdict(set)
    missed = []
    headline = []
    for i in range(1, 9):
        case = f"N{i:02d}"
        for op, record in read(f"details/{case}").items():
            entries = record["entries"]
            for e in entries:
                ordinal = e["ordinal"]
                r = index.pop((case, op, ordinal))
                dims = tuple(e["geometry"])
                require(
                    len(dims) == 6
                    and min(dims) > 0
                    and tuple(map(int, r["geometry"].split("x"))) == dims,
                    case,
                )
                lookup[case].add((e["id"], *dims))
                require(
                    r["direction"] == e["phase"] and r["live_shape"] == str(e["live"]),
                    case,
                )
                close(float(r["ordinary_us"]), e["us"], case)
                for key, metric in [
                    ("HBM_pct", "dram__throughput.avg.pct_of_peak_sustained_elapsed"),
                    ("HBM_bytes", "dram__bytes.sum"),
                    ("SM_pct", "sm__throughput.avg.pct_of_peak_sustained_elapsed"),
                ]:
                    close(float(r[key]), e["metrics"][metric], case)
                if not e["live"]:
                    missed.append(f"{case} {op} {e['phase']} #{ordinal}")
            if (case, op) in [
                ("N02", "attention"),
                ("N02", "multiply"),
                ("N07", "attention"),
            ]:
                phase = "forward" if op == "multiply" else "backward"
                peak = max(
                    (x for x in entries if x["phase"] == phase), key=lambda x: x["us"]
                )
                require(peak["live"], "No live match for selected kernel")
                dram = peak["metrics"][
                    "dram__throughput.avg.pct_of_peak_sustained_elapsed"
                ]
                headline.append(
                    f"| [{case}](exports/details/{case}.json) | {op} {phase} | {peak['ordinal']} | {peak['us']:,.3f} | {dram:.2f}% |"
                )
    require(not index, "Orphan counter rows")
    return lookup, len(csv_rows), missed, headline


def gpu():
    lookup, count, missed, headline = replay_counters()
    util = read("utilization")
    table = []
    for tag, cases in TRACE_CASES.items():
        system = read(tag)
        first, last = system["requested_steps"]
        windows = system["windows"]
        require(set(windows) == {str(i) for i in range(first, last + 1)}, tag)
        wall = busy = nccl = 0
        for i in range(first, last + 1):
            w = windows[str(i)]
            close(w["offset_ms"], wall, tag)
            wall += w["wall_ms"]
            busy += w["wall_ms"] - w["no_recorded_activity_ms"]
            nccl += w["nccl_without_other_activity_ms"]
            close(w["gpu_busy_ms"], w["gpu_work_ms"] - w["overlap_excess_ms"], tag)
            close(w["gpu_busy_ms"], w["wall_ms"] - w["no_recorded_activity_ms"], tag)
        allowed = set().union(*(lookup[c] for c in cases))
        matched = total = 0
        for row in read("coverage/" + tag):
            require(len(row) == 9 and row[-2] > 0 and row[-1] >= 0, tag)
            total += row[-1]
            if tuple(row[:7]) in allowed:
                matched += row[-1]
        for key, val in {
            "busy_pct": busy * 100 / wall,
            "nccl_only_pct": nccl * 100 / wall,
            "non_nccl_work_ms": total / 1e6,
            "compatible_ms": matched / 1e6,
            "compatible_pct": matched * 100 / total,
        }.items():
            close(util[tag][key], val, tag + " " + key)
        table.append(
            f"| [{tag}](exports/{tag}.json) | {system['rank']} | {first}–{last} | {busy / wall:.1%} | {nccl / wall:.1%} | {total / 1e9:.3f} | {matched / 1e9:.3f} | [{matched / total:.1%}](exports/coverage/{tag}.json) |"
        )
    return f"""## GPU busy time and HBM coverage

For each trace I recomputed busy time from elapsed time minus gaps, and checked the result against summed GPU work minus overlapping work. NCCL alone is a fraction of the same wall interval. For the last three columns I used **non-NCCL kernel work**, excluding explicit copies and memsets. I matched the symbol hash and all six launch dimensions to isolated cases with the same backend and crop. Duplicate signatures count once per live group.

| Trace | Rank | Updates | Busy | NCCL alone | Kernel s | Matched s | Matched share |
|---|---:|---|---:|---:|---:|---:|---:|
{chr(10).join(table)}

All seven rows reconcile with the [coverage summary](exports/utilization.json). **No live training kernel has direct HBM counter coverage.** A matching launch can still see different strides, values, cache state and overlap. I checked all {count} [counter rows](exports/counters.csv) against the eight isolated exports. The only launch flagged without a live match was {", ".join(missed)}.

Each example below selects the longest launch by ordinary isolated time for its indicated call. The HBM reading is the isolated replay’s percentage of sustained peak DRAM throughput. These values cannot establish time saved in training.

| Case | Call | Ordinal | Ordinary µs | HBM |
|---|---|---:|---:|---:|
{chr(10).join(headline)}"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    ready_result = ready()
    gpu_result = gpu()
    comparisons, stats, ratios = pairs(*clean())
    check_comparisons(comparisons, stats)
    footer = """## Reproduce

Run `python3 scripts/openbind/profiling/check_headlines.py --check` from the checkout. Omit `--check` to regenerate this page. This independent calculation uses only saved exports. It does not reopen raw GPU traces, checkpoints or job logs. See the [separate rank and loader checks](second-reader.md)."""
    text = (
        "\n\n".join(
            (clean_text(comparisons, stats, ratios), ready_result, gpu_result, footer)
        )
        + "\n"
    )
    if args.check:
        require(REPORT.read_text() == text, "Stale report")
    else:
        REPORT.write_text(text)


if __name__ == "__main__":
    main()
