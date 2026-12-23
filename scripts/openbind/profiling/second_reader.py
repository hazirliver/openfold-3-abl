"""Reproduce pilot and campaign results without importing the campaign analysis."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import correlation, median

RESEARCH = Path(__file__).resolve().parents[3] / "docs" / "research"
ARMS = ("cueq-A", "cueq-B", "native", "triton", "cueq-640", "cueq-768")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(timing, summary):
    with timing.open(newline="") as source:
        reader = csv.DictReader(source)
        require(reader.fieldnames == ["update", "recycles", *ARMS], "Bad columns")
        rows = list(reader)
    require([int(r["update"]) for r in rows] == list(range(221, 401)), "Bad coverage")
    recycles = [int(r["recycles"]) for r in rows]
    require(set(recycles) == set(range(4)), "Bad recycles")
    panel = json.loads(summary.read_text())
    observed = {str(c): n * 8 for c, n in Counter(recycles).items()}
    seconds = {}
    for arm in ARMS:
        entry = panel[arm]
        require(
            entry["complete"]
            and entry["finite"]
            and entry["world_size"] == entry["distinct_devices"] == 8
            and entry["start_step"] == 200
            and entry["end_step"] == 400
            and entry["timed_updates"] == 180
            and entry["audit_matches"] == 1600
            and entry["provenance"]["source"] == panel["parent"]["checkpoint"]
            and entry["timed_recycle_histogram"] == observed,
            f"Invalid summary for {arm}",
        )
        cumulative = [Decimal(0)] + [Decimal(r[arm]) for r in rows]
        increments = [b - a for a, b in zip(cumulative, cumulative[1:])]
        require(all(d.is_finite() and d > 0 for d in increments), f"Bad deltas {arm}")
        elapsed = Decimal(str(entry["timed_seconds"]))
        require(abs(sum(increments) - elapsed) <= Decimal("0.0000005"), arm)
        require(
            abs(Decimal(str(entry["crops_per_second"])) * elapsed - 1440)
            < Decimal("1e-8"),
            arm,
        )
        seconds[arm] = increments
    for test, control in [("native", "cueq-B"), ("triton", "cueq-A")]:
        pair = panel[test]["comparison"]
        require(
            pair["reference"] == control
            and pair["same_rank_placement"]
            and pair["lr_matches"]
            and all(pair["input_matches"].values())
            and all(pair["provenance_matches"].values()),
            f"Pair mismatch for {test}",
        )
    return panel, recycles, seconds


def residuals(values, recycles):
    typical = {
        c: median(value for value, r in zip(values, recycles) if r == c)
        for c in set(recycles)
    }
    return [float(value - typical[c]) for value, c in zip(values, recycles)]


def split(delta, selector, threshold, include_next=False):
    selected = {i for i, t in enumerate(selector) if t > threshold}
    if include_next:
        selected |= {i + 1 for i in selected if i + 1 < len(delta)}
    total = sum((delta[i] for i in selected), Decimal(0))
    return len(selected), total


def render(timing, summary):
    panel, cycles, t = load(timing, summary)
    require(cycles[15] == cycles[16] == 2, "Expected two recycles at 236 and 237")
    high = [i for i, c in enumerate(cycles) if c >= 2]
    a, b = t["cueq-A"], t["cueq-B"]
    x, y = residuals(a, cycles), residuals(b, cycles)
    rows = []
    for key in ARMS:
        values = t[key]
        rows.append(
            "| "
            + key
            + " | "
            + " | ".join(f"{values[i - 221]:.2f}" for i in (236, 237, 242, 329))
            + " |"
        )
    pairs = []
    checks = []
    for test, control, selector in (
        ("native", "cueq-B", "cueq-A"),
        ("triton", "cueq-A", "cueq-B"),
    ):
        diff = [u - v for u, v in zip(t[test], t[control])]
        gap = sum(diff)
        gain = gap / sum(t[control])
        many = sum(diff[i] for i in high)
        pairs.append(
            f"| {test} − {control} | {gap:.2f} | {gain:.2%} |"
            f" {many:.2f} | {many / gap:.1%} |"
        )
        count, marked = split(diff, t[selector], 10)
        nearby, expanded = split(diff, t[selector], 10, True)
        signs = [split(diff, t[selector], cut)[1] for cut in range(8, 13)]
        checks.append(
            f"| {selector} | {test} − {control} | {count} | {marked:.2f} |"
            f" {gap - marked:.2f} | {nearby} | {expanded:.2f} |"
            f" {min(signs):.2f} to {max(signs):.2f} |"
        )
    crop = [v - u for u, v in zip(t["cueq-640"], t["cueq-768"])]
    crop_high = sum(crop[i] for i in high)
    peak = (
        panel["cueq-768"]["peak_allocated_bytes"]
        - panel["cueq-640"]["peak_allocated_bytes"]
    ) / 2**30
    timing_digest = hashlib.sha256(timing.read_bytes()).hexdigest()
    summary_digest = hashlib.sha256(summary.read_bytes()).hexdigest()
    return f"""# Independent check of the OpenBind-0 pilot and fresh traces

The long 384-token intervals recur at the same updates on both cuEq nodes, but the
apparent cost relative to native reverses when we include the next interval.

## Repeated delays

Each value is the difference in cumulative host seconds at successive boundaries.
Both 236 and 237 had {cycles[15]} recycles. The exports retain the maximum elapsed
time over eight ranks at each boundary, so they cannot identify the first late
rank.

| Arm | 236 | 237 | 242 | 329 |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

I subtracted each run’s median cadence for the observed recycle count. The Pearson
correlation between the cuEq A and B residuals is **{correlation(x, y):.3f}**
across 180 matched updates. Pairing A with the next B update gives
{correlation(x[:-1], y[1:]):.3f} and with the previous B update gives
{correlation(x[1:], y[:-1]):.3f} across 179 overlaps each. Recycle count alone
fails to explain the repeated pattern. Shared input order, other scheduled work
and synchronization remain plausible.

## Paired throughput and crop scaling

Each 384-token comparison covers one matched pair, updates 221–400, 1,440 crops
per run. Positive savings favor cuEq. Throughput gain equals seconds saved divided
by cuEq elapsed seconds.

| Pair | Saved s | Gain | Saved s on {len(high)} updates with 2–3 recycles | Share |
|---|---:|---:|---:|---:|
{chr(10).join(pairs)}

At 768 versus 640 tokens, the {180 - len(high)} updates with 0–1 recycle added
{sum(crop) - crop_high:.2f} s and the remaining {len(high)} removed
{-crop_high:.2f} s. Net time rose {sum(crop):.3f} s and peak allocation rose
{peak:.2f} GiB per GPU. These runs used different nodes. Host group totals cannot
establish kernel scaling.

## Does the apparent penalty survive a wider window?

I marked intervals over 10 s using the cuEq run on the **other** node, then
evaluated the paired difference on the test node. I also took the union of the
marked updates and their immediate successors, counting each update once. The
final column varies the cutoff from 8 to 12 s in 1 s increments for the original
selection.

| Selector | Pair | n | Saved s | Other s | Union n | Union s | Range, s |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(checks)}

The negative differences persist across thresholds. At the 10 s cutoff, they
change sign when we include the next update. Adjacent intervals may carry
asynchronous work or ordinary compute savings. These exploratory groups cannot
quantify recoverable stall time. Compare input completion, trainer waits and GPU
activity across the same boundaries to separate them.

## Reproduce

Run `python3 scripts/openbind/profiling/second_reader.py --check` in the checkout.
All six endpoints reconcile to the JSON within 0.5 microseconds of CSV rounding.
The preceding sections use historical exports only. It does not independently verify the
original checkpoint or rank logs.

- [Pilot timing CSV](../../figures/timing.csv) SHA-256 `{timing_digest}`
- [Pilot summary](../../pilot-results.json) SHA-256 `{summary_digest}`
"""


def difference(pair):
    start, finish = pair
    require(start <= finish, "Negative interval")
    return finish - start


def overlap(x, y):
    return max(0, min(x[1], y[1]) - max(x[0], y[0]))


def arrivals(entry, cycles):
    rows = entry["ranks"]
    require(sorted(r["rank"] for r in rows) == list(range(8)), "Rank mismatch")
    result = {}
    for r in rows:
        t = r["reduce"][0][0]
        require(
            t == r["arrival"]
            and r["wait"][1] <= t
            and r["cycles"] == cycles
            and r["worker"]["collate"][1] <= r["wait"][1] + 1,
            "Invalid arrival or sample alignment",
        )
        result[r["rank"]] = (t, difference(r["wait"]), r)
    return result


def advance(data, fraction, floor=100, msa_only=False):
    before, after = [], []
    for rank, (arrival, wait, row) in data.items():
        excess = max(0, wait - floor)
        if msa_only:
            msa = row["worker"]["create_msa_features"]
            excess = min(excess, overlap(row["wait"], msa))
        before.append((arrival, rank))
        after.append((arrival - excess * fraction, rank))
    last, old_rank = max(before)
    new_last, new_rank = max(after)
    return last - new_last, old_rank != new_rank


def verify_issues(nsys, cupti, step):
    rows = [r for r in nsys["issued_phases"] if r["step"] == step]

    def count(types, key="count"):
        return sum(r[key] for r in rows if r["kind"] in types)

    copies = ("HtoD", "DtoH", "DtoD")
    total = dict(
        K=count(("kernel", "nccl")),
        C=count(copies),
        C_bytes=count(copies, "bytes"),
        M=count(("memset",)),
        M_bytes=count(("memset",), "bytes"),
    )
    require(total == cupti["steps"][f"u{step}"], "CUPTI and Nsight counts differ")
    w = nsys["windows"][str(step)]
    require(
        abs(w["wall_ms"] - w["gpu_busy_ms"] - w["no_recorded_activity_ms"]) < 1e-5,
        "Busy time does not reconcile",
    )
    gap = w["host"]["wait"]["without_recorded_gpu_ms"]
    require(gap <= w["host"]["wait"]["union_ms"], "Invalid wait")
    return (
        f"| {step} | {w['wall_ms']:.1f} | {w['gpu_busy_ms']:.1f} | {gap:.1f} |"
        f" {total['K']:,} | {total['C']:,} | {total['C_bytes']:,} | {total['M']:,} |"
    )


def fresh(base):
    def read(name):
        return json.loads((base / f"{name}.json").read_text())

    marker, control = read("first/M01"), read("first/A1")
    require(marker["mode"] == "markers" and control["mode"] == "off", "Wrong control")
    totals = []
    for run, name in [(control, "A1"), (marker, "M01")]:
        seconds = run["cumulative"][-1]
        valid = sum(run["valid"])
        require(
            len(run["cumulative"]) == len(run["valid"]) == len(run["recycles"]) == 180
            and run["stop"] == 400
            and run["crop"] == 384
            and run["backend"] == "cueq"
            and run["valid"] == marker["valid"]
            and run["recycles"] == marker["recycles"]
            and abs(seconds - run["timed_seconds"]) < 1e-6
            and abs(seconds - run["windows"]["221-400"]) < 1e-6
            and abs(seconds * run["tokens_per_second"] - valid) < 0.001
            and abs(seconds * run["crops_per_second"] - 1440) < 0.001,
            f"Inconsistent window {name}",
        )
        a, b, c = run["cumulative"][14:17]
        totals.append(
            f"| {name} | {seconds:.3f} | {seconds / 180:.3f} |"
            f" {1440 / seconds:.3f} | {valid / seconds:.2f} |"
            f" {b - a:.3f} | {c - b:.3f} |"
        )
    timelines = {n: read(f"panel/{n}-timeline") for n in ("M01", "H01", "S01", "U01")}
    full = timelines["M01"]
    require(set(map(int, full)) == set(range(221, 401)), "Missing updates")
    records = []
    for u in range(221, 401):
        entry = full[str(u)]
        data = arrivals(entry, marker["recycles"][u - 221] + 1)
        times = [x[0] for x in data.values()]
        require(max(times) == data[entry["late"]][0], "Last rank mismatch")
        require(abs(max(times) - min(times) - entry["skew"]) < 0.002, "Wrong skew")
        for part, label in [(0.5, "half_wait"), (1, "wait")]:
            shift, _ = advance(data, part)
            require(abs(shift - entry[label]) < 0.003, "Inconsistent arrival shift")
        records.append(data)

    def average(part=1, floor=100, msa_only=False):
        return sum(advance(d, part, floor, msa_only)[0] for d in records) / len(records)

    changes = []
    for f in (0.5, 1):
        shifted = [advance(d, f) for d in records]
        changes.append(
            f"| {f:.0%} | {average(f):,.1f} | {sum(x > 0 for x, _ in shifted)} |"
            f" {sum(changed for _, changed in shifted)} |"
            f" {average(f, 50):,.1f} | {average(f, 200):,.1f} |"
        )
    evidence = []
    for tag, timeline in timelines.items():
        for u in ["236", "237"]:
            data = arrivals(timeline[u], 3)
            t, wait, row = data[0]
            msa = row["worker"]["create_msa_features"]
            last = max(data, key=lambda r: data[r][0])
            skew = data[last][0] - min(x[0] for x in data.values())
            evidence.append(
                f"| {tag} | {u} | {last} | {skew:,.1f} | {wait:,.1f} |"
                f" {difference(msa):,.1f} | {row['cpu']['create_msa_features']:,.1f} |"
                f" {overlap(row['wait'], msa):,.1f} |"
            )
    nsys, cupti = read("S01"), read("details/U01")
    require(cupti["complete"] and not cupti["footer"]["dropped"], "Incomplete CUPTI")
    reconciliation = [verify_issues(nsys, cupti, u) for u in [236, 237]]
    ratio = marker["timed_seconds"] / control["timed_seconds"] - 1
    return f"""
## Fresh campaign check · cuEq 384

In all four traces, rank 0 was last to enter the first gradient reduction on
update 236. Its trainer was waiting while its loader was still creating MSA
features. On 237, that loader had completed MSA creation before the trainer
asked for the batch. Both updates had two recycles.

[Clean A1](exports/first/A1.json) and [marker M01](exports/first/M01.json) match
on the recycle sequence and {valid:,} valid tokens over 180 updates. The final
cumulative time sets the throughput denominator. The last two columns subtract
successive cumulative maxima, so they can differ from maximum single-rank
intervals. M01 elapsed time differed from A1 by {ratio:+.2%}. A single comparison
cannot isolate instrumentation overhead from placement and run variation.

| Run | Total s | s/update | Crops/s | Valid tokens/s | 236 s | 237 s |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(totals)}

### Rank and worker evidence

Arrival spread is latest minus earliest host entry among eight ranks in ms.
The other four timings are rank 0 only in ms. MSA CPU is process time, and
overlap is the intersection of MSA processing with the trainer wait. MSA
creation includes feature work that can start several updates earlier.

| Run | Step | Last | Spread | Wait | MSA wall | MSA CPU | Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(evidence)}

Timelines from [M01](exports/panel/M01-timeline.json),
[H01](exports/panel/H01-timeline.json), [S01](exports/panel/S01-timeline.json)
and [U01](exports/panel/U01-timeline.json) use separate restarts.

### GPU cross-check

[Nsight Systems](exports/S01.json) measures rank 0 between consecutive EMA
starts. Quiet wait is the host wait without recorded GPU activity. Summing
phase-tagged operations issued on rank 0, including NCCL kernels, matches
[standalone CUPTI](exports/details/U01.json) on both steps. Issued counts
exclude untagged operations. Equal counts do not imply equal device duration.
CUPTI reported zero drops. The Nsight export has no drop count.

| Step | Wall ms | Busy union ms | Quiet wait ms | Kernels | Copies | Bytes | Sets |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(reconciliation)}

### How much earlier could the last rank arrive?

For each M01 update I subtracted the specified fraction of each rank's wait
above 100 ms from that rank’s first reduction entry. I recomputed the latest
entry and averaged its advance across all 180 updates, including zero changes.
The last two columns vary the retained wait. All timing columns are ms/update.

| Removed | Mean at 100 ms | Earlier n | Last rank changed n | 50 ms | 200 ms |
|---|---:|---:|---:|---:|---:|
{chr(10).join(changes)}

Restricting the removable wait to its overlap with MSA creation yields
{average(msa_only=True):,.1f} ms/update at full removal above 100 ms. These
local shifts hold subsequent work and queue state fixed. Earlier requests
could drain prefetch buffers sooner. GPU dependencies or another rank can
also absorb the advance. The estimates cannot establish end-to-end savings.
Test a matched input replay with identical crops and synchronized endpoints.

The same `--check` command verifies all rows from the saved exports. It checks
derived fields against individual rank ranges within 0.003 ms for rounding.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", type=Path, default=RESEARCH / "figures/timing.csv")
    parser.add_argument("--summary", type=Path, default=RESEARCH / "pilot-results.json")
    parser.add_argument(
        "--report",
        type=Path,
        default=RESEARCH / "profiling/h100-20261223/second-reader.md",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = render(args.timing, args.summary) + fresh(args.report.parent / "exports")
    if args.check:
        require(args.report.read_text() == content, "Report differs from exports")
    else:
        args.report.write_text(content)


if __name__ == "__main__":
    main()
