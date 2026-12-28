"""Compare late deliveries with older worker timings at the same rank and step.

--collect needs the original five marker exports. --check and --report read the
numeric summary on stdin and use only the portable retained timing evidence.
late_us records the update, rank, median total, structure and MSA microseconds,
then the unanimous longest stage (1 structure, 2 MSA, 3 template).
pearson_ppm holds correlations × 10⁶ for shifts −1, 0, +1 in each arm.
"""

import argparse
import hashlib
import json
import sys
from statistics import correlation, median

from scripts.openbind.profiling import zip_index_retained_waits as waits
from scripts.openbind.profiling.hopper_checks import require, unique

ROOT = waits.card.ROOT
STEM = waits.SPEC.timing
SOURCES = {
    "graph-loop-prefetch-8-gc": (
        "57f84950d141d3eead14f1ba91b1936bff39a553a460802b9e58ea87b3a95919"
    ),
    "msa-readinto-ipc": (
        "02fd355dfa652d1099c5c2e3ffa997f62082e8f5ade805c6cd4f7ceca55f271c"
    ),
    "prefetch-8-ipc": (
        "1033dac5b4f254b29ea0e657293653090be72f7153851143e6a29c2ffe14cbe2"
    ),
    "pack-perms-ipc": (
        "0984cabed77f7a998174792486e1f9dfa220869d1633e55f4136990464fbf286"
    ),
    "prefetch-8-markers": (
        "88cb41e98d3731c1d41003ec44a3965715df1269d94fa6451425b3d7feaca622"
    ),
}
PIN = "a4acb6f70a79372a9c6aef4413bb93a247d7a9454e38a87a949a4d67e729c289"


def trace(data):
    """Verify every timed position and retain only durations in microseconds."""
    from scripts.openbind.profiling import hopper_markers as markers

    summary, timeline = data["summary"], data["timeline"]
    for key, expected in dict(
        crop=384,
        world_size=8,
        depth=8,
        timed_updates=180,
        checked_updates=200,
        matched_samples=1600,
        valid_tokens=494281,
    ).items():
        require(summary[key] == expected)
    require(summary["finite"] is True)
    require(list(timeline) == list(map(str, markers.TIMED)))
    cycles, records = {}, {}
    fields = ("create_all_features", *markers.WORKER)
    for step in markers.TIMED:
        rows = timeline[str(step)]["ranks"]
        require([r["rank"] for r in rows] == list(markers.RANKS))
        for row in rows:
            key = (step, row["rank"])
            cycles[key] = row["cycles"]
            worker = row["worker"]
            markers.ordered([worker[k] for k in markers.WORKER], *worker[fields[0]])
            times = [markers.duration(worker[k]) for k in fields]
            cpu = markers.number(row["cpu"][fields[0]])
            require(cpu > 0 and times[0] > 0)
            records[key] = [round(x * 1000) for x in (*times, cpu)]
    for i, name in enumerate(fields):
        observed = markers.stats(row[i] / 1000 for row in records.values())
        expected = summary["phase_ms"]["all"][name]
        require(observed.keys() == expected.keys())
        require(all(abs(x - expected[k]) < 0.00011 for k, x in observed.items()))
    return cycles, records


def historical(root):
    result = []
    reference = None
    for name, pin in SOURCES.items():
        path = root / f"{name}.json"
        require(not path.is_symlink())
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == pin)
        cycles, records = trace(json.loads(raw, object_pairs_hook=unique))
        if reference is None:
            reference = cycles
        require(cycles == reference)
        result.append(records)
    return result


def receivers():
    data = waits.card.read(ROOT / f"{STEM}-waits.json")
    arms = waits.check(data)["arms"]
    late = [
        (s, r)
        for s in range(221, 401)
        for r in range(8)
        if any(arm[r][s - 201][2] > 0 for arm in arms)
    ]
    return arms, late


def gap(rows, step):
    """Approximate consecutive ready times from the preceding update length."""
    i = step - 201
    return rows[i - 1][0] + (rows[i][2] - rows[i - 1][2]) / 1e9


def collect(root=ROOT):
    arms, late = receivers()
    traces = historical(root)
    costs = {
        k: [median(col) for col in zip(*(t[k] for t in traces), strict=True)]
        for k in traces[0]
    }
    # Use the identical position set for all three shifts. No late examples
    # contribute their own delivery gap to this check of the join.
    ready = [k for k in costs if k not in late]
    interior = [(s, r) for s, r in ready if 221 < s < 400]
    correlations = []
    for arm in arms:
        y = [gap(arm[r], s) for s, r in interior]
        correlations.append(
            [
                round(1e6 * correlation(y, [costs[s + j, r][0] for s, r in interior]))
                for j in (-1, 0, 1)
            ]
        )
    rows = []
    for key in late:
        values = [t[key] for t in traces]
        stages = [row[1:4] for row in values]
        require(all(v.count(max(v)) == 1 for v in stages))
        dominant = [v.index(max(v)) + 1 for v in stages]
        require(len(set(dominant)) == 1)
        rows.append([*key, *costs[key][:3], dominant[0]])
    return dict(
        late_us=rows,
        ready_median_us=median(costs[k][0] for k in ready),
        top_decile_us=sorted(v[0] for v in costs.values())[-144],
        max_cpu_deviation_ppm=round(
            1e6 * max(abs(t[k][4] / t[k][0] - 1) for k in late for t in traces)
        ),
        interior=len(interior),
        pearson_ppm=correlations,
    )


def check(data):
    require(waits.digest(data) == PIN)
    arms, late = receivers()
    require([tuple(row[:2]) for row in data["late_us"]] == late)
    return arms


def report(data):
    arms = check(data)
    rows = data["late_us"]
    high = sum(row[2] >= data["top_decile_us"] for row in rows)
    lines = [
        "# Which worker stages coincide with late inputs at 384?",
        "",
        f"These {len(rows)} positions include every [late input]({STEM}-waits.md) "
        "in either run of the retained comparison. "
        "The five earlier traces measured feature preparation at depth 8. "
        "The retained runs used depth 12 and a different reader. "
        "Historical columns are separate medians across traces. All five "
        "agreed on the longest of structure, MSA and template at each position.",
        "",
        "| Update | Rank | Feature s | Structure s | MSA s | Longest "
        "| Estimated arrival gap s, control → trial |",
        "|---:|---:|---:|---:|---:|---|---:|",
    ]
    for step, rank, total, structure, msa, longest in rows:
        stage = ("Structure", "MSA", "Template")[longest - 1]
        a, b = (gap(arm[rank], step) for arm in arms)
        lines.append(
            f"| {step} | {rank} | {total / 1e6:.2f} | {structure / 1e6:.2f} "
            f"| {msa / 1e6:.2f} | {stage} | {a:.2f} → {b:.2f} |"
        )
    delayed_median = median(row[2] for row in rows) / 1e6
    # First position late only in the trial. Compare the previous lead with
    # the change in the gap, without treating either as exposed training cost.
    step, rank = next((s, r) for s, r, *_ in rows if arms[0][r][s - 201][2] <= 0)
    control, trial = (a[rank] for a in arms)
    prior = [(a[step - 202][2] / -1e9) for a in (control, trial)]
    extra = gap(trial, step) - gap(control, step)
    lines.extend(
        [
            "",
            f"Median historical feature time was {delayed_median:.2f} s "
            f"at those positions and {data['ready_median_us'] / 1e6:.2f} s at the "
            f"other {1440 - len(rows):,}. Of the {len(rows)}, {high} were in the "
            f"slowest tenth (≥{data['top_decile_us'] / 1e6:.2f} s), but "
            f"{144 - high} other draws in that tenth arrived on time in both runs. "
            "At the late positions, historical worker process CPU time was within "
            f"{data['max_cpu_deviation_ppm'] / 1e4:.2f}% of feature wall time.",
            "",
            f"At the first delay unique to the trial (update {step}, rank {rank}), "
            f"the estimated arrival gap grew by only {extra:.2f} s. One draw "
            f"earlier, the control was already {prior[0]:.2f} s ahead of demand "
            f"and the trial only {prior[1]:.2f} s ahead. Faster consumption can "
            "deplete that lead even if a worker maintains its pace.",
            "",
            "## Check the alignment on other draws",
            "",
            "The five traces agree on rank order, recycle counts and 494,281 "
            "timed valid tokens. We cannot verify cross-run sample identity from "
            "these exports. Estimate the gap between consecutive arrivals as the "
            "preceding update duration plus the change in ready time relative "
            "to request. This assumes requests occur at a fixed offset within "
            "each update. Gaps include refill delays and IPC.",
            "",
            f"Pearson correlation across {data['interior']:,} positions ready in "
            "both arms on updates 222–399. Compare each gap to historical feature "
            "time on the same rank. Shift the historical step either way as a control.",
            "",
            "| Run | Previous | Same step | Next |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, row in zip(("Control", "Trial"), data["pearson_ppm"], strict=True):
        lines.append(f"| {name} | " + " | ".join(f"{x / 1e6:+.3f}" for x in row) + " |")
    lines.extend(
        [
            "",
            "The alignment supports measuring structure preparation around 260 and "
            "264 on rank 2 and MSA processing around 373, 377 and 385 on rank 3. "
            "Keep the full ordered schedule and record worker CPU and wall times, "
            "collation and receiver timestamps before attributing the current "
            "waits to a specific stage. These observations cannot establish a speedup.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for option in ("collect", "check", "report"):
        mode.add_argument("--" + option, action="store_true")
    args = cli.parse_args()
    record = (
        collect() if args.collect else json.load(sys.stdin, object_pairs_hook=unique)
    )
    if args.report:
        print(report(record))
    else:
        check(record)
        print(json.dumps(record, sort_keys=True, separators=(",", ":")))
