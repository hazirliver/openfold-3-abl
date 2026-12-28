"""Reconcile two-host indexing p95 with adjacent rank update times, offline."""

from itertools import pairwise
from math import ceil, fsum
from statistics import fmean, median

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_pair_power, index16_seed_power
from scripts.openbind.profiling.hopper_checks import require


def _p95(values):
    ordered = sorted(values)
    return ordered[ceil(0.95 * len(ordered)) - 1]


def _windows(rows, width):
    """Take the maximum *after* summing durations on each rank."""
    n = len(rows[0])
    require(1 <= width <= n and all(len(row) == n for row in rows))
    return [
        max(fsum(r[i : i + width]) for r in rows) / width for i in range(n - width + 1)
    ]


def _events(rows, threshold):
    steps = list(zip(*rows, strict=True))
    centered = []
    for step in steps:
        mid = median(step)
        centered.append([t - mid for t in step])
    events = []
    for i, (step, following) in enumerate(pairwise(centered)):
        excess = max(step)
        if excess > threshold:
            rank = step.index(excess)
            events.append((i + 221, rank, excess, following[rank]))
    return events


def _summary(source, role, data, timing):
    rows = [[cell[4] for cell in rank] for rank in data[role]]
    require(len(rows) == 16 and all(len(row) == 180 for row in rows))
    maxima = _windows(rows, 1)
    p95 = _p95(maxima)
    require(
        abs(_windows(rows, 180)[0] - timing["seconds_per_update"]) <= 1e-6
        and abs(median(maxima) - timing["p50_max_rank_seconds"]) <= 1e-6
        and abs(p95 - timing["p95_max_rank_seconds"]) <= 1e-6
    )
    midpoint = _p95(median(step) for step in zip(*rows, strict=True))
    events = _events(rows, 0.5)
    n = len(events)
    tail = sum(maxima[step - 221] >= p95 for step, *_ in events)
    residual = f"{1000 * median(abs(a + b) for _, _, a, b in events):.1f}" if n else "—"
    job = timing["job"]
    label = f"[{job}]({source.STEM}-power.json)"
    return (
        f"| {label} | {p95:.3f} | {midpoint:.3f} | {_p95(_windows(rows, 2)):.3f} "
        f"| {_p95(_windows(rows, 15)):.3f} | {fmean(sorted(maxima)[-10:]):.3f} |",
        f"| {label} | {len(_events(rows, 0.25))} | {n} | {len(_events(rows, 0.7))} "
        f"| {tail} | {sum(b < -0.5 for _, _, _, b in events)}/{n} "
        f"| {residual} |",
        [_p95(maxima[:i] + maxima[i + 15 :]) for i in range(0, 180, 15)],
    )


def report():
    results = []
    for source in (index16_pair_power, index16_seed_power):
        data = card.read(card.ROOT / f"{source.STEM}-power.json")
        source.check(data)
        timing = card.read(card.ROOT / f"{source.STEM}-pair.json")
        for role in source.ROLES:
            results.append(_summary(source, role, data, timing[role]))
    latency, offsets, omissions = zip(*results, strict=True)
    changes = [(b - a) * 1000 for a, b in zip(omissions[2], omissions[3], strict=True)]
    return "\n".join(
        [
            "# Why p95 and sustained throughput differ on 16 H100s",
            "",
            "The [seed-43 pair](group-index-batch-768-2x8-seed43-pair.json) "
            "won all [12 blocks](group-index-batch-768-2x8-seed43-pair-blocks.json) "
            "but raised single-update p95. The p95 of the median rank barely moved. "
            "The p95 across two consecutive updates improved. The "
            "[seed-42 pair](group-index-batch-768-2x8-pair.json) improved all three.",
            "",
            "Seconds per update, control first within each pair. The official p95 "
            "uses the slowest rank on each of 180 updates and takes the tenth "
            "largest duration. The other p95 columns use the median rank or the "
            "slowest cumulative rank over each sliding window. The final column "
            "averages the ten slowest single updates in each job.",
            "",
            "| Job | Official p95 | Median rank p95 | 2 updates p95 | 15 updates p95 "
            "| Slowest 10 mean |",
            "|---|---:|---:|---:|---:|---:|",
            *latency,
            "",
            "Omitting each matching block of 15 updates in turn on seed 43 "
            f"left the single-update p95 change between {min(changes):+.0f} and "
            f"{max(changes):+.0f} ms. No one block explains the regression.",
            "",
            "## Do long rank timings persist?",
            "",
            "Count updates 221–399 where the slowest rank exceeded the median by "
            "the indicated threshold. For gaps above 500 ms, count how often "
            "the update reached the official p95. Also check that same rank "
            "against the next update's median. Reversal means its next measured "
            "duration was over 500 ms shorter than the median. "
            "The residual is the median absolute sum of the two signed gaps.",
            "",
            "| Job | >250 ms | >500 ms | >700 ms | >500 ms and ≥p95 "
            "| Reversals | Residual ms |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *offsets,
            "",
            "The [host callback](../../../../scripts/openbind/metrics.py) "
            "synchronizes the device at warmup end and the last batch. It times "
            "successive callbacks locally. Ranks can cross timing boundaries "
            "at different instants, then wait for peers. Every large gap reversed "
            "here. That pattern can inflate single-step maxima even when several "
            "updates together get faster. The counters do not identify the cause "
            "of a pause. Check synchronized timestamps before attributing it to "
            "the host, GPU or interconnect. Thresholds are exploratory and "
            "overlapping windows share observations.",
        ]
    )


if __name__ == "__main__":
    print(report())
