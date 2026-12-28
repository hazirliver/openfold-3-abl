"""Compare depth-8 marker exports. Supply stock IPC, packed IPC, then other runs."""

import json
import math
import sys
from collections import namedtuple
from pathlib import Path
from statistics import fmean, median

STEPS = range(221, 401)
RANKS = range(8)
Draw = namedtuple("Draw", "arrival interval calls")


def check(condition):
    if not condition:
        raise ValueError("Invalid or inconsistent marker exports")


def number(x):
    check(type(x) in (int, float) and math.isfinite(x))
    return x


def unpack(report):
    summary, timeline = report["summary"], report["timeline"]
    expected = dict(
        depth=8,
        crop=384,
        world_size=8,
        timed_updates=180,
        checked_updates=200,
        matched_samples=1600,
    )
    check(all(summary[k] == v for k, v in expected.items()))
    tokens = summary["valid_tokens"]
    check(
        summary["finite"] is True and type(tokens) is int and 0 < tokens <= 1440 * 384
    )
    check(set(timeline) == {str(step) for step in STEPS})
    cycles, windows = [], []
    ipc = "handoff" in summary
    for step in STEPS:
        entry = timeline[str(step)]
        ranks = entry["ranks"]
        check([r["rank"] for r in ranks] == list(RANKS))
        cycle = ranks[0]["cycles"]
        check(type(cycle) is int and cycle in range(1, 5))
        cycles.append(cycle)
        draws = []
        for r in ranks:
            check(
                type(r["rank"]) is int
                and type(r["cycles"]) is int
                and r["cycles"] == cycle
            )
            start, end = map(number, r["_rollout"])
            train, stop = map(number, r["_train_diffusion"])
            arrival = number(r["arrival"])
            check(0 <= start <= end <= train <= stop <= arrival <= number(r["end"]))
            check(len(r["reduce"]) == 3 and r["reduce"][0][0] == arrival)
            # The exporter rounds host timestamps to microseconds.
            interval = round(train - end, 3)
            check(interval <= number(r["unknown"]) + 0.002)
            check(("ipc" in r) == ipc)
            calls = r["ipc"]["detach_calls"] if ipc else None
            check(not ipc or (type(calls) is int and calls > 0))
            draws.append(Draw(arrival, interval, calls))
        last = max(RANKS, key=lambda rank: draws[rank].arrival)
        check(type(entry["late"]) is int and entry["late"] == last)
        skew = draws[last].arrival - min(d.arrival for d in draws)
        check(abs(skew - number(entry["skew"])) <= 0.002)
        windows.append(draws)
    flat = [d for draws in windows for d in draws]
    if ipc:
        receipt = summary["handoff"]["all"]["detach_calls"]
        check(receipt["count"] == len(flat))
        check(abs(fmean(d.calls for d in flat) - number(receipt["mean"])) < 0.0001)
    match = tokens, cycles, summary.get("input_hashes")
    return match, windows, [d.calls for d in flat] if ipc else None


def stats(draws):
    values = sorted(d.interval for d in draws)
    return fmean(values), median(values), values[math.ceil(0.95 * len(values)) - 1]


def advance(draws, fraction):
    return max(d.arrival for d in draws) - max(
        d.arrival - fraction * d.interval for d in draws
    )


def render(stock, packed, *others):
    runs = [unpack(report) for report in (stock, packed, *others)]
    baseline, _, original = runs[0]
    shared = runs[1][2]
    check(original and shared and len(set(shared)) == 1 and original != shared)
    groups = [a - b + 1 for a, b in zip(original, shared, strict=True)]
    check(all(1 <= n <= 384 for n in groups))
    names = [
        "Stock IPC",
        "Packed IPC",
        *(f"Additional {i + 1}" for i in range(len(others))),
    ]
    lines = [
        "# Host interval after rollout · 384 tokens, depth 8",
        "",
        "Milliseconds from the end of `_rollout` to the start of `_train_diffusion`. "
        "The interval includes permutation alignment and may include waits for "
        "earlier GPU work. It cannot isolate alignment cost or GPU idle time.",
        "",
        "The **All** columns cover 1,440 rank updates. **Last** selects the last "
        "rank entering the first gradient reduction on each of 180 updates "
        "(221–400). P95 uses the nearest rank. IPC runs include interprocess "
        "transfer timing. Additional runs follow command-line order.",
        "",
        "| Run | All mean | All p50 | All p95 | Last mean | Last p50 | Last p95 | "
        "Advance at 25% | Advance at 50% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    intervals = []
    for name, (match, windows, counts) in zip(names, runs, strict=True):
        check(match == baseline and counts in (None, original, shared))
        flat = [d for draws in windows for d in draws]
        intervals.append([d.interval for d in flat])
        last = [max(draws, key=lambda d: d.arrival) for draws in windows]
        values = (
            *stats(flat),
            *stats(last),
            *(fmean(advance(w, f) for w in windows) for f in (0.25, 0.5)),
        )
        lines.append(f"| {name} |" + "".join(f" {v:.2f} |" for v in values))
    lines.extend(
        [
            "",
            "Advance is a sensitivity estimate. Shorten every rank’s interval by "
            "25% or 50%, recompute the latest arrival on each update, then average "
            "the differences. Queue timing and all other work stay fixed. "
            "Actual training gains may differ.",
            "",
            "## Median interval by estimated permutation group count",
            "",
            "The proxy is stock descriptor receipts minus packed receipts plus one "
            "for the shared storage. This assumes only permutation storage packing "
            "changed the counts. The join checks update, rank, cycles and total "
            "valid tokens. These exports omit draw IDs, so matching inputs also "
            "relies on the original audits. Group size associations are descriptive.",
            "",
            "| Proxy groups | Draws | " + " | ".join(f"{n} ms" for n in names) + " |",
            "|---|---:|" + "---:|" * len(names),
        ]
    )
    for lo, hi in ((1, 127), (128, 255), (256, 349), (350, 384)):
        selected = [i for i, n in enumerate(groups) if lo <= n <= hi]
        values = [
            f"{median(row[i] for i in selected):.2f}" if selected else "—"
            for row in intervals
        ]
        lines.append(f"| {lo}–{hi} | {len(selected)} | " + " | ".join(values) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("Usage: hopper_interval.py STOCK_IPC PACKED_IPC [OTHER ...]")
    try:
        print(render(*(json.loads(Path(p).read_bytes()) for p in sys.argv[1:])))
    except Exception:
        # Do not print source paths or malformed input values.
        raise SystemExit("Missing or inconsistent marker exports") from None
