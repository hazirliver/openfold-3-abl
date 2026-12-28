"""Estimate the effect of an earlier refill on the 384-token indexing budget.

Pipe --emit to PYTHONPATH=candidate/src python3 -BS - 9594 9595 in the
verified phase directory. Only relative clocks are retained.
"""

import argparse
import hashlib
import inspect
import json
from statistics import median

from scripts.openbind.profiling import zip_index_budget as budget
from scripts.openbind.profiling.hopper_checks import require

WINDOW = "b72432b6548f3511df9fda7e54abcfdf228155ca45c0e805992faaa5985d3099"
REFILL = "98d0dd2642828754119b5ddfca109bda943cbc80e921e949cb8f21cafc3769cb"
DEPTH = 12


def bounds(report, root, jobs, window):
    """Save relative enclosing span starts, receiver waits and residual times."""
    from scripts.openbind.profiling import queue_thread

    report.check_source()
    result = report.collect(report, root, jobs)
    fingerprint = json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    report.require(
        hashlib.sha256(fingerprint.encode()).hexdigest() == window, "Bad index window"
    )
    attempt, _ = report.graph_depth.receipt_paths(
        root, "candidate", report.zip_suffix.KEY, "9595"
    )
    with report.clock.window():
        records = report.clock.check(attempt)
    rows = [[] for _ in range(180)]
    for rank, record in enumerate(records):
        receiver = attempt / f"rank-{rank}/receiver.json"
        raw = json.loads(receiver.read_bytes(), object_pairs_hook=report.clock._unique)
        queue_thread.check_record(raw, rank, count=200)
        draws = raw["deliveries"]
        report.require(draws["prefetch"] == 12, "Wrong refill depth")
        spans = [s for s in record["spans"] if s["label"] == "wait"]
        start = spans[0]["host_ns"][0]
        for i, (span, draw) in enumerate(zip(spans, draws["draws"][20:], strict=True)):
            a, b = span["host_ns"]
            wait = draw["wait_ns"]
            report.require(
                span["step"] == 221 + i == draw["ordinal"] + 200, "Unmatched clocks"
            )
            report.require(
                result["rows"][i][rank][2] == draw["ready_minus_request_ns"],
                "Unmatched offset",
            )
            report.require(b - a >= wait, "Receiver outside host interval")
            rows[i].append([a - start, wait, b - a - wait])
    return dict(job=9595, first=221, last=400, depth=12, rows=rows)


def emit():
    base, marker, _ = budget.emit().partition(
        "try:\n    jobs = tuple(map(int, sys.argv[1:]))"
    )
    require(marker and "def collect(" in base)
    reader = "\n".join(
        [
            base,
            inspect.getsource(bounds),
            f"""try:
    report = sys.modules[__name__]
    jobs = tuple(map(int, sys.argv[1:]))
    data = bounds(report, Path.cwd(), jobs, {WINDOW!r})
    print(json.dumps(data, separators=(",", ":"), allow_nan=False))
except Exception:
    sys.exit("Refill check failed")""",
        ]
    )
    compile(reader, "refill-reader", "exec")
    return reader


def gaps(raw, rows):
    """Enclose previous ready minus refill without publishing absolute clocks."""
    expected = dict(job=9595, first=221, last=400, depth=DEPTH)
    require(type(raw) is dict and "rows" in raw)
    require(
        budget.phase.canonical({k: v for k, v in raw.items() if k != "rows"})
        == budget.phase.canonical(expected)
    )
    clocks = raw["rows"]
    require(type(clocks) is list and len(clocks) == len(rows) == 180)
    ranges = []
    for i, batch in enumerate(clocks):
        require(type(batch) is list and len(batch) == len(rows[i]) == 8)
        group = []
        for rank, rec in enumerate(batch):
            require(
                type(rec) is list
                and len(rec) == 3
                and all(type(v) is int and 0 <= v < 3600e9 for v in rec)
            )
            q, wait, room = rec
            lag = rows[i][rank][2]
            require(lag <= wait)
            if i == 0:
                require(q == 0)
            else:
                prev, w, pad = clocks[i - 1][rank]
                prior = prev + rows[i - 1][rank][2]
                require(prev + w + pad <= q and prior <= q + lag + room)
            if i >= DEPTH:
                start, duration, slack = clocks[i - DEPTH][rank]
                # _try_put_index runs after its own delivery becomes available,
                # and before the call returns. Account for both unknown offsets.
                earliest = start + max(0, rows[i - DEPTH][rank][2])
                latest = start + slack + duration
                require(earliest <= latest and max(prior, earliest) <= q + lag + room)
                group.append((prior - latest, prior + pad - earliest))
        ranges.append(group)
    return ranges


def advance(gap, prior, refill):
    """Change in max(previous ready, refill), with the refill clock set to zero."""
    return max(gap, 0) - max(gap - prior, -refill)


def replay(rows, ranges, cut, high=False, delay_ms=0):
    """Conservative interval propagation for fixed residual service times."""
    require(0 <= cut <= 100 and type(high) is bool and 0 <= delay_ms <= 1000)
    leads, takes, previous = [], [], []
    lead = 0
    for i, (batch, group) in enumerate(zip(rows, ranges, strict=True)):
        ready, take, arrivals = [], [], []
        for rank, (entry, post, lag) in enumerate(batch):
            gain = 0
            if i >= DEPTH:
                lo, hi = group[rank]
                prior = previous[rank]
                release = takes[i - DEPTH][rank]
                # Piecewise monotone in gap, monotone in each dependency.
                gains = [advance(g, prior, release) for g in (lo, hi)]
                gain = (max if high else min)(gains) - delay_ms * 1e6
            ready.append(gain)
            # Earlier request and earlier readiness share the same measured lag.
            acquired = max(0, lag) - max(-lead, lag - gain)
            take.append(acquired)
            arrivals.append(entry - acquired - post * cut / 100)
        previous = ready
        takes.append(take)
        lead = max(r[0] for r in batch) - max(arrivals)
        leads.append(lead / 1e9)
    return leads


def rate(rows, ranges, cut, **kw):
    return replay(rows, ranges, cut, **kw)[-1] * 1000 / len(rows)


def threshold(rows, ranges, target, delay_ms=0):
    lo, hi = 0, 1001
    while lo < hi:
        mid = (lo + hi) // 2
        if rate(rows, ranges, mid / 10, delay_ms=delay_ms) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo / 10 if lo <= 1000 else None


def analyze(folder):
    window = budget.phase.load(folder / "zip-index-384-window.json", WINDOW)
    checks = budget.analyze(window, folder.parent)
    data = budget.phase.load(folder / "zip-index-384-refill.json", REFILL)
    rows = window["rows"]
    ranges = gaps(data, rows)
    require(replay(rows, ranges, 0) == [0] * len(rows))
    require(replay(rows, ranges, 0, True) == [0] * len(rows))
    both = checks["both_ms"]
    delays = (0, 20, 50)
    table = []
    for cut in budget.CUTS:
        low, high = (replay(rows, ranges, cut, f) for f in (False, True))
        require(all(a <= b + 1e-8 for a, b in zip(low, high, strict=True)))
        table.append(
            dict(
                cut=cut,
                fixed_ms=budget.project(rows, cut, 0)["ms_per_update"],
                low_ms=low[-1] * 1000 / len(rows),
                high_ms=high[-1] * 1000 / len(rows),
                responsive_ms=budget.project(rows, cut, 1)["ms_per_update"],
                slower_ms=[rate(rows, ranges, cut, delay_ms=d) for d in delays[1:]],
                tail_s=low[163:166],
            )
        )
    bounds = [pair for group in ranges for pair in group]
    room = [r[2] / 1e6 for b in data["rows"] for r in b]
    return dict(
        prev=sum(lo > 0 for lo, _ in bounds),
        refill=sum(hi < 0 for _, hi in bounds),
        total=len(bounds),
        median_ms=median(room),
        max_ms=max(room),
        steady=threshold(rows, ranges, checks["steady_ms"]),
        both=both,
        pct=[threshold(rows, ranges, both, d) for d in delays],
        table=table,
    )


def report(data):
    rest = data["total"] - data["prev"] - data["refill"]
    lines = [
        "# Earlier input requests and the 384-token index budget",
        "",
        "Job 9595 used one ordered input worker per rank, depth 12, scheduled "
        "collections, retained activations and stock indexing. The [host waits]"
        "(zip-index-384-refill.json) and [arrival clocks](zip-index-384-window.json) "
        "cover 180 updates on eight H100s. The first 12 draws per rank get no "
        "credit for changes before update 221.",
        "",
        f"The host span exceeded the receiver interval by {data['median_ms']:.3f} ms "
        f"at the median and at most {data['max_ms']:.3f} ms. Of {data['total']:,} "
        f"comparisons, the preceding delivery followed refill in {data['prev']:,}, "
        f"earlier in {data['refill']:,} and ambiguous in {rest}.",
        "",
        "## Modeled milliseconds saved per update",
        "",
        "Cut the whole post-rollout interval by the fraction shown. The [fixed and "
        "responsive cases](zip-index-384-budget.md) move delivery times by zero "
        "and the full trainer lead. The refill model instead propagates advances "
        "in the later of the previous delivery and the request for new work "
        "12 draws back. Low and high include uncertainty in host timestamps and "
        "the refill instant. The last columns add 20 or 50 ms of service per "
        "delivery after the first 12 and use the lower estimate.",
        "",
        "| Cut | Fixed | Refill low | Refill high | Responsive | +20 ms | +50 ms |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in data["table"]:
        values = [row[k] for k in ("fixed_ms", "low_ms", "high_ms", "responsive_ms")]
        lines.append(
            f"| {row['cut']}% | "
            + " | ".join(f"{v:.3f}" for v in values + row["slower_ms"])
            + " |"
        )
    tail = " → ".join(f"{t:.3f}" for t in data["table"][2]["tail_s"])
    cuts = " / ".join("unreachable" if v is None else f"{v:.1f}%" for v in data["pct"])
    lines += [
        "",
        f"With a 50% cut, lower estimated lead at updates 384 → 385 → 386 "
        f"is {tail} seconds. For 1% more steady throughput the lower model "
        f"needs a {data['steady']:.1f}% cut with unchanged service. For 1% on both "
        f"clocks it needs {data['both']:.2f} ms/update. The required cuts are "
        f"{cuts} with 0 / 20 / 50 ms added service. No startup cost or warmup gain.",
        "",
        "## Limits",
        "",
        "The model shifts each request by the prior final synchronization gain "
        "and reselects the last rank. It holds the remaining time from release to "
        "readiness fixed except for the stated delays. Readiness is recorded "
        "after interprocess transfer. Worker execution can overlap that transfer. "
        "The interval covers clock uncertainty under these assumptions only. "
        "Post-rollout includes work outside indexing. A matched comparison must "
        "establish the actual saving, delivery behavior and training quality.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--emit", action="store_true")
    mode.add_argument("--json", action="store_true")
    args = cli.parse_args()
    if args.emit:
        print(emit())
    else:
        data = analyze(budget.ROOT / "hopper-20261225")
        print(json.dumps(data, allow_nan=False) if args.json else report(data))
