"""Offline trainer GC overlap and sensitivity from a hopper_markers.py export."""

import json
import sys
from math import ceil, fsum, isclose
from pathlib import Path
from statistics import fmean, median

if __package__:
    from scripts.openbind.profiling import hopper_interval, hopper_queue
else:
    import hopper_interval
    import hopper_queue

RANKS = range(8)
PHASES = (
    "ema",
    "run_trunk",
    "_rollout",
    "_train_diffusion",
    "loss",
    "clip_and_accumulate",
    "adam",
)
THRESHOLD = 500  # milliseconds


def check(ok):
    if not ok:
        raise ValueError("Inconsistent GC timeline")


def validate(report):
    """Reconcile the relative event rows with both timing and generation totals."""
    hopper_interval.unpack(report)
    summary = report["summary"]["gc"]
    check(
        summary["checked_rank_updates"] == 1600
        and summary["timed_rank_updates"] == 1440
    )
    groups = [[], [], []]
    for entry in report["timeline"].values():
        for r in entry["ranks"]:
            # Marker boundaries are rounded to microseconds independently.
            start = r["end"] - hopper_interval.number(r["elapsed"])
            previous = start - 0.002
            for key in ("ema", "wait", *PHASES[1:]):
                a, b = map(hopper_interval.number, r[key])
                check(previous <= a <= b <= r["end"])
                check(b <= r["arrival"] if key != "adam" else a >= r["arrival"])
                previous = b
            worker = r["worker"]
            begin, finish = map(hopper_interval.number, worker["create_all_features"])
            a, b = map(hopper_interval.number, worker["collate"])
            check(begin <= finish <= a <= b <= r["wait"][1] + 1)
            previous = max(0, start - 0.002)
            check(isinstance(r["gc"], list))
            for event in r["gc"]:
                a, b, cpu, gen, collected, uncollectable = event
                check(all(type(n) is int and n >= 0 for n in event[3:]) and gen < 3)
                check(
                    previous
                    <= hopper_interval.number(a)
                    <= hopper_interval.number(b)
                    <= r["end"] + 0.001
                )
                check(hopper_interval.number(cpu) >= 0)
                groups[gen].append((round(b - a, 6), cpu, collected, uncollectable))
                previous = b
    for events, total in zip(groups, summary["generations"], strict=True):
        check(total["count"] == len(events))
        for i, key in enumerate(("wall_ms", "cpu_ms", "collected", "uncollectable")):
            value = hopper_interval.number(total[key])
            check(isclose(value, fsum(e[i] for e in events), rel_tol=0, abs_tol=1e-6))
    return groups


def anomalies(timeline):
    """Each scenario has distinct savings before and after the queue request."""
    counts = {p: [0, 0, 0.0, 0.0] for p in PHASES}
    other = 0
    flagged = [[] for _ in RANKS]
    excess, coincident = [], []
    matched = set()
    for step, entry in timeline.items():
        rows = entry["ranks"]
        excess.append([[0.0, 0.0] for _ in RANKS])
        coincident.append([[0.0, 0.0] for _ in RANKS])
        for phase in PHASES:
            center = median(r[phase][1] - r[phase][0] for r in rows)
            for rank, r in enumerate(rows):
                a, b = r[phase]
                delta = round(b - a - center, 6)
                hit = delta > THRESHOLD
                overlap = 0.0
                for index, event in enumerate(r.get("gc", [])):
                    start, end = event[:2]
                    if round(end - start, 6) <= THRESHOLD:
                        continue
                    common = min(b, end) - max(a, start)
                    if common > 0.001:  # ignore sub-microsecond marker rounding
                        overlap += common
                        if hit:
                            matched.add((step, rank, index))
                if not hit:
                    other += overlap > 0
                    continue
                shared = min(delta, overlap)
                counts[phase][0] += 1
                counts[phase][1] += shared > 0
                counts[phase][2] += delta
                counts[phase][3] += shared
                if not flagged[rank] or flagged[rank][-1] != int(step):
                    flagged[rank].append(int(step))
                if phase != "adam":
                    column = int(phase != "ema")
                    excess[-1][rank][column] += delta
                    coincident[-1][rank][column] += shared
    gaps = [b - a for steps in flagged for a, b in zip(steps, steps[1:])]
    return counts, gaps, other, len(matched), excess, coincident


def raw(timeline, costs, fraction):
    fixed, moved, changed = [], [], 0
    for entry, delta in zip(timeline.values(), costs, strict=True):
        times = [r["arrival"] for r in entry["ranks"]]
        gains = [fraction * (pre + post) for pre, post in delta]
        new = [a - b for a, b in zip(times, gains, strict=True)]
        last = entry["late"]
        fixed.append(gains[last])
        moved.append(times[last] - max(new))
        changed += last != max(RANKS, key=new.__getitem__)
    return fmean(fixed), fmean(moved), changed


def queued(timeline, costs, fraction, depth):
    """hopper_queue recurrence with rank-varying savings on both sides of wait."""
    check(depth in (8, 12) and 0 <= fraction <= 1)
    origin = shift = 0.0
    previous, takes = [], []
    for i, (entry, delta) in enumerate(zip(timeline.values(), costs, strict=True)):
        ready, requests, arrivals = [], [], []
        rows = entry["ranks"]
        for rank, row in enumerate(rows):
            w = row["worker"]
            start = origin + w["create_all_features"][0]
            finish = origin + w["collate"][1]
            advance = 0.0
            if i:
                last, earlier = previous[rank]
                old, new = last, last - earlier
                if i >= 8:
                    old = max(old, takes[i - 8][rank][0])
                if i >= depth:
                    t, gain = takes[i - depth][rank]
                    new = max(new, t - gain)
                check(old <= start + 250)
                advance = min(max(0, start), max(0, old - new))
            ready.append((finish, advance))
            pre, post = delta[rank]
            request, take = (origin + t for t in row["wait"])
            gain = max(request, finish) - max(
                request - shift - fraction * pre, finish - advance
            )
            requests.append((take, gain))
            arrivals.append(row["arrival"] - gain - fraction * post)
        previous = ready
        takes.append(requests)
        shift = max(r["arrival"] for r in rows) - max(arrivals)
        origin += min(r["end"] for r in rows)
    check(0 <= shift < origin)
    return shift / len(timeline)


def render(report):
    groups = validate(report)
    timeline = report["timeline"]
    counts, gaps, other, matched, excess, shared = anomalies(timeline)
    lines = [
        "# Trainer cyclic garbage collection · 384 tokens, depth 8",
        "",
        "Graph-loop markers cover 180 timed updates (221–400) on eight ranks. "
        "All 1,600 update boundaries including warmup matched the trainer traces. "
        "Times below sum over ranks. Process CPU includes concurrent threads.",
        "",
        "| Gen | Collections | Over 500 ms | Wall s | CPU s | p50 ms | p95 ms "
        "| Max ms | Collected | Uncollectable |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    long = 0
    for gen, events in enumerate(groups):
        durations = sorted(e[0] for e in events)
        n = len(durations)
        large = sum(t > THRESHOLD for t in durations)
        long += large
        tail = (
            f"{median(durations):.3f} | {durations[ceil(0.95 * n) - 1]:.3f} "
            f"| {durations[-1]:.3f}"
            if n
            else "— | — | —"
        )
        lines.append(
            f"| {gen} | {n} | {large} | {fsum(durations) / 1000:.3f} | "
            f"{fsum(e[1] for e in events) / 1000:.3f} | {tail} | "
            f"{sum(e[2] for e in events)} | {sum(e[3] for e in events)} |"
        )
    flagged = sum(v[0] for v in counts.values())
    linked = sum(v[1] for v in counts.values())
    lines.extend(
        [
            "",
            "## Phase anomalies",
            "",
            "Flag a rank when a phase runs over 500 ms longer than the eight-rank "
            "median on that update. Count overlap above 1 µs with any collection "
            "lasting over 500 ms. Cap the shared duration at each phase’s excess.",
            "",
            "| Phase | Flags / 1,440 | With long GC | Excess s | Shared s |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for p, (n, hit, cost, common) in counts.items():
        lines.append(f"| {p} | {n} | {hit} | {cost / 1000:.3f} | {common / 1000:.3f} |")
    lines.extend(
        [
            "",
            f"Long collections overlapped {linked}/{flagged} flagged phases and "
            f"{other}/{1440 * len(PHASES) - flagged} other phases in this selection. "
            f"{matched}/{long} long collections touched a flag. "
            f"{sum(13 <= d <= 15 for d in gaps)}/{len(gaps)} consecutive gaps between "
            "flagged updates on the same rank were 13–15 updates apart.",
            "",
            "## Hypothetical advance to the first gradient reduction",
            "",
            "Mean milliseconds per update. Exclude Adam after reduction. Hold the "
            "original last rank fixed, then recompute the last rank independently "
            "on each update. Queue columns propagate earlier requests and refills "
            "and subtract the corresponding zero-saving schedule at each depth.",
            "",
            "| Time removed | Fixed last | New last | Changed | Depth 8 | Depth 12 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    baseline = {}
    for depth in (8, 12):
        baseline[depth] = hopper_queue.simulate(timeline, depth, reference_depth=8)
        check(queued(timeline, excess, 0, depth) == baseline[depth])
    for name, costs, fraction in (
        ("50% of shared", shared, 0.5),
        ("All shared", shared, 1),
        ("All flagged excess", excess, 1),
    ):
        fixed, moved, changed = raw(timeline, costs, fraction)
        d8, d12 = [queued(timeline, costs, fraction, d) - baseline[d] for d in (8, 12)]
        lines.append(
            f"| {name} | {fixed:.2f} | {moved:.2f} | {changed}/180 | "
            f"{d8:.2f} | {d12:.2f} |"
        )
    lines.extend(
        [
            "",
            "Queue estimates keep worker service and residual gaps fixed, freeze "
            "pre-window work and apply EMA savings before the request. Only depth 8 "
            "was observed. Host markers include waits for prior GPU work. Coincidence "
            "cannot establish cause or device idle time. These scenarios assume "
            "removed work never returns and ignore memory effects. Confirm "
            "throughput with clean paired runs.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: hopper_gc.py REPORT.json")
    try:
        print(render(json.loads(Path(sys.argv[1]).read_bytes())))
    except Exception:
        raise SystemExit("Missing or inconsistent GC markers") from None
