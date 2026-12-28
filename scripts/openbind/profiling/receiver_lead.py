"""Measure advance warning before late handoffs using relative timings only.

Stream to the two-host campaign with 'python3 -BS - extract' or read
the resulting timing export on stdin with 'python3 -BS receiver_lead.py'.
"""

import json
import math
import sys
from itertools import accumulate
from pathlib import Path
from statistics import median
from types import SimpleNamespace


def require(condition):
    if not condition:
        raise ValueError("Inconsistent two-host delivery clocks")


def extract(root):
    from scripts.openbind.profiling import compare_runs, observations
    from scripts.openbind.profiling import zip16_receive as pair

    plan = pair.read(root / "plan.json")
    require(plan["zip16_bounded"] is True)
    check = pair.extract(root, 9515, 9516)["receive"]
    path = compare_runs.attempt(root, "candidate", pair.KEY)
    summary, *_ = compare_runs.load_run(compare_runs.run_path(path))
    steps = []
    observations.training(
        root,
        plan,
        "candidate-" + pair.KEY,
        summary,
        check["valid_tokens_per_second"],
        SimpleNamespace(writerow=steps.append),
    )
    spans = {(r["rank"], r["step"]): r["seconds"] for r in steps}
    require(len(spans) == len(steps) == 3200)
    ranks = []
    for rank in range(16):
        draws = pair.read(path / f"rank-{rank}/receiver.json")["deliveries"]["draws"]
        require([d["ordinal"] for d in draws] == list(range(1, 201)))
        ranks.append(
            [
                [
                    round(1e9 * spans[rank, i]),
                    d["ready_minus_request_ns"],
                    d["wait_ns"],
                ]
                for i, d in enumerate(draws, 201)
            ]
        )
    return dict(job=9516, depth=12, ranks=ranks)


def verify(record):
    require(
        set(record) == {"job", "depth", "ranks"}
        and record["job"] == 9516
        and record["depth"] == 12
        and type(record["ranks"]) is list
        and len(record["ranks"]) == 16
    )
    for rows in record["ranks"]:
        require(type(rows) is list and len(rows) == 200)
        for row in rows:
            require(
                type(row) is list and len(row) == 3 and all(type(k) is int for k in row)
            )
            span, lag, wait = row
            require(0 < span < 600e9 and -600e9 < lag <= wait < 600e9 and wait >= 0)
    return record["ranks"]


def warning(ranks, start, stop, threshold_s):
    # The draw before the first timed one is available from warmup.
    cases = [
        (-rows[i - 1][1] < threshold_s * 1e9, rows[i][1] > 0)
        for rows in ranks
        for i in range(start, stop)
    ]
    alarms = sum(a for a, _ in cases)
    late = sum(b for _, b in cases)
    hits = sum(a and b for a, b in cases)
    return dict(
        threshold_s=threshold_s,
        deliveries=len(cases),
        late=late,
        alarms=alarms,
        hits=hits,
        precision=hits / alarms if alarms else None,
        recall=hits / late if late else None,
    )


def replay(ranks, depth, exposed):
    """Shift requests with the part of the longest wait exposed to all ranks.

    The trainer's previous update end approximates request time. Ready times
    use the measured offsets. A single serial producer starts when its prior
    draw finishes and a refill slot is available. Preserve measured offsets
    plus the change in that start time, even where the clock proxy is noisy.
    These assumptions are sensitivity tests, not a fit to worker service.
    """
    require(type(depth) is int and 12 <= depth <= 24 and 0 <= exposed <= 1)
    req = [list(accumulate((s / 1e9 for s, _, _ in rows), initial=0)) for rows in ranks]
    changed = [[] for _ in ranks]
    advances = [0.0] * len(ranks)
    shift = warm = 0.0
    late = 0
    prior_gap, refill_gap = [], []
    for i in range(200):
        old = new = 0.0
        for r, rows in enumerate(ranks):
            _, offset, duration = rows[i]
            lag, wait = offset / 1e9, duration / 1e9
            if i:
                prior_gap.append((rows[i - 1][0] - rows[i - 1][1] + offset) / 1e9)
            if i >= 12:
                prior = req[r][i - 1] + rows[i - 1][1] / 1e9
                slot = req[r][i - 12] + rows[i - 12][2] / 1e9
                refill_gap.append(req[r][i] + lag - slot)
                earlier = changed[r][i - depth] if i >= depth else 0.0
                advances[r] = max(prior, slot) - max(prior - advances[r], earlier)
            delay = max(0.0, lag + shift - advances[r])
            old = max(old, lag)
            new = max(new, delay)
            # Keep measured overhead after the batch is ready.
            changed[r].append(req[r][i] - shift + wait + (delay - max(lag, 0)))
            late += int(i >= 20 and delay > 0)
        shift += (old - new) * exposed
        if i == 19:
            warm = shift
    scenario = dict(
        depth=depth,
        exposed=exposed,
        late=late,
        warmup_saved_s=warm,
        timed_saved_ms=(shift - warm) * 1000 / 180,
    )
    if depth == 12 and exposed == 1:
        for key, gaps in (("prior", prior_gap), ("refill", refill_gap)):
            scenario[key] = dict(
                checks=len(gaps),
                violations=sum(g < 0 for g in gaps),
                min_gap_s=min(gaps),
            )
    return scenario


def analyze(record):
    ranks = verify(record)
    lead = [-lag / 1e9 for rows in ranks for _, lag, _ in rows[20:]]
    positive = [x for x in lead if x < 0]
    return dict(
        job=9516,
        depth=12,
        ranks=len(ranks),
        median_lead_s=median(lead),
        total_late_s=-math.fsum(positive),
        all=[warning(ranks, 20, 200, t) for t in (2, 4, 8, 12, 16)],
        halves=[warning(ranks, i, i + 90, 8) for i in (20, 110)],
        scenarios=[
            replay(ranks, d, f) for d in (12, 13, 14, 16, 20, 24) for f in (0.5, 1.0)
        ],
    )


if __name__ == "__main__":
    require(sys.argv[1:] in (["extract"], []))
    result = extract(Path.cwd()) if sys.argv[1:] else analyze(json.load(sys.stdin))
    print(json.dumps(result, allow_nan=False))
