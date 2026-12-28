"""Locate late inputs in the retained 384-token comparison, without rerunning it.

Stream --emit to PYTHONPATH=candidate/src python3 -BS - in the verified
campaign. Pass both exports through --check locally. Never subtract a
receiver wait from rank time as if the entire wait were on the critical path.
"""

import argparse
import hashlib
import inspect
import json
import math
import sys
from statistics import fmean, median, quantiles

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import paired_blocks, zip_index_retained
from scripts.openbind.profiling.hopper_checks import require, unique

SPEC = card.RETAINED_INDEX
PIN = "c14424b742d9787551e4eb3d7d04648be6d83c786ca3b554e0343569d78a3092"


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def collect(root, jobs, stamp):
    from scripts.openbind.profiling import compare_runs, queue_thread, zip_suffix
    from scripts.openbind.summarize import read_rank

    pair = zip_suffix.extract(root, *jobs)
    require(digest(pair) == stamp)
    arms = []
    for side, job in zip(("baseline", "candidate"), jobs, strict=True):
        attempt = compare_runs.attempt(root, side, zip_suffix.KEY)
        run = compare_runs.run_path(attempt)
        require((attempt / "id").read_text().strip() == str(job))
        ranks = []
        for rank in range(8):
            path = attempt / f"rank-{rank}/receiver.json"
            require(path.resolve(strict=True) == path and path.is_file())
            raw = json.loads(path.read_bytes(), object_pairs_hook=unique)
            queue_thread.check_record(raw, rank, count=200)
            require(raw["deliveries"]["prefetch"] == 12)
            draws = raw["deliveries"]["draws"]
            _, rows, _, timed = read_rank(
                run / f"metrics/rank-{rank:05d}.jsonl", rank, 8
            )
            require(timed == list(range(221, 401)))
            values = []
            for step, draw in zip(range(201, 401), draws, strict=True):
                require(draw["ordinal"] == step - 200)
                values.append(
                    [
                        rows[step]["seconds"],
                        draw["wait_ns"],
                        draw["ready_minus_request_ns"],
                    ]
                )
            ranks.append(values)
        arms.append(ranks)
    return dict(jobs=list(jobs), timing=stamp, arms=arms)


def timing():
    data = card.read(card.ROOT / f"{SPEC.timing}.json")
    require(SPEC.jobs == (10060, 10061))
    card.timing(SPEC, 384, data)
    return data


def emit():
    code = "\n".join(inspect.getsource(f) for f in (require, unique, digest, collect))
    return f"""import hashlib, json
from pathlib import Path
{code}
root = Path.cwd()
for name, stamp in (("plan.json", {zip_index_retained.PLAN!r}),
                    ("candidate/preflight/helpers", {zip_index_retained.HELPERS!r})):
    path = root / name
    require(path.resolve(strict=True) == path)
    require(hashlib.sha256(path.read_bytes()).hexdigest() == stamp)
result = collect(root, {SPEC.jobs!r}, {digest(timing())!r})
print(json.dumps(result, allow_nan=False))
"""


def validate_arm(ranks, totals, arm, warm=False):
    require(type(ranks) is list and len(ranks) == 8)
    wait, offset = [], []
    for rank, draws in enumerate(ranks):
        require(type(draws) is list and len(draws) == (20 if warm else 180))
        for seconds, ns, lag in draws:
            require(
                type(seconds) is float
                and 0 < seconds < math.inf
                and type(ns) is type(lag) is int
                and ns >= max(0, lag)
            )
            wait.append(ns / 1e6)
            offset.append(lag / 1e6)
        for i, block in enumerate(totals):
            require(math.fsum(x[0] for x in draws[i * 15 : i * 15 + 15]) == block[rank])
    receiver = arm["receiver"]["warmup" if warm else "timed"]
    elapsed = max(math.fsum(row[0] for row in rank) for rank in ranks)
    card.close(arm["warmup_seconds" if warm else "timed_seconds"], elapsed)
    require(
        len(wait) == receiver["deliveries"]
        and sum(x <= 0 for x in offset) == receiver["ready"]
    )
    for key, value in dict(
        wait_ms=fmean(wait),
        median_wait_ms=median(wait),
        p95_wait_ms=quantiles(wait, n=20, method="inclusive")[-1],
        max_wait_ms=max(wait),
        median_ready_minus_request_ms=median(offset),
    ).items():
        card.close(receiver[key], value)


def check(record):
    pair = timing()
    blocks = paired_blocks.verify(
        card.read(card.ROOT / f"{SPEC.timing}-blocks.json"), pair
    )
    require(
        record.keys() == {"jobs", "timing", "arms"}
        and record["jobs"] == list(SPEC.jobs)
        and all(type(j) is int for j in record["jobs"])
        and record["timing"] == digest(pair)
    )
    for ranks, totals, role in zip(
        record["arms"], blocks["rank_seconds"], SPEC.roles, strict=True
    ):
        validate_arm([r[:20] for r in ranks], [], pair[role], warm=True)
        validate_arm([r[20:] for r in ranks], totals, pair[role])
        full = max(math.fsum(row[0] for row in rank) for rank in ranks)
        card.close(pair[role]["all_updates_seconds"], full)
    raw = json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
    require(hashlib.sha256(raw.encode()).hexdigest() == PIN)
    return record


def partition(arms):
    """Partition elapsed seconds additively by averaging over all eight ranks."""
    ready, late = [], []
    for i in range(180):
        step = [[rank[i] for rank in arm] for arm in arms]
        delayed = {
            rank for ranks in step for rank, (_, _, ns) in enumerate(ranks) if ns > 0
        }
        a, b = (fmean(row[0] for row in ranks) for ranks in step)
        if not delayed:
            ready.append(a - b)
            continue
        leads = [
            [(-ranks[rank][2] / 1e9) for rank in sorted(delayed)] for ranks in step
        ]
        late.append((221 + i, sorted(delayed), *leads, a, b))
    total = sum(ready) + sum(a - b for *_, a, b in late)
    x, y = (fmean(math.fsum(d[0] for d in r) for r in arm) for arm in arms)
    card.close(total, x - y)
    return ready, late


def refill_slack(rows):
    """Latest refill minus earliest previous readiness, in seconds.

    Treat the request and the release of a new slot as inside the measured
    update. For delivery i, the slot is freed on draw i-12. Previous readiness
    equals request plus its signed offset. We can use opposite endpoints of
    the two enclosing updates without assuming exact within-update clocks.
    """
    bounds = []
    for i in range(12, len(rows)):
        gap = math.fsum(row[0] for row in rows[i - 11 : i - 1])
        bounds.append(-gap - rows[i - 1][2] / 1e9)
    return bounds


def replay(arm, depth, speed=0, exposure=1):
    """How much earlier might the trial finish with the same ordered inputs?"""
    require(12 <= depth <= 24 and 0 <= speed < 1 and 0 < exposure <= 1)
    requests = [0.0] * 8
    old_end = [[] for _ in arm]
    new_end = [[] for _ in arm]
    previous = [(0, 0)] * 8
    lead = 0.0
    for i in range(200):
        old_wait = new_wait = 0.0
        for rank, rows in enumerate(arm):
            seconds, delay, offset = rows[i]
            lag = offset / 1e9
            overhead = delay / 1e9 - max(0, lag)
            q = requests[rank]
            new_q = q - lead
            ready = q + lag
            arrival = ready
            if i >= 12:
                before, start = previous[rank]
                service = ready - max(before, old_end[rank][i - 12])
                if service < 0:
                    raise ValueError(
                        f"Rank {rank} step {i + 201} implied {service:.3f} s service"
                    )
                require(new_q >= new_end[rank][-1])
                if i >= depth:
                    start = max(start, new_end[rank][i - depth])
                arrival = start + service * (1 - speed)
            previous[rank] = ready, arrival
            old_end[rank].append(max(q, ready) + overhead)
            new_end[rank].append(max(new_q, arrival) + overhead)
            old_wait = max(old_wait, lag)
            new_wait = max(new_wait, arrival - new_q)
            requests[rank] += seconds
        lead += exposure * (old_wait - new_wait)
    return lead


def sensitivity(arm, trial):
    """Compare service and depth under the same exposure assumptions."""
    slack = refill_slack(arm[3])
    require(len(slack) == 188)
    lines = [
        "",
        "## Would earlier refill help?",
        "",
        "Assume one ordered producer per rank. Its next delivery can start "
        "after both the previous batch is ready and the next slot is freed. "
        "If the receiver requests and refills within the enclosing update, "
        "we can compare the latest possible refill with the earliest previous "
        "readiness. This includes all 20 warmup updates.",
        "",
        f"On rank 3 in the trial, {sum(s <= 0 for s in slack)} of 188 refills "
        "would already be early enough. Even crediting every ambiguous interval "
        f"gives at most {sum(max(0, s) for s in slack):.2f} s for advancing "
        "that producer at fixed service time and unchanged initial deliveries. "
        "This bound applies only to the model. CPU work and IPC can overlap.",
        "",
        "For a point estimate, place requests at update start, refill at "
        "receiver return and keep the first 12 deliveries fixed. Infer remaining "
        "service time after the later prerequisite. Move all future requests by "
        "the change in the largest positive delay across ranks, either in full "
        "or by half. Keep receiver handling overhead fixed. The service scenarios "
        "shorten each inferred interval, including worker and IPC time, by the "
        "stated fraction.",
        "",
        "All inferred service intervals were positive for the indexed run. "
        "In the control this approximation reverses the order of two arrivals "
        "on rank 7 at update 219 by 0.111 s. The receiver logged relative "
        "offsets. Treat this as a sensitivity test on the "
        "indexed job alone.",
        "",
        "Projected seconds saved across the 200 indexed updates, before extra "
        "startup cost. A 1% gain over the indexed job needs "
        f"{trial / 101:.2f} s.",
        "",
        "| Depth | Exposed | Same service | 1% shorter | 2% shorter |",
        "|---:|---:|---:|---:|---:|",
    ]
    for depth in (12, 16):
        for exposure in (0.5, 1):
            gains = [replay(arm, depth, s, exposure) for s in (0, 0.01, 0.02)]
            lines.append(
                f"| {depth} | {exposure:.0%} | "
                + " | ".join(f"{round(g, 2) or 0:.2f}" for g in gains)
                + " |"
            )
    return lines + [
        "",
        "Defer a depth-only replay. Measure worker preparation, decompression, "
        "IPC and distribution of heavy draws on ranks 2 and 3 before investing "
        "in another 384-token input change.",
    ]


def report(record):
    pair = timing()
    arms = check(record)["arms"]
    ready, late = partition([[r[20:] for r in arm] for arm in arms])
    a, b = card.timing(SPEC, 384, pair)
    ledger = card.allocations(card.ROOT)
    require(card.allocation_line(SPEC, pair, ledger.copy()))
    control, trial = (ledger[j]["elapsed_s"] for j in SPEC.jobs)
    loss = sum(y - x for *_, x, y in late)
    cost = 1000 * (b.seconds * b.gpu - a.seconds * a.gpu) / 100
    outside = trial - control + 180 * (a.seconds - b.seconds)
    threshold = 1000 * (control / 101 + outside) / 180
    lines = [
        "# Late inputs in the retained 384-token trial",
        "",
        f"[10060 → 10061]({SPEC.timing}.json) used one eight-H100 worker, "
        "depth 12 and retained the final 16 blocks in both arms. Only the "
        "trial batched indexing checks. Both processed 494,281 timed valid tokens.",
        "",
        f"**Measured** throughput rose {a.rate:.1f} → {b.rate:.1f} valid tokens/s "
        f"({a.seconds / b.seconds - 1:+.2%}) and "
        f"{control / trial - 1:+.2%} across "
        "[complete jobs](scorecard-allocations.json) "
        f"({control} → {trial} s). The trial won 10 of 12 "
        f"[timing blocks]({SPEC.timing}-blocks.json). The observed "
        f"{1000 * (a.seconds - b.seconds):.2f} ms saved per update fell below "
        f"the [61.86–62.07 ms projection](zip-index-384-transfer.md). "
        f"At the measured costs outside the timed window, 1% over the allocation "
        f"needed {threshold:.2f} ms/update.",
        "",
        f"On the {len(ready)} updates where every input was ready on both arms, "
        f"the trial saved {sum(ready):.2f} s ({1000 * fmean(ready):.1f} ms/update). "
        f"It lost {loss:.2f} s on the {len(late)} updates with at least one late "
        f"input. That consumed {loss / sum(ready):.1%} of the first group's saving.",
        "",
        "This partition uses mean rank duration, which adds across updates. "
        "Official throughput uses the slowest cumulative rank. Faster training "
        "can itself drain a queue. Selecting only ready updates would bias "
        "the result, and subtracting the waits would assume they were fully exposed.",
        "",
        f"[Receiver clocks]({SPEC.timing}-waits.json) show seconds of advance "
        "at the delayed rank. Negative means late. Update duration averages all ranks.",
        "",
        "| Update | Rank | Control lead s | Trial lead s | Control s | Trial s "
        "| Saved s |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for step, ranks, old, new, x, y in late:
        cols = [", ".join(map(str, ranks))]
        cols.extend(", ".join(f"{s:+.3f}" for s in col) for col in (old, new))
        lines.append(
            f"| {step} | " + " | ".join(cols) + f" | {x:.3f} | {y:.3f} | {x - y:+.3f} |"
        )
    lines.extend(
        [
            "",
            f"GPU activity was {a.gpu:.2f} → {b.gpu:.2f}% and mean gauge power "
            f"{a.watts:.1f} → {b.watts:.1f} W/GPU. Multiplying wall time by activity "
            f"estimates {cost:.1f} ms more active time per update and "
            f"{cost + 1000 * (a.seconds - b.seconds):.1f} ms less idle time. "
            "Collective waits count toward activity. The observations cannot identify "
            "how much of this change was useful arithmetic.",
            "",
            "The four late trial deliveries on rank 3 coincide with the two losing "
            "blocks. The 1% target for another change uses the indexed job as "
            "its baseline.",
        ]
    )
    lines.extend(sensitivity(arms[1], trial))
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--emit", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--report", action="store_true")
    args = cli.parse_args()
    if args.emit:
        print(emit(), end="")
    else:
        data = json.load(sys.stdin, object_pairs_hook=unique)
        if args.report:
            print(report(data))
        else:
            print(json.dumps(check(data), separators=(",", ":"), allow_nan=False))
