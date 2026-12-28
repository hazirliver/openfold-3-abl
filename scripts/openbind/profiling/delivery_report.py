"""Read a private depth-12 diagnostic and model ordered preparation.

From its campaign root, feed this file to PYTHONPATH=candidate/src python3
-BS - BASELINE_JOB INDEXED_JOB. The output contains only relative durations,
aggregate counts and resource levels. The fixed-demand simulation measures
late delivery, without converting it to a training speedup.
"""

import argparse
import bisect
import heapq
import json
import math
from pathlib import Path
from statistics import fmean, median

FEATURES = ("structure", "msa", "template", "loss")
DEPTH = 12
STEPS = 200


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _ns(*values):
    require(all(type(x) is int and x >= 0 for x in values), "Expected nanoseconds")


def _ordered(*values):
    _ns(*values)
    require(list(values) == sorted(values), "Out-of-order clocks")


def merge(producers, consumers, draws):
    """Reconcile every handoff with the independent receiver receipt."""
    require(len(producers) == len(consumers) == len(draws) == STEPS, "Short replay")
    ready = [item["ready"] for item in consumers]
    _ordered(*ready)
    rows = []
    previous = received = 0
    for i, (p, c, draw) in enumerate(zip(producers, consumers, draws, strict=True)):
        require(
            p["ordinal"] == c["ordinal"] == draw["ordinal"] == i + 1
            and c["received"] - c["request"] == draw["wait_ns"]
            and c["ready"] - c["request"] == draw["ready_minus_request_ns"]
            and c["cpu_unpinned"] == draw["cpu_unpinned"] > 0,
            "Inconsistent receiver evidence",
        )
        _ordered(c["submit"], c["submitted"])
        _ordered(
            max(c["submit"], previous),
            p["start"],
            p["sampled"],
            p["collate"],
            p["done"],
            c["ready"],
            c["received"],
        )
        _ordered(received, c["request"], c["received"], c["transfer"], c["transferred"])
        if i >= DEPTH:
            release = consumers[i - DEPTH]
            _ordered(
                release["request"], c["submit"], c["submitted"], release["received"]
            )
        else:
            _ordered(c["submit"], consumers[0]["request"])
        previous, received = p["done"], c["received"]
        gpu = c["transfer_stream_ms"]
        require(
            type(gpu) in (float, int) and math.isfinite(gpu) and gpu >= 0,
            "Invalid transfer interval",
        )
        stages = {k: p[k + "_ns"] for k in FEATURES}
        _ns(*stages.values(), p["cpu_ns"], p["gc_ns"], *p["archive"].values())
        other = p["sampled"] - p["start"] - sum(stages.values())
        _ns(other)
        before, after = p["before"], p["after"]
        faults = {
            k: after[k] - before[k]
            for k in ("minor", "major", "involuntary", "voluntary")
        }
        _ns(*faults.values())
        queue = bisect.bisect_right(ready, c["request"]) - i
        require(0 <= queue <= DEPTH, "Invalid queue occupancy")
        # Partition lateness at the rank. A later transfer is a different cost.
        cuts = [c["request"]]
        for t in (p["start"], p["sampled"], p["done"], c["ready"]):
            cuts.append(max(c["request"], t))
        late = dict(
            zip(
                ("backlog", "features", "collation", "handoff"),
                (b - a for a, b in zip(cuts, cuts[1:])),
                strict=True,
            )
        )
        require(
            sum(late.values()) == max(0, draw["ready_minus_request_ns"]),
            "Inconsistent lateness",
        )
        rows.append(
            dict(
                step=i + 201,
                # Relative to this worker's first start. Keep clock origins private.
                submit_ns=c["submit"] - producers[0]["start"],
                request_ns=c["request"] - producers[0]["start"],
                start_ns=p["start"] - producers[0]["start"],
                queue=queue,
                lead_ns=c["request"] - c["ready"],
                wait_ns=draw["wait_ns"],
                late_ns=late,
                stages_ns=stages,
                service_ns=p["done"] - p["start"],
                cpu_ns=p["cpu_ns"],
                gc_ns=p["gc_ns"],
                other_ns=other,
                collation_ns=p["done"] - p["collate"],
                handoff_ns=c["ready"] - p["done"],
                archive=p["archive"],
                transfer_host_ns=c["transferred"] - c["transfer"],
                transfer_stream_ms=gpu,
                cpu_migrated=int(before["cpu"] != after["cpu"]),
                affinity=after["affinity"],
                peak_kib=after["peak_kib"],
                shm_free=after["shm_free"],
                faults=faults,
            )
        )
    return rows


def simulate(producers, consumers, workers):
    """Hold requests and release times fixed. Add capacity, never lookahead."""
    require(type(workers) is int and workers in (1, 2), "Expected one or two workers")
    # Give every simulator worker the measured startup cost. No second
    # worker may serve a draw before the real producer first came online.
    first = producers[0]["start"]
    free = [first] * workers
    last_ready, previous = 0, first
    waits = []
    for p, c in zip(producers, consumers, strict=True):
        gap = p["start"] - max(c["submit"], previous)
        _ns(gap)
        begin = max(heapq.heappop(free), c["submit"]) + gap
        stop = begin + p["done"] - p["start"]
        heapq.heappush(free, stop)
        previous = p["done"]
        last_ready = max(last_ready, stop + c["ready"] - p["done"])
        if workers == 1:
            require(last_ready == c["ready"], "One-worker replay drift")
        waits.append(max(0, last_ready - c["request"]))
    return waits


def describe(rows):
    require(bool(rows), "Empty delivery sample")
    return dict(
        draws=len(rows),
        median_service_ms=median(row["service_ns"] for row in rows) / 1e6,
        mean_cpu_ms=fmean(row["cpu_ns"] for row in rows) / 1e6,
        mean_stages_ms={
            name: fmean(row["stages_ns"][name] for row in rows) / 1e6
            for name in FEATURES
        },
        mean_handoff_ms=fmean(row["handoff_ns"] for row in rows) / 1e6,
        mean_transfer_host_ms=fmean(row["transfer_host_ns"] for row in rows) / 1e6,
        mean_transfer_stream_ms=fmean(row["transfer_stream_ms"] for row in rows),
        max_peak_kib=max(row["peak_kib"] for row in rows),
        min_shm_free=min(row["shm_free"] for row in rows),
    )


def summarize(ranks):
    require(len(ranks) == 8 and all(len(r) == STEPS for r in ranks), "Short rank panel")
    timed = [(i, r) for i, rank in enumerate(ranks) for r in rank[20:]]
    private = {"submit_ns", "request_ns", "start_ns"}
    late = [
        dict(rank=i, **{k: v for k, v in r.items() if k not in private})
        for i, r in timed
        if r["lead_ns"] < 0
    ]
    # This is a sum of per-update maxima across the ranks. It measures
    # concurrent late supply, without assuming full exposure on the GPU.
    sums = {}
    for n in (1, 2):
        delays = [
            max(r[f"wait_{n}_ns"] for r in step) for step in zip(*ranks, strict=True)
        ]
        sums[n] = sum(delays[20:]) / 1e9
    return dict(
        timed=describe([r for _, r in timed]),
        late=late,
        late_updates=len({r["step"] for r in late}),
        fixed_request_max_lateness_s=sums,
        late_rank_seconds={
            key: sum(r["late_ns"][key] for r in late) / 1e9
            for key in ("backlog", "features", "collation", "handoff")
        },
    )


def arm(root, side):
    """Read one completed producer replay, after the worker proof has passed."""
    from scripts.openbind.profiling import compare_runs, queue_thread, zip_suffix

    attempt = compare_runs.attempt(root, side, zip_suffix.KEY)
    ranks = []
    for rank in range(8):
        directory = attempt / f"rank-{rank}"

        def read(name, directory=directory):
            path = directory / (name + ".json")
            require(path.resolve(strict=True) == path, "Linked clock source")
            return zip_suffix.graph.read(path)

        receipt = read("receiver")
        queue_thread.check_record(receipt, rank, count=STEPS)
        producers, consumers = read("producer"), read("consumer")
        rows = merge(producers, consumers, receipt["deliveries"]["draws"])
        for n in (1, 2):
            waits = simulate(producers, consumers, n)
            for row, wait in zip(rows, waits, strict=True):
                row[f"wait_{n}_ns"] = wait
        ranks.append(rows)
    return dict(summary=summarize(ranks), rows=ranks)


def collect(root, jobs):
    from scripts.openbind.profiling import zip_suffix

    plan = zip_suffix.graph.read(root / "plan.json")
    require("delivery_probe_sha256" in plan, "Need instrumented replay")
    pair = zip_suffix.extract(root, *jobs)
    result = dict(jobs=list(jobs), pair=pair)
    for side in ("baseline", "candidate"):
        result[side] = arm(root, side)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("jobs", type=int, nargs=2)
    print(json.dumps(collect(Path.cwd(), cli.parse_args().jobs), allow_nan=False))
