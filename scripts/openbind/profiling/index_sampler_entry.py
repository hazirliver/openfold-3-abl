"""Compare queued work at sampler entry and return in three 768 profiles.

Use --emit JOB and --check JOB as for index_phase_windows, retaining only
relative nanoseconds for the host and its calibrated current stream.
"""

import argparse
import inspect
import json
import sys
from statistics import fmean, median

from scripts.openbind.profiling import index_phase_report as phase
from scripts.openbind.profiling import index_phase_windows as audit
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.tpf_dual_power import digest

STEM = "index-sampler-entry"
PINS = {
    9718: "a71bac5725431e585bef7720de73fda9027af22b11674b1d7e76db850bfa3685",
    9723: "4e5c9304d5941b0177e36a0b94b8f73e70e8fe728986bb6efb58798b2d890afb",
    10007: "9e8570980e8f6b1c0335a720336547ebcedf410fdb9c078dec8c9b4c84afc965",
}


def entry(records):
    """Group by rank and withhold the absolute host and device clocks."""
    from scripts.openbind.profiling import phase_clock

    by_rank = []
    for record in records:
        phase_clock.validate(record)
        rows = [s for s in record["spans"] if s["label"] == "sample_diffusion"]
        require([s["step"] for s in rows] == list(range(221, 245)))
        times = []
        for row in rows:
            x, y = row["host_ns"]
            a, b = (phase_clock.host_ns(record, t) for t in row["cuda_ms"])
            require(a < b and x < y)
            times.append([a - x, b - y, y - x])
        by_rank.append(times)
    return by_rank


def emit(job):
    code = audit.emit(job)
    anchor = "        windows=windows(folder, records, proof),"
    require(code.count(anchor) == code.count("def extract(") == 1)
    code = code.replace("def extract(", inspect.getsource(entry) + "\ndef extract(")
    code = code.replace(anchor, anchor + "\n        entry=entry(records),")
    compile(code, "entry", "exec")
    return code


def reconcile(records, intervals):
    require(type(records) is list and len(records) == 8)
    for rank, rows in enumerate(records):
        require(type(rows) is list and len(rows) == 24)
        for i, row in enumerate(rows):
            require(
                type(row) is list and len(row) == 3 and all(type(v) is int for v in row)
            )
            start, stop, host = row
            require(
                0 < host < 60 * 10**9
                and 0 < intervals[i][rank] == host + stop - start
                and min(start, stop) > -(10**8)
                and max(start, stop) < 60 * 10**9
            )


def check(data, job, candidate=False):
    require(
        type(job) is int
        and job in PINS
        and type(data) is dict
        and data.keys() == {"job", "windows", "rank_ns"}
        and type(data["job"]) is int
        and data["job"] == job
        and data["windows"] == audit.PINS[job]
    )
    windows, _ = phase.read(job)
    reconcile(data["rank_ns"], windows["intervals_ns"][phase.SAMPLE])
    require(digest(data) == PINS[job] or (candidate is True and not PINS[job]))
    return data


def extract(raw, job, candidate=False):
    windows = audit.extract({k: v for k, v in raw.items() if k != "entry"}, job)
    return check(
        dict(job=job, windows=digest(windows), rank_ns=raw["entry"]), job, candidate
    )


def advance(offsets, rank_ns, fraction, steps=phase.STEPS):
    """Preserve the old final arrivals except for the estimated overlap."""
    projected = []
    for step in steps:
        i = step - 221
        net = [max(0, rank[i][0] - rank[i][1]) for rank in rank_ns]
        projected.append(phase.advance(offsets[i], net, fraction))
    return fmean(projected)


def report():
    target = (
        phase.side("index-adds-768-pair")["fused"]["seconds_per_update"] * 1000 / 101
    )
    lines = [
        "# Does sampling still start behind earlier GPU work?",
        "",
        "A host marker begins immediately before it records a CUDA event. "
        "The entry delay measures how much later that event executes on the "
        "current stream. It can include queued GPU operations, waits and clock "
        "error. Each job covers 24 updates and eight ranks at 768 tokens.",
        "",
        "| Job | Host ms | Stream ms | Entry mean ms | Entry median ms | "
        "Exit mean ms | Maximum absolute drift ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    results = []
    for job in PINS:
        ref = audit.reference(job)
        data = check(audit.budget.card.read(audit.ROOT / f"{STEM}-{job}.json"), job)
        records = data["rank_ns"]
        entry, exit_delay, host = zip(
            *(row for rank in records for row in rank), strict=True
        )
        timing, offsets = phase.read(job)
        stream = timing["phases"][phase.SAMPLE]["seconds"] * 1000 / 192
        audit.budget.card.close(
            fmean(host) / 1e6 - stream, (fmean(entry) - fmean(exit_delay)) / 1e6
        )
        lines.append(
            f"| [{job}]({STEM}-{job}.json) | {fmean(host) / 1e6:.2f} | "
            f"{stream:.2f} | {fmean(entry) / 1e6:.2f} | "
            f"{median(entry) / 1e6:.2f} | {fmean(exit_delay) / 1e6:.3f} | "
            f"{ref['max_abs_drift_ms']:.3f} |"
        )

        def saving(f, positions=offsets, values=records):
            return advance(positions, values, f)

        fraction = phase.required(saving, target)
        require(fraction is not None)
        results.append(
            f"| {job} | {saving(0.50):.2f} | {saving(0.75):.2f} | "
            f"{saving(1):.2f} | {advance(offsets, records, 1, phase.OMIT):.2f} | "
            f"{fraction:.1%} |"
        )
    lines.extend(
        [
            "",
            "## What if the host could submit work earlier?",
            "",
            "Host duration minus stream duration equals the entry delay minus the "
            "exit delay for every recorded interval. That difference is timing "
            "headroom to investigate. It includes real device work which still "
            "has to run. Assume we overlap a fraction of the positive difference "
            "on each rank, then select the last arrival at gradient sync again. "
            "Everything else stays fixed. The table shows projected savings in "
            "ms/update for the 23 complete intervals ending at 222–244.",
            "",
            "| Job | 50% | 75% | 100% | 100% omitting 240–241 | Needed for 1% |",
            "|---|---:|---:|---:|---:|---:|",
            *results,
            "",
            f"The threshold uses {target:.2f} ms from the [clean 9981 reference]"
            "(index-adds-768-pair.json). Only near-complete overlap qualifies in "
            "this scenario. Any extra wait consumes part of that saving. The "
            "[earlier submission model](stack-sampler-queue.md) highlights why "
            "eliminating one host check may merely move the wait. The two models "
            "address the same opportunity and cannot be added.",
            "",
            "A trial should include preparation before the marker and monitor the "
            "following phase through gradient synchronization. Starting with a "
            "device-wide synchronization would erase the measured queue. Verify "
            "real inputs and replay before measuring throughput.",
        ]
    )
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    for name in ("emit", "check", "candidate-digest"):
        group.add_argument("--" + name, type=int, choices=PINS)
    group.add_argument("--report", action="store_true")
    args = cli.parse_args()
    if args.report:
        print(report())
        return
    if args.emit:
        print(emit(args.emit))
        return
    row = json.load(sys.stdin, object_pairs_hook=unique)
    if args.check:
        print(
            json.dumps(extract(row, args.check), allow_nan=False, separators=(",", ":"))
        )
    else:
        print(digest(extract(row, args.candidate_digest, candidate=True)))


if __name__ == "__main__":
    main()
