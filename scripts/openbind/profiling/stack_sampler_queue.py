"""Estimate how long earlier CUDA submissions could survive the next scalar read.

Repeat the stack_sampler_sync trace and validate ordered single-stream
execution after the initial scalar transfer. Export only intervals and
totals for each of the 81 reads. No device or cluster topology identifiers.
"""

import argparse
import inspect
import json
import sys
from bisect import bisect_right
from collections import defaultdict
from statistics import fmean

from scripts.openbind.profiling import stack_kernels as sk
from scripts.openbind.profiling import stack_sampler_sync as base
from scripts.openbind.profiling.hopper_checks import unique
from scripts.openbind.profiling.stack_patterns import check, fingerprint
from scripts.openbind.profiling.stack_sampler_sync import PHASE, capture_reads
from scripts.openbind.profiling.stack_sampler_sync import PIN as PREVIOUS

PIN = "e8e0525684427f8be4d5338b77714094a932d0b90f2e3e6582d97c538601057a"


def spans(key, api, gpu, ref):
    """Each DtoH copy must close one segment of a single launch stream."""
    begin, end, step, _ = key
    slots = {}
    waits = []
    for a, b, cid, kind in api:
        if kind == "sync":
            waits.append((a, b))
        else:
            check(cid not in slots or slots[cid] == len(waits))
            slots[cid] = len(waits)
    check(len(waits) == 81)
    taken = set()
    streams = set()
    cost = [0] * 82
    gaps = []
    last = begin
    prev = begin
    for a, b, cid, stream_id, dtoh in sorted(gpu):
        if cid not in slots:
            check(not gaps)
            continue
        index = slots[cid]
        check(cid not in taken and index == len(gaps) and last <= a < b <= end)
        taken.add(cid)
        streams.add(stream_id)
        cost[index] += b - a
        last = b
        if dtoh:
            x, y = waits[index]
            check(
                x <= b <= y
                and b - a == ref["rows"][index][1]
                and y - x == ref["rows"][index][3]
            )
            gaps.append(b - prev - cost[index])
            prev = b
    check(len(streams) == 1 and len(gaps) == 81 and all(x > 0 for x in cost))
    # No lead before the initial read. Its interval can include queued
    # work from before the host marker. Subtract that work from idle time.
    gaps[0] -= ref["prior_ns"]
    gaps.append(end - prev - cost[-1])
    check(min(gaps) >= 0 and sum(gaps) == ref["gap_ns"])
    check(sum(cost) == ref["current_ns"])
    return dict(step=step, calls=len(taken), duration_ns=cost, idle_ns=gaps)


def queues(db, expected):
    # Keep the full source and adjacency checks in the earlier independent reader.
    result = capture_reads(db, expected)
    check(fingerprint(result) == PREVIOUS)
    names = sk.capture(db)
    tid, parts, _, _, _ = sk.markers(db, names)
    samples = [p for p in parts if p[3] == PHASE]
    starts = [p[0] for p in samples]
    api = defaultdict(list)
    gpu = defaultdict(list)
    for a, b, thread, cid, kind, status, _ in sk.host_calls(db, names):
        i = bisect_right(starts, a) - 1
        if i >= 0 and a < samples[i][1]:
            check(thread == tid and status == 0)
            api[i].append((a, b, cid, kind))
    for label in ("KERNEL", "MEMCPY", "MEMSET"):
        flag = "copyKind" if label == "MEMCPY" else "NULL"
        table = sk.KIND + label
        sql = f"SELECT start,end,correlationId,streamId,{flag} FROM {table}"
        for a, b, cid, stream_id, copy in db.execute(sql):
            i = max(0, bisect_right(starts, a) - 1)
            while i < len(samples) and starts[i] < b:
                if a < samples[i][1]:
                    gpu[i].append((a, b, cid, stream_id, copy == 2))
                i += 1
    return dict(
        job=9359,
        source=PREVIOUS,
        updates=[
            spans(p, api[i], gpu[i], result["updates"][i])
            for i, p in enumerate(samples)
        ],
    )


def emit():
    code = base.emit()
    anchor = "def stream(expected):"
    old = "row = capture_reads(db, expected)"
    check(code.count(anchor) == code.count(old) == 1)
    helper = (
        f"PREVIOUS={base.PIN!r}\n"
        + inspect.getsource(spans)
        + "\n"
        + inspect.getsource(queues)
    )
    code = code.replace(anchor, helper + "\n" + anchor).replace(
        old, "row = queues(db, expected)"
    )
    compile(code, "sampler_queue", "exec")
    return code


def reference():
    root = base.evidence.audit.ROOT
    return base.validate(
        json.loads(
            (root / "stack-sampler-sync.json").read_bytes(), object_pairs_hook=unique
        )
    )


def validate(data, *, candidate=False):
    ref = reference()
    check(
        type(data) is dict
        and data.keys() == {"job", "updates", "source"}
        and type(data["job"]) is int
        and data["job"] == 9359
        and data["source"] == base.PIN
        and type(data["updates"]) is list
        and len(data["updates"]) == 5
    )
    for row, original in zip(data["updates"], ref["updates"], strict=True):
        check(
            type(row) is dict
            and row.keys() == {"step", "calls", "duration_ns", "idle_ns"}
            and type(row["step"]) is int
            and row["step"] == original["step"]
            and type(row["calls"]) is int
            and row["calls"] > 81
        )
        for key, truth, minimum in (
            ("duration_ns", "current_ns", 1),
            ("idle_ns", "gap_ns", 0),
        ):
            seq = row[key]
            check(
                type(seq) is list
                and len(seq) == 82
                and all(type(t) is int and t >= minimum for t in seq)
                and sum(seq) == original[truth]
            )
        check(
            all(row["duration_ns"][i] >= r[1] for i, r in enumerate(original["rows"]))
        )
    total = base.evidence.side("stack-compile-768-kernels")["phases"][base.PHASE][
        "calls"
    ]
    check(sum(r["calls"] for r in data["updates"]) == total)
    check(fingerprint(data) == PIN or (candidate is True and not PIN))
    return data


def lead(waits, gaps, skipped):
    """Fixed GPU work, fixed gaps between submissions, no removed copies.

    Let a launch become ready H ns earlier and its predecessor finish P ns
    earlier. Its completion advances by min(H, P + preceding device gap).
    All work from one scalar completion to the next has the same H. A kept
    wait returns after the same delay from its copy's completion.
    """
    check(
        len(gaps) == len(waits) + 1
        and len(waits) > 0
        and all(type(x) is int and x > 0 for x in waits)
        and all(type(x) is int and x >= 0 for x in gaps)
        and all(type(i) is int and 0 <= i < len(waits) for i in skipped)
    )
    host = device = 0
    for i, wait in enumerate(waits):
        device = min(host, device + gaps[i])
        if i in skipped:
            host += wait
        else:
            host = device
    return min(host, device + gaps[-1])


def estimates(data):
    updates = validate(data)["updates"]
    samples = reference()["updates"]

    def run(skipped):
        return [
            lead([r[3] for r in base_row["rows"]], row["idle_ns"], skipped) / 1e6
            for base_row, row in zip(samples, updates, strict=True)
        ]

    prefixes = [run(range(n)) for n in range(82)]
    check(prefixes[0] == [0] * 5)
    for series in zip(*prefixes, strict=True):
        check(list(series) == sorted(series))
    return prefixes, run(range(1, 81)), run(range(2, 81))


def report(data):
    prefix, later, rest = estimates(data)
    target = (
        base.evidence.side("index-adds-768-pair")["fused"]["seconds_per_update"]
        * 1000
        / 101
    )
    crossing = next(n for n, p in enumerate(prefix) if fmean(p) >= target)
    all_five = next(n for n, p in enumerate(prefix) if min(p) >= target)
    lines = [
        "# Can earlier CPU submissions survive the next scalar read?",
        "",
        f"Skipping just the first wait projects **{fmean(prefix[1]):.2f} ms** "
        "earlier completion of the sampling marker. Preserving that wait and "
        f"skipping the next 80 projects **{fmean(later):.2f} ms**. With the first "
        f"two waits intact the estimate drops to **{fmean(rest):.2f} ms**.",
        "",
        "## What the trace establishes",
        "",
        "The [five updates](stack-sampler-queue.json) on rank zero of job 9359 "
        "each have 81 reads on a single submission thread. Device operations "
        "inside the sampler were serialized on one stream. Each copy closes its "
        "group of submissions before a host synchronization. Earlier work ended "
        "by the first read. Every interval reconciles with the [copy and sync "
        "timings](stack-sampler-sync.md) and the full "
        "[trace](stack-compile-768-kernels.md).",
        "",
        "## Estimated advance at the sampling boundary",
        "",
        "These scenarios skip consecutive synchronization waits from marker "
        "entry. They retain the copies, GPU work, and all other host costs. "
        "The first read is followed by 20 groups of four reads. Values are "
        "milliseconds across five profiled updates.",
        "",
        "| Initial waits skipped | Minimum | Mean | Maximum |",
        "|---:|---:|---:|---:|",
    ]
    for n in sorted({0, 1, 2, 5, 9, 13, 17, 21, 25, 81, crossing, all_five}):
        values = prefix[n]
        lines.append(
            f"| {n} | {min(values):.2f} | {fmean(values):.2f} | {max(values):.2f} |"
        )
    lines.extend(
        [
            "",
            f"The [newer timing reference](index-adds-768-pair.json) needs "
            f"{target:.2f} ms saved for 1% more throughput. As a screening threshold "
            f"this takes {crossing} consecutive waits on average or {all_five} in "
            "all five traces. The historical CPU schedule, profiler overhead and "
            "rank assignment limit transfer to a clean run. The model grants free "
            "access to data that the CPU may actually require. It ignores any cost "
            "before the marker and any waiting after it.",
            "",
            "The model starts with zero advance on both host and device. Between "
            "copies the GPU can advance by the smaller of the host advance and its "
            "previous advance plus recorded gaps. At a skipped wait, the host "
            "advance increases by the recorded wait duration. A retained wait "
            "returns after a fixed delay from device completion and absorbs any "
            "excess host advance. The last interval includes the remaining device "
            "work and time to marker end.",
            "",
            "Defer a change confined to one read or to the repeated reads alone. "
            "Before testing an uninterrupted prefix on hardware, establish which "
            "values are available without a host round trip. Include preparation "
            "time and any resulting wait at the next boundary in the decision.",
        ]
    )
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for name in ("emit", "candidate-digest", "check", "report"):
        mode.add_argument("--" + name, action="store_true")
    args = cli.parse_args()
    if args.emit:
        print(emit())
        return
    data = validate(
        json.load(sys.stdin, object_pairs_hook=unique), candidate=args.candidate_digest
    )
    if args.report:
        print(report(data))
    elif args.candidate_digest:
        print(fingerprint(data))
    else:
        print(json.dumps(data, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
