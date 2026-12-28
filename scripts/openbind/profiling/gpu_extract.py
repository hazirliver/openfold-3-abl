"""Read-only GPU path aggregation. Review names before release."""

import argparse
import bisect
import heapq
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from scripts.openbind.profiling.nsys_extract import (
        COPY,
        KIND,
        LAUNCH,
        MASK,
        TAG,
        TYPES,
        Ranges,
        group,
        select,
    )
else:
    from nsys_extract import COPY, KIND, LAUNCH, MASK, TAG, TYPES, Ranges, group, select

BIN = 10_000_000


def clean(name):
    raw = (
        re.sub(
            r"^(?:void|static|__global__) +",
            "",
            name.replace("(anonymous namespace)::", "").replace("<unnamed>::", ""),
        )
        .split("<")[0]
        .split("(")[0]
        .strip()
    )
    return (
        raw if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.$: ]{0,180}", raw) else "unresolved"
    )


def labels(threads, tid, t):
    if tid not in threads:
        return ()
    tree = threads[tid]
    i = bisect.bisect_right(tree.starts, t) - 1
    path = []
    while i >= 0:
        if tree.ends[i] > t:
            path.append(tree.labels[i])
        i = tree.parents[i]
    return tuple(reversed(path))


def dump(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":")) + "\n")


def nsys(file, destination=None, expected_rank=None):
    db = sqlite3.connect(file.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    names = dict(select(db, "StringIds", ["id", "value"]))
    marks = defaultdict(list)
    starts = {}
    for a, b, tid, txt, key in select(
        db, "NVTX_EVENTS", ["start", "end", "globalTid", "text", "textId"]
    ):
        match = TAG.fullmatch(txt or names.get(key) or "")
        if not match or a is None or b is None or a >= b:
            continue
        step, rank, _, direction, phase = match.groups()
        if expected_rank is not None and int(rank) != expected_rank:
            raise ValueError("Unexpected rank")
        marks[tid].append((a, b, (direction, group(phase))))
        if phase == "ema":
            assert int(step) not in starts
            starts[int(step)] = a
    (pid,) = {tid & MASK for tid in marks}
    first, last = (233, 237) if 233 in starts else (320, 323)
    case = (
        destination
        or {
            "native-384": "S02",
            "triton-384": "S03",
            "cueq-640": "S04",
            "cueq-768": "S05",
            "cueq-384": "S07" if rank == "1" else "S06" if first == 320 else "S01",
        }[file.parents[1].name.split("-nsys")[0]]
    )
    threads = {tid: Ranges(v) for tid, v in marks.items()}
    lo, hi = starts[first], starts[last + 1]
    links = {}
    issued = {}
    for table in ("RUNTIME", "DRIVER"):
        for a, _b, tid, cid, key in select(
            db, KIND + table, ["start", "end", "globalTid", "correlationId", "nameId"]
        ):
            if not (
                lo <= a < hi
                and tid & MASK == pid
                and cid is not None
                and LAUNCH.search(names.get(key, ""))
            ):
                continue
            if cid in links:
                if table == "RUNTIME":
                    links[cid] = ()
                    issued.pop(cid, None)
                continue
            issued[cid] = a
            links[cid] = labels(threads, tid, a)

    def records(table, kind):
        cols = [
            "start",
            "end",
            "globalPid",
            "correlationId",
            "shortName",
            "demangledName",
            "copyKind",
        ]
        for a, b, p, c, short, full, copy in select(
            db, KIND + table, cols, 'ORDER BY "start"'
        ):
            if a < hi and b > lo and b > a and p in (pid, None):
                yield a, b, kind, c, short, full, copy

    streams = heapq.merge(
        *(records(k, v) for k, v in TYPES.items()), key=lambda r: r[0]
    )
    output = {}
    cache = {}
    row = next(streams, None)
    carry = []
    for step in range(first, last + 1):
        start, end = starts[step], starts[step + 1]
        stacks = Counter()
        bins = [[0] * 5 for _ in range((end - start + BIN - 1) // BIN)]
        prev = [start] * 5

        longest = {}

        def span(j, a, b, prev=prev, start=start, bins=bins):
            a = max(a, prev[j])
            while a < b:
                k = (a - start) // BIN
                z = min(b, start + (k + 1) * BIN)
                bins[k][j] += z - a
                a = z
            prev[j] = max(prev[j], b)

        def take(event, start=start, end=end, stacks=stacks, longest=longest):
            a, b, kind, cid, short, full, copy = event
            a = max(start, a)
            b = min(end, b)
            if kind == "kernel":
                if (short, full) not in cache:
                    raw = names.get(full) or names.get(short) or "unresolved"
                    cache[short, full] = (
                        clean(names.get(short) or raw),
                        2 if "nccl" in raw.lower() else 1,
                    )
                leaf, j = cache[short, full]
            else:
                leaf, j = (COPY.get(copy, "copy") if kind == "copy" else "memset"), 3
            span(0, a, b)
            span(j, a, b)
            chain = links.get(cid)
            path = (
                (chain[-1][0], *(v[1] for v in chain))
                if chain
                else ("No enclosing marker",)
            )
            key = (*path, ("Kernel", "NCCL", "Memory")[j - 1], leaf)
            stacks[key] += b - a
            if event[0] >= start and cid in issued:
                k = (a - start) // BIN
                if k not in longest or longest[k][0] < b - a:
                    longest[k] = (b - a, key, issued[cid] - start, a - start)

        for event in carry:
            take(event)
        carry = [event for event in carry if event[1] > end]
        while row and row[0] < end:
            take(row)
            if row[1] > end:
                carry.append(row)
            row = next(streams, None)
        for a, b in sorted(
            (a, b)
            for ranges in marks.values()
            for a, b, (_, phase) in ranges
            if phase == "wait" and a < end and b > start
        ):
            span(4, max(start, a), min(end, b))
        ids = {k: i for i, k in enumerate(sorted(stacks))}
        output[step] = {
            "launch": [
                [k, ids[key], api, gpu, dur]
                for k, (dur, key, api, gpu) in sorted(longest.items())
            ],
            "wall": end - start,
            "bins": bins,
            "stacks": [[k, v] for k, v in sorted(stacks.items())],
        }
    db.close()
    dump(destination or Path(case + ".json"), output)
    print(case, "complete", flush=True)


def torch(file):
    entries = json.loads(file.read_bytes())["traceEvents"]
    ranges = defaultdict(list)
    calls = {}
    stats = Counter()
    for e in entries:
        cat = e.get("cat")
        if e.get("ph") != "X":
            continue
        stats[cat] += 1
        if cat in ("cpu_op", "user_annotation"):
            name = e["name"]
            m = TAG.fullmatch(name)
            if m:
                label = "OF3 " + group(m[5])
            elif cat == "cpu_op":
                label = clean(name)
            else:
                continue
            a = e["ts"]
            if e["dur"] > 0:
                ranges[e["tid"]].append((a, a + e["dur"], label))
        if cat == "cuda_runtime" and "correlation" in e.get("args", {}):
            cid = e["args"]["correlation"]
            calls[cid] = (e["tid"], e["ts"]) if cid not in calls else None
    print(stats, flush=True)
    # Query enclosing intervals by launch time, including overlapping CPU scopes.
    by_thread = defaultdict(list)
    for cid, call in calls.items():
        if call:
            by_thread[call[0]].append((call[1], cid))
    paths = {}
    for tid, items in by_thread.items():
        ordered = iter(sorted(ranges[tid], key=lambda r: (r[0], -r[1])))
        row = next(ordered, None)
        active = []
        for t, cid in sorted(items):
            while row and row[0] <= t:
                active.append(row)
                row = next(ordered, None)
            active = [r for r in active if r[1] > t]
            paths[cid] = tuple(r[2] for r in active)
    stacks = Counter()
    for e in entries:
        if e.get("cat") != "kernel" or e.get("ph") != "X" or e["dur"] <= 0:
            continue
        path = paths.get(e["args"].get("correlation")) or ("No enclosing operator",)
        stacks[(*path, clean(e["name"]))] += round(e["dur"] * 1000)
    dump(Path("T01.json"), [[k, v] for k, v in sorted(stacks.items())])
    print("T01 complete", len(stacks), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    arg = parser.parse_args()
    (torch if arg.file.suffix == ".json" else nsys)(arg.file)
