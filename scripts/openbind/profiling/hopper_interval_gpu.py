"""Recorded activity between rollout return and diffusion training entry.

Run with --trace RANK SQLITE for each archived rank, in desired output order.
Times are integer nanoseconds. Counts include rows intersecting each half-open
host interval, even for work submitted earlier. Byte counts use copy starts.
Sync calls are runtime/driver API records, possibly nested. Their time union
can overlap GPU activity. Absence of recorded work does not prove device idle.
"""

import argparse
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import nsys_extract as ns
else:
    import nsys_extract as ns


def windows(db, names, rank, first, last):
    """Require unique host markers bounded by consecutive EMA callbacks."""
    if not 0 <= first <= last or rank < 0:
        raise ValueError("Invalid step or rank")
    marks = {}
    threads = set()
    columns = ["start", "end", "globalTid", "text", "textId"]
    for a, b, tid, text, key in ns.select(db, "NVTX_EVENTS", columns):
        tag = ns.TAG.fullmatch(text or names.get(key) or "")
        if not tag or int(tag[2]) != rank:
            continue
        step, phase = int(tag[1]), tag[5]
        if phase not in ("ema", "_rollout", "_train_diffusion"):
            continue
        if not first <= step <= last + (phase == "ema"):
            continue
        if (step, phase) in marks or not all(type(v) is int for v in (a, b, tid)):
            raise ValueError("Ambiguous or incomplete marker")
        if b <= a:
            raise ValueError("Invalid marker duration")
        threads.add(tid)
        marks[step, phase] = a, b
    if len(threads) != 1 or len(marks) != 3 * (last - first + 1) + 1:
        raise ValueError("Expected complete steps on one rank thread")
    spans = {}
    for step in range(first, last + 1):
        start, left = marks[step, "_rollout"]
        right, end = marks[step, "_train_diffusion"]
        previous, following = marks[step, "ema"][1], marks[step + 1, "ema"][0]
        if not previous <= start <= left <= right <= end <= following:
            raise ValueError("Markers out of order")
        spans[step] = (left, right)
    return threads.pop() & ns.MASK, spans


def extract(db, rank, first=233, last=237):
    names = dict(ns.select(db, "StringIds", ["id", "value"]))
    pid, spans = windows(db, names, rank, first, last)
    # Scan each large table once. Only read activity intersecting the small
    # windows, using the integer timestamps checked above.
    where = "WHERE " + " OR ".join(
        f"(start < {b} AND end > {a})" for a, b in spans.values()
    )
    records = {step: defaultdict(list) for step in spans}
    sizes = defaultdict(int)
    small = defaultdict(int)
    devices = set()

    def record(a, b, kind, size=0):
        for step, (left, right) in spans.items():
            lo, hi = max(left, a), min(right, b)
            if lo < hi:
                records[step][kind].append((lo, hi))
                if kind == "DtoH":
                    small[step] += 0 < size <= 8
                    if a >= left:
                        sizes[step] += size

    columns = ["start", "end", "globalPid", "deviceId", "copyKind", "bytes"]
    for table, kind in ns.TYPES.items():
        rows = ns.select(db, ns.KIND + table, columns, where)
        if not rows and table != "MEMSET":
            raise ValueError("Missing device activity table")
        for a, b, process, device, copy, size in rows:
            if process is None:
                raise ValueError("Missing GPU process identity")
            if process != pid:
                continue
            if device is None or b < a or (kind == "copy" and copy is None):
                raise ValueError("Invalid GPU record")
            devices.add(device)
            dtoh = kind == "copy" and ns.COPY.get(copy) == "DtoH"
            record(a, b, "DtoH" if dtoh else kind, size)
    if len(devices) > 1:
        raise ValueError("Multiple GPUs for one rank")

    for table in ("RUNTIME", "DRIVER"):
        fields = ["start", "end", "globalTid", "nameId"]
        rows = ns.select(db, ns.KIND + table, fields, where)
        if not rows and table == "RUNTIME":
            raise ValueError("Missing runtime API table")
        for a, b, tid, key in rows:
            if tid & ns.MASK == pid and ns.SYNC.search(names[key]):
                record(a, b, "sync")

    steps = []
    for step, (left, right) in spans.items():
        kinds = records[step]
        sync = kinds.pop("sync", [])
        busy = ns.union(row for rows in kinds.values() for row in rows)
        active = ns.duration(busy)
        steps.append(
            dict(
                step=step,
                interval_ns=right - left,
                gpu_busy_ns=active,
                no_recorded_activity_ns=right - left - active,
                kernel_count=len(kinds["kernel"]),
                dtoh_count=len(kinds["DtoH"]),
                dtoh_le_8_bytes_count=small[step],
                dtoh_bytes_started=sizes[step],
                dtoh_ns=ns.duration(kinds["DtoH"]),
                sync_count=len(sync),
                sync_ns=ns.duration(sync),
                sync_gpu_overlap_ns=ns.intersection(sync, busy),
            )
        )
    return dict(rank=rank, steps=steps)


def read(rank, path, first, last):
    uri = Path(path).resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        return extract(db, int(rank), first, last)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace", nargs=2, action="append", metavar=("RANK", "SQLITE"), required=True
    )
    parser.add_argument("--first", type=int, default=233)
    parser.add_argument("--last", type=int, default=237)
    args = parser.parse_args()
    try:
        runs = [read(rank, path, args.first, args.last) for rank, path in args.trace]
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
        raise SystemExit("Missing or inconsistent rank profile") from None
    print(json.dumps({"traces": runs}, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
