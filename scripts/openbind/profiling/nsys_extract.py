"""Offline, read-only extraction for the OF3 rank-local Nsight Systems SQLite file.

Example
-------
python3 nsys_extract.py window.sqlite --rank 0 --first 233 --last 237 \
    --detail private.json > analysis.json

Time intervals are half-open. Use EMA start to next EMA start as an approximation
of trainer callback boundaries. Work issued by nested CPU ranges is attributed
by CUDA API entry on that thread. Keep this separate from device activity
intersecting a window, which can include work issued in a previous update.

Only short kernel symbols, marker groups and relative durations go to stdout.
The optional detailed file contains full symbols, launch geometry and per-phase
breakdowns. Keep it in the private archive next to the original SQLite export.
See https://docs.nvidia.com/nsight-systems/AnalysisGuide/ for schema conventions.
"""

import argparse
import bisect
import hashlib
import heapq
import json
import math
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

NS_PER_MS = 1_000_000
MASK = ~((1 << 24) - 1)
TAG = re.compile(r"u(\d+)/r(\d+)/c(-?\d+)/(\w+)/([.\w]+)")
KIND = "CUPTI_ACTIVITY_KIND_"
TYPES = {"KERNEL": "kernel", "MEMCPY": "copy", "MEMSET": "memset"}
COPY = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}
SYNC = re.compile("StreamSynchronize|DeviceSynchronize|CtxSynchronize|EventSynchronize")
LAUNCH = re.compile("Launch|Memcpy|Memset|GraphLaunch")
GEOMETRY = ("gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ")


def ms(ns):
    return round(ns / NS_PER_MS, 6)


def distribution_ns(values):
    if not values:
        return {"n": 0}
    values = sorted(values)
    return {
        "n": len(values),
        **{
            label: ms(values[math.ceil(fraction * len(values)) - 1])
            for label, fraction in (("p50_ms", 0.5), ("p95_ms", 0.95), ("max_ms", 1))
        },
    }


def union(intervals):
    merged = []
    for a, b in sorted(intervals):
        if b < a:
            raise ValueError("Negative interval")
        if b == a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def duration(intervals):
    return sum(b - a for a, b in union(intervals))


def intersection(left, right):
    a, b = union(left), union(right)
    i = j = total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return total


def group(phase):
    """Collapse per-block labels for portable reports."""
    if "." in phase:
        phase = re.sub(r"\.\d+\.", ".*.", phase)
    return phase


class Label(NamedTuple):
    step: int
    cycle: int
    direction: str
    phase: str


class Ranges:
    """Nested push/pop ranges per CPU thread. O(log n + depth) query."""

    def __init__(self, rows):
        self.starts = []
        self.ends = []
        self.parents = []
        self.labels = []
        parent = -1
        for a, b, label in sorted(rows, key=lambda r: (r[0], -r[1])):
            while parent >= 0 and self.ends[parent] <= a:
                parent = self.parents[parent]
            if parent >= 0 and self.ends[parent] < b:
                raise ValueError("Crossing NVTX ranges on one thread")
            self.starts.append(a)
            self.ends.append(b)
            self.parents.append(parent)
            self.labels.append(label)
            parent = len(self.starts) - 1

    def at(self, t):
        i = bisect.bisect_right(self.starts, t) - 1
        while i >= 0 and t >= self.ends[i]:
            i = self.parents[i]
        return self.labels[i] if i >= 0 else None


class Window:
    def __init__(self, a, b):
        if b <= a:
            raise ValueError("Out-of-order EMA boundaries")
        self.a, self.b = a, b
        self.gpu = defaultdict(list)
        self.host = defaultdict(list)
        self.launch = []
        self.streams = set()
        self.copy_bytes = Counter()
        self.targets = defaultdict(Counter)
        self.pending = []
        self.previous = a
        self.serial = 0
        self.solo = Counter()

    def record_host(self, name, a, b):
        a, b = max(self.a, a), min(self.b, b)
        if b > a:
            self.host[name].append((a, b))

    def _advance(self, t):
        # Device rows arrive ordered by start. Attribute only time with exactly
        # one recorded activity in flight to an individual kernel.
        while self.pending and self.pending[0][0] <= t:
            end, _, key = heapq.heappop(self.pending)
            if not self.pending:
                self.solo[key] += end - self.previous
            self.previous = end
        if len(self.pending) == 1:
            self.solo[self.pending[0][2]] += t - self.previous
        self.previous = t

    def record_gpu(self, kind, a, b, stream, size, key):
        start, end = max(a, self.a), min(b, self.b)
        if end <= start:
            return
        self._advance(start)
        self.serial += 1
        heapq.heappush(self.pending, (end, self.serial, key))
        self.gpu[kind].append((start, end))
        self.streams.add(stream)
        if self.a <= a < self.b:
            self.copy_bytes[kind] += size
        if kind in ("kernel", "nccl"):
            target = self.targets[key]
            target["intersections"] += 1
            target["work"] += end - start

    def finish(self, origin, symbols):
        self._advance(self.b)
        activity = [x for rows in self.gpu.values() for x in rows]
        busy = union(activity)
        elapsed = self.b - self.a
        busy_ns = duration(busy)
        total_work = sum(b - a for a, b in activity)
        gaps = [
            (a, b)
            for (_, a), (b, _) in zip(
                [(0, self.a), *busy], [*busy, (self.b, 0)], strict=True
            )
            if b > a
        ]
        launches = [self.a, *sorted(self.launch), self.b]
        other = [x for k, rows in self.gpu.items() if k != "nccl" for x in rows]
        nccl = self.gpu.get("nccl", [])
        return {
            "offset_ms": ms(self.a - origin),
            "wall_ms": ms(elapsed),
            "gpu_busy_ms": ms(busy_ns),
            "gpu_work_ms": ms(total_work),
            "overlap_excess_ms": ms(total_work - busy_ns),
            "no_recorded_activity_ms": ms(elapsed - busy_ns),
            "nccl_without_other_activity_ms": ms(
                duration(nccl) - intersection(nccl, other)
            ),
            "streams": len(self.streams),
            "activity": {
                k: dict(
                    intersections=len(rows),
                    busy_ms=ms(duration(rows)),
                    bytes_started=self.copy_bytes[k],
                )
                for k, rows in self.gpu.items()
            },
            "host": {
                k: dict(
                    calls=len(rows),
                    union_ms=ms(duration(rows)),
                    without_recorded_gpu_ms=ms(
                        duration(rows) - intersection(rows, busy)
                    ),
                )
                for k, rows in self.host.items()
            },
            "launch_gaps_including_edges": distribution_ns(
                [b - a for a, b in zip(launches, launches[1:], strict=False)]
            ),
            "longest_gpu_gaps": [
                dict(offset_ms=ms(a - self.a), duration_ms=ms(b - a))
                for a, b in sorted(gaps, key=lambda x: x[0] - x[1])[:5]
            ],
            "kernel_targets": [
                dict(
                    symbol=symbols[key]["short"],
                    id=key,
                    intersections=self.targets[key]["intersections"],
                    work_ms=ms(self.targets[key]["work"]),
                    solo_ms=ms(self.solo[key]),
                )
                for key in sorted(self.targets, key=lambda k: -self.solo[k])[:12]
            ],
        }


def select(db, table, columns, order=""):
    """Query only known fields and fill absent optional columns with NULL."""
    existing = {r[1] for r in db.execute(f'PRAGMA table_info("{table}")')}
    if not existing:
        return ()
    fields = ", ".join(f'"{c}"' if c in existing else "NULL" for c in columns)
    return db.execute(f'SELECT {fields} FROM "{table}" {order}')


def extract(db, rank, first, last):
    if last < first:
        raise ValueError("Invalid range")
    warnings = []
    coverage = Counter()
    strings = dict(select(db, "StringIds", ["id", "value"]))

    def resolve(value):
        return value if isinstance(value, str) else strings.get(value, "") or ""

    ranges = defaultdict(list)
    starts = defaultdict(list)
    host_ranges = []
    for a, b, tid, txt, txtid in select(
        db, "NVTX_EVENTS", ["start", "end", "globalTid", "text", "textId"]
    ):
        tag = TAG.fullmatch(txt or resolve(txtid))
        if not tag or int(tag[2]) != rank:
            continue
        if a is None or b is None or b <= a or tid is None:
            coverage["incomplete_markers"] += 1
            continue
        step = int(tag[1])
        label = Label(step, int(tag[3]), tag[4], tag[5])
        ranges[tid].append((a, b, label))
        if label.phase == "ema":
            starts[step].append((a, tid))
        host_ranges.append((a, b, label))
    if not ranges:
        raise ValueError("No OF3 NVTX ranges for requested rank")
    processes = {tid & MASK for tid in ranges}
    if len(processes) != 1:
        raise ValueError("Multiple processes marked for this rank")
    pid = processes.pop()
    threads = {tid: Ranges(rows) for tid, rows in ranges.items()}
    windows = {}
    for step in range(first, last + 1):
        if len(starts[step]) != 1 or len(starts[step + 1]) != 1:
            warnings.append(
                f"Missing or ambiguous EMA boundary at {step} or {step + 1}"
            )
            continue
        (a, tid), (b, tid2) = starts[step][0], starts[step + 1][0]
        if tid != tid2:
            raise ValueError("EMA callback moved between threads")
        windows[step] = Window(a, b)
    if not windows:
        raise ValueError("No adjacent EMA boundaries found")
    origin = min(w.a for w in windows.values())
    end = max(w.b for w in windows.values())
    for a, b, label in host_ranges:
        if label.step in windows:
            windows[label.step].record_host(group(label.phase), a, b)
    api = {}
    for table in ("RUNTIME", "DRIVER"):
        for a, b, tid, cid, nameid in select(
            db, KIND + table, ["start", "end", "globalTid", "correlationId", "nameId"]
        ):
            if tid is None or tid & MASK != pid or a is None or b is None:
                continue
            if a >= end or b <= origin:
                continue
            name = resolve(nameid)
            cover = threads[tid].at(a) if tid in threads else None
            if SYNC.search(name):
                for win in windows.values():
                    win.record_host("api_sync", a, b)
                    if cover and cover.phase == "_sync_and_average_grads":
                        win.record_host("api_sync_in_averaging", a, b)
            if not LAUNCH.search(name):
                continue
            for win in windows.values():
                if win.a <= a < win.b:
                    if table == "RUNTIME" and "Launch" in name:
                        win.record_host("runtime_launch_api", a, b)
                    win.launch.append(a)
                    break
            if cid is None:
                continue
            if cid in api:
                if table == "DRIVER" and api[cid] and api[cid][3] == "RUNTIME":
                    continue
                coverage["ambiguous_correlations"] += 1
                api[cid] = None
            else:
                api[cid] = (a, b, cover, table)
    for a, b, tid, _nameid in select(
        db, "OSRT_API", ["start", "end", "globalTid", "nameId"]
    ):
        if tid not in threads or a is None or b is None or a >= end or b <= origin:
            continue
        if b - a >= 100_000:
            for win in windows.values():
                win.record_host("osrt_ge_100us", a, b)
    columns = [
        "start",
        "end",
        "globalPid",
        "correlationId",
        "deviceId",
        "contextId",
        "streamId",
        "shortName",
        "demangledName",
        "bytes",
        "copyKind",
        *GEOMETRY,
    ]
    readers = []

    def rows(table, kind):
        for row in select(db, KIND + table, columns, 'ORDER BY "start"'):
            yield row[0], kind, row

    for table, kind in TYPES.items():
        readers.append(rows(table, kind))
    symbols = {}
    lookup = {}
    phases = defaultdict(Counter)
    kernels = defaultdict(Counter)
    all_kernels = defaultdict(Counter)
    per_step = defaultdict(Counter)
    delays = defaultdict(list)
    device_ids = set()
    for a, kind, row in heapq.merge(*readers, key=lambda x: x[0]):
        _, b, gpid, cid, device, context, stream, short, full, size, copy, *geometry = (
            row
        )
        if gpid is not None and gpid != pid:
            coverage["other_process_rows"] += 1
            continue
        if a is None or b is None or b <= a:
            coverage["invalid_device_intervals"] += 1
            continue
        if a >= end or b <= origin:
            continue
        device_ids.add(device)
        size = size or 0
        key = kind
        if kind == "kernel":
            if (short, full) not in lookup:
                raw = resolve(full) or resolve(short) or "unknown"
                key = hashlib.sha256(raw.encode()).hexdigest()[:16]
                name = resolve(short) or raw.split("(")[0].split("<")[0]
                if not re.fullmatch(r"[A-Za-z0-9_:$ .<>(),*&+\[\]-]{1,128}", name):
                    name = "complex_symbol"
                symbols[key] = dict(
                    short=name, demangled=raw, nccl="nccl" in raw.lower()
                )
                lookup[short, full] = key
            key = lookup[short, full]
            all_kernels[key]["work"] += min(b, end) - max(a, origin)
            all_kernels[key]["calls"] += 1
            if symbols[key]["nccl"]:
                kind = "nccl"
        elif kind == "copy":
            kind = COPY.get(copy, f"copy_{copy}")
        for win in windows.values():
            if a < win.b and b > win.a:
                win.record_gpu(kind, a, b, (context, stream), size, key)
        coverage["device_records"] += 1
        item = api.get(cid)
        if not item:
            coverage["unjoined_records"] += 1
            continue
        entry, exit_, label, source = item
        coverage["joined_" + source] += 1
        delays[kind].append(a - entry)
        if not label:
            coverage["outside_marker"] += 1
            continue
        if label.step not in windows:
            coverage["outside_steps"] += 1
            continue
        coverage["attributed_records"] += 1
        key_phase = group(label.phase)
        phase = phases[(label.step, key_phase, label.direction, kind)]
        phase["count"] += 1
        phase["bytes"] += size
        phase["work"] += b - a
        step_totals = per_step[label.step]
        step_totals[kind] += 1
        if kind == "DtoH" and 0 < size <= 8:
            step_totals["small_DtoH"] += 1
            if label.phase == "_sync_and_average_grads":
                step_totals["small_DtoH_in_averaging"] += 1
                windows[label.step].record_host(
                    "small_DtoH_api_in_averaging", entry, exit_
                )
        if kind in ("kernel", "nccl"):
            rec = kernels[(key, tuple(geometry), label)]
            rec["count"] += 1
            rec["work"] += b - a
    if len(device_ids) > 1:
        raise ValueError("Multiple GPUs active in one rank")
    if not coverage["device_records"]:
        warnings.append("No matching device activity")
    if not coverage["attributed_records"]:
        warnings.append("No launch correlated to an OF3 range")
    if coverage["incomplete_markers"]:
        warnings.append("Incomplete NVTX markers")
    if coverage["ambiguous_correlations"]:
        warnings.append("Ambiguous CUDA correlations excluded")
    details = {
        "symbols": symbols,
        "launches": [
            dict(
                id=k,
                geometry=geo,
                **label._asdict(),
                count=rec["count"],
                work_ms=ms(rec["work"]),
            )
            for (k, geo, label), rec in kernels.items()
        ],
    }
    report = {
        "all_kernels": {
            k: dict(name=symbols[k]["short"], ms=ms(v["work"]), calls=v["calls"])
            for k, v in all_kernels.items()
        },
        "rank": rank,
        "requested_steps": [first, last],
        "warnings": warnings,
        "boundary": "EMA start to next EMA start, entry included and exit excluded",
        "coverage": dict(coverage),
        "dropped_records": None,
        "notes": [
            "No recorded activity can also reflect incomplete collection.",
            "Solo time excludes overlap. Dependencies can limit speedup.",
            "Phase work counts intersecting records in full, by innermost "
            "same-thread marker at API entry.",
            "Small DtoH copies are a scalar-read proxy. Check the calling code.",
            "Dropped events require separate collection diagnostics.",
        ],
        "launch_entry_to_gpu_start": {k: distribution_ns(v) for k, v in delays.items()},
        "windows": {
            str(step): win.finish(origin, symbols) for step, win in windows.items()
        },
        "issued_counts": {str(s): dict(count) for s, count in per_step.items()},
        "issued_phases": [
            dict(
                step=step,
                phase=name,
                direction=d,
                kind=kind,
                count=c["count"],
                bytes=c["bytes"],
                work_ms=ms(c["work"]),
            )
            for (step, name, d, kind), c in sorted(phases.items())
        ],
    }
    return report, details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sqlite", type=Path)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--detail", type=Path)
    args = p.parse_args()
    with closing(
        sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("PRAGMA query_only = ON")
        report, details = extract(db, args.rank, args.first, args.last)
    if args.detail:
        with args.detail.open("x") as f:
            json.dump(details, f, allow_nan=False)
    json.dump(report, sys.stdout, allow_nan=False)
    print()
    if report["warnings"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
