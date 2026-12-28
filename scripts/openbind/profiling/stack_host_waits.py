"""Partition 9359 rank-zero intervals outside markers by adjacent phases.

Stream --emit KERNELS.json into python3 -B -S - window.sqlite 9359 chunk-00000.json
and check the returned JSON locally with --check KERNELS.json on stdin.

Series follow EMA windows 233–237. Counts use API entry time. Device work
uses the full transfer duration, but the gap partition clips both GPU and
host activity to each bracket. "Between" means no tracked launch, memcpy,
memset or synchronization API on any thread. It can include untracked APIs,
Python work and profiler overhead. Gap categories are exclusive. During
overlapping APIs the first label in API wins. Adjacent means the next tracked
call on that thread in the same bracket is a non-overlapping sync. A completion
between sync entry and exit is temporal evidence only. Neither adjacency nor
the following submission gap proves a stream dependency or a removable wait.

Copy size groups sum all five windows. Height fits use only the private
rank-zero shape series, as in stack_step_cost. Five observations give
descriptive sensitivities, not a prediction of clean training performance.
"""

import inspect
import json
import math
import re
import sqlite3
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

if __package__:
    from scripts.openbind.profiling import stack_step_cost as cost
else:
    import stack_step_cost as cost

sk, check, fingerprint = cost.sk, cost.check, cost.fingerprint
heights, regression, unique = cost.heights, cost.regression, cost.unique


def emit(reference):
    cost.report.validate(reference)
    core, marker, _ = (
        Path(sk.__file__).read_text().partition('if __name__ == "__main__":')
    )
    _, start, reader = Path(__file__).read_text().partition("\n# Standalone reader\n")
    check(marker and start)
    helpers = (check, fingerprint, unique, heights, cost.centered, cost.dot, regression)
    return "\n".join(
        (
            core,
            "import math\nfrom unittest.mock import patch\nsk = sys.modules[__name__]",
            *(inspect.getsource(f) for f in helpers),
            reader.partition("\n# Local verification\n")[0],
            f"stream_waits({fingerprint(reference)!r})",
        )
    )


# Standalone reader
BRACKETS = tuple(
    f"{left} -> {right}"
    for left, right in zip(sk.TOP, sk.TOP[1:] + sk.TOP[:1], strict=True)
)
API = ("dtoh_sync", "other_sync", "dtoh_copy", "other_submit")
GAPS = (*API, "between_after_dtoh", "between_other")
FIELDS = (
    "host_ns",
    "busy_ns",
    "gap_ns",
    "max_gap_ns",
    "max_between_ns",
    *(f"gap_{k}_ns" for k in GAPS),
    "calls",
    "kernels",
    "index",
    "reduce",
    "DtoD",
    "HtoD",
    "DtoH",
    "sync_calls",
    "sync_api_ns",
    "dtoh_sync_calls",
    "dtoh_sync_api_ns",
)
COPY_FIELDS = (
    "calls",
    "bytes",
    "work_ns",
    "copy_api_ns",
    "sync_calls",
    "sync_api_ns",
    "completion_in_sync",
)
SIZES = ("1B", "2B", "4B", "8B", "other_to_64B", "65_to_4096B", "over_4096B")
HEIGHT_FIT = "065567351d14ab170ed5646577653f684739a74d2f5749dd339934f3d45904ae"


def bucket(n):
    if n in (1, 2, 4, 8):
        return f"{n}B"
    return SIZES[4 if n <= 64 else 5 if n <= 4096 else 6]


def bracket(parts, i):
    def outer(name):
        if name in sk.TRUNK:
            return "run_trunk"
        if name in sk.ROLLOUT:
            return "_rollout"
        return name

    left = outer(parts[i - 1][3])
    right = outer(parts[i + 1][3]) if i + 1 < len(parts) else "ema"
    name = f"{left} -> {right}"
    check(name in BRACKETS)
    return name


def partition(lo, hi, events, counts):
    """Sweep all endpoints. Only time without recorded GPU work enters gap_*."""
    active = Counter()
    previous, gap, between, last = lo, 0, 0, None
    events.append((hi, 0, "end"))
    for point, delta, label in sorted(events):
        duration = point - previous
        if duration:
            counts["host_ns"] += duration
            kind = next((k for k in API if active[k]), None)
            if kind:
                last = kind
            if active["gpu"]:
                counts["busy_ns"] += duration
                gap = between = 0
            else:
                gap += duration
                between = 0 if kind else between + duration
                counts["gap_ns"] += duration
                counts["max_gap_ns"] = max(counts["max_gap_ns"], gap)
                counts["max_between_ns"] = max(counts["max_between_ns"], between)
                if not kind:
                    kind = (
                        "between_after_dtoh"
                        if last in ("dtoh_copy", "dtoh_sync")
                        else "between_other"
                    )
                counts[f"gap_{kind}_ns"] += duration
        active[label] += delta
        previous = point
    check(not any(active.values()) and counts["host_ns"] == hi - lo)


def host_spans(rows, transfers, counts, sizes, events, end):
    # Match stack_kernels' runtime preference for nested copy correlations.
    runtime = {r[3] for r in rows if r[4] == "copy" and r[-1] == "RUNTIME"}
    previous = {}
    for a, b, tid, cid, kind, _, source in rows:
        if kind == "copy" and source == "DRIVER" and cid in runtime:
            events.extend(((a, 1, "other_submit"), (min(b, end), -1, "other_submit")))
            continue
        label = "other_submit"
        prior = previous.pop(tid, None)
        if kind == "sync":
            label = "other_sync"
            counts["sync_calls"] += 1
            counts["sync_api_ns"] += b - a
            if prior and prior[0] <= a:
                label = "dtoh_sync"
                _, done, stats = prior
                stats["sync_calls"] += 1
                stats["sync_api_ns"] += b - a
                stats["completion_in_sync"] += int(a <= done <= b)
                counts["dtoh_sync_calls"] += 1
                counts["dtoh_sync_api_ns"] += b - a
        elif kind == "copy" and cid in transfers:
            label = "dtoh_copy"
            start, done, size = transfers[cid]
            stats = sizes[bucket(size)]
            stats.update(calls=1, bytes=size, work_ns=done - start, copy_api_ns=b - a)
            previous[tid] = (b, done, stats)
        events.extend(((a, 1, label), (min(b, end), -1, label)))


def fit(x, ns):
    return regression(x, ns) if len(set(ns)) > 1 else None


def host_waits(db, job, expected, chunks):
    x = heights(chunks)
    _, parts, _, _, _ = sk.markers(db, sk.capture(db))
    starts = [p[0] for p in parts]
    spans = {p: bracket(parts, i) for i, p in enumerate(parts) if p[3] == "unassigned"}
    check(len(spans) == len({(key[2], name) for key, name in spans.items()}))
    events, apis, counts = defaultdict(list), defaultdict(list), defaultdict(Counter)
    transfers = {}

    def intersect(a, b):
        i = max(0, bisect_right(starts, a) - 1)
        while i < len(parts) and starts[i] < b:
            p = parts[i]
            if p in spans and a < p[1]:
                yield p, max(a, p[0]), min(b, p[1])
            i += 1

    host, device = sk.host_calls, sk.activities

    def observe_host(db, names):
        for api in host(db, names):
            a, b = api[:2]
            for key, u, v in intersect(a, b):
                if a == u:
                    apis[key].append(api)
                else:
                    # Count API starts only in the owning bracket. Include
                    # queued-over API time in gap coverage without attribution.
                    k = "other_sync" if api[4] == "sync" else "other_submit"
                    events[key].extend(((u, 1, k), (v, -1, k)))
            yield api

    def observe_device(db):
        for a, kind, row in device(db):
            if kind == "copy" and row[-1] == 2 and row[1] > starts[0]:
                check(row[5] not in transfers and len(transfers) < 250000)
                transfers[row[5]] = (a, row[1], row[-2])
            yield a, kind, row

    class Trace(sk.Timeline):
        def record(self, a, b, key, other, family, sha, geometry, size):
            super().record(a, b, key, other, family, sha, geometry, size)
            for part, u, v in intersect(a, b):
                events[part].extend(((u, 1, "gpu"), (v, -1, "gpu")))
            if key in spans:
                c = counts[key]
                c["calls"] += 1
                c["kernels"] += int(bool(sha))
                c[family] += 1

    with patch.multiple(
        sk, Timeline=Trace, host_calls=observe_host, activities=observe_device
    ):
        ref = sk.extract(db, job)
    check(fingerprint(ref) == expected)
    if job == 9359:
        # Reproduce the archived height fit, in addition to verifying all
        # 44 private records. This check does not reveal the input heights.
        work = [round(r["backward"]["work_ms"] * 1e6) for r in ref["steps"]]
        check(fingerprint(regression(x, work)) == HEIGHT_FIT)
    windows = {}
    for name in BRACKETS:
        rows = [Counter() for _ in sk.STEPS]
        sizes = defaultdict(Counter)
        for key, label in spans.items():
            if label != name:
                continue
            lo, hi, step, _ = key
            c = counts[key]
            host_spans(apis[key], transfers, c, sizes, events[key], hi)
            partition(lo, hi, events[key], c)
            rows[step - sk.STEPS.start] = c
        if not any(rows):
            continue
        series = {k: [r[k] for r in rows] for k in FIELDS}
        windows[name] = dict(
            series={
                k.removesuffix("_ns") + "_ms" if k.endswith("_ns") else k: [
                    n / 1e6 for n in v
                ]
                if k.endswith("_ns")
                else v
                for k, v in series.items()
            },
            dtoh_sizes={
                s: sk.summarize({k: c[k] for k in COPY_FIELDS})
                for s, c in sorted(sizes.items())
            },
            height_fit={k: fit(x, series[k + "_ns"]) for k in ("host", "gap")},
        )
    result = dict(
        job=job,
        rank=0,
        reference_sha256=expected,
        steps=list(sk.STEPS),
        windows=windows,
    )
    validate(result, ref)
    return result


def unpack(row, fields, *, series=False):
    result = {}
    check(type(row) is dict and len(row) == len(fields))
    for key in fields:
        ms = key.endswith("_ns")
        value = row[key[:-3] + "_ms" if ms else key]
        values = value if series else [value]
        check(type(values) is list and len(values) == (len(sk.STEPS) if series else 1))
        ns = []
        for v in values:
            check(type(v) is (float if ms else int) and 0 <= v < 2**63)
            n = round(v * 1e6) if ms else v
            check(n < 2**63 and (not ms or v == n / 1e6))
            ns.append(n)
        result[key] = ns if series else ns[0]
    return result


def validate(data, ref):
    """Keep the output numeric and reconcile counts and durations in ns."""
    check(type(data) is dict and type(data["windows"]) is dict)
    windows = data["windows"]
    check(windows and windows.keys() <= set(BRACKETS))
    header = dict(
        job=ref["job"],
        rank=0,
        reference_sha256=fingerprint(ref),
        steps=list(sk.STEPS),
        windows=windows,
    )
    check(fingerprint(data) == fingerprint(header))
    total, copies = Counter(), Counter()
    for row in windows.values():
        check(
            type(row) is dict and row.keys() == {"series", "dtoh_sizes", "height_fit"}
        )
        v = unpack(row["series"], FIELDS, series=True)
        check(sum(v["host_ns"]) > 0)
        for i in range(len(sk.STEPS)):
            c = {k: seq[i] for k, seq in v.items()}
            check(
                c["busy_ns"] + c["gap_ns"] == c["host_ns"]
                and sum(c[f"gap_{k}_ns"] for k in GAPS) == c["gap_ns"]
                and c["max_between_ns"] <= c["max_gap_ns"] <= c["gap_ns"]
                and c["max_between_ns"]
                <= c["gap_between_after_dtoh_ns"] + c["gap_between_other_ns"]
                and c["index"] + c["reduce"] <= c["kernels"]
                and c["kernels"] + c["DtoH"] + c["DtoD"] + c["HtoD"] <= c["calls"]
                and c["dtoh_sync_calls"] <= min(c["sync_calls"], c["DtoH"])
                and c["dtoh_sync_calls"] <= c["dtoh_sync_api_ns"] <= c["sync_api_ns"]
                and c["sync_calls"] <= c["sync_api_ns"]
                and bool(c["sync_calls"]) == bool(c["sync_api_ns"])
                and bool(c["dtoh_sync_calls"]) == bool(c["dtoh_sync_api_ns"])
            )
            peak = max(total["max_gap_ns"], c["max_gap_ns"])
            total.update(c)
            total["max_gap_ns"] = peak
        sizes = row["dtoh_sizes"]
        check(type(sizes) is dict and sizes.keys() <= set(SIZES))
        partial = Counter()
        for key, group in sizes.items():
            c = unpack(group, COPY_FIELDS)
            n = c["calls"]
            check(
                0 < n <= min(c["work_ns"], c["copy_api_ns"])
                and c["completion_in_sync"] <= c["sync_calls"] <= n
                and c["sync_calls"] <= c["sync_api_ns"]
                and bool(c["sync_calls"]) == bool(c["sync_api_ns"])
            )
            index = SIZES.index(key)
            if index < 4:
                check(c["bytes"] == n * 2**index)
            elif index == 4:
                check(c["bytes"] <= 64 * n)
            elif index == 5:
                check(65 * n <= c["bytes"] <= 4096 * n)
            else:
                check(c["bytes"] > 4096 * n)
            partial.update(c)
        check(
            partial["calls"] == sum(v["DtoH"])
            and partial["sync_calls"] == sum(v["dtoh_sync_calls"])
            and partial["sync_api_ns"] == sum(v["dtoh_sync_api_ns"])
        )
        copies.update(partial)
        fits = row["height_fit"]
        check(type(fits) is dict and fits.keys() == {"host", "gap"})
        for key, f in fits.items():
            if len(set(v[key + "_ns"])) == 1:
                check(f is None)
                continue
            check(
                type(f) is dict
                and f.keys()
                == {"r", "ms_per_1000", "leave_one_out_min", "leave_one_out_max"}
                and all(type(z) is float and math.isfinite(z) for z in f.values())
                and abs(f["r"]) <= 1 + 1e-12
                and f["r"] * f["ms_per_1000"] >= 0
                and f["leave_one_out_min"] <= f["ms_per_1000"] <= f["leave_one_out_max"]
            )
    original = ref["phases"]["unassigned"]
    for k, n in sk.summarize(total).items():
        if k in original:
            check(n == original[k])
    for k in ("index", "reduce", "DtoH", "DtoD", "HtoD"):
        check(total[k] == original["families"].get(k, {}).get("calls", 0))
    dtoh = original["families"].get("DtoH", {})
    check(
        copies["bytes"] == dtoh.get("bytes", 0)
        and copies["work_ns"] / 1e6 == dtoh.get("work_ms", 0)
    )


def stream_waits(expected):
    try:
        check(len(sys.argv) == 4 and re.fullmatch("[1-9][0-9]*", sys.argv[2]))
        chunks = Path(sys.argv[3])
        check(not chunks.is_symlink() and chunks.stat().st_size <= 65536)
        rows = json.loads(chunks.read_bytes(), object_pairs_hook=unique)
        uri = Path(sys.argv[1]).resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-8192")
            result = host_waits(db, int(sys.argv[2]), expected, rows)
        print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    except Exception:
        sys.exit("Host wait trace verification failed")


# Local verification
if __name__ == "__main__":
    try:
        check(len(sys.argv) == 3 and sys.argv[1] in ("--emit", "--check"))
        ref = json.loads(Path(sys.argv[2]).read_bytes(), object_pairs_hook=unique)
        check(fingerprint(ref) == cost.PIN)
        if sys.argv[1] == "--emit":
            print(emit(ref))
        else:
            cost.report.validate(ref)
            data = json.load(sys.stdin, object_pairs_hook=unique)
            validate(data, ref)
            print(json.dumps(data, allow_nan=False, separators=(",", ":")))
    except Exception:
        sys.exit("Invalid host wait report or reference")
