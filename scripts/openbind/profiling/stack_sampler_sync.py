"""Reconcile sampling scalar reads with recorded GPU work in the 9359 trace.

Stream --emit to python3 -BS - window.sqlite 9359 on the private stage.
Check two independent reads with --candidate-digest and bind their digest
before saving --check. Read only the anonymous receipt when reporting.
"""

import argparse
import inspect
import json
import sqlite3
import sys
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_phase_report as evidence
from scripts.openbind.profiling import stack_kernels as sk
from scripts.openbind.profiling.hopper_checks import unique
from scripts.openbind.profiling.stack_patterns import check, fingerprint

PIN = "9117e3c893a86dedc38404ef6d5cf7f9f7de2071f689d869aaa19b57e1758608"
PHASE = "sample_diffusion"
FIELDS = (
    "bytes",
    "work_ns",
    "copy_api_ns",
    "sync_ns",
    "prior_ns",
    "current_ns",
    "empty_ns",
    "after_ns",
    "completion_in_sync",
)


def union(spans):
    """Sorted closed-open spans, touching or overlapping intervals merged."""
    result = []
    for start, stop in sorted(spans):
        check(start < stop)
        if result and start <= result[-1][1]:
            lo, hi = result.pop()
            result.append((lo, max(hi, stop)))
        else:
            result.append((start, stop))
    return result


def overlap(spans, lo, hi):
    total = 0
    for i in range(max(0, bisect_right(spans, (lo, hi)) - 1), len(spans)):
        a, b = spans[i]
        if a >= hi:
            break
        total += max(0, min(b, hi) - max(a, lo))
    return total


def markerspan(key, tid, apis, transfers, events):
    """Intersect the non-overlapping host waits with two GPU interval unions."""
    lo, hi, step, _ = key
    prior = union([(a, b) for a, b, own in events if not own])
    current = union([(a, b) for a, b, own in events if own])
    busy = union(prior + current)
    before = sum(b - a for a, b in prior)
    inside = sum(b - a for a, b in current)
    check(before + inside == sum(b - a for a, b in busy))
    # Suppress duplicate driver calls for the same runtime copy only.
    runtime = {r[3] for r in apis if r[4] == "copy" and r[-1] == "RUNTIME"}
    seen = set()
    syncs = []
    pending = None
    for a, b, thread, cid, kind, status, source in apis:
        if kind == "copy" and source == "DRIVER" and cid in runtime:
            continue
        dtoh = kind == "copy" and cid in transfers
        if dtoh or kind == "sync":
            check(thread == tid and lo <= a < b <= hi and status == 0)
        if thread != tid:
            continue
        if kind == "sync":
            check(pending is not None)
            x, y, driver_id = pending
            u, v, size = transfers[driver_id]
            check(y <= a and x <= u < v <= b and 0 < size <= 64)
            check(not syncs or syncs[-1][1] <= x)
            syncs.append((a, b, u, v, size, y - x))
        else:
            check(pending is None)
        pending = None
        if dtoh:
            check(cid not in seen)
            seen.add(cid)
            pending = (a, b, cid)
    check(pending is None and len(seen) == len(syncs) > 0)
    rows = []
    # A post-return gap ends at the first recorded GPU work, the next wait
    # or the sampling marker end, whichever comes first.
    for i, (a, b, u, v, size, cpu) in enumerate(syncs):
        earlier = overlap(prior, a, b)
        own = overlap(current, a, b)
        stop = syncs[i + 1][0] if i + 1 < len(syncs) else hi
        next_busy = bisect_right(busy, (b, hi))
        if next_busy and busy[next_busy - 1][1] > b:
            stop = b
        elif next_busy < len(busy):
            stop = min(stop, busy[next_busy][0])
        check(stop >= b and earlier + own <= b - a)
        rows.append(
            [
                size,
                v - u,
                cpu,
                b - a,
                earlier,
                own,
                b - a - earlier - own,
                stop - b,
                int(a <= v <= b),
            ]
        )
    return dict(
        step=step,
        host_ns=hi - lo,
        prior_ns=before,
        current_ns=inside,
        gap_ns=hi - lo - before - inside,
        rows=rows,
    )


def capture_reads(db, expected):
    """Replay the full 9359 verifier as the only source of launch ownership."""
    tid, parts, _, _, _ = sk.markers(db, sk.capture(db))
    samples = [p for p in parts if p[3] == PHASE]
    check([p[2] for p in samples] == list(sk.STEPS))
    starts = [p[0] for p in samples]
    calls, events = defaultdict(list), defaultdict(list)
    transfers = {}
    host, device = sk.host_calls, sk.activities

    def hosts(db, names):
        for row in host(db, names):
            a = row[0]
            i = bisect_right(starts, a) - 1
            if i >= 0 and a < samples[i][1]:
                calls[samples[i]].append(row)
            yield row

    def gpu(db):
        for a, kind, row in device(db):
            if kind == "copy" and row[-1] == 2 and row[1] > starts[0]:
                check(row[5] not in transfers and len(transfers) < 250000)
                transfers[row[5]] = (a, row[1], row[-2])
            yield a, kind, row

    class Trace(sk.Timeline):
        def record(self, a, b, key, other, family, sha, geometry, size):
            super().record(a, b, key, other, family, sha, geometry, size)
            i = max(0, bisect_right(starts, a) - 1)
            while i < len(samples) and starts[i] < b:
                p = samples[i]
                if a < p[1]:
                    check(key == p or (key is not None and key[1] <= p[0]))
                    events[p].append((max(a, p[0]), min(b, p[1]), p == key))
                i += 1

    with patch.multiple(sk, Timeline=Trace, host_calls=hosts, activities=gpu):
        original = sk.extract(db, 9359)
    check(fingerprint(original) == expected)
    return dict(
        job=9359,
        reference=expected,
        fields=list(FIELDS),
        updates=[markerspan(p, tid, calls[p], transfers, events[p]) for p in samples],
    )


def stream(expected):
    try:
        check(len(sys.argv) == 3 and sys.argv[2] == "9359")
        path = Path(sys.argv[1])
        check(not path.is_symlink() and path.is_file())
        uri = path.resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-8192")
            row = capture_reads(db, expected)
        print(json.dumps(row, allow_nan=False, separators=(",", ":")))
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(
            f"Sampling check failed in {tb.tb_frame.f_code.co_name} at {tb.tb_lineno}"
        )


def emit():
    ref = evidence.side("stack-compile-768-kernels")
    core, marker, _ = (
        Path(sk.__file__).read_text().partition('if __name__ == "__main__":')
    )
    check(marker)
    functions = (check, fingerprint, union, overlap, markerspan, capture_reads, stream)
    code = "\n".join(
        [
            core,
            "from unittest.mock import patch\nsk=sys.modules[__name__]",
            f"PHASE={PHASE!r}\nFIELDS={FIELDS!r}",
            *(inspect.getsource(fn) for fn in functions),
            f"stream({fingerprint(ref)!r})",
        ]
    )
    compile(code, "sampling", "exec")
    return code


def validate(data, *, candidate=False):
    ref = evidence.side("stack-compile-768-kernels")
    check(
        type(data) is dict
        and data.keys() == {"job", "reference", "fields", "updates"}
        and type(data["job"]) is int
        and data["job"] == ref["job"] == 9359
        and data["reference"] == fingerprint(ref)
        and data["fields"] == list(FIELDS)
        and type(data["updates"]) is list
        and len(data["updates"]) == 5
    )
    phase = ref["phases"][PHASE]
    copy = phase["families"]["DtoH"]
    rows = []
    for step, rec in zip(sk.STEPS, data["updates"], strict=True):
        check(
            type(rec) is dict
            and rec.keys()
            == {"step", "host_ns", "prior_ns", "current_ns", "gap_ns", "rows"}
            and all(type(rec[k]) is int and rec[k] >= 0 for k in rec if k != "rows")
            and rec["step"] == step
            and rec["host_ns"] == rec["prior_ns"] + rec["current_ns"] + rec["gap_ns"]
            and type(rec["rows"]) is list
            and len(rec["rows"]) == 81
        )
        for row in rec["rows"]:
            check(
                type(row) is list
                and len(row) == len(FIELDS)
                and all(type(v) is int and v >= 0 for v in row)
                and all(v > 0 for v in row[:4])
                and row[0] <= 64
                and sum(row[4:7]) == row[3]
                and row[-1] <= 1
            )
        for idx, key in ((4, "prior_ns"), (5, "current_ns"), (6, "gap_ns")):
            check(
                sum(r[idx] + (r[7] if idx == 6 else 0) for r in rec["rows"]) <= rec[key]
            )
        check([r[0] for r in rec["rows"]] == [1] + [1, 8, 1, 4] * 20)
        check(all(r[-1] == 1 for r in rec["rows"]))
        rows.extend(rec["rows"])
    check(len(rows) == phase["sync_calls"] == copy["calls"])
    check(sum(r[0] for r in rows) == copy["bytes"])
    check(sum(r[1] for r in rows) == round(copy["work_ms"] * 1e6))
    check(sum(r[3] for r in rows) == round(phase["sync_api_ms"] * 1e6))
    for key, field in (
        ("busy_ms", None),
        ("host_ms", "host_ns"),
        ("work_ms", "current_ns"),
        ("gap_ms", "gap_ns"),
    ):
        amount = sum(
            (r[field] if field else r["prior_ns"] + r["current_ns"])
            for r in data["updates"]
        )
        check(amount == round(phase[key] * 1e6))
    check(fingerprint(data) == PIN or (candidate is True and not PIN))
    return data


def report(data):
    updates = validate(data)["updates"]
    n = len(updates)
    columns = [[r["rows"][i] for r in updates] for i in range(81)]
    scale = n * 1e6
    total = [x for col in columns for x in col]
    sync = sum(r[3] for r in total) / scale
    empty = sum(r[6] for r in total) / scale
    after = sum(r[7] for r in total) / scale
    gap = sum(r["gap_ns"] for r in updates) / scale
    lines = [
        "# Where did the sampler wait?",
        "",
        f"The host spent **{sync:.2f} ms/update** in synchronization APIs. "
        f"The GPU had no recorded work during **{empty:.2f} ms** of those calls. "
        f"Another **{after:.2f} ms** of gaps immediately followed their returns. "
        f"Together those account for {100 * (empty + after) / gap:.2f}% of the "
        f"{gap:.2f} ms gap inside the sampling marker.",
        "",
        "The [original Nsight trace](stack-compile-768-kernels.md) covers rank "
        "zero of job 9359 at 768 tokens on updates 233–237. "
        "All [405 device-to-host copies](stack-sampler-sync.json) had a sync "
        "as the next tracked CUDA call on the issuing thread. Each copy finished "
        "during that call. One byte came first, followed by 20 identical sequences "
        "of 1, 8, 1 and 4 bytes. Size and order alone cannot identify a source line.",
        "",
        "## Measured ms per update",
        "",
        "| Copy position | Calls | Copy work | Sync | Prior GPU | Sampler GPU | "
        "Idle in sync | Gap after |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    groups = [("First, 1 B", columns[0])]
    for i in range(1, 5):
        groups.append(
            (
                f"Repeated {i}, {columns[i][0][0]} B",
                [r for col in columns[i::4] for r in col],
            )
        )
    for label, rows in [*groups, ("All", total)]:
        fields = [sum(r[i] for r in rows) / scale for i in (1, 3, 4, 5, 6, 7)]
        lines.append(
            f"| {label} | {len(rows) // n} | "
            + " | ".join(f"{v:.3f}" for v in fields)
            + " |"
        )
    lines.extend(
        [
            "",
            "Prior GPU, sampler GPU and idle time partition each sync. Prior GPU "
            "covers work launched before the sampling marker. Copy work is already "
            "included in device activity when it overlaps. Each gap after return "
            "stops at the first recorded device work, the next sync or marker end.",
            "",
            "A wait can prevent the CPU from submitting later work even while the "
            "GPU is busy. The idle column measures direct overlap only. The host "
            "duration also cannot be treated as a predicted saving. A later read "
            "may simply reintroduce the wait. Check how much earlier submission can "
            "persist to the end of the sampler before prioritizing scalar batching. "
            "See [phase budgets on newer runs](index-phase-windows.md).",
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
