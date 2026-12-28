"""Measure outstanding auxiliary-head GPU work and the subsequent idle bracket.

Pipe --emit KERNELS.json HOST-WAITS.json to python3 -BS - window.sqlite 9359.
Pass its JSON to --check KERNELS.json HOST-WAITS.json on stdin.

At time t, count only auxiliary launches whose host APIs have already
returned. Queue time is the union of their recorded device intervals after
t, including the remainder of in-flight operations. It can peak only at an
API return. Drain time intersects that union with a trainer synchronization
API. First, longest, greatest drain and first after the final attention
launch can refer to the same wait. The latter is a temporal proxy only.
There is no shape boundary or stream dependency encoded in those labels.

Gap means no recorded GPU activity between rollout and training diffusion.
Caps take a per-step minimum with that later gap, then average. They assume
free rescheduling and zero contention. They are neither additive nor clean
timings. The trace covers only one profiled rank and five updates.
"""

import inspect
import json
import re
import sqlite3
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

if __package__:
    from scripts.openbind.profiling import stack_host_waits as hw
else:
    import stack_host_waits as hw

sk, check, fingerprint, unpack = hw.sk, hw.check, hw.fingerprint, hw.unpack
WAITS_PIN = "18e7840339b6fdcc27b6c213a7ad3026da359433167fed17e86928d729c0387e"


def following(ref, waits):
    hw.cost.report.validate(ref)
    hw.validate(waits, ref)
    s = waits["windows"]["_rollout -> _train_diffusion"]["series"]
    return list(zip(s["host_ms"], s["gap_ms"], strict=True))


def emit(ref, waits):
    after = following(ref, waits)
    core, marker, _ = (
        Path(sk.__file__).read_text().partition('if __name__ == "__main__":')
    )
    _, start, reader = Path(__file__).read_text().partition("\n# Standalone reader\n")
    check(marker and start)
    return "\n".join(
        (
            core,
            "from unittest.mock import patch\nsk = sys.modules[__name__]",
            *(inspect.getsource(f) for f in (check, fingerprint, unpack)),
            reader.partition("\n# Local verification\n")[0],
            f"stream_queue({fingerprint(ref)!r}, {after!r})",
        )
    )


# Standalone reader
POINTS = ("first", "longest", "post_attention", "max_drain")
WINDOW = (
    "ordinal",
    "offset_ns",
    "duration_ns",
    "pending",
    "queued_ns",
    "drain_ns",
    "dtoh_finishes",
    "attention_issued",
)
FIELDS = (
    "step",
    "calls",
    "kernels",
    "attention",
    "dtoh",
    "host_ns",
    "work_ns",
    "past_phase_ns",
    "sync_calls",
    "sync_api_ns",
    "peak_queued_ns",
    "quarter_ns",
    "half_ns",
    "three_quarters_ns",
    "following_host_ns",
    "following_gap_ns",
)


def union(spans):
    """Integer duration of an interval union. Empty clips are ignored."""
    total, end = 0, None
    for a, b in sorted(spans):
        total += max(0, b - (a if end is None else max(a, end)))
        end = b if end is None else max(end, b)
    return total


def measure(part, launches, syncs, following_spans, gap):
    lo, hi, step, _ = part
    check(launches and syncs and len(launches) <= 4096 and len(syncs) <= 128)
    check(all(lo <= finish <= hi for finish, *_ in launches))
    check(all(lo <= a < b <= hi for a, b in syncs))
    attention = [end for end, _, _, f in launches if f == "attention"]
    check(attention)

    def queue(t):
        return [(max(t, a), b) for end, a, b, _ in launches if end <= t < b]

    def point(i, start, stop):
        pending = queue(start)
        return dict(
            ordinal=i,
            offset_ns=start - lo,
            duration_ns=stop - start,
            pending=len(pending),
            queued_ns=union(pending),
            drain_ns=union((a, min(b, stop)) for a, b in pending),
            dtoh_finishes=sum(
                end <= start < b <= stop and f == "DtoH" for end, _, b, f in launches
            ),
            attention_issued=sum(t <= start for t in attention),
        )

    points = [point(i, a, b) for i, (a, b) in enumerate(syncs, 1)]
    first_after = next(
        (p for p in points if p["attention_issued"] == len(attention)),
        dict.fromkeys(WINDOW, 0),
    )
    duration = hi - lo
    sizes = [union(queue(lo + duration * j // 4)) for j in (1, 2, 3)]
    return dict(
        **sk.summarize(
            dict(
                step=step,
                calls=len(launches),
                kernels=sum(
                    f not in (*sk.COPY.values(), "memset", "other_copy")
                    for *_, f in launches
                ),
                attention=len(attention),
                dtoh=sum(f == "DtoH" for *_, f in launches),
                host_ns=duration,
                work_ns=sum(b - a for _, a, b, _ in launches),
                past_phase_ns=sum(max(0, b - max(a, hi)) for _, a, b, _ in launches),
                sync_calls=len(syncs),
                sync_api_ns=sum(b - a for a, b in syncs),
                peak_queued_ns=max(union(queue(t)) for t, *_ in launches),
                quarter_ns=sizes[0],
                half_ns=sizes[1],
                three_quarters_ns=sizes[2],
                following_host_ns=gap[1] - gap[0],
                following_gap_ns=gap[1] - gap[0] - union(following_spans),
            )
        ),
        first=sk.summarize(points[0]),
        longest=sk.summarize(max(points, key=lambda p: p["duration_ns"])),
        post_attention=sk.summarize(first_after),
        max_drain=sk.summarize(max(points, key=lambda p: p["drain_ns"])),
    )


def summary(steps):
    def mean(values):
        return round(sum(values) / len(steps), 7)

    def cap(values):
        return mean(
            min(v, r["following_gap_ms"]) for v, r in zip(values, steps, strict=True)
        )

    return dict(
        mean_aux_work_ms=mean(s["work_ms"] for s in steps),
        mean_following_gap_ms=mean(s["following_gap_ms"] for s in steps),
        mean_peak_cap_ms=cap(s["peak_queued_ms"] for s in steps),
        **{f"mean_{k}_cap_ms": cap(s[k]["drain_ms"] for s in steps) for k in POINTS},
        post_attention_observed=sum(s["post_attention"]["ordinal"] > 0 for s in steps),
        peak_cap_at_least_150ms=sum(
            min(s["peak_queued_ms"], s["following_gap_ms"]) >= 150 for s in steps
        ),
    )


def aux_queue(db, job, expected, after):
    tid, parts, *_ = sk.markers(db, sk.capture(db))
    starts = [p[0] for p in parts]
    aux = {p[2]: p for p in parts if p[3] == "aux_heads"}
    gaps = {
        p[2]: p
        for i, p in enumerate(parts)
        if p[3] == "unassigned"
        and parts[i - 1][3] in ("_rollout", "aux_heads")
        and parts[i + 1][3] == "_train_diffusion"
    }
    check(aux.keys() == gaps.keys() == set(sk.STEPS))
    api_end, current = {}, None
    syncs, issued, busy = defaultdict(list), defaultdict(list), defaultdict(list)
    host, device = sk.host_calls, sk.activities

    def observe_host(db, names):
        for api in host(db, names):
            a, b, thread, cid, kind, _, src = api
            if starts[0] <= a < parts[-1][1]:
                key = parts[bisect_right(starts, a) - 1]
                if key[3] == "aux_heads":
                    check(thread == tid)
                    if kind == "sync":
                        syncs[key[2]].append((a, b))
                    elif src == "RUNTIME" or cid not in api_end:
                        api_end[cid] = b
            yield api

    def observe_device(db):
        # The validated join calls Trace.record while this generator is paused.
        nonlocal current
        for a, kind, row in device(db):
            current = row[5]
            yield a, kind, row

    class Trace(sk.Timeline):
        def record(self, a, b, key, other, family, sha, geometry, size):
            super().record(a, b, key, other, family, sha, geometry, size)
            if key and key[3] == "aux_heads":
                check(not other and current in api_end)
                issued[key[2]].append((api_end.pop(current), a, b, family))
            for step, (lo, hi, _, _) in gaps.items():
                if a < hi and lo < b:
                    busy[step].append((max(lo, a), min(hi, b)))

    with patch.multiple(
        sk, Timeline=Trace, host_calls=observe_host, activities=observe_device
    ):
        ref = sk.extract(db, job)
    check(fingerprint(ref) == expected)
    rows = [measure(aux[s], issued[s], syncs[s], busy[s], gaps[s]) for s in sk.STEPS]
    data = dict(job=job, rank=0, steps=rows, summary=summary(rows))
    validate(data, ref, after)
    return data


def validate(data, ref, after):
    rows = data["steps"]
    check(type(rows) is list and len(rows) == len(after) == len(sk.STEPS))
    total = Counter()
    for step, row, following_ms in zip(sk.STEPS, rows, after, strict=True):
        check(type(row) is dict and set(POINTS) <= row.keys())
        r = unpack({k: v for k, v in row.items() if k not in POINTS}, FIELDS)
        check(
            r["step"] == step
            and 0 < r["attention"] <= r["kernels"] <= r["calls"] - r["dtoh"]
            and 0 < r["sync_calls"] <= r["sync_api_ns"]
            and max(r["quarter_ns"], r["half_ns"], r["three_quarters_ns"])
            <= r["peak_queued_ns"]
            <= r["work_ns"]
            and r["past_phase_ns"] <= r["work_ns"]
            and (row["following_host_ms"], row["following_gap_ms"])
            == tuple(following_ms)
        )
        stats = {k: unpack(row[k], WINDOW) for k in POINTS}
        check(stats["first"]["ordinal"] == 1)
        seen = {}
        for k, c in stats.items():
            if not c["ordinal"]:
                check(k == "post_attention" and not any(c.values()))
                continue
            check(
                c["ordinal"] <= r["sync_calls"]
                and seen.setdefault(c["ordinal"], c) == c
                and 0
                < c["duration_ns"]
                <= stats["longest"]["duration_ns"]
                <= r["sync_api_ns"]
                and c["offset_ns"] + c["duration_ns"] <= r["host_ns"]
                and c["dtoh_finishes"] <= min(c["pending"], r["dtoh"])
                and c["pending"] <= r["calls"]
                and bool(c["pending"]) == bool(c["queued_ns"])
                and c["attention_issued"] <= r["attention"]
                and c["drain_ns"]
                <= min(c["duration_ns"], stats["max_drain"]["drain_ns"])
                and c["drain_ns"] <= c["queued_ns"] <= r["peak_queued_ns"]
            )
            if c["attention_issued"] == r["attention"]:
                check(0 < stats["post_attention"]["ordinal"] <= c["ordinal"])
            if k == "post_attention":
                check(c["attention_issued"] == r["attention"])
        total.update(r)
    original = ref["phases"]["aux_heads"]
    for k, v in sk.summarize(total).items():
        if k in original:
            check(original[k] == v)
    for k, f in (("attention", "attention"), ("dtoh", "DtoH")):
        check(total[k] == original["families"].get(f, {}).get("calls", 0))
    check(
        fingerprint(data)
        == fingerprint(dict(job=ref["job"], rank=0, steps=rows, summary=summary(rows)))
    )
    return data


def stream_queue(expected, after):
    try:
        check(len(sys.argv) == 3 and re.fullmatch("[1-9][0-9]*", sys.argv[2]))
        uri = Path(sys.argv[1]).resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-8192")
            result = aux_queue(db, int(sys.argv[2]), expected, after)
        print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    except Exception:
        sys.exit("Auxiliary queue trace verification failed")


# Local verification
if __name__ == "__main__":
    try:
        check(len(sys.argv) == 4 and sys.argv[1] in ("--emit", "--check"))
        ref, waits = (
            json.loads(Path(p).read_bytes(), object_pairs_hook=hw.unique)
            for p in sys.argv[2:]
        )
        check(fingerprint(ref) == hw.cost.PIN and fingerprint(waits) == WAITS_PIN)
        if sys.argv[1] == "--emit":
            print(emit(ref, waits))
        else:
            row = json.load(sys.stdin, object_pairs_hook=hw.unique)
            validate(row, ref, following(ref, waits))
            print(json.dumps(row, allow_nan=False, separators=(",", ":")))
    except Exception:
        sys.exit("Invalid auxiliary queue report or references")
