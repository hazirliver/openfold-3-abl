"""Check for triples of layout copies after the wide attention backward.

Run --emit locally, feed to python3 -BS - window.sqlite 9359 on the archive,
then --check or --report on the numeric JSON on stdin. The timing is for
the copy launches only. No tensor identity is available from this trace.
"""

import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from scripts.openbind.profiling import stack_chains as chains
from scripts.openbind.profiling import stack_patterns as sp

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
# Canonical JSON from two identical reads of the archived rank-zero trace.
TRACE_PIN = "9834299ad6f3b52af4866ee6812f0e97173e9700d5fd90f4047ed4c3d406d6ac"
PINS = {
    "kernels": "be53ead5e489eeb47e0a2260b9d6d2e9e7ea3acf15b9eac3a3e4a23beee62c8f",
    "patterns": "240fb06e87f630486b55fb94717bed5e5085cb97d8b98c274891e0946068fcdd",
    "chains": "6a5a9a7abbddd043f162f8174a073880a0d8514d9eeeb0609ac05ba43937f3ce",
}


# Standalone attribution
# From the complete sequence in attention-768.json (8943), ordinals 5–13.
# The finalizer is shared with narrower heads. Require all four wide waves,
# matching finalizers and the wide reduction contiguously on one stream.
WAVE = ("attention", "d7fc3fc0ed3ea54e", (12, 4, 56, 256, 1, 1))
LAST = ("attention", "d7fc3fc0ed3ea54e", (12, 4, 24, 256, 1, 1))
FINAL = ("attention", "6a2aee601981841c", (1152, 1, 1, 256, 1, 1))
FOLD = ("attention", "9b58bf4ac7cf8c30", (36864, 1, 1, 256, 1, 1))
SEQUENCE = (WAVE, FINAL) * 3 + (LAST, FINAL, FOLD)
WINDOW = 32
COUNTS = (
    "waves",
    "last",
    "folds",
    "anchors",
    "shape",
    "bmm",
    "before",
    "after",
    "triples",
)
METERED = ("shape", "bmm", "before", "after", "triple")


def _span(events, counts, groups):
    """Use device start order within a single stream and backward span."""
    keys, times = zip(*events, strict=True)
    copy = chains.KEYS["B"]
    bmm = tuple(chains.KEYS[t] for t in "CCBBG")
    hits = {i for i, k in enumerate(keys) if k == copy}
    packed = set()
    for i in hits:
        if i >= 2 and keys[i - 2 : i + 3] == bmm:
            packed.update((i, i + 1))
    counts["shape"] += len(hits)
    counts["shape_ns"] += sum(times[i] for i in hits)
    counts["bmm"] += len(packed)
    counts["bmm_ns"] += sum(times[i] for i in packed)
    free = hits - packed
    counts["waves"] += keys.count(WAVE)
    counts["last"] += keys.count(LAST)
    counts["folds"] += keys.count(FOLD)
    spans = [
        i
        for i, k in enumerate(keys)
        if k == WAVE and keys[i : i + len(SEQUENCE)] == SEQUENCE
    ]
    counts["anchors"] += len(spans)
    prev = 0
    for a, stop in zip(spans, spans[1:] + [len(keys)]):
        end = a + len(SEQUENCE)
        # Clip both windows at the neighboring anchors, so one copy can
        # appear at most once on either side. The two sides can overlap.
        left = [i for i in range(max(a - WINDOW, prev), a) if i in free]
        right = [i for i in range(end, min(stop, end + WINDOW)) if i in free]
        prev = end
        for name, positions in (("before", left), ("after", right)):
            counts[name] += len(positions)
            counts[name + "_ns"] += sum(times[i] for i in positions)
        if len(right) != 3:
            continue
        counts["triples"] += 1
        counts["triple_ns"] += sum(times[i] for i in right)
        # Include GEMM positions as a check on surrounding work. Preserve
        # their hashes and geometry, never add their time to the estimate.
        offsets = tuple(i - end + 1 for i in right)
        products = tuple(
            (i - end + 1, k[1], *k[2])
            for i in range(end, min(stop, end + WINDOW))
            if (k := keys[i])[0] == "gemm"
        )
        group = groups[offsets, products]
        group[0] += 1
        for slot, i in enumerate(right, 1):
            group[slot] += times[i]


def contexts(launches):
    streams = {}
    rows = [Counter() for _ in sp.sk.STEPS]
    groups = defaultdict(lambda: [0, 0, 0, 0])

    def close_span(part, events):
        if events:
            _span(events, rows[part[2] - sp.sk.STEPS.start], groups)

    for stream, start, end, part, key in launches:
        prior, span, events = streams.get(stream, (-1, None, []))
        sp.check(start > prior and end > start)
        if part != span:
            close_span(span, events)
            events = []
        if part and part[3] == "backward":
            sp.check(part[2] in sp.sk.STEPS and len(events) < 200000)
            events.append((key, end - start))
        streams[stream] = start, part, events
        sp.check(len(streams) <= 4096)
    for _, part, events in streams.values():
        close_span(part, events)
    fields = COUNTS + tuple(k + "_ns" for k in METERED)
    return dict(
        job=9359,
        rank=0,
        window=WINDOW,
        steps=list(sp.sk.STEPS),
        by_step=[{k: r[k] for k in fields} for r in rows],
        groups=[
            dict(offsets=list(o), gemms=[list(v) for v in g], count=r[0], copy_ns=r[1:])
            for (o, g), r in sorted(groups.items())
        ],
    )


def _read_trace(db, args, pin):
    # Replay all three reference reports, retaining only backward launches
    # for the new context check on the very same stream of observations.
    expected, pattern, proof = args
    sp.check(sp.fingerprint(sp.patterns(db, 9359, expected)) == pattern)
    names = sp.sk.capture(db)
    parts = sp.sk.markers(db, names)[1]
    sample = []
    opened = set()

    def capture_backward():
        for item in sp.launches(db, names, parts, {}):
            inside = item[3] and item[3][3] == "backward"
            # Preserve a break in device order even when the same host span
            # resumes on this stream after work issued outside backward.
            if inside or item[0] in opened:
                sample.append(item)
                sp.check(len(sample) <= 200000)
            if inside:
                opened.add(item[0])
            else:
                opened.discard(item[0])
            yield item

    previous = chains.scan(capture_backward())
    chains.anchor(previous, proof)
    sp.check(sp.fingerprint(previous) == pin)
    return contexts(sample)


def _stream_trace(args, pin):
    try:
        sp.check(len(sys.argv) == 3 and sys.argv[2] == "9359")
        uri = Path(sys.argv[1]).resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-8192")
            result = _read_trace(db, args, pin)
        print(json.dumps(result, separators=(",", ":"), allow_nan=False))
    except Exception:
        sys.exit("Head gradient trace verification failed")


# Local verification
def references():
    data = []
    for stem, pin in PINS.items():
        path = ROOT / f"stack-compile-768-{stem}.json"
        value = json.loads(
            path.read_bytes(), object_pairs_hook=sp.stack_kernel_report.unique
        )
        sp.check(sp.fingerprint(value) == pin)
        data.append(value)
    chains.validate(data[2], *data[:2])
    return data


def emit(ref, patterns, prior):
    core, sep, _ = chains.emit(ref, patterns).rpartition("\nrun_chains(")
    _, start, body = (
        Path(__file__).read_text().partition("\n# Standalone attribution\n")
    )
    reader, finish, _ = body.partition("\n# Local verification\n")
    sp.check(sep and start and finish)
    args = chains.evidence(ref, patterns)
    return "\n".join(
        (
            core,
            "chains = sys.modules[__name__]",
            reader,
            f"_stream_trace({args!r},{sp.fingerprint(prior)!r})",
        )
    )


def validate(data, previous, sites=104):
    sp.check(
        type(data) is dict
        and data.keys() == {"job", "rank", "window", "steps", "by_step", "groups"}
    )
    sp.check(
        sp.fingerprint([data[k] for k in ("job", "rank", "window", "steps")])
        == sp.fingerprint([9359, 0, WINDOW, list(sp.sk.STEPS)])
    )
    rows = data["by_step"]
    sp.check(type(rows) is list and len(rows) == len(sp.sk.STEPS))
    total = Counter()
    fields = set(COUNTS) | {k + "_ns" for k in METERED}
    for r, old in zip(
        rows, previous["phases"]["backward"]["bf16"]["by_step"], strict=True
    ):
        sp.check(type(r) is dict and r.keys() == fields)
        sp.check(all(type(v) is int and 0 <= v < 2**63 for v in r.values()))
        sp.check(
            r["last"] == r["folds"] == r["anchors"] == sites and r["waves"] == 3 * sites
        )
        sp.check(r["shape"] == old["shape_calls"] and r["shape_ns"] == old["shape_ns"])
        sp.check(r["bmm"] == 2 * old["full"] and r["bmm_ns"] == old["full_copy_ns"])

        def subset(n, t):
            sp.check(0 <= n <= t and bool(n) == bool(t))

        for side in ("before", "after"):
            sp.check(r[side] <= WINDOW * sites)
            subset(r[side], r[side + "_ns"])
            subset(
                r["shape"] - r["bmm"] - r[side],
                r["shape_ns"] - r["bmm_ns"] - r[side + "_ns"],
            )
        sp.check(r["triples"] <= sites)
        sp.check(r["after"] - 3 * r["triples"] <= WINDOW * (sites - r["triples"]))
        subset(3 * r["triples"], r["triple_ns"])
        subset(r["after"] - 3 * r["triples"], r["after_ns"] - r["triple_ns"])
        total.update(r)
    sp.check(type(data["groups"]) is list and len(data["groups"]) <= total["triples"])
    cases = duration = 0
    last = None
    for g in data["groups"]:
        sp.check(
            type(g) is dict and g.keys() == {"offsets", "gemms", "count", "copy_ns"}
        )
        n, t, o, products = (g[k] for k in ("count", "copy_ns", "offsets", "gemms"))
        sp.check(
            type(n) is int
            and n > 0
            and type(t) is list
            and len(t) == 3
            and all(type(x) is int and x >= n for x in t)
        )
        sp.check(
            type(o) is list
            and len(o) == 3
            and all(type(x) is int and 1 <= x <= WINDOW for x in o)
            and o == sorted(set(o))
        )
        sp.check(type(products) is list and len(products) <= WINDOW - 3)
        at = 0
        for item in products:
            sp.check(type(item) is list and len(item) == 8)
            i, sha, *geo = item
            sp.check(type(i) is int and at < i <= WINDOW and i not in o)
            sp.identity(dict(family="gemm", symbol=sha, geometry=geo))
            at = i
        sp.check(last is None or last < (o, products))
        last = o, products
        cases += n
        duration += sum(t)
    sp.check(cases == total["triples"] and duration == total["triple_ns"])
    return total


def report(data, previous):
    t = validate(data, previous)
    scale = len(sp.sk.STEPS) * 1e6
    other = t["shape_ns"] - t["bmm_ns"] - t["triple_ns"]
    lines = [
        "# Layout copies after wide attention backward at 768 tokens",
        "",
        "Job 9359, rank 0, updates 233–237. Each anchor ends with the wide "
        "dQ reduction after four leaf and finalization pairs. The projection "
        "backward suggests three BF16 layout copies per anchor. The windows "
        f"cover up to {WINDOW} kernel launches in each direction on one stream "
        "within one backward span. Stop at a neighboring anchor. Exclude "
        "[previously measured BMM pairs](stack-compile-768-chains.md).",
        "",
        "| Update | Anchors | Copies before | Copies after | Exact triples | "
        "Triple copy ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s, r in zip(data["steps"], data["by_step"], strict=True):
        lines.append(
            f"| {s} | {r['anchors']} | {r['before']} | {r['after']} | "
            f"{r['triples']} | {r['triple_ns'] / 1e6:.3f} |"
        )
    lines.extend(
        [
            "",
            f"The full shape took {t['shape_ns'] / scale:.2f} ms/update. "
            f"BMM pairs took {t['bmm_ns'] / scale:.2f} ms. "
            f"Exact triples account for **{t['triple_ns'] / scale:.2f} ms/update**. "
            f"Other copies took {other / scale:.2f} ms. "
            "Only copies after each anchor enter the triple total. The before window "
            "is a comparison and can overlap a preceding after window.",
            "",
            "Offsets count launches starting at one after the reduction. "
            "The [numeric export](head-grad-768-trace.json) gives each GEMM hash and "
            "grid and block dimensions. The table shows the most frequent layouts.",
            "",
            "| Anchors | Copy offsets | GEMM offsets | Triple µs per anchor |",
            "|---:|---|---|---:|",
        ]
    )
    for g in sorted(data["groups"], key=lambda x: -x["count"])[:8]:
        copies = ", ".join(map(str, g["offsets"]))
        gemms = ", ".join(str(v[0]) for v in g["gemms"]) or "—"
        mean = sum(g["copy_ns"]) / g["count"] / 1000
        lines.append(f"| {g['count']} | {copies} | {gemms} | {mean:.2f} |")
    lines.extend(
        [
            "",
            "These observations use GPU start order, ignoring transfers and fills. "
            "Adjacency cannot prove tensor identity, dependencies or removable cost. "
            "Times sum device durations without credit for GEMMs or reductions. "
            "Compare identical upstream gradients in both physical layouts with the "
            "same matrix products before changing stores. Include any added store "
            "cost and verify both input and weight gradients.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        sp.check(
            len(sys.argv) == 2 and sys.argv[1] in ("--emit", "--check", "--report")
        )
        refs = references()
        if sys.argv[1] == "--emit":
            print(emit(*refs))
        else:
            data = json.load(sys.stdin, object_pairs_hook=sp.stack_kernel_report.unique)
            validate(data, refs[2])
            sp.check(sp.fingerprint(data) == TRACE_PIN)
            if sys.argv[1] == "--report":
                print(report(data, refs[2]))
            else:
                print(json.dumps(data, allow_nan=False, indent=2))
    except Exception:
        sys.exit("Invalid head gradient trace or reference")
