"""Optional second pass over the same immutable rank-zero kernel export.

Emit with python3 -B -S -m scripts.openbind.profiling.stack_patterns --emit REF
and stream that source to python3 -B -S - window.sqlite JOB. Check the result
with the local module using --check REF < result.json. REF is the original
stack_kernels JSON. Only its canonical digest is embedded in the reader.

Time is summed device work issued in each phase over updates 233–237, including
queued tails. Neighbors are adjacent kernels in GPU start order on one stream,
ignoring transfers and fills. Empty neighbors mark a change of host span or
the end of observations. Adjacency does not establish a data dependency.
Type and operation hints describe symbol text only, never conversion direction.
"""

import hashlib
import json
import math
import re
import sqlite3
import sys
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import stack_kernel_report
    from scripts.openbind.profiling import stack_kernels as sk
else:
    import stack_kernel_report
    import stack_kernels as sk


def emit(reference):
    stack_kernel_report.validate(reference)
    core, marker, _ = (
        Path(sk.__file__).read_text().partition('if __name__ == "__main__":')
    )
    _, start, reader = Path(__file__).read_text().partition("\n# Standalone reader\n")
    check(marker and start)
    return "\n".join(
        (
            core,
            "import math\nsk = sys.modules[__name__]",
            reader.split("\n# Local CLI\n")[0],
            f"stream_report({fingerprint(reference)!r})",
        )
    )


# Standalone reader
PHASES = ("backward", "pairformer_stack")
TARGETS = ("copy_cast", "pointwise")
FAMILY = {k for k, _ in sk.FAMILIES} | {"other"}
TOP_SHAPES, TOP_PAIRS = 8, 3
TYPES = {
    "bf16": r"bfloat16|bf16",
    "fp16": r"(?<![a-z])(?:float16|half|fp16)",
    "fp32": r"\bfloat\b|float32|fp32",
    "fp64": r"\bdouble\b|float64|fp64",
}
OPS = {
    "transpose": "transpose_kernel",
    "cast_path": "withcast|cast_kernel|_to_copy",
    "copy": "direct_copy|copy_kernel|batchedcopy",
    **{
        op: rf"(^|[^a-z]){op}(functor|kernel|[^a-z]|$)"
        for op in ("add", "mul", "sub", "div", "neg", "where", "fill", "exp")
    },
}


def check(condition):
    if not condition:
        raise ValueError("Inconsistent kernel patterns")


def fingerprint(reference):
    raw = json.dumps(reference, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def hints(raw):
    text = raw.lower()
    types = [k for k, expr in TYPES.items() if re.search(expr, text)]
    ops = [k for k, expr in OPS.items() if re.search(expr, text)]
    return types, ops[0] if len(ops) == 1 or "cast_path" in ops else "other"


def launches(db, names, parts, metadata):
    """Reuse the validated entry-time convention, preferring a nested runtime API."""
    starts = [p[0] for p in parts]
    host = (r for r in sk.host_calls(db, names) if r[4] == "kernel")
    api, pending, cache = next(host, None), {}, {}
    sql = (
        "SELECT start,end,correlationId,streamId,demangledName,"
        + ",".join(sk.GEOMETRY)
        + f" FROM {sk.KIND}KERNEL ORDER BY start"
    )
    for a, b, cid, stream, ident, *dims in db.execute(sql):
        while api and api[0] <= a and api[0] < parts[-1][1]:
            if api[-1] == "RUNTIME" or api[3] not in pending:
                pending[api[3]] = api[0]
            api = next(host, None)
        entry = pending.pop(cid, None)
        if b <= starts[0]:
            continue
        check(type(stream) is int and stream >= 0)
        if entry is None or entry < starts[0]:
            yield stream, a, b, None, None
            continue
        part = parts[bisect_right(starts, entry) - 1]
        geo = tuple(dims)
        if (ident, geo) not in cache:
            family, digest = sk.symbol(names[ident], geo)
            cache[ident, geo] = (family, digest, geo)
            if family in TARGETS and digest not in metadata:
                metadata[digest] = hints(names[ident])
        yield stream, a, b, part, cache[ident, geo]


def signature(key):
    return dict(family=key[0], symbol=key[1], geometry=list(key[2])) if key else {}


def ranked_work(groups, limit):
    ordered = sorted(groups, key=lambda k: (-groups[k][1], -groups[k][0], k))
    tail = ordered[limit:]
    return ordered[:limit], dict(
        calls=sum(groups[k][0] for k in tail),
        work_ms=sum(groups[k][1] for k in tail) / 1e6,
    )


def add(group, duration):
    group[0] += 1
    group[1] += duration


def blank():
    return [0, 0]


def patterns(db, job, expected):
    reference = sk.extract(db, job)
    check(fingerprint(reference) == expected)
    names = sk.capture(db)
    parts = sk.markers(db, names)[1]
    totals, shapes = defaultdict(blank), defaultdict(lambda: defaultdict(blank))
    steps = defaultdict(lambda: [blank() for _ in sk.STEPS])
    neighbors = defaultdict(lambda: defaultdict(blank))
    streams, metadata = {}, {}
    count = 0

    def close(previous, after):
        nonlocal count
        _, part, before, focus, duration = previous
        if part and part[3] in PHASES and focus[0] in TARGETS:
            pairs = neighbors[part[3], focus]
            if (before, after) not in pairs:
                count += 1
                check(count <= 100000)
            add(pairs[before, after], duration)

    for stream, a, b, part, focus in launches(db, names, parts, metadata):
        before = ()
        if prior := streams.get(stream):
            check(prior[0] < a)
            if prior[1] == part and part:
                before = prior[3]
            close(prior, focus if before else ())
        streams[stream] = (a, part, before, focus, b - a)
        check(len(streams) <= 4096)
        if part:
            _, _, step, label = part
            add(totals[label, focus[0]], b - a)
            if label in PHASES and focus[0] in TARGETS:
                add(shapes[label, focus[0]][focus], b - a)
                add(steps[label, focus][step - sk.STEPS.start], b - a)
    for prior in streams.values():
        close(prior, ())
    for label, stats in reference["phases"].items():
        for family, c in stats["families"].items():
            if family in FAMILY:
                check(
                    totals.pop((label, family), None)
                    == [c["calls"], round(c["work_ms"] * 1e6)]
                )
    check(not totals)
    result = heading(reference)
    for label in PHASES:
        phase = result["phases"][label]
        for family in TARGETS:
            groups = shapes[label, family]
            top, rest = ranked_work(groups, TOP_SHAPES)
            rows = []
            for key in top:
                calls, ns = groups[key]
                by_step, contexts = steps[label, key], neighbors[label, key]
                best, other = ranked_work(contexts, TOP_PAIRS)
                types, op = metadata[key[1]]
                rows.append(
                    dict(
                        **signature(key),
                        types=types,
                        op=op,
                        calls=calls,
                        work_ms=ns / 1e6,
                        step_calls=[x for x, _ in by_step],
                        step_ms=[y / 1e6 for _, y in by_step],
                        pairs=[
                            dict(
                                before=signature(x),
                                after=signature(y),
                                calls=contexts[x, y][0],
                                work_ms=contexts[x, y][1] / 1e6,
                            )
                            for x, y in best
                        ],
                        other_pairs=other,
                    )
                )
            phase[family].update(top=rows, other=rest)
    validate(result, reference)
    return result


def heading(ref):
    def counts(row):
        return {k: row[k] for k in ("kernels", "work_ms")}

    data = dict(
        job=ref["job"],
        rank=0,
        reference_sha256=fingerprint(ref),
        steps=list(sk.STEPS),
        totals=counts(ref["totals"]),
        phases={},
    )
    for name in PHASES:
        p = ref["phases"][name]
        phase = data["phases"][name] = counts(p)
        for family in TARGETS:
            c = p["families"].get(family, {})
            phase[family] = dict(calls=c.get("calls", 0), work_ms=c.get("work_ms", 0.0))
    return data


def identity(row):
    if not row:
        check(row == {})
        return ()
    f, sha, g = row["family"], row["symbol"], row["geometry"]
    check(f in FAMILY and type(sha) is str and re.fullmatch("[a-f0-9]{16}", sha))
    check(
        type(g) is list
        and len(g) == 6
        and all(type(x) is int and 0 < x < 2**31 for x in g)
    )
    check(max(g[1:3]) <= 65535 and math.prod(g[3:]) <= 1024)
    return f, sha, tuple(g)


def measure(calls, ms):
    check(
        type(calls) is int
        and 0 <= calls < 2**63
        and type(ms) is float
        and 0 <= ms < 2**63 / 1e6
    )
    ns = round(ms * 1e6)
    check(calls <= ns and bool(calls) == bool(ns) and ms == ns / 1e6)
    return calls, ns


def partition(total, rows, other, limit):
    check(
        type(rows) is list and len(rows) <= limit and bool(rows) == bool(total["calls"])
    )
    check(type(other) is dict and other.keys() == {"calls", "work_ms"})
    check(not other["calls"] or len(rows) == limit)
    values = [measure(r["calls"], r["work_ms"]) for r in rows]
    check(
        all(n for n, t in values)
        and values == sorted(values, key=lambda v: v[::-1], reverse=True)
    )
    values.append(measure(other["calls"], other["work_ms"]))
    check(tuple(map(sum, zip(*values))) == measure(total["calls"], total["work_ms"]))


def validate(data, reference):
    """Check all payload keys and reconcile every time at nanosecond precision."""
    expected = heading(reference)
    for phase in PHASES:
        for family in TARGETS:
            group = data["phases"][phase][family]
            rows, tail = group["top"], group["other"]
            partition(group, rows, tail, TOP_SHAPES)
            expected["phases"][phase][family].update(top=rows, other=tail)
            seen = set()
            for r in rows:
                check(
                    r.keys()
                    == {
                        "family",
                        "symbol",
                        "geometry",
                        "types",
                        "op",
                        "calls",
                        "work_ms",
                        "step_calls",
                        "step_ms",
                        "pairs",
                        "other_pairs",
                    }
                )
                key = identity(r)
                check(key[0] == family and key not in seen)
                seen.add(key)
                check(
                    r["op"] in (*OPS, "other")
                    and r["types"] == [t for t in TYPES if t in r["types"]]
                )
                check(
                    all(
                        type(r[k]) is list and len(r[k]) == len(sk.STEPS)
                        for k in ("step_calls", "step_ms")
                    )
                )
                values = [
                    measure(n, t)
                    for n, t in zip(r["step_calls"], r["step_ms"], strict=True)
                ]
                check(
                    tuple(map(sum, zip(*values))) == measure(r["calls"], r["work_ms"])
                )
                partition(r, r["pairs"], r["other_pairs"], TOP_PAIRS)
                pairs = set()
                for p in r["pairs"]:
                    check(p.keys() == {"before", "after", "calls", "work_ms"})
                    for field in ("before", "after"):
                        check(
                            type(p[field]) is dict
                            and (
                                not p[field]
                                or p[field].keys() == {"family", "symbol", "geometry"}
                            )
                        )
                    pair = identity(p["before"]), identity(p["after"])
                    check(pair not in pairs)
                    pairs.add(pair)
    check(fingerprint(data) == fingerprint(expected))


def stream_report(expected):
    try:
        check(len(sys.argv) == 3 and re.fullmatch("[1-9][0-9]*", sys.argv[2]))
        uri = Path(sys.argv[1]).resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-8192")
            result = patterns(db, int(sys.argv[2]), expected)
        print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    except Exception:
        sys.exit("Kernel pattern verification failed")


# Local CLI
def report(value, ref):
    """Render only validated fields. The central kernel owns each duration."""
    stack_kernel_report.validate(ref)
    validate(value, ref)
    n = len(value["steps"])
    out = [
        "# Repeated GPU work at 768 tokens",
        "",
        f"Job {value['job']}, rank 0, updates 233–237. "
        "Times are summed device milliseconds per update for kernels issued "
        "in the named host phase. They include queued work. "
        "Use clean paired runs to measure speedups.",
        "",
        "Each row groups one anonymized kernel and launch geometry. "
        "Operation and type hints come from symbol text. They cannot establish "
        "tensor shape, the direction of a cast or its necessity. "
        "The last columns show the most expensive adjacent pair on the same "
        "stream and the middle kernel’s time in that context. "
        "Those milliseconds are already in the row total. "
        "Adjacency ignores transfers and fills and does not establish a dependency.",
    ]

    def neighbor(row):
        return stack_kernel_report.FAMILIES[row["family"]] if row else "Boundary"

    def dims(axes):
        return "×".join(map(str, axes)) if axes[1:] != [1, 1] else str(axes[0])

    for phase, p in value["phases"].items():
        for family in TARGETS:
            group = p[family]
            top = group["top"]
            if not top:
                continue
            work = group["work_ms"]
            shown = sum(r["work_ms"] for r in top)
            out.extend(
                [
                    "",
                    f"## {stack_kernel_report.PHASES[phase]} · "
                    f"{stack_kernel_report.FAMILIES[family].lower()}",
                    "",
                    f"{len(top)} leading shapes cover {shown / n:.1f} of "
                    f"{work / n:.1f} ms/update ({shown / work:.1%}).",
                    "",
                    "| ID | Grid / block | Hint | Calls/update | ms/update | "
                    "Before → after | ms in context |",
                    "|---|---|---|---:|---:|---|---:|",
                ]
            )
            for r in top:
                g = r["geometry"]
                pair = r["pairs"][0]
                hint = " ".join([r["op"].replace("_", " "), *r["types"]])
                out.append(
                    f"| `{r['symbol'][:8]}` | {dims(g[:3])} / {dims(g[3:])} | "
                    f"{hint} | {r['calls'] / n:.1f} | {r['work_ms'] / n:.2f} | "
                    f"{neighbor(pair['before'])} → {neighbor(pair['after'])} | "
                    f"{pair['work_ms'] / n:.2f} |"
                )
    return "\n".join(out)


if __name__ == "__main__":
    try:
        check(len(sys.argv) == 3 and sys.argv[1] in ("--emit", "--check", "--report"))
        ref = json.loads(
            Path(sys.argv[2]).read_bytes(), object_pairs_hook=stack_kernel_report.unique
        )
        if sys.argv[1] == "--emit":
            print(emit(ref))
        else:
            stack_kernel_report.validate(ref)
            value = json.load(sys.stdin, object_pairs_hook=stack_kernel_report.unique)
            if sys.argv[1] == "--report":
                print(report(value, ref))
            else:
                validate(value, ref)
                print(json.dumps(value, allow_nan=False, separators=(",", ":")))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        ArithmeticError,
        RecursionError,
    ):
        sys.exit("Invalid kernel patterns or reference")
