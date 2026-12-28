"""Attribute variation in issued backward GPU work across five 9359 windows.

Emit with --emit KERNELS.json and stream to
python3 -B -S - window.sqlite 9359 chunk-00000.json
Verify the returned JSON with --check KERNELS.json on stdin.

Each launch uses the original API-entry attribution, including queued tails.
Rows group an opaque symbol's six-dimensional geometries by whether each
geometry occurs equally often, at varying positive counts, or intermittently.
An intermittent geometry can also indicate a missing operation. Identical
launch dimensions do not imply equal tensor sizes. Families, geometry classes
and symbols describe the same work. Their signed variance contributions use
cov(group, total) / var(total), including copies and fills in the denominator.
The descriptive slope uses five observations and a private rank-zero height.
Leave-one-out extrema show sensitivity to individual observations. No clean
throughput or generalization beyond the captured windows is implied.
"""

import inspect
import json
import math
import re
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

if __package__:
    from scripts.openbind.profiling import stack_kernel_report as report
    from scripts.openbind.profiling import stack_kernels as sk
    from scripts.openbind.profiling.stack_patterns import check, fingerprint, measure
else:
    import stack_kernel_report as report
    import stack_kernels as sk
    from stack_patterns import check, fingerprint, measure


PIN = "be53ead5e489eeb47e0a2260b9d6d2e9e7ea3acf15b9eac3a3e4a23beee62c8f"


def emit(reference):
    report.validate(reference)
    core, marker, _ = (
        Path(sk.__file__).read_text().partition('if __name__ == "__main__":')
    )
    _, start, body = Path(__file__).read_text().partition("\n# Standalone reader\n")
    check(marker and start)
    return "\n".join(
        (
            core,
            "import math\nfrom unittest.mock import patch\nsk = sys.modules[__name__]",
            *(inspect.getsource(fn) for fn in (check, fingerprint, measure)),
            body.partition("\n# Local verification\n")[0],
            f"stream({fingerprint(reference)!r})",
        )
    )


# Standalone reader
MODES = ("fixed", "varying_count", "intermittent")
MEMORY = {*sk.COPY.values(), "other_copy", "memset"}
LIMIT = 24


def unique(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs))
    return result


def heights(rows):
    check(type(rows) is list and len(rows) == 44)
    values = []
    for step, row in enumerate(rows, 201):
        h = row["height"]
        check(type(h) is int and 0 < h < 2**31)
        expected = dict(
            rank=0,
            step=step,
            calls=32,
            graphs=1,
            backend="inductor",
            threads=2,
            smoke=False,
            height=h,
        )
        check(fingerprint(row) == fingerprint(expected))
        if step in sk.STEPS:
            values.append(h)
    check(len(set(values)) >= 3)
    return values


def centered(values):
    return [len(values) * v - sum(values) for v in values]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def regression(x, ns):
    """Fit total work in ms against height in thousands, with an intercept."""
    a, b = centered(x), centered(ns)

    def slope(i):
        xx = centered([v for j, v in enumerate(x) if j != i])
        yy = centered([v for j, v in enumerate(ns) if j != i])
        return dot(xx, yy) / dot(xx, xx) / 1000

    leave = [slope(i) for i in range(len(x))]
    return dict(
        r=dot(a, b) / math.sqrt(dot(a, a) * dot(b, b)),
        ms_per_1000=slope(None),
        leave_one_out_min=min(leave),
        leave_one_out_max=max(leave),
    )


def empty():
    return [[0, 0] for _ in sk.STEPS]


def add(target, source):
    for x, y in zip(target, source, strict=True):
        x[0] += y[0]
        x[1] += y[1]


def weights(ref):
    ns = [round(r["backward"]["work_ms"] * 1e6) for r in ref["steps"]]
    check(len(set(ns)) > 1)
    return ns, centered(ns)


def series(values, w):
    calls, ns = map(list, zip(*values))
    return dict(
        step_calls=calls,
        step_ms=[v / 1e6 for v in ns],
        variance_pct=round(100 * dot(w[1], ns) / dot(w[1], w[0]), 8),
    )


def order(row):
    return (
        -abs(row["variance_pct"]),
        -sum(round(v * 1e6) for v in row["step_ms"]),
        row["family"],
        row["symbol"],
        row["mode"],
    )


def heading(ref):
    return dict(
        job=ref["job"],
        rank=0,
        reference_sha256=fingerprint(ref),
        steps=[
            dict(
                step=r["step"],
                **{
                    k: r["backward"][k]
                    for k in (
                        "work_ms",
                        "host_ms",
                        "gap_ms",
                        "overlap_ms",
                        "calls",
                        "kernels",
                    )
                },
            )
            for r in ref["steps"]
        ],
    )


def step_cost(db, job, expected, chunks):
    x = heights(chunks)
    shapes = defaultdict(empty)

    class Trace(sk.Timeline):
        def record(self, a, b, key, other, family, sha, geometry, size):
            super().record(a, b, key, other, family, sha, geometry, size)
            if key and key[3] == "backward":
                row = shapes[family, sha, geometry][key[2] - sk.STEPS.start]
                row[0] += 1
                row[1] += b - a

    # Reuse the exact correlation and coverage pass, including transfers.
    with patch.object(sk, "Timeline", Trace):
        ref = sk.extract(db, job)
    check(fingerprint(ref) == expected)
    w = weights(ref)
    families, modes, groups = defaultdict(empty), defaultdict(empty), defaultdict(empty)
    counts = defaultdict(int)
    for (family, sha, _), values in shapes.items():
        add(families[family], values)
        calls = [n for n, _ in values]
        if not sha:
            add(modes["transfers"], values)
            continue
        mode = (
            "intermittent"
            if not min(calls)
            else "fixed"
            if len(set(calls)) == 1
            else "varying_count"
        )
        add(modes[mode], values)
        key = family, sha, mode
        counts[key] += 1
        add(groups[key], values)
    rows = sorted(
        (
            dict(family=f, symbol=s, mode=m, shapes=counts[f, s, m], **series(v, w))
            for (f, s, m), v in groups.items()
        ),
        key=order,
    )
    rest = empty()
    for row in rows[LIMIT:]:
        add(rest, groups[row["family"], row["symbol"], row["mode"]])
    result = dict(
        **heading(ref),
        height_fit=regression(x, w[0]),
        families={k: series(v, w) for k, v in sorted(families.items())},
        geometry={k: series(modes[k], w) for k in (*MODES, "transfers")},
        top=rows[:LIMIT],
        other_kernels=series(rest, w),
    )
    validate(result, ref)
    return result


def validate(data, ref):
    """Reconcile per-step and per-family totals to the original nanosecond."""
    w = weights(ref)
    families = ref["phases"]["backward"]["families"]
    expected = heading(ref)
    expected.update(families={}, geometry={}, top=[])

    def values(row):
        v = [
            measure(n, t)
            for n, t in zip(row["step_calls"], row["step_ms"], strict=True)
        ]
        check(len(v) == len(sk.STEPS))
        return v

    total, memory, modes = empty(), empty(), empty()
    per_family, per_mode = defaultdict(empty), defaultdict(empty)
    for family, c in families.items():
        v = values(data["families"][family])
        check(tuple(map(sum, zip(*v))) == measure(c["calls"], c["work_ms"]))
        expected["families"][family] = series(v, w)
        add(total, v)
        if family in MEMORY:
            add(memory, v)
    for i, r in enumerate(ref["steps"]):
        bw = r["backward"]
        check(
            total[i] == [bw["calls"], w[0][i]]
            and total[i][0] - memory[i][0] == bw["kernels"]
        )
    for mode in (*MODES, "transfers"):
        v = values(data["geometry"][mode])
        calls = [n for n, _ in v]
        if mode == "fixed":
            check(len(set(calls)) == 1)
        if mode == "varying_count" and any(calls):
            check(all(calls))
        expected["geometry"][mode] = series(v, w)
        add(modes, v)
    check(total == modes and series(memory, w) == expected["geometry"]["transfers"])
    top, other = data["top"], values(data["other_kernels"])
    check(0 < len(top) <= LIMIT and sorted(top, key=order) == top)
    check(len(top) == LIMIT or not any(n for n, t in other))
    expected["other_kernels"] = series(other, w)
    add(memory, other)
    seen = set()
    for r in top:
        f, s, m, n = r["family"], r["symbol"], r["mode"], r["shapes"]
        check(
            f in families
            and f not in MEMORY
            and re.fullmatch("[0-9a-f]{16}", s)
            and m in MODES
            and (f, s, m) not in seen
        )
        seen.add((f, s, m))
        v = values(r)
        calls = [a for a, b in v]
        check(type(n) is int and 1 <= n <= sum(calls))
        if m != "intermittent":
            check(min(calls) >= n)
        if m == "fixed":
            check(len(set(calls)) == 1)
        if n == 1:
            check(
                (min(calls) == 0) == (m == "intermittent")
                and (len(set(calls)) == 1) == (m == "fixed")
            )
        add(memory, v)
        add(per_family[f], v)
        add(per_mode[m], v)
        expected["top"].append(
            dict(family=f, symbol=s, mode=m, shapes=n, **series(v, w))
        )
    check(total == memory)
    for key, buckets in (("families", per_family), ("geometry", per_mode)):
        for k, subtotal in buckets.items():
            check(
                all(
                    a <= b
                    for sub, all_ in zip(
                        subtotal, values(expected[key][k]), strict=True
                    )
                    for a, b in zip(sub, all_, strict=True)
                )
            )
    fit = data["height_fit"]
    check(
        fit.keys() == {"r", "ms_per_1000", "leave_one_out_min", "leave_one_out_max"}
        and all(type(v) is float and math.isfinite(v) for v in fit.values())
        and -1 <= fit["r"] <= 1
        and fit["r"] * fit["ms_per_1000"] >= 0
        and fit["leave_one_out_min"] <= fit["ms_per_1000"] <= fit["leave_one_out_max"]
    )
    expected["height_fit"] = fit
    check(fingerprint(data) == fingerprint(expected))


def stream(expected):
    try:
        check(len(sys.argv) == 4 and re.fullmatch("[1-9][0-9]*", sys.argv[2]))
        path = Path(sys.argv[3])
        check(not path.is_symlink() and path.stat().st_size <= 65536)
        chunks = json.loads(path.read_bytes(), object_pairs_hook=unique)
        uri = Path(sys.argv[1]).resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-8192")
            result = step_cost(db, int(sys.argv[2]), expected, chunks)
        print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    except Exception:
        sys.exit("Kernel cost verification failed")


# Local verification
if __name__ == "__main__":
    try:
        check(len(sys.argv) == 3 and sys.argv[1] in ("--emit", "--check"))
        ref = json.loads(Path(sys.argv[2]).read_bytes(), object_pairs_hook=unique)
        check(fingerprint(ref) == PIN)
        if sys.argv[1] == "--emit":
            print(emit(ref))
        else:
            report.validate(ref)
            data = json.load(sys.stdin, object_pairs_hook=unique)
            validate(data, ref)
            print(json.dumps(data, allow_nan=False, separators=(",", ":")))
    except Exception:
        sys.exit("Invalid kernel cost report or reference")
