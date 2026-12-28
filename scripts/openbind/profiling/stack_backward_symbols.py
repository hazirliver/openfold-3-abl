"""Identify exclusive time in the 'other' backward kernels of job 9359.

Use --emit KERNELS.json and pipe to python3 -BS - window.sqlite 9359.
Use --check KERNELS.json or --report KERNELS.json on the result via stdin.
Keep the verified stack-compile-768-backward-tail.json beside KERNELS.json.
Only digests and the reference family's counts and duration are streamed.
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

if __package__:
    from scripts.openbind.profiling import stack_backward_tail as tail
    from scripts.openbind.profiling.stack_backward_tail import (
        MS,
        backward_tail,
        check,
        fingerprint,
        ns,
        sk,
    )
else:
    import stack_backward_tail as tail
    from stack_backward_tail import MS, backward_tail, check, fingerprint, ns, sk


TAIL_PIN = "05f4e357176b6b797863efa764111195572ac6a4c6d0139492f2340f7b4558ea"


def pins(reference, timing):
    tail.report.validate(reference)
    tail.validate(timing, reference)
    counts = reference["phases"]["backward"]["families"]["other"]
    return (
        fingerprint(reference),
        fingerprint(timing),
        counts["calls"],
        ns(counts["work_ms"]),
    )


def emit(reference, timing):
    # Preserve the immutable SQLite connection, budget and exact original sweep.
    expected = pins(reference, timing)
    source = tail.emit(reference)
    call = "data = backward_tail(db, 9359, expected)"
    check(source.count(call) == 1)
    core, sep, last = source.rpartition("\n")
    check(sep and last == f"stream({expected[0]!r})")
    _, start, body = Path(__file__).read_text().partition("\n# Standalone reader\n")
    reader, end, _ = body.partition("\n# Local verification\n")
    check(start and end)
    return "\n".join(
        (
            core.replace(call, "data = symbol_cost(db, 9359, expected)"),
            reader,
            f"stream({expected!r})",
        )
    )


# Standalone reader
LIMIT, SHAPES = 16, 4
# No captured substrings are returned, including on a miss. Library and
# operation hints describe demangled text and do not establish ownership.
LIBRARIES = {
    "TPF": r"turbopairformer|turbo_pairformer|\btpf[_:]",
    "cuEq": r"cuequivariance|\bcueq[_:]",
    "PyTorch": r"\b(?:at|aten|torch|c10)::|pytorch",
    "NVIDIA": r"cudnn|cublas|cusparse|cusolver|cufft|cutlass|thrust::|cub::|"
    r"nvidia|nvjet|xmma|(?:hopper|ampere|sm_?[89]0)[_:]",
}
OPS = {
    "outer product": r"outer_?product|\bopm[_:]",
    "matrix product": r"matmul|batched_?mm|(?:^|[_: ])bmm|xmma|hgemm|wgmma|cublas",
    "attention": r"attention|attn|(?:^|[_: ])(?:mha|dkv|dq|pv)(?:[_: ]|$)|flash",
    "triangle": r"triangle|trimul",
    "softmax": r"softmax|logsumexp",
    "normalization": r"normaliz|(?:layer|batch|group|rms|vector)_?norm|moments",
    "convolution": r"convol|conv[123]d|implicit_?conv",
    "embedding": r"embedding|renorm",
    "concatenation": r"concat|catarray|parallel_?cat|cat_?kernel",
    "indexing": r"index|scatter|gather|take_?kernel",
    "ordering": r"sort|top_?k|radix|partition|selection",
    "scan": r"scan|cumsum|cumprod",
    "reduction": r"reduc|row_?sum|block_?sum|segmented|atomic_?add|welford",
    "layout": r"permute|transpose|strided|contiguous|relayout|reorder|pack_?kernel",
    "copy": r"copy|memset|memcpy|fill_?kernel",
    "cast": r"cast_?kernel|convert_?kernel",
    "random": r"philox|random|randn|bernoulli|curand",
    "activation": r"gelu|relu|sigmoid|silu|tanh|swish",
    "distance": r"cdist|pdist|pairwise_?distance",
    "pointwise": r"pointwise|elementwise|tensoriterator|vectorized_?kernel",
    "linear algebra": r"svd|cholesky|solver|jacobi|gesvd|triangular_?solve",
}


def hints(raw):
    name = raw.lower()
    lib = next(
        (k for k, pattern in LIBRARIES.items() if re.search(pattern, name)), "unknown"
    )
    if lib == "TPF" and re.search("sr_leaf|sr_merge|sr_finalize", name):
        return lib, "attention"
    op = next((k for k, pattern in OPS.items() if re.search(pattern, name)), "unknown")
    return lib, op if lib != "unknown" else "unknown"


def empty():
    return [[0] * 5 for _ in sk.STEPS]


def add(target, values):
    for dest, row in zip(target, values, strict=True):
        for i, v in enumerate(row):
            dest[i] += v


def stats(values):
    calls, late, work, solo, final = zip(*values, strict=True)
    return dict(
        calls=list(calls),
        tail_calls=list(late),
        work_ms=[v / MS for v in work],
        solo_ms=[v / MS for v in solo],
        tail_ms=[v / MS for v in final],
    )


def rank(row):
    return (
        -sum(ns(v) for v in row["tail_ms"]),
        -sum(ns(v) for v in row["solo_ms"]),
        row.get("symbol", ""),
        row.get("grid", []),
        row.get("block", []),
    )


def pack(groups, labels, expected, timing):
    by_symbol = defaultdict(list)
    totals = defaultdict(empty)
    for (symbol, geometry), values in groups.items():
        by_symbol[symbol].append(
            dict(grid=list(geometry[:3]), block=list(geometry[3:]), **stats(values))
        )
        add(totals[symbol], values)
    leaders = sorted([dict(symbol=s, **stats(v)) for s, v in totals.items()], key=rank)
    remainder = empty()
    omitted = 0
    for i, row in enumerate(leaders):
        s = row["symbol"]
        variants = sorted(by_symbol[s], key=rank)
        if i >= LIMIT:
            add(remainder, totals[s])
            omitted += len(variants)
            continue
        shapes = empty()
        for item in variants[SHAPES:]:
            add(shapes, groups[s, tuple(item["grid"] + item["block"])])
        lib, op = labels[s]
        row.update(
            library=lib,
            operation=op,
            shapes=len(variants),
            geometry=variants[:SHAPES],
            remainder=stats(shapes),
        )
    result = dict(
        job=timing["job"],
        rank=0,
        reference_sha256=expected[0],
        tail_sha256=expected[1],
        family="other",
        window_ms=250,
        steps=list(sk.STEPS),
        symbols=leaders[:LIMIT],
        remainder=dict(
            symbols=max(0, len(leaders) - LIMIT), shapes=omitted, **stats(remainder)
        ),
    )
    return reconcile(result, timing, expected)


def symbol_cost(db, job, expected):
    labels, owners, ends = {}, {}, {}
    events = defaultdict(list)
    original = sk.symbol

    def classify(raw, geometry):
        family, sha = original(raw, geometry)
        if family == "other":
            hint = hints(raw)
            check(labels.setdefault(sha, hint) == hint)
        return family, sha

    class Symbols(sk.Timeline):
        def record(self, a, b, key, other, family, sha, geometry, size):
            super().record(a, b, key, other, family, sha, geometry, size)
            if key and key[3] == "backward":
                s, phase = key[2:]
                ends[s] = max(ends.get(s, b), b)
                if family == "other":
                    group = self.groups[phase, family, sha, geometry]
                    owners[id(self.steps[s, phase]), id(group)] = s, sha, geometry
                    events[s].append((a, b, sha, geometry, False))

        def segment(self, end):
            if self.t < end and len(self.active) == 1:
                counters = self.active[0][2]
                if len(counters) == 3:
                    key = owners.get((id(counters[0]), id(counters[2])))
                    if key:
                        s, sha, geometry = key
                        events[s].append((self.t, end, sha, geometry, True))
            super().segment(end)

    # The existing tail reader subclasses this observer. Both see the same
    # sweep, with the original correlation, classification and solo checks.
    with patch.object(sk, "Timeline", Symbols), patch.object(sk, "symbol", classify):
        timing = backward_tail(db, job, expected[0])
    check(fingerprint(timing) == expected[1])
    groups = defaultdict(empty)
    for i, s in enumerate(sk.STEPS):
        cutoff = ends[s] - 250 * MS
        for a, b, sha, geometry, solo in events[s]:
            row = groups[sha, geometry][i]
            if solo:
                row[3] += b - a
                row[4] += max(0, b - max(a, cutoff))
            else:
                row[0] += 1
                row[1] += int(b > cutoff)
                row[2] += b - a
    return pack(groups, labels, expected, timing)


def reconcile(data, timing, expected):
    def series(row):
        values = []
        for calls, late, work, solo, final in zip(
            row["calls"],
            row["tail_calls"],
            row["work_ms"],
            row["solo_ms"],
            row["tail_ms"],
            strict=True,
        ):
            w, x, y = ns(work), ns(solo), ns(final)
            check(
                type(calls) is type(late) is int
                and 0 <= late <= calls <= w
                and bool(calls) == bool(w)
                and y <= x <= w
                and (not y or late)
            )
            values.append([calls, late, w, x, y])
        check(len(values) == len(sk.STEPS))
        return values

    def count(values):
        return sum(r[0] for r in values)

    check(
        fingerprint(timing) == expected[1] and timing["reference_sha256"] == expected[0]
    )
    symbols = data["symbols"]
    check(
        type(symbols) is list
        and 0 < len(symbols) <= LIMIT
        and sorted(symbols, key=rank) == symbols
    )
    seen = set()
    total = empty()
    verified = []
    for row in symbols:
        s, lib, op = row["symbol"], row["library"], row["operation"]
        check(
            type(s) is str
            and re.fullmatch("[0-9a-f]{16}", s)
            and s not in seen
            and (lib in LIBRARIES or lib == "unknown")
            and (op in OPS or op == "unknown")
            and (lib != "unknown" or op == "unknown")
        )
        seen.add(s)
        n, variants = row["shapes"], row["geometry"]
        values = series(row)
        check(
            type(n) is int
            and 1 <= n <= count(values)
            and type(variants) is list
            and len(variants) == min(n, SHAPES)
            and variants == sorted(variants, key=rank)
        )
        other = series(row["remainder"])
        check((count(other) > 0) == (n > SHAPES) and count(other) >= n - len(variants))
        sub, layouts, kept = empty(), set(), []
        add(sub, other)
        for item in variants:
            grid, block = item["grid"], item["block"]
            check(
                all(
                    type(g) is list
                    and len(g) == 3
                    and all(type(v) is int and 0 < v < 2**31 for v in g)
                    for g in (grid, block)
                )
            )
            key = tuple(grid + block)
            check(key not in layouts)
            layouts.add(key)
            shape = series(item)
            check(count(shape) > 0)
            add(sub, shape)
            kept.append(dict(grid=grid, block=block, **stats(shape)))
        check(sub == values)
        add(total, values)
        verified.append(
            dict(
                symbol=s,
                library=lib,
                operation=op,
                shapes=n,
                geometry=kept,
                remainder=stats(other),
                **stats(values),
            )
        )
    rest = data["remainder"]
    n, m = rest["symbols"], rest["shapes"]
    extra = series(rest)
    check(
        type(n) is type(m) is int
        and 0 <= n <= m <= count(extra)
        and bool(n) == bool(m) == bool(count(extra))
        and (not n or len(symbols) == LIMIT)
    )
    add(total, extra)
    check(count(total) == expected[2] and sum(row[2] for row in total) == expected[3])
    for row, step in zip(total, timing["steps"], strict=True):
        solo = [ns(r["solo_ms"].get("other", 0.0)) for r in step["slices"]]
        check(row[3] == sum(solo) and row[4] == solo[-1])
    checked = dict(
        rank=0,
        job=timing["job"],
        reference_sha256=expected[0],
        tail_sha256=expected[1],
        family="other",
        window_ms=250,
        steps=list(sk.STEPS),
        symbols=verified,
        remainder=dict(symbols=n, shapes=m, **stats(extra)),
    )
    check(fingerprint(data) == fingerprint(checked))
    return data


# Local verification
def validate(data, reference, timing):
    return reconcile(data, timing, pins(reference, timing))


def render(data, reference, timing):
    validate(data, reference, timing)
    symbols = data["symbols"]
    n = len(sk.STEPS)

    def mean_ms(row, k):
        return sum(ns(v) for v in row[k]) / MS / n

    full, late = [
        sum(mean_ms(row, k) for row in (*symbols, data["remainder"]))
        for k in ("solo_ms", "tail_ms")
    ]
    lines = [
        "# Unclassified kernels in the final 250 ms of backward",
        "",
        f"Job {reference['job']}, rank 0, updates 233–237. The original other family "
        f"ran alone for {late:.3f} ms in the last 250 ms and {full:.3f} ms across "
        "the full backward device interval, averaged over five updates. Each tail "
        "ends with the last GPU activity issued during the backward host range.",
        "",
        "Rows are ranked by final exclusive time across launch shapes. A call "
        "counts if its GPU interval intersects the window. Exclusive time counts "
        "only the portion running alone inside the window.",
        "",
        "| Symbol ID | Library hint | Operation hint | Shapes | Final calls/update | "
        "Final ms/update | Full ms/update |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in symbols:
        lines.append(
            f"| `{row['symbol']}` | {row['library']} | {row['operation']} | "
            f"{row['shapes']} | {sum(row['tail_calls']) / n:.1f} | "
            f"{mean_ms(row, 'tail_ms'):.3f} | {mean_ms(row, 'solo_ms'):.3f} |"
        )
    rest = data["remainder"]
    if rest["symbols"]:
        lines.append(
            f"| Remaining {rest['symbols']} | — | — | {rest['shapes']} | "
            f"{sum(rest['tail_calls']) / n:.1f} | {mean_ms(rest, 'tail_ms'):.3f} | "
            f"{mean_ms(rest, 'solo_ms'):.3f} |"
        )
    lines += [
        "",
        "## Leading launch shapes per symbol",
        "",
        "| Symbol ID | Grid | Block | Final ms/update | Full ms/update |",
        "|---|---|---|---:|---:|",
    ]
    for row in symbols:
        for shape in row["geometry"]:
            grid, block = ["×".join(map(str, shape[k])) for k in ("grid", "block")]
            lines.append(
                f"| `{row['symbol']}` | {grid} | {block} | "
                f"{mean_ms(shape, 'tail_ms'):.3f} | {mean_ms(shape, 'solo_ms'):.3f} |"
            )
    lines += [
        "",
        "IDs are 16 hexadecimal digits of the SHA-256 of each demangled "
        "symbol. Hints use fixed categories and can reflect template arguments. "
        "They establish neither an exact operation nor the availability of "
        "independent work on another GPU.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        check(len(sys.argv) == 3 and sys.argv[1] in ("--emit", "--check", "--report"))
        path = Path(sys.argv[2])
        ref = json.loads(path.read_bytes(), object_pairs_hook=tail.unique)
        baseline = json.loads(
            path.with_name("stack-compile-768-backward-tail.json").read_bytes(),
            object_pairs_hook=tail.unique,
        )
        check(fingerprint(ref) == tail.PIN and fingerprint(baseline) == TAIL_PIN)
        if sys.argv[1] == "--emit":
            print(emit(ref, baseline))
        else:
            payload = json.load(sys.stdin, object_pairs_hook=tail.unique)
            if sys.argv[1] == "--report":
                print(render(payload, ref, baseline))
            else:
                print(
                    json.dumps(
                        validate(payload, ref, baseline),
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                )
    except Exception:
        sys.exit("Invalid backward symbol evidence")
