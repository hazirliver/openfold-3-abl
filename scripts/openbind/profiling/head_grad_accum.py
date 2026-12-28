"""Classify the BF16 adds near the wide attention backward copy triples.

Pass --emit to the same immutable window.sqlite 9359 reader used for
head_grad_trace. Check the two independent exports with --candidate-digest
before pinning the result. Only the original rank-zero trace is accepted.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scripts.openbind.profiling import head_grad_trace as head
from scripts.openbind.profiling import stack_patterns as sp
from scripts.openbind.profiling.head_grad_trace import SEQUENCE, WAVE, WINDOW, contexts

PIN = "1ffea98d07fa7aebac3b8e895f82f7a8dadc96aaf32825f8399e29e765914e37"


# Standalone extension
ADD = ("pointwise", "b292436bdfddfd16", (73728, 1, 1, 128, 1, 1))


def neighborhoods(sample, trace_pin):
    from itertools import groupby

    proof = contexts(sample)
    sp.check(sp.fingerprint(proof) == trace_pin)
    streams = defaultdict(list)
    for stream, start, end, part, key in sample:
        streams[stream].append((part, key, end - start))
    groups = defaultdict(Counter)
    counts, times = Counter(), Counter()
    for stream in streams.values():
        for part, events in groupby(stream, key=lambda row: row[0]):
            if not part or part[3] != "backward":
                continue
            step = part[2]
            _, keys, ns = zip(*events, strict=True)
            anchors = []
            for i, key in enumerate(keys):
                if key == ADD:
                    counts[step] += 1
                    times[step] += ns[i]
                if key == WAVE and keys[i : i + len(SEQUENCE)] == SEQUENCE:
                    anchors.append(i)
            for i, stop in zip(anchors, anchors[1:] + [len(keys)]):
                begin = i + len(SEQUENCE)
                end = min(stop, begin + WINDOW)
                bucket = groups[step, keys[begin:end]]
                bucket["sites"] += 1
                for slot, value in enumerate(ns[begin:end]):
                    bucket[slot] += value
    return dict(
        trace_sha256=trace_pin,
        add_calls=[counts[s] for s in sp.sk.STEPS],
        add_ns=[times[s] for s in sp.sk.STEPS],
        regions=[
            dict(
                step=s,
                sites=row["sites"],
                launches=[
                    [family, symbol, list(geo), row[i]]
                    for i, (family, symbol, geo) in enumerate(keys)
                ],
            )
            for (s, keys), row in sorted(groups.items())
        ],
    )


# Local verification
def emit(refs, trace_pin=head.TRACE_PIN):
    core, call, args = head.emit(*refs).rpartition("\n_stream_trace(")
    marker = "return contexts(sample)"
    _, start, text = Path(__file__).read_text().partition("\n# Standalone extension\n")
    extra, finish, _ = text.partition("\n# Local verification\n")
    sp.check(call and start and finish and core.count(marker) == 1)
    return (
        core.replace(marker, f"return neighborhoods(sample, {trace_pin!r})")
        + extra
        + call
        + args
    )


def references():
    _, patterns, prior = head.references()
    path = head.ROOT / "head-grad-768-trace.json"
    proof = json.loads(
        path.read_bytes(), object_pairs_hook=sp.stack_kernel_report.unique
    )
    sp.check(sp.fingerprint(proof) == head.TRACE_PIN)
    head.validate(proof, prior)
    add = patterns["phases"]["backward"]["pointwise"]["top"][0]
    sp.check(
        sp.identity(add) == ADD and add["op"] == "add" and add["types"] == ["bf16"]
    )
    return proof, add


def validate(data, proof, add):
    """Reconcile 32-launch windows with the legacy copy, GEMM and add counts."""
    sp.check(
        type(data) is dict
        and data.keys() == {"trace_sha256", "add_calls", "add_ns", "regions"}
    )
    sp.check(data["trace_sha256"] == sp.fingerprint(proof))
    for key, expected in (
        ("add_calls", add["step_calls"]),
        ("add_ns", [round(t * 1e6) for t in add["step_ms"]]),
    ):
        sp.check(data[key] == expected and all(type(v) is int for v in data[key]))
    regions = data["regions"]
    sp.check(
        type(regions) is list
        and 0 < len(regions) <= sum(r["anchors"] for r in proof["by_step"])
    )
    groups = defaultdict(Counter)
    by_step = defaultdict(Counter)
    pair = add["pairs"][0]
    before, after = (sp.identity(pair[k]) for k in ("before", "after"))
    last = None
    for row in regions:
        sp.check(type(row) is dict and row.keys() == {"step", "sites", "launches"})
        s, n, ops = row["step"], row["sites"], row["launches"]
        sp.check(type(s) is int and s in sp.sk.STEPS and type(n) is int and n > 0)
        sp.check(type(ops) is list and len(ops) == WINDOW)
        keys, copies, gemms = [], [], []
        stats = by_step[s]
        stats["sites"] += n
        for i, op in enumerate(ops, 1):
            sp.check(type(op) is list and len(op) == 4)
            family, symbol, geo, ns = op
            key = sp.identity(dict(family=family, symbol=symbol, geometry=geo))
            sp.check(type(ns) is int and n <= ns < 2**63)
            keys.append(key)
            if key == head.chains.KEYS["B"]:
                copies.append(i)
                stats["copies_ns"] += ns
            elif family == "copy_cast":
                stats["other_copies_ns"] += ns
            elif family == "gemm":
                gemms.append((i, symbol, *geo))
            elif key == ADD:
                stats["near"] += n
                stats["near_ns"] += ns
        sp.check(last is None or last < (s, keys))
        last = (s, keys)
        sp.check(
            copies == [2, 3, 4] and [g[0] for g in gemms[:6]] == [5, 7, 10, 12, 15, 17]
        )
        # Only the add following each of the first three GEMM pairs.
        # Cross-check the entire population against a prior, independent
        # three-kernel scan. Later adds may belong to residuals.
        for i in (7, 12, 17):
            sp.check(keys[i - 1 : i + 2] == [before, ADD, after])
            stats["preceding_ns"] += ops[i - 1][3]
            stats["paired"] += n
            stats["paired_ns"] += ops[i][3]
        stats["first_ns"] += ops[7][3]
        bucket = groups[tuple(copies), tuple(gemms)]
        bucket["sites"] += n
        for i in copies:
            bucket[i] += ops[i - 1][3]
    sp.check(len(groups) == len(proof["groups"]))
    for prior in proof["groups"]:
        key = tuple(prior["offsets"]), tuple(map(tuple, prior["gemms"]))
        sp.check(key in groups and groups[key]["sites"] == prior["count"])
        sp.check([groups[key][i] for i in key[0]] == prior["copy_ns"])
    for idx, s in enumerate(sp.sk.STEPS):
        current, prev = by_step[s], proof["by_step"][idx]
        sp.check(current["sites"] == prev["anchors"] == prev["triples"])
        sp.check(current["copies_ns"] == prev["triple_ns"])
        sp.check(current["near"] <= data["add_calls"][idx])
        sp.check(current["near_ns"] <= data["add_ns"][idx])
    sp.check(sum(r["paired"] for r in by_step.values()) == pair["calls"])
    sp.check(
        sum(r["paired_ns"] for r in by_step.values()) == round(pair["work_ms"] * 1e6)
    )
    return by_step


def report(stats):
    total = sum(stats.values(), Counter())
    scale = 1e6 * len(stats)
    gross = (total["copies_ns"] + total["paired_ns"]) / scale
    partial = gross - total["first_ns"] / scale
    products = total["preceding_ns"] / scale
    per_site = 1000 * len(stats) / total["sites"]
    lines = [
        "# BF16 additions after wide attention backward",
        "",
        "Job 9359, rank 0, updates 233–237. Each row covers 32 kernels "
        "after every wide attention reduction in one stream and one backward "
        "span. Count the [three copies](head-grad-768-trace.md) at offsets "
        "2–4 and BF16 additions at offsets 8, 13 and 18. These follow the "
        "first three pairs of matrix products. The same launches account "
        f"for all {total['paired']:,} instances of the matching GEMM, add and "
        "cast sequence in the [previous scan](stack-compile-768-patterns.md).",
        "",
        "| Update | Sites | Triple copies ms | Paired adds ms | Other nearby adds ms |",
        "|---|---:|---:|---:|---:|",
    ]
    for step, row in sorted(stats.items()):
        lines.append(
            f"| {step} | {row['sites']} | {row['copies_ns'] / 1e6:.3f} "
            f"| {row['paired_ns'] / 1e6:.3f} "
            f"| {(row['near_ns'] - row['paired_ns']) / 1e6:.3f} |"
        )
    lines.extend(
        [
            "",
            f"The copies took {total['copies_ns'] / scale:.2f} ms/update and "
            f"the additions took {total['paired_ns'] / scale:.2f} ms/update. "
            f"The **{gross:.2f} ms/update** combined device time excludes "
            f"{(total['near_ns'] - total['paired_ns']) / scale:.2f} ms of "
            f"other matching adds and {total['other_copies_ns'] / scale:.2f} ms "
            "of other copies or casts in these windows. No matrix product or "
            "earlier BMM copy enters that total.",
            "",
            "If an existing gradient must be added before the three projected "
            "contributions, fusing only the three products risks changing BF16 "
            "rounding. Keeping the first add would leave at most "
            f"**{partial:.2f} ms/update** from the copies and two later adds.",
            "",
            "The matrix products just before the three adds took "
            f"{products:.2f} ms/update. If they compute the input gradients "
            "and a single kernel replaces them, saving 93 ms/update allows "
            f"**{(gross + products - 93) * per_site:.1f} µs/site** for the "
            "replacement and added store costs with three adds removed, or "
            f"**{(partial + products - 93) * per_site:.1f} µs/site** with two. "
            "This assumes fully exposed work and unchanged costs elsewhere.",
            "",
            "Launch order alone cannot identify operands or prove a speedup. "
            "Check actual gradient strides and accumulation order before attempting "
            "fusion. Compare the shared input and all weight gradients byte for byte.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        sp.check(len(sys.argv) == 2)
        if sys.argv[1] == "--emit":
            print(emit(head.references()))
        else:
            data = json.load(sys.stdin, object_pairs_hook=sp.stack_kernel_report.unique)
            stats = validate(data, *references())
            digest = sp.fingerprint(data)
            if sys.argv[1] == "--candidate-digest":
                print(digest)
            else:
                sp.check(sys.argv[1] in ("--check", "--report") and digest == PIN)
                if sys.argv[1] == "--check":
                    print(json.dumps(data, allow_nan=False, indent=2))
                else:
                    print(report(stats))
    except Exception:
        sys.exit("Invalid attention gradient neighborhood")
