"""Check proposed copy chains against the two archived 9359 summaries.

Use --emit KERNELS.json PATTERNS.json and stream the source to
python3 -B -S - window.sqlite 9359. Use --check or --report with the same
two references and the returned JSON on stdin. All times in JSON are integer
device ns. An adjacent pair with the expected GEMM is a candidate. A match
also has the expected immediate predecessor. Full context is a subset of
matches. Only the two matched copies own the reported opportunity.

The archived 384 traces motivated the longer contexts. Their timings, counts
and launch geometries are never substituted for those observed at 768.
"""

import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import stack_patterns as sp
else:
    import stack_patterns as sp


# Family, demangled ID, full grid and block from 9359. A lower-precision
# copy hint is not evidence that a particular operand was cast.
KEYS = {
    "B": ("copy_cast", "b6bd650f349a7a79", (147456, 1, 1, 128, 1, 1)),
    "C": ("copy_cast", "6d64df327b5ffa7c", (73728, 1, 1, 128, 1, 1)),
    "G": ("gemm", "a3e6542c3f0520ce", (2, 66, 1, 384, 1, 1)),
    "F": ("copy_cast", "f428dd0b489f5b42", (294912, 1, 1, 128, 1, 1)),
    "M": ("pointwise", "4a2d2d2f9cddf4a9", (73728, 1, 1, 128, 1, 1)),
    "H": ("gemm", "ff769e99b8e48d21", (132, 1, 1, 384, 1, 1)),
    "N": ("layer_norm", "1eb555b4a349d3bb", (589824, 1, 1, 32, 4, 1)),
}


# Chain reader
CASES = {"backward": {"bf16": "CBBG", "fp32": "MFFH"}, "aux_heads": {"fp32": "MFFH"}}
FIELDS = (
    "shape_calls",
    "shape_ns",
    "pairs",
    "matches",
    "first_ns",
    "second_ns",
    "gemm_ns",
    "full",
    "full_copy_ns",
    "full_gemm_ns",
    "lead_ns",
    "post_copy_ns",
    "norm_ns",
    "doublets",
)


def scan(launches):
    """Keep six consecutive kernels on each stream within one exclusive span."""
    tags = {v: k for k, v in KEYS.items()}
    rows = {
        phase: {
            dtype: [dict.fromkeys(FIELDS, 0) for _ in sp.sk.STEPS] for dtype in cases
        }
        for phase, cases in CASES.items()
    }
    streams = {}
    for stream, start, end, part, key in launches:
        prior, span, text, times, waiting = streams.get(stream, (-1, None, "", (), 0))
        sp.check(start > prior and end > start)
        if part != span:
            text, times, waiting = "", (), 0
        if part and part[3] in rows:
            phase = part[3]
            step = part[2] - sp.sk.STEPS.start
            tag = tags.get(key, "-")
            text = text[-5:] + tag
            times = (*times[-5:], end - start)
            waiting = max(0, waiting - 1)
            for dtype, code in CASES[phase].items():
                row = rows[phase][dtype][step]
                if tag == code[1]:
                    row["shape_calls"] += 1
                    row["shape_ns"] += times[-1]
                if text.endswith(code[1:]):
                    row["pairs"] += 1
                if text.endswith(code):
                    row["matches"] += 1
                    row["first_ns"] += times[-3]
                    row["second_ns"] += times[-2]
                    row["gemm_ns"] += times[-1]
                if dtype == "bf16" and text.endswith("CCBBG"):
                    row["full"] += 1
                    row["full_copy_ns"] += times[-3] + times[-2]
                    row["full_gemm_ns"] += times[-1]
                    row["lead_ns"] += sum(times[-5:-3])
                    # Consume disjoint pairs even for three or more repeats.
                    if waiting == 1:
                        row["doublets"] += 1
                        waiting = 0
                    else:
                        waiting = 6
                if dtype == "fp32" and text.endswith("MFFHFN"):
                    row["full"] += 1
                    row["full_copy_ns"] += times[-5] + times[-4]
                    row["full_gemm_ns"] += times[-3]
                    row["lead_ns"] += times[-6]
                    row["post_copy_ns"] += times[-2]
                    row["norm_ns"] += times[-1]
        streams[stream] = start, part, text, times, waiting
        sp.check(len(streams) <= 4096)
    for cases in rows.values():
        for dtype, by_step in cases.items():
            total = {k: sum(r[k] for r in by_step) for k in FIELDS}
            cases[dtype] = dict(total=total, by_step=by_step)
    return dict(job=9359, rank=0, steps=list(sp.sk.STEPS), phases=rows)


def inspect_row(row, dtype):
    sp.check(type(row) is dict and row.keys() == set(FIELDS))
    sp.check(all(type(n) is int and 0 <= n < 2**63 for n in row.values()))
    matches, full = row["matches"], row["full"]
    sp.check(full <= matches <= row["pairs"] <= row["shape_calls"] // 2)
    sp.check(row["doublets"] * 2 <= full and (dtype == "bf16" or not row["doublets"]))
    post = full if dtype == "fp32" else 0
    for key, calls in (
        ("full_copy_ns", 2 * full),
        ("full_gemm_ns", full),
        ("first_ns", matches),
        ("second_ns", matches),
        ("gemm_ns", matches),
        ("lead_ns", 2 * full - post),
        ("post_copy_ns", post),
        ("norm_ns", post),
    ):
        sp.check(row[key] >= calls and bool(calls) == bool(row[key]))
    for ns, count in (
        (row["first_ns"] + row["second_ns"] - row["full_copy_ns"], 2),
        (row["gemm_ns"] - row["full_gemm_ns"], 1),
    ):
        sp.check(ns >= count * (matches - full) and bool(ns) == (matches != full))
    left = row["shape_calls"] - 2 * matches - post
    ns = row["shape_ns"] - row["first_ns"] - row["second_ns"] - row["post_copy_ns"]
    sp.check(0 <= left <= ns and bool(left) == bool(ns))


def anchor(value, proof):
    """Validate the numeric schema, time partitions and nested counts."""
    sp.check(value.keys() == {"job", "rank", "steps", "phases"})
    sp.check(
        sp.fingerprint([value[k] for k in ("job", "rank", "steps")])
        == sp.fingerprint([9359, 0, list(sp.sk.STEPS)])
    )
    sp.check(value["phases"].keys() == CASES.keys())
    for phase, cases in CASES.items():
        group = value["phases"][phase]
        sp.check(group.keys() == cases.keys())
        used = Counter()
        for dtype in cases:
            item = group[dtype]
            sp.check(item.keys() == {"total", "by_step"})
            total, by_step = item["total"], item["by_step"]
            sp.check(type(by_step) is list and len(by_step) == len(sp.sk.STEPS))
            for row in [total, *by_step]:
                inspect_row(row, dtype)
            sp.check(total == {k: sum(r[k] for r in by_step) for k in FIELDS})
            bounds = proof[phase][dtype]
            sp.check([total["shape_calls"], total["shape_ns"]] == bounds["shape"])
            if phase == "backward":
                sp.check(
                    [[r["shape_calls"], r["shape_ns"]] for r in by_step]
                    == bounds["steps"]
                )
                sp.check(total["pairs"] == bounds["second"][0])
                for side in ("first", "second"):
                    calls, ns = bounds[side]
                    extra = calls - total["matches"]
                    extra_ns = ns - total[side + "_ns"]
                    sp.check(0 <= extra <= extra_ns and bool(extra) == bool(extra_ns))
            used["copy_cast"] += total["shape_ns"]
            used["gemm"] += total["gemm_ns"]
            used["copy_cast" if dtype == "bf16" else "pointwise"] += total["lead_ns"]
            used["layer_norm"] += total["norm_ns"]
        sp.check(all(t <= proof[phase]["limits"][k] for k, t in used.items()))


def extract_chains(db, job, expected, patterns_digest, proof):
    # patterns() first replays the original validated kernel report. Require
    # both fingerprints before making the independent, longer-window join.
    sp.check(job == 9359)
    observed = sp.patterns(db, job, expected)
    sp.check(sp.fingerprint(observed) == patterns_digest)
    names = sp.sk.capture(db)
    parts = sp.sk.markers(db, names)[1]
    result = scan(sp.launches(db, names, parts, {}))
    anchor(result, proof)
    return result


def run_chains(*args):
    try:
        sp.check(len(sys.argv) == 3 and sys.argv[2] == "9359")
        uri = Path(sys.argv[1]).resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-8192")
            result = extract_chains(db, 9359, *args)
        print(json.dumps(result, separators=(",", ":"), allow_nan=False))
    except Exception:
        sys.exit("Kernel chain verification failed")


# Local CLI
def evidence(ref, patterns):
    sp.stack_kernel_report.validate(ref)
    sp.validate(patterns, ref)
    sp.check(ref["job"] == 9359)
    proof = {}
    for phase, cases in CASES.items():
        stats = ref["phases"][phase]
        proof[phase] = dict(
            limits={
                k: round(stats["families"].get(k, {}).get("work_ms", 0) * 1e6)
                for k in ("copy_cast", "gemm", "pointwise", "layer_norm")
            }
        )
        for dtype, code in cases.items():
            prior, cp, _, gemm = (KEYS[t] for t in code)
            layouts = [
                g
                for r in stats["top"]
                if (r["family"], r["symbol"]) == cp[:2]
                for g in r["geometry"]
                if tuple(g["grid"] + g["block"]) == cp[2]
            ]
            sp.check(len(layouts) == 1)
            shape = layouts[0]
            bounds = proof[phase][dtype] = dict(
                shape=[shape["calls"], round(shape["work_ms"] * 1e6)]
            )
            if phase != "backward":
                continue
            rows = patterns["phases"][phase]["copy_cast"]["top"]
            matches = [r for r in rows if sp.identity(r) == cp]
            sp.check(len(matches) == 1)
            r = matches[0]
            sp.check(list(sp.measure(r["calls"], r["work_ms"])) == bounds["shape"])
            bounds["steps"] = [
                list(sp.measure(n, ms))
                for n, ms in zip(r["step_calls"], r["step_ms"], strict=True)
            ]
            pairs = {
                (sp.identity(p["before"]), sp.identity(p["after"])): list(
                    sp.measure(p["calls"], p["work_ms"])
                )
                for p in r["pairs"]
            }
            sp.check((prior, cp) in pairs and (cp, gemm) in pairs)
            bounds.update(first=pairs[prior, cp], second=pairs[cp, gemm])
    return sp.fingerprint(ref), sp.fingerprint(patterns), proof


def emit(ref, patterns):
    args = evidence(ref, patterns)
    core, marker, _ = sp.emit(ref).rpartition("\nstream_report(")
    _, start, source = Path(__file__).read_text().partition("\n# Chain reader\n")
    reader, finish, _ = source.partition("\n# Local CLI\n")
    sp.check(marker and start and finish)
    return "\n".join(
        (
            core,
            "sp = sys.modules[__name__]",
            f"KEYS = {KEYS!r}",
            reader,
            f"run_chains(*{args!r})",
        )
    )


def validate(value, ref, patterns):
    anchor(value, evidence(ref, patterns)[2])


def report(value, ref, patterns):
    validate(value, ref, patterns)
    scale = len(sp.sk.STEPS) * 1e6
    lines = [
        "# Copy sequences before matrix multiplication at 768 tokens",
        "",
        "Job 9359, rank 0, updates 233–237. Each row tracks a different phase "
        "or copy kernel. Counts cover all five updates. Times are summed device "
        "milliseconds per update, including queued work.",
        "",
        "| Phase | Copy | Pairs before GEMM | With lead | Full | Full per step | "
        "Matched copies, ms | Of which full, ms | GEMM, ms | "
        "All copies of this shape, ms |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    cost = 0
    for phase, cases in CASES.items():
        for dtype in cases:
            item = value["phases"][phase][dtype]
            row = item["total"]
            copies = row["first_ns"] + row["second_ns"]
            cost += copies
            calls = ", ".join(str(r["full"]) for r in item["by_step"])
            label = sp.stack_kernel_report.PHASES[phase]
            lines.append(
                f"| {label} | {dtype.upper()} | {row['pairs']} | {row['matches']} | "
                f"{row['full']} | {calls} | {copies / scale:.2f} | "
                f"{row['full_copy_ns'] / scale:.2f} | {row['gemm_ns'] / scale:.2f} | "
                f"{row['shape_ns'] / scale:.2f} |"
            )
    twins = value["phases"]["backward"]["bf16"]["total"]["doublets"]
    lines.extend(
        [
            "",
            "Each pair precedes a specific GEMM. The lead is one mixed-type copy "
            "for BF16 or a multiply for FP32. Full BF16 context requires two "
            f"preceding mixed-type copies. There are {twins} disjoint pairs of "
            "consecutive full BF16 sequences. Full FP32 context requires another copy "
            "of the same shape "
            "and layer normalization immediately after the GEMM.",
            "",
            f"The two copies in each sequence with a lead total **{cost / scale:.2f} "
            f"ms/update**. Halving only these durations could save at most "
            f"{cost / (2 * scale):.2f} ms/update before overlap. These copies are "
            "already included in the shape totals. GEMM and surrounding operations "
            "receive no savings credit.",
            "",
            "Adjacency uses device start order within one stream and one issuing host "
            "span. Transfers and fills are ignored. Earlier 384-token traces suggested "
            "the sequences to check. The matches cannot identify the call site, prove "
            "a dependency or establish which copies can be removed.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        sp.check(
            len(sys.argv) == 4 and sys.argv[1] in ("--emit", "--check", "--report")
        )
        references = [
            json.loads(
                Path(p).read_bytes(), object_pairs_hook=sp.stack_kernel_report.unique
            )
            for p in sys.argv[2:]
        ]
        if sys.argv[1] == "--emit":
            print(emit(*references))
        else:
            data = json.load(sys.stdin, object_pairs_hook=sp.stack_kernel_report.unique)
            if sys.argv[1] == "--report":
                print(report(data, *references))
            else:
                validate(data, *references)
                print(json.dumps(data, allow_nan=False, separators=(",", ":")))
    except Exception:
        sys.exit("Invalid kernel chains or references")
