"""Render the anonymous stack_kernels JSON as Markdown, reading stdin or a file."""

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import stack_kernels as sk
else:
    import stack_kernels as sk

N = len(sk.STEPS)
METRICS = set(sk.summarize(sk.phase_counts()))
ACTIVITY = {"calls", "work_ms", "solo_ms"}
TRANSFERS = {*sk.COPY.values(), "other_copy", "memset"}
KERNELS = {name for name, _ in sk.FAMILIES} | {"other"}
PHASES = {
    "ema": "EMA",
    "wait": "Batch wait",
    "transfer": "Batch transfer",
    "run_trunk": "Other trunk work",
    "template": "Template",
    "msa_module": "MSA",
    "pairformer_stack": "Pairformer",
    "_rollout": "Other rollout work",
    "sample_diffusion": "Sampling",
    "aux_heads": "Auxiliary heads",
    "_train_diffusion": "Diffusion training",
    "loss": "Loss",
    "backward": "Backward",
    "clip_and_accumulate": "Gradient clipping and accumulation",
    "_sync_and_average_grads": "Gradient synchronization",
    "reset_accumulator": "Accumulator reset",
    "adam": "Adam",
    "unassigned": "Outside markers",
}
FAMILIES = {
    "nccl": "NCCL",
    "attention": "Attention",
    "triangle_multiplication": "Triangle multiplication",
    "softmax": "Softmax",
    "layer_norm": "Layer normalization",
    "split_k_reduce": "Split-K reduction",
    "gemm": "GEMM",
    "dropout": "Dropout",
    "activation": "Activation",
    "index": "Indexing",
    "reduce": "Reduction",
    "copy_cast": "Copy or cast",
    "multi_tensor": "Multi-tensor",
    "pointwise": "Pointwise",
    "triton": "Other Triton",
    "other": "Other kernels",
    "HtoD": "Host to device",
    "DtoH": "Device to host",
    "DtoD": "Device to device",
    "PtoP": "Peer to peer",
    "other_copy": "Other copies",
    "memset": "Memory fill",
}


def require(cond):
    if not cond:
        raise ValueError("Inconsistent kernel summary")


def keys(row, fields):
    require(type(row) is dict and row.keys() == fields)


def count(x):
    require(type(x) is int and 0 <= x < 2**63)
    return x


def numbers(row, fields):
    for k in fields:
        x = row[k]
        if k.endswith("_ms"):
            require(type(x) in (int, float) and 0 <= x < 2**63 / 1e6)
        else:
            count(x)


def check_activity(row):
    numbers(row, ACTIVITY)
    require(row["calls"] and 0 <= row["solo_ms"] <= row["work_ms"] > 0)


def reconcile(total, rows, fields, *, partial=False):
    for k in fields:
        values = [r[k] for r in rows]
        v = (
            max(values)
            if k == "max_gap_ms"
            else math.fsum(values)
            if k.endswith("_ms")
            else sum(values)
        )
        tolerance = 1e-7 if k.endswith("_ms") else 0
        require(abs(v - total[k]) <= tolerance or (partial and v <= total[k]))


def check_top(name, row):
    """Check even the fields that never appear in the public report."""
    families = row["families"]
    require(type(families) is dict and families.keys() <= KERNELS | TRANSFERS)
    for k, c in families.items():
        keys(c, ACTIVITY | ({"bytes"} if k in TRANSFERS and "bytes" in c else set()))
        if "bytes" in c:
            require(count(c["bytes"]) > 0)
        check_activity(c)
    reconcile(row, families.values(), ACTIVITY)
    require(
        row["kernels"] == sum(c["calls"] for k, c in families.items() if k in KERNELS)
    )
    top = row["top"]
    limit = 16 if name == "backward" else 4
    require(
        type(top) is list
        and len(top) <= 2 * limit
        and bool(top) == bool(row["kernels"])
    )
    selected = defaultdict(list)
    seen = set()
    for item in top:
        keys(item, ACTIVITY | {"family", "symbol", "shapes", "geometry"})
        check_activity(item)
        k = item["family"]
        digest = item["symbol"]
        require(
            k in families
            and k in KERNELS
            and type(digest) is str
            and re.fullmatch("[0-9a-f]{16}", digest)
            and digest not in seen
        )
        seen.add(digest)
        selected[k].append(item)
        shapes = count(item["shapes"])
        geo = item["geometry"]
        require(
            type(geo) is list
            and min(shapes, 2) <= len(geo) <= min(shapes, 4)
            and 0 < shapes <= item["calls"]
        )
        distinct = set()
        for g in geo:
            keys(g, ACTIVITY | {"grid", "block"})
            check_activity(g)
            for d in (g["grid"], g["block"]):
                require(
                    type(d) is list and len(d) == 3 and all(count(x) > 0 for x in d)
                )
            distinct.add(tuple(g["grid"] + g["block"]))
        require(len(distinct) == len(geo))
        reconcile(item, geo, ACTIVITY, partial=len(geo) < shapes)
    for k in families.keys() & KERNELS:
        reconcile(families[k], selected[k], ACTIVITY, partial=len(top) >= limit)


def check_counters(c, phase=False):
    keys(c, METRICS | ({"families", "top"} if phase else set()))
    numbers(c, METRICS)
    require(abs(c["host_ms"] - c["busy_ms"] - c["gap_ms"]) < 1e-7)
    require(c["max_gap_ms"] <= c["gap_ms"] <= c["gaps"] * c["max_gap_ms"] + 1e-7)
    require(bool(c["gaps"]) == bool(c["gap_ms"]))
    require(c["kernels"] <= c["calls"] and c["off_thread_calls"] <= c["calls"])
    for calls, duration in (
        ("calls", "work_ms"),
        ("kernels", "kernel_api_ms"),
        ("sync_calls", "sync_api_ms"),
        ("off_thread_calls", "off_thread_work_ms"),
    ):
        require(bool(c[calls]) == bool(c[duration]))
    require(
        max(c[k] for k in ("solo_ms", "off_thread_work_ms", "past_phase_ms"))
        <= c["work_ms"]
    )
    # Activity issued within this interval can outlive it. The part that
    # completed inside must fit the intersection including overlap.
    require(c["work_ms"] - c["past_phase_ms"] <= c["busy_ms"] + c["overlap_ms"] + 1e-7)


def validate(data):
    keys(data, {"job", "rank", "steps", "phases", "totals", "coverage"})
    require(count(data["job"]) > 0 and count(data["rank"]) == 0)
    coverage = data["coverage"]
    keys(
        coverage,
        {
            "runtime",
            "driver",
            "from_leading_guard",
            "unmatched_copy_apis",
            "unmatched_memset_apis",
        },
    )
    numbers(coverage, coverage)
    total = data["totals"]
    check_counters(total)
    require(total["calls"] == coverage["runtime"] + coverage["driver"])
    require(total["host_ms"] > 0 and total["solo_ms"] <= total["busy_ms"])
    if not coverage["from_leading_guard"]:
        require(total["busy_ms"] + total["overlap_ms"] <= total["work_ms"] + 1e-7)
        require(total["busy_ms"] - total["solo_ms"] <= total["overlap_ms"] + 1e-7)
    steps = data["steps"]
    require(type(steps) is list and len(steps) == N)
    for s, row in zip(sk.STEPS, steps, strict=True):
        keys(row, {"step", "cycles", "totals", "backward"})
        require(count(row["step"]) == s and count(row["cycles"]) == sk.CYCLES[s])
        check_counters(row["totals"])
        check_counters(row["backward"])
        require(row["backward"]["kernels"] and row["backward"]["busy_ms"])
        reconcile(row["totals"], [row["backward"]], METRICS, partial=True)
    phases = data["phases"]
    require(type(phases) is dict and sk.LABELS <= phases.keys() <= PHASES.keys())
    for name, c in phases.items():
        check_counters(c, True)
        check_top(name, c)
    reconcile(total, phases.values(), METRICS)
    reconcile(total, [s["totals"] for s in steps], METRICS)
    reconcile(phases["backward"], [s["backward"] for s in steps], METRICS)


def render(data):
    validate(data)
    total, p, steps = data["totals"], data["phases"], data["steps"]
    bw = p["backward"]
    wall = total["host_ms"]
    windows = [s["totals"]["host_ms"] for s in steps]
    pairs = [(name, k, c) for name, r in p.items() for k, c in r["families"].items()]
    pairs.sort(key=lambda r: (-r[2]["solo_ms"], -r[2]["work_ms"], r[0], r[1]))
    leader, family, biggest = pairs[0]
    lines = [
        "# H100 kernel costs at 768 tokens",
        "",
        f"Job {data['job']}, rank 0. Nsight Systems measured updates 233–237 "
        f"between consecutive EMA starts. The five windows averaged {wall / N:,.1f} ms "
        f"({min(windows):,.1f}–{max(windows):,.1f} ms) with 1, 4, 2, 3 and 3 "
        "trunk rounds. "
        "Use clean runs for throughput comparisons.",
        "",
        f"**{PHASES[leader]} · {FAMILIES[family]}** accounted for the most "
        f"time running alone ({biggest['solo_ms'] / N:,.1f} ms/update). "
        f"**Backward** issued {bw['kernels'] / N:,.0f} kernels per update "
        f"({100 * bw['kernels'] / total['kernels']:.1f}% of launches). "
        f"Its GPU work ran alone for {bw['solo_ms'] / N:,.1f} ms per update "
        f"({100 * bw['solo_ms'] / wall:.1f}% of wall time).",
        "",
        "## Time by phase",
        "",
        "All times are ms per update. The innermost host marker owns each instant. "
        "Busy counts the union of recorded GPU activity inside that marker. "
        "Gap counts time without recorded activity. Work sums device durations "
        "by launch time, including any portion that ran past the issuing phase. "
        "Solo counts only time in these windows without other recorded GPU work.",
        "",
        "| Phase | Wall | Busy | Gap | Work | Past phase | Solo | Kernels/update |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    order = sorted(p, key=lambda k: (-p[k]["host_ms"], k))
    chosen = set(order[:8]) | {leader, "backward"}
    rows = [("All", total)] + [(PHASES[k], p[k]) for k in order if k in chosen]
    rows.append(
        (
            "Remaining phases",
            {
                k: sum(p[phase][k] for phase in order if phase not in chosen)
                for k in METRICS
                if k != "max_gap_ms"
            },
        )
    )
    for name, r in rows:
        times = " | ".join(
            f"{r[k + '_ms'] / N:,.1f}"
            for k in ("host", "busy", "gap", "work", "past_phase", "solo")
        )
        lines.append(f"| {name} | {times} | {r['kernels'] / N:,.1f} |")
    lines.extend(
        [
            "",
            "## Largest costs by phase and family",
            "",
            "Rows rank by solo time. Families are inferred from kernel names. "
            "Fused kernels count once. Calls include copies and memory fills. "
            "NCCL may include waits for peers.",
            "",
            "The last column assumes a 2× speedup of one row and gives the time "
            "saved if every microsecond removed from summed work shortened the "
            "update. Overlap, queues and dependencies can reduce the saving. "
            "Treat each row separately.",
            "",
            "| Phase | Family | Calls/update | µs/call | Work ms/update | "
            "Solo ms/update | 2× ceiling, ms/update |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, k, c in pairs[:10]:
        lines.append(
            f"| {PHASES[name]} | {FAMILIES[k]} | {c['calls'] / N:,.1f} | "
            f"{1000 * c['work_ms'] / c['calls']:,.2f} | {c['work_ms'] / N:,.1f} | "
            f"{c['solo_ms'] / N:,.1f} | {min(wall, c['work_ms'] / 2) / N:,.1f} |"
        )
    coverage = data["coverage"]
    average_us = 1000 * total["kernel_api_ms"] / total["kernels"]
    transfers = total["calls"] - total["kernels"]
    lines.extend(
        [
            "",
            "## Launch counts and overlap",
            "",
            f"- The trace matched {total['kernels']:,} kernels and "
            f"{transfers:,} copies or fills to launches across five updates. "
            f"{coverage['unmatched_copy_apis']:,} copy and "
            f"{coverage['unmatched_memset_apis']:,} fill API calls had no matching "
            f"device record. Earlier launches contributed "
            f"{coverage['from_leading_guard']:,} operations.",
            f"- Other CPU threads issued {bw['off_thread_calls']:,} of "
            f"{bw['calls']:,} backward operations. Attribution uses API entry "
            "time in the same process, including autograd workers.",
            f"- Kernel launch APIs averaged {average_us:.2f} µs. A 10% cut "
            f"would remove {total['kernel_api_ms'] / 10 / N:,.1f} ms per update "
            "from summed host API time. This can overlap GPU execution.",
            f"- Concurrent GPU work added {total['overlap_ms'] / N:,.2f} ms per update "
            "above the busy union. The longest gap within one phase was "
            f"{total['max_gap_ms']:,.2f} ms. A gap alone cannot prove idleness.",
        ]
    )
    return "\n".join(lines)


def unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs))
    return data


if __name__ == "__main__":
    try:
        require(len(sys.argv) <= 2)
        raw = (
            Path(sys.argv[1]).read_bytes()
            if len(sys.argv) == 2
            else sys.stdin.buffer.read()
        )
        print(render(json.loads(raw, object_pairs_hook=unique)))
    except (OSError, KeyError, ValueError, TypeError, ArithmeticError, RecursionError):
        sys.exit("Invalid kernel summary")
