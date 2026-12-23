"""Rebuild all available individual S-series reports and the Nsight panel.

python3 scripts/openbind/profiling/nsys_panel.py docs/research/profiling/h100-20261223
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

if __package__:
    from scripts.openbind.profiling.nsys_report import render
else:
    from nsys_report import render

# Backend, crop, detailed rank, first and last reported update.
CASES = {
    "S01": ("cueq", 384, 0, 233, 237),
    "S02": ("native", 384, 0, 233, 237),
    "S03": ("triton", 384, 0, 233, 237),
    "S04": ("cueq", 640, 0, 233, 237),
    "S05": ("cueq", 768, 0, 233, 237),
    "S06": ("cueq", 384, 0, 320, 323),
    "S07": ("cueq", 384, 1, 233, 237),
}
LABELS = {"cueq": "cuEq", "native": "Native", "triton": "Triton"}
GROUPS = {
    "att_core": "Attention adapters and generic attention",
    "att_outer": "Triangle attention outside the adapters",
    "mult_core": "cuEq multiplication",
    "combine": "Native projection combination",
    "mult_outer": "Other triangle multiplication",
    "diffusion": "Diffusion and mini-rollout",
    "transition": "Transitions and outer product",
    "gradient": "Gradient handling, Adam and EMA",
    "other": "Remaining labelled kernels",
    "backward": "Direct backward marker",
    "nccl": "NCCL",
    "copies": "Memory copies",
    "memset": "Memory sets",
    "residual": "Unassigned work and edge correction",
    "total": "All GPU work",
}
SUBSETS = {
    "att": "All attention groups",
    "mult": "All multiplication groups",
    "recompute": "All marked recomputation kernels",
    "att_recompute": "Attention during recomputation",
    "mult_recompute": "Multiplication during recomputation",
    "bw_intersection": "GPU busy during host backward",
}


def category(phase, kind):
    if kind in ("nccl", "memset"):
        return kind
    if kind != "kernel":
        return "copies"
    if phase in ("_attention", "_cueq_triangle_attn", "_triton_evo_attn"):
        return "att_core"
    if ".tri_att_" in phase:
        return "att_outer"
    if phase == "_cueq_triangle_mult":
        return "mult_core"
    if phase == "_combine_projections":
        return "combine"
    if ".tri_mul_" in phase:
        return "mult_outer"
    if "diffusion" in phase or phase == "_rollout":
        return "diffusion"
    if "transition" in phase or "outer_product_mean" in phase:
        return "transition"
    if phase in {
        "adam",
        "ema",
        "clip_and_accumulate",
        "_sync_and_average_grads",
        "_flatten_dense_tensors",
        "_unflatten_dense_tensors",
        "reduce",
        "reset_accumulator",
    }:
        return "gradient"
    if phase == "backward":
        return "backward"
    return "other"


def metric(window, key, field="without_recorded_gpu_ms"):
    return window["host"][key][field]


def summarize(report, code):
    _, _, rank, first, last = CASES[code]
    windows = report["windows"]
    expected = {str(i) for i in range(first, last + 1)}
    if (
        report["rank"] != rank
        or report["requested_steps"] != [first, last]
        or set(windows) != expected
        or report["warnings"]
    ):
        raise ValueError(f"{code} requires review before inclusion")
    wc = Counter()
    for w in windows.values():
        for field in (
            "wall_ms",
            "gpu_work_ms",
            "gpu_busy_ms",
            "no_recorded_activity_ms",
            "nccl_without_other_activity_ms",
            "overlap_excess_ms",
        ):
            wc[field] += w[field]
        wc["bw_intersection"] += metric(w, "backward", "union_ms") - metric(
            w, "backward"
        )
        wc["wait"] += metric(w, "wait")
        wc["sync_wall"] += metric(w, "api_sync_in_averaging", "union_ms")
        wc["sync_gap"] += metric(w, "api_sync_in_averaging")
    n = len(windows)
    ct = Counter()
    seen = 0
    for row in report["issued_phases"]:
        if str(row["step"]) not in expected:
            raise ValueError("Unexpected phase step")
        key = category(row["phase"], row["kind"])
        ct[key] += row["work_ms"]
        seen += row["count"]
        if row["direction"] == "recompute" and row["kind"] == "kernel":
            wc["recompute"] += row["work_ms"]
            if key.startswith("att"):
                wc["att_recompute"] += row["work_ms"]
            if key.startswith("mult") or key == "combine":
                wc["mult_recompute"] += row["work_ms"]
    if seen != report["coverage"]["attributed_records"]:
        raise ValueError("Phase counts differ from coverage")
    ct["residual"] = wc["gpu_work_ms"] - sum(ct.values())
    if not math.isclose(sum(ct[g] for g in GROUPS), wc["gpu_work_ms"], abs_tol=0.00001):
        raise ValueError("GPU work did not reconcile")
    wc["att"] = ct["att_core"] + ct["att_outer"]
    wc["mult"] = ct["mult_core"] + ct["mult_outer"] + ct["combine"]
    wc["total"] = wc["gpu_work_ms"]
    wc.update(ct)
    return Counter({k: v / n for k, v in wc.items()})


def find_metrics(root, code, mode):
    backend, crop, rank, first, last = CASES[code]
    ids = [code] if mode == "nsys" else ["A1", "B1", "C1", "D1", "E1"]
    for folder in ("panel", "first"):
        for item in ids:
            rel = f"{folder}/{item}.json"
            path = root / "exports" / rel
            if not path.exists():
                continue
            data = json.loads(path.read_text())
            if (data["backend"], data["crop"], data["mode"]) != (backend, crop, mode):
                continue
            if mode == "off" and data["stop"] != 400:
                raise ValueError("Control ended early")
            if mode == "nsys" and data["rank"] != rank:
                raise ValueError("Unexpected detailed rank")
            window = f"{first}-{last}"
            return (f"[{item}](../exports/{rel})", data["windows"][window] * 1000, data)
    return None


def note(root, code, raw, report):
    backend, crop, _, first, last = CASES[code]
    control = find_metrics(root, code, "off")
    measured = find_metrics(root, code, "nsys")
    text, svg = render(report, code, backend, crop, hashlib.sha256(raw).hexdigest())
    cost = "—"
    if control:
        label, ref, base = control
        total = sum(w["wall_ms"] for w in report["windows"].values())
        source = "one-rank EMA interval"
        extra = ""
        if measured:
            prof, total, run = measured
            source = f"{prof} longest-rank callback interval"
            for key in ("valid", "recycles"):
                span = slice(first - 221, last - 220)
                if run[key][span] != base[key][span]:
                    raise ValueError(f"{code} {key} mismatch")
            extra = (
                f" Peak allocation was {run['peak']:.2f} GiB per GPU through "
                f"{run['stop']} versus {base['peak']:.2f} through 400. "
                "The different run lengths limit this comparison."
            )
        cost = f"{label} {total / ref - 1:+.1%}" + ("" if measured else " *")
        msg = (
            f"For updates {first}–{last}, the {source} took {total / 1000:.3f} s. "
            f"The clean {label} longest-rank callback interval took "
            f"{ref / 1000:.3f} s, a difference of {total / ref - 1:+.1%}. "
            "Placement and run variability confound collector overhead." + extra
        )
        text = text.replace(
            "Disturbance is unmeasured here. Use clean controls for throughput.", msg
        )
    text += (
        f"\n[Aggregate](../exports/{code}.json) · "
        "[Nsight comparison](../reports/nsys.md)\n"
        "\nRebuild the comparison and control annotations from the repository root "
        'with `python3 scripts/openbind/profiling/nsys_panel.py "$OUT"`.\n'
    )
    (root / "results" / f"{code}.md").write_text(text)
    (root / "figures" / f"{code}.svg").write_text(svg)
    return cost


def table(lines, data, labels):
    lines.append("| Mean ms per update | " + " | ".join(data) + " |")
    lines.append("|---|" + "---:|" * len(data))
    for k, name in labels.items():
        cells = [
            f"{v[k]:,.1f}" if abs(v[k]) >= 0.05 or v[k] == 0 else f"{v[k]:.3f}"
            for v in data.values()
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")


def summary(root, reports, stats, costs):
    lines = ["# Nsight Systems · where the GPU waited", ""]
    if "S01" in reports:
        a, b = [reports["S01"]["windows"][str(i)] for i in (236, 237)]
        lines.extend(
            [
                f"In [S01](../results/S01.md), update 236 took "
                f"{(a['wall_ms'] - b['wall_ms']) / 1000:.2f} s longer than 237. "
                f"Rank 0 waited for input with no recorded GPU activity for "
                f"**{metric(a, 'wait') / 1000:.2f} s** versus "
                f"{metric(b, 'wait') / 1000:.2f} s. "
                f"NCCL ran alone for {a['nccl_without_other_activity_ms']:.1f} and "
                f"{b['nccl_without_other_activity_ms']:.1f} ms. "
                "The long wait precedes compute on this rank. Identifying the first "
                "late worker requires all ranks’ timestamps.",
                "",
                "![Rank 0 busy time and gaps in cuEq 384](../figures/S01.svg)",
                "",
            ]
        )
    lines.extend(
        [
            "## What changed under collection?",
            "",
            "Each trace covers one rank of an eight-H100 restart from the verified "
            "step-200 checkpoint. Nsight Systems 2025.3.2 collected CUDA, NVTX and "
            "OS runtime events inside the rank. Wall spans consecutive EMA starts. "
            "Busy is the union of kernels, copies and memory sets across streams. "
            "Gap is wall minus busy. Input reports the portion of trainer fetch "
            "inside that gap. All durations below are means per update in ms.",
            "",
            "| Note | Path | Rank | Steps | Wall | Busy | Gap | Input | Control Δ |",
            "|---|---|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for code, v in stats.items():
        backend, crop, rank, a, b = CASES[code]
        lines.append(
            f"| [{code}](../results/{code}.md) | {LABELS[backend]} {crop} | {rank} "
            f"| {a}–{b} | {v['wall_ms']:,.1f} | {v['gpu_busy_ms']:,.1f} | "
            f"{v['no_recorded_activity_ms']:,.1f} | {v['wait']:,.1f} | {costs[code]} |"
        )
    lines.extend(
        [
            "",
            "Control Δ compares the longest rank’s callback window in each "
            "diagnostic with the same updates in one clean run. An asterisk "
            "uses the traced rank’s EMA interval as numerator. A dash means the "
            "control export is missing. Different placements and run variation "
            "confound these estimates. S06 changes steps and S07 changes rank in "
            "a separate run. None measures an optimization speedup.",
            "",
            "## Which operation changed?",
            "",
        ]
    )
    for lhs, rhs in (("S02", "S01"), ("S03", "S01"), ("S05", "S04")):
        if lhs in stats and rhs in stats:
            delta = {k: stats[lhs][k] - stats[rhs][k] for k in (*GROUPS, *SUBSETS)}
            lines.append(
                f"- **{lhs} minus {rhs}** gave {delta['total']:+,.1f} ms of GPU "
                f"work per update. Attention contributed {delta['att']:+,.1f} ms, "
                f"multiplication {delta['mult']:+,.1f} ms, explicit copies "
                f"{delta['copies']:+,.1f} ms and the residual "
                f"{delta['residual']:+,.1f} ms. Marked recomputation across "
                f"all groups changed by {delta['recompute']:+,.1f} ms."
            )
    lines.extend(
        [
            "",
            "The table adds recorded device durations, including concurrent work. "
            "Each record belongs to the innermost range on its submitting CPU thread. "
            "CUDA correlation IDs connect calls to kernels. The residual reconciles "
            "the full duration of marked records against activity clipped to the "
            "window, including launches outside marked ranges. GPU work may overlap "
            "other work or waits on another rank.",
            "",
        ]
    )
    table(lines, stats, GROUPS)
    lines.extend(
        [
            "These additional views overlap the preceding rows. The last row is a "
            "device interval union intersected with host backward, including "
            "recomputation and any earlier launches still running.",
            "",
        ]
    )
    table(lines, stats, SUBSETS)
    lines.extend(
        [
            "The attention group includes `_attention`, `_cueq_triangle_attn` and "
            "`_triton_evo_attn`, plus the outer triangle modules. Generic attention "
            "also runs elsewhere. The data cannot isolate triangle attention alone. "
            "Multiplication includes `_cueq_triangle_mult`, native "
            "`_combine_projections` and outer incoming and outgoing modules. "
            "Stock OF3 Triton retains native training multiplication. Explicit "
            "copies exclude layout conversions implemented by kernels.",
            "",
            "The direct backward marker covers calls issued on the marked thread. "
            "Autograd workers can launch kernels on other threads. The residual "
            "therefore includes unknown backward work. Assigning the entire residual "
            "to gradients would overstate the evidence.",
            "",
            "## Were collectives or scalar reads responsible?",
            "",
            "NCCL alone counts the union of NCCL kernel intervals outside other "
            "device activity. A kernel may be waiting for peers. The peak column "
            "identifies the largest individual update. Sync and sync in gap use "
            "the host synchronization API union inside gradient averaging. Small "
            "reads are 1–8 byte device-to-host transfers in that phase.",
            "",
            "| Trace | NCCL alone ms | Peak step · ms | Median ms | Small reads/update "
            "| Sync ms | Sync in gap ms | Labelled device records |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for code, report in reports.items():
        times = {
            s: w["nccl_without_other_activity_ms"] for s, w in report["windows"].items()
        }
        peak = max(times, key=times.get)
        reads = sum(
            report["issued_counts"][s].get("small_DtoH_in_averaging", 0) for s in times
        )
        cov = report["coverage"]
        v = stats[code]
        lines.append(
            f"| [{code}](../exports/{code}.json) | "
            f"{v['nccl_without_other_activity_ms']:.1f}"
            f" | {peak} · {times[peak]:,.1f} | {median(times.values()):.1f} | "
            f"{reads / len(times):,.1f} | {v['sync_wall']:.1f} | {v['sync_gap']:.1f} | "
            f"{cov['attributed_records']:,}/{cov['device_records']:,} |"
        )
    timeline_path = root / "exports/panel/S01-timeline.json"
    if timeline_path.exists() and "S01" in reports:
        timeline = json.loads(timeline_path.read_text())
        intro = timeline["233"]
        stall = timeline["236"]
        arrival = {r["rank"]: r["arrival"] for r in intro["ranks"]}
        delay = max(arrival.values()) - arrival[0]
        nccl = reports["S01"]["windows"]["233"]["nccl_without_other_activity_ms"]
        lines.extend(
            [
                "",
                f"The [S01 all-rank timeline](../exports/panel/S01-timeline.json) "
                f"places rank {intro['late']} at the first reduction {delay:.1f} ms "
                f"after rank 0 on update 233. Rank 0 recorded {nccl:.1f} ms of "
                "NCCL without other GPU activity. This agreement is consistent "
                "with waiting for a peer. On update 236 the last arrival was rank "
                f"{stall['late']}, with {stall['skew']:,.1f} ms between first and "
                "last arrivals. Profiling one rank can itself change that order.",
            ]
        )
    lines.extend(
        [
            "",
            "The read count is consistent with per-parameter participation checks "
            "and a global count in `openfold3/core/utils/grad_manager.py`. Sync in "
            "gap excludes concurrent GPU work but misses host dispatch between "
            "calls. It cannot establish savings from changing the branch.",
            "",
            "The exporter cannot verify dropped events. Inspect the private logs "
            "before treating gaps as idle time. Nsight and CUPTI share a source "
            "of device events.",
            "",
            "## Rebuild",
            "",
            "Run this command from the project root. Individual notes document "
            "how to extract each private SQLite file on a CPU worker.",
            "",
            "```bash",
            "python3 scripts/openbind/profiling/nsys_panel.py "
            f"docs/research/profiling/{root.name}",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def build(root):
    for folder in ("results", "figures", "reports"):
        (root / folder).mkdir(exist_ok=True)
    reports, stats, costs = {}, {}, {}
    for code in CASES:
        path = root / "exports" / f"{code}.json"
        if path.exists():
            raw = path.read_bytes()
            report = reports[code] = json.loads(raw)
            stats[code] = summarize(report, code)
            costs[code] = note(root, code, raw, report)
    if not reports:
        raise ValueError("No S-series exports available")
    (root / "reports/nsys.md").write_text(summary(root, reports, stats, costs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    build(parser.parse_args().campaign)
