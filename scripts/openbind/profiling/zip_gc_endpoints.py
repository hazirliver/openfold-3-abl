"""Recheck public 384-token controls and endpoints with background delivery.

Use python3 -BS -m scripts.openbind.profiling.zip_gc_endpoints [--json].
Each pair has its own matched control. Only the two scheduler comparisons
change the scheduled collection count. No training or private files needed.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import (
    paired_blocks,
    stack_seed_report,
    zip_compare,
    zip_freeze_rank,
    zip_gc_periods,
    zip_panel,
    zip_reuse_report,
)
from scripts.openbind.profiling.zip_gc_periods import check, close, number

ROOT = zip_panel.ROOT
BASE = dict(depth=12, crop=384, world_size=8, cpu_job=9330, timed_updates=180)
REUSE = dict(reuse_smoke_job=9604, reuse_receiver_384=True, reuse_gc=True)


class Study(NamedTuple):
    name: str
    kind: str
    control: int
    trial: int
    quality: int | None

    @property
    def roles(self):
        return (
            paired_blocks.SCHEDULED
            if self.kind in ("Schedule", "Freeze")
            else paired_blocks.ZIP
        )


STUDIES = (
    Study("gc-clean", "Schedule", 9483, 9482, 9511),
    Study("gc-clean-forward", "Schedule", 9522, 9523, 9547),
    Study("wide-12-suffix-gc", "Retain 16", 9527, 9528, 9554),
    Study("wide-12-suffix-gc-reverse", "Retain 16", 9570, 9569, 9592),
    Study("wide-12-reuse", "Reuse", 9605, 9606, 9630),
    Study("wide-12-reuse-reverse", "Reuse", 9632, 9631, 9636),
    Study("gc-freeze", "Freeze", 9609, 9610, 9633),
    Study("gc-freeze-reverse", "Freeze", 9650, 9649, 9671),
)


def _read(root, name, *, optional=False):
    path = root / f"zip-{name}.json"
    check(not path.is_symlink())
    if optional and not path.exists():
        return None
    check(path.is_file())
    record = json.loads(path.read_bytes(), object_pairs_hook=zip_panel._unique)
    check(type(record) is dict)
    return record


def _endpoint(study, row):
    """Apply the established per-seed and mean checks with exact role names."""
    if row is None:
        return None
    specs = {}
    if study.kind in ("Reuse", "Freeze"):
        if study.kind == "Reuse":
            trial = "reuse"
            fixed = dict(REUSE, matched_samples=1600)
            if study.trial < study.control:
                fixed["reuse_first"] = True
        else:
            trial = "scheduled"
            fixed = dict(zip_panel.GC, gc_clean=True, gc_freeze_384=True)
        specs[study.name] = zip_panel.Panel(
            ("control", trial), ((study.control, study.trial, study.kind, {}),), fixed
        )
    with patch.dict(zip_panel.PANELS, specs):
        points = zip_panel.panel(study.name, row)
    qjob = row["quality_job"]
    check(study.quality is None or qjob == study.quality)
    a, b = (points[j] for j in (study.control, study.trial))
    deltas = [y - x for x, y in zip(a[2:], b[2:], strict=True)]
    return dict(
        quality_job=qjob,
        selection=[a[0], b[0]],
        rmsd=[a[1], b[1]],
        selection_delta=b[0] - a[0],
        rmsd_delta=b[1] - a[1],
        positive_selection_seeds=sum(d > 0 for d in deltas),
        selection_omit_one=list(stack_seed_report.sensitivity(deltas)),
    )


def _freeze(arm, trial):
    boundaries = arm["gc_boundaries"]
    check(type(boundaries) is list and len(boundaries) == 8)
    counts = []
    for rank, rows in enumerate(boundaries):
        original = zip_freeze_rank.validate(
            dict(rank=rank, freeze=trial, rows=rows), rank, trial
        )
        counts.append(zip_freeze_rank.clean.validate(original, rank, True))
    check(arm["gen2"] == {k: sum(r[k] for r in counts) for k in counts[0]})
    check(
        max(r[-1]["peak_allocated_bytes"] for r in boundaries)
        == arm["peak_allocated_bytes"]
    )


def _arm(data, study, job):
    trial = job == study.trial
    check(type(data["job"]) is int and data["job"] == job)
    for name, n, tensors in (("warmup", 160, 60822), ("timed", 1440, 548134)):
        receiver = data["receiver"][name]
        check(
            all(type(receiver[k]) is int for k in ("deliveries", "ready", "unpinned"))
        )
        check(
            receiver["deliveries"] == n
            and receiver["unpinned"] == tensors
            and 0 <= receiver["ready"] <= n
        )
    gc = data["gen2"]
    explicit = 16 if study.kind == "Schedule" and not trial else 128
    check(
        set(gc) == {"explicit", "total", "residual"}
        and all(type(v) is int for v in gc.values())
        and gc["total"] >= gc["explicit"] == explicit
        and gc["residual"] == 0
    )
    if study.kind == "Freeze":
        _freeze(data, trial)
    else:
        check("gc_boundaries" not in data)
    norms = data["preclip"]
    clips = norms["above_threshold"]
    peak = number(norms["maximum"])
    check(
        norms["count"] == 1600
        and norms["threshold"] == 10
        and type(clips) is int
        and 0 <= clips <= 1600
        and (clips > 0) == (peak > 10)
        and peak > 0
    )
    if study.roles == paired_blocks.ZIP:
        n = 16 if study.kind == "Retain 16" and trial else 0
        check(
            data["retained_blocks"] == n
            and data["first_batch_attention"] == 434 - n
            and data["first_batch_cueq_attention"] == 376 - 2 * n
            and data["first_batch_cueq_multiply"] == 328 - 2 * n
            and data["clip_count"] == clips
            and data["peak_preclip_norm"] == peak
            and data["mean_capped_norm"] == norms["mean_capped"]
        )
        rate = data["hardware"]["tokens_s"]
    else:
        check(data["timed_valid_tokens"] == 494281)
        rate = data["valid_tokens_per_second"]
    if study.kind == "Reuse":
        check(
            type(data["first_batch_preparations"]) is int
            and data["first_batch_preparations"] == int(trial)
            and data["preparations"] == 1600 * int(trial)
        )
    else:
        check("preparations" not in data and "first_batch_preparations" not in data)
    step = number(data["seconds_per_update"])
    close(data["timed_seconds"], 180 * step)
    close(number(rate) * data["timed_seconds"], 494281)
    allocated = data["peak_allocated_bytes"]
    check(
        type(allocated) is int
        and 0 < allocated <= data["peak_reserved_bytes"]
        and step > 0
    )
    return dict(
        job=job,
        seconds=step,
        peak_gib=allocated / 2**30,
        clips=clips,
        peak_norm=peak,
        p95_s=number(data["p95_max_rank_seconds"]),
        extra_gen2=gc["total"] - explicit,
        late=1440 - data["receiver"]["timed"]["ready"],
    )


def _timing(study, pair, traffic):
    fixed = BASE.copy()
    c = pair["comparison"]
    if study.roles == paired_blocks.SCHEDULED:
        fixed.update(updates=200, candidate_traffic_per_run=traffic)
        if study.kind == "Freeze":
            fixed["gc_freeze_384"] = True
        check(c["matched_samples"] == 1600 and c["lr_updates"] == 200)
    else:
        fixed.update(matched_samples=1600)
        if study.kind == "Reuse":
            fixed.update(REUSE)
            if study.trial < study.control:
                fixed["reuse_first"] = True
        else:
            fixed.update(
                suffix_smoke_job=9034, suffix_gc=True, suffix_receiver_384=True
            )
            if study.trial < study.control:
                fixed["suffix_first"] = True
    zip_panel._fields(pair, fixed, (*study.roles, "comparison"))
    a, b = (pair[k] for k in study.roles)
    left, right = (_arm(a, study, study.control), _arm(b, study, study.trial))
    x, y = left["seconds"], right["seconds"]
    close(c["seconds_saved_per_update"], x - y)
    close(c["throughput_pct"], 100 * (x / y - 1))
    close(c["p95_saved_s"], left["p95_s"] - right["p95_s"])
    close(c["all_updates_saved_s"], a["all_updates_seconds"] - b["all_updates_seconds"])
    close(
        c["mean_capped_norm_delta"],
        b["preclip"]["mean_capped"] - a["preclip"]["mean_capped"],
    )
    if study.roles == paired_blocks.SCHEDULED:
        close(c["speedup"], x / y)
    else:
        close(c["baseline"], x)
        close(c["candidate"], y)
    return dict(
        control=left,
        trial=right,
        saved_ms=1000 * (x - y),
        saved_all_s=c["all_updates_saved_s"],
        throughput_pct=c["throughput_pct"],
    )


def summarize(root=ROOT):
    traffic = zip_compare.proof(zip_compare.rerun.ROOT, "zip-wide-12")
    zip_reuse_report.validate(_read(root, "wide-12-reuse-upstream"), 9604)
    outputs = []
    jobs = {j for s in STUDIES for j in (s.control, s.trial)}
    for s in STUDIES:
        pending = s.quality is None
        pair = _read(root, s.name, optional=pending)
        blocks = _read(root, s.name + "-blocks", optional=pending)
        scores = _endpoint(s, _read(root, s.name + "-quality", optional=pending))
        if scores:
            check(scores["quality_job"] not in jobs)
            jobs.add(scores["quality_job"])
        entry = dict(
            change=s.kind,
            jobs=[s.control, s.trial],
            timing=None,
            blocks=None,
            endpoint=scores,
        )
        if pair is None:
            check(blocks is None and scores is None)
        else:
            entry["timing"] = _timing(s, pair, traffic)
            if s.kind == "Schedule":
                zip_gc_periods.verify(_read(root, s.name + "-periods"), pair)
            if blocks is not None:
                paired_blocks.verify(blocks, pair)
                limits = blocks["omissions"][1]
                entry["blocks"] = dict(
                    faster=blocks["faster_blocks"],
                    min_saved_ms=limits["min_saved_ms"],
                    max_saved_ms=limits["max_saved_ms"],
                )
        outputs.append(entry)
    return outputs


def render(rows):
    lines = [
        "# Matched 384-token runs with background delivery",
        "",
        "Each pair used eight H100s, the wide decoder at depth 12 and seed 42. "
        "The schedule rows add a full collection every 12 updates. "
        "Other pairs keep that schedule. The lower job number ran first.",
        "",
        "| Change | Control → trial | s/update | ms saved | Faster blocks | "
        "Omit 30, ms saved | Peak GiB | Clips |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    endpoints = []
    for row in rows:
        a, b = row["jobs"]
        label = f"{a} → {b}"
        prefix = f"| {row['change']} | {label} |"
        t = row["timing"]
        if t is None:
            lines.append(prefix + " pending | — | — | — | — | — |")
        else:
            x, y = t["control"], t["trial"]
            v = row["blocks"]
            variation = (
                f"{v['faster']}/12 | {v['min_saved_ms']:.1f}–{v['max_saved_ms']:.1f}"
                if v
                else "pending | pending"
            )
            lines.append(
                f"{prefix} {x['seconds']:.4f} → {y['seconds']:.4f} | "
                f"{t['saved_ms']:.2f} | "
                f"{variation} | {x['peak_gib']:.2f} → {y['peak_gib']:.2f} | "
                f"{x['clips']} → {y['clips']} |"
            )
        q = row["endpoint"]
        if not q:
            endpoints.append(f"| {label} | pending | — | — | — | — | — |")
        else:
            low, high = q["selection_omit_one"]
            endpoints.append(
                f"| {label} | {q['quality_job']} | "
                f"{q['selection'][0]:.6f} → {q['selection'][1]:.6f} | "
                f"{q['selection_delta']:+.6f} | "
                f"{low:+.6f} to {high:+.6f} | "
                f"{q['rmsd'][0]:.6f} → {q['rmsd'][1]:.6f} | {q['rmsd_delta']:+.6f} |"
            )
    lines.extend(
        [
            "",
            "Timing covers updates 221–400 in 15-update blocks. The range "
            "omits each adjacent pair of blocks in turn. Peak is allocated GPU memory. "
            "Clips count norms above 10 across all 1,600 draws per arm.",
            "",
            "| Control → trial | Eval job | Selection ↑ | Δ selection | "
            "Δ selection omitting one seed | RMSD ↓ | Δ RMSD |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *endpoints,
            "",
            "Deltas use each trial’s own control at update 400. The same four targets "
            "and five evaluation seeds recur across checkpoints. The selection range "
            "shows how the mean difference changes when each evaluator seed is "
            "omitted in turn. The timing blocks "
            "and evaluation seeds share one training seed. These results cannot "
            "establish equivalence or combined gains.",
        ]
    )
    for kind in ("Retain 16", "Reuse", "Freeze"):
        scores = [r["endpoint"] for r in rows if r["change"] == kind]
        if len(scores) == 2 and all(scores):
            x, y = scores
            lines.extend(
                [
                    "",
                    f"For **{kind}**, control selection differed between orders by "
                    f"{abs(x['selection'][0] - y['selection'][0]):.6f} and trial "
                    f"selection by {abs(x['selection'][1] - y['selection'][1]):.6f}. "
                    "The corresponding absolute RMSD differences were "
                    f"{abs(x['rmsd'][0] - y['rmsd'][0]):.6f} and "
                    f"{abs(x['rmsd'][1] - y['rmsd'][1]):.6f}.",
                ]
            )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        result = summarize()
        print(json.dumps(result, allow_nan=False) if args.json else render(result))
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        parser.error("Missing or inconsistent scheduled comparison receipts")
