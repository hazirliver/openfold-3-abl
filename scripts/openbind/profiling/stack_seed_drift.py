"""Locate the onset of numerical differences in the seed-43 delivery runs.

Pipe --emit to python3 -BS - in the profiling directory. The reader verifies
each pair in its own snapshot, then computes rank-aggregated differences in
memory on the cluster. It publishes no individual samples or raw rank traces.
"""

import argparse
import inspect
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import fmean

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import stack_clip_check as clips
from scripts.openbind.profiling.hopper_checks import expect, require, unique
from scripts.openbind.profiling.stack_clip_check import digest
from scripts.openbind.profiling.stack_receiver_variation import _draws

CAMPAIGNS = {
    card.SEED_DUAL: "repeat-E0bUbhVd",
    card.SEED_TRI: "repeat-qRiZgYvv",
    card.SEED_INDEX: "repeat-86pcNKOy",
}
PAIRS = (
    (9836, 9729),
    (9836, 9783),
    (9729, 9783),
    (9836, 9837),
    (9729, 9837),
    (9783, 9837),
    (9729, 9730),
    (9783, 9784),
)
COLUMNS = (
    "loss_changed",
    "loss_above_1e_4",
    "norm_changed",
    "norm_above_1e_4",
    "clip_disagreements",
    "mean_loss_delta",
    "loss_mae",
    "norm_mae",
    "capped_mae",
    "loss_max_gap",
    "norm_max_gap",
    "capped_max_gap",
)
PIN = "ec555a4156cd6472a9e9085a8d916b9c464945c4a712e7003673010a71f1af9d"


def differences(left, right):
    """Reduce only after subtracting at identical update and rank positions."""
    norms, losses, means, clipped = left
    other, values, averages, above = right
    require(len(norms) == len(losses) == len(other) == len(values) == 1600)
    require(len(means) == len(averages) == 200)
    rows = []
    disagreements = clipped ^ above
    for i, (a, b) in enumerate(zip(means, averages, strict=True)):
        positions = range(8 * i, 8 * i + 8)
        loss = [abs(values[j] - losses[j]) for j in positions]
        raw = [abs(other[j] - norms[j]) for j in positions]
        capped = [abs(min(10, other[j]) - min(10, norms[j])) for j in positions]
        rows.append(
            [
                sum(d > 0 for d in loss),
                sum(d > 1e-4 for d in loss),
                sum(d > 0 for d in raw),
                sum(d > 1e-4 for d in raw),
                sum(j in disagreements for j in positions),
                b - a,
                fmean(loss),
                fmean(raw),
                fmean(capped),
                max(loss),
                max(raw),
                max(capped),
            ]
        )
    return rows


def sources():
    """Local preparation. Bind the three original readers and their receipts."""
    readers = []
    for spec, folder in CAMPAIGNS.items():
        record = clips.timing(spec)
        receipt = card.read(card.ROOT / (spec.panel + "-clip.json"))
        clips.check(spec, receipt)
        require(
            record["train_seed"] == 43
            and record["parent_job"] == 9662
            and "receiver_loop" not in record
            and all("first_clip_calls" not in record[r] for r in spec.roles)
        )
        routes = (
            (("baseline", "candidate-control"), ("candidate", "candidate-index"))
            if spec == card.SEED_INDEX
            else (
                ("candidate", "candidate-joint-original"),
                ("candidate", "candidate-joint-tiles"),
            )
        )
        readers.append((folder, spec.jobs, routes, clips.emit(spec), digest(receipt)))
    return readers


def verify_campaigns(root, readers):
    """Keep the three incompatible staged Python packages isolated."""
    for folder, _, _, source, expected in readers:
        base = root / folder
        require(base.resolve(strict=True) == base)
        result = subprocess.run(
            [sys.executable, "-BS", "-"],
            cwd=base,
            env={"PYTHONPATH": "candidate/src"},
            input=source,
            capture_output=True,
            text=True,
            timeout=120,
        )
        require(
            result.returncode == 0 and digest(json.loads(result.stdout)) == expected
        )


def collect(readers):
    root = Path.cwd()
    verify_campaigns(root, readers)
    sys.path.insert(0, str(root / readers[0][0] / "candidate/src"))
    from scripts.openbind.profiling import (
        compare_runs,
        stack_index_pair,
        stack_placement,
    )
    from scripts.openbind.summarize import compare

    reference = identity = None
    samples = {}
    for folder, jobs, routes, _, _ in readers:
        base = root / folder
        plan = json.loads((base / "plan.json").read_bytes())
        for job, (side, key) in zip(jobs, routes, strict=True):
            attempt = compare_runs.attempt(base, side, key)
            run = compare_runs.run_path(attempt)
            require(
                run
                == base / side / "runs" / f"compare-turbo-768-{job}"
                == run.resolve()
            )
            data = compare_runs.load_run(run)
            summary, batches, _, timed, _ = data
            config = stack_placement.runner(base, plan, run, summary["provenance"])
            valid = [[x["valid_tokens"] for x in batch] for batch in batches.values()]
            replay = stack_index_pair._replay(run)
            require(len(replay) == 8 and timed == list(range(221, 401)))
            if reference is None:
                reference = data
                identity = config, valid, replay
            matched = compare(data, reference)
            require(config == identity[0])
            require(valid == identity[1])
            require(replay == identity[2])
            require(
                all(matched["input_matches"].values())
                and all(matched["provenance_matches"].values())
                and matched["lr_matches"]
                and (matched["speedup"] or matched["cross_node_ratio"])
            )
            samples[job] = _draws(data)
    return dict(
        version=1,
        seed=43,
        parent=9662,
        first=201,
        ranks=8,
        updates=200,
        columns=list(COLUMNS),
        pairs=[
            dict(jobs=[a, b], rows=differences(samples[a], samples[b]))
            for a, b in PAIRS
        ],
    )


def emit():
    # Reuse the validated numerical extraction from the clipping diagnostic.
    functions = "\n".join(
        inspect.getsource(f)
        for f in (
            digest,
            differences,
            verify_campaigns,
            collect,
            clips.variation._draws,
        )
    )
    return f"""import hashlib, json, math, subprocess, sys
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
def require(ok, message=None):
    if not ok:
        raise ValueError("Seed comparison failed")
def number(x):
    require(type(x) in (int,float) and math.isfinite(x))
    return x
power=SimpleNamespace(stack=SimpleNamespace(number=number))
STEPS,CAP=list(range(201,401)),10
PAIRS={PAIRS!r}
COLUMNS={COLUMNS!r}
{functions}
try:
    print(json.dumps(collect({sources()!r}),allow_nan=False,separators=(',',':')))
except Exception as exc:
    t = exc.__traceback__
    while t.tb_next:
        t=t.tb_next
    site = t.tb_frame.f_code.co_name
    sys.exit(f"Seed comparison failed: {{type(exc).__name__}} {{site}} {{t.tb_lineno}}")
"""


def _rows(rows):
    require(type(rows) is list and len(rows) == 200)
    for row in rows:
        require(type(row) is list and len(row) == len(COLUMNS))
        require(all(type(x) is int and 0 <= x <= 8 for x in row[:5]))
        require(all(type(x) is float and math.isfinite(x) for x in row[5:]))
        require(row[4] <= row[2] and abs(row[5]) <= row[6] + 1e-12)
        for i in range(3):
            mean, peak = row[6 + i], row[9 + i]
            require(0 <= mean <= peak <= 8 * mean)
            if i < 2:
                changed, above = row[2 * i : 2 * i + 2]
                require(
                    above <= changed
                    and bool(changed) == (peak > 0)
                    and bool(above) == (peak > 1e-4)
                )
        require(row[8] <= row[7] and row[11] <= min(10, row[10]))


def mean(rows, k):
    return fmean(row[k] for row in rows)


def reconcile(data):
    """Recheck old endpoints, clipping counts, and signed losses for every row."""
    header = dict(
        version=1,
        seed=43,
        parent=9662,
        first=201,
        ranks=8,
        updates=200,
        columns=list(COLUMNS),
    )
    expect(
        data,
        header
        | {
            "pairs": [
                dict(jobs=list(jobs), rows=lambda v: type(v) is list) for jobs in PAIRS
            ]
        },
    )
    arms, records = {}, {}
    for spec in CAMPAIGNS:
        record = clips.timing(spec)
        archive = card.read(card.ROOT / (spec.panel + "-clip.json"))
        records[spec.jobs] = clips.check(spec, archive)
        for name, job in zip(spec.roles, spec.jobs, strict=True):
            arms[job] = record[name]
    for pair in data["pairs"]:
        left, right = pair["jobs"]
        rows = pair["rows"]
        _rows(rows)
        a, b = arms[left], arms[right]
        for key, window in (
            ("mean", rows),
            ("first20", rows[:20]),
            ("last20", rows[-20:]),
        ):
            card.close(mean(window, 5), b["loss"][key] - a["loss"][key])
        c, d = [arm["preclip"]["above_threshold"] for arm in (a, b)]
        disagreements = sum(row[4] for row in rows)
        require(
            abs(c - d) <= disagreements <= c + d and (c + d - disagreements) % 2 == 0
        )
        if (left, right) in records:
            old = records[left, right]
            require(disagreements == old["clip_disagreements"])
            card.close(mean(rows, 5), old["mean_loss_delta"])
            card.close(
                fmean(abs(row[5]) for row in rows), old["mean_abs_mean_loss_delta"]
            )
            card.close(max(abs(row[5]) for row in rows), old["max_abs_mean_loss_delta"])
            for i, key in enumerate(("loss", "preclip", "capped")):
                card.close(mean(rows, 6 + i), old[f"mean_abs_rank_{key}_delta"])
                card.close(
                    max(r[9 + i] for r in rows), old[f"max_abs_rank_{key}_delta"]
                )
    # The first six comparisons share four runs. Differences telescope
    # exactly before rounding. Mean and maximum distances obey the triangle inequality.
    for i, j, k in ((0, 2, 1), (0, 4, 3), (1, 5, 3), (2, 5, 4)):
        items = [data["pairs"][m]["rows"] for m in (i, j, k)]
        for x, y, z in zip(*items, strict=True):
            card.close(x[5] + y[5], z[5])
            for q in (0, 2, 4, 6, 7, 8, 9, 10, 11):
                require(abs(x[q] - y[q]) - 1e-12 <= z[q] <= x[q] + y[q] + 1e-12)
    return data


def validate(data):
    reconcile(data)
    require(digest(data) == PIN)
    return data


def first(rows, k):
    return next((i for i, row in enumerate(rows, 201) if row[k]), None)


def report(data):
    pairs = validate(data)["pairs"]
    labels = [
        "Controls",
        "Controls",
        "Controls",
        "Both changes",
        "Both vs earlier control",
        "Both vs earlier control",
        "Multiplication",
        "Indexing",
    ]
    out = [
        "# When do the seed-43 runs start to differ?",
        "",
        "All six runs start at checkpoint 9662 and resume on update 201. "
        "The reader checked all 1,600 ordered draws and valid-token counts, "
        "learning rates, normalized runner settings, audited input heights and "
        "eight endpoint replay files. It compared the same rank at each update. "
        "The indexing pair used another worker. The controls also differ in "
        "instrumentation and build overhead.",
        "",
        "## First differences",
        "",
        "Each entry is the first update with a difference on any rank. The "
        "0.0001 cutoff is a descriptive marker. Disagreement means only one "
        "run clipped the draw at a preclip norm above 10. A dash means none.",
        "",
        "| Comparison | Jobs | Loss | Loss gap >0.0001 | Norm "
        "| Norm gap >0.0001 | Clip disagreement |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, pair in zip(labels, pairs, strict=True):
        a, b = pair["jobs"]
        fields = " | ".join(str(first(pair["rows"], j) or "—") for j in range(5))
        out.append(f"| {label} | {a} → {b} | {fields} |")
    out.extend(
        [
            "",
            "## How big are the differences?",
            "",
            "Mean absolute differences after matching ranks. Capped norms use "
            "min(norm, 10). The first 20 updates include warmup. All 200 include "
            "every draw, including clipping disagreements.",
            "",
            "| Jobs | Loss at 201 | Loss 201–220 | Loss 221–400 "
            "| Loss all | Capped norm all |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for pair in pairs:
        x, y = pair["jobs"]
        rows = pair["rows"]
        out.append(
            f"| {x} → {y} | {rows[0][6]:.7f} | {mean(rows[:20], 6):.6f} "
            f"| {mean(rows[20:], 6):.6f} | {mean(rows, 6):.6f} | {mean(rows, 8):.6f} |"
        )
    rows = pairs[3]["rows"]
    warm = rows[:20]
    peak = max(range(20), key=lambda j: abs(warm[j][5]))
    omit = [mean(warm[:j] + warm[j + 1 :], 5) for j in range(20)]
    other = [p["rows"] for p in pairs[:3]]
    loss = [mean(x, 6) for x in other]
    capped = [mean(x, 8) for x in other]
    out.extend(
        [
            "",
            "## What does the combined trial tell us?",
            "",
            "All three control comparisons and the "
            "[combined comparison](tpf-dual-seed43-768-pair.json) showed "
            f"loss and norm differences on update {first(rows, 0)}. "
            "The combined pair first disagreed on clipping at update "
            f"{first(rows, 4)}, after those initial differences.",
            "",
            f"Mean signed loss over updates 201–220 was {mean(warm, 5):+.6f} "
            f"(trial minus control). Update {peak + 201} contributed "
            f"{warm[peak][5] / sum(r[5] for r in warm):.1%} of that signed gap. "
            f"Omitting each warmup update in turn gave {min(omit):+.6f} to "
            f"{max(omit):+.6f}. This is a sensitivity check. The comparison keeps "
            "every update.",
            "",
            f"Over 200 updates, the mean absolute loss gap was {mean(rows, 6):.6f} "
            f"against {min(loss):.6f}–{max(loss):.6f} among controls. "
            f"The mean absolute capped norm gap was {mean(rows, 8):.6f} against "
            f"{min(capped):.6f}–{max(capped):.6f}. These controls share runs. "
            "Scalar norms cannot establish gradient-vector agreement or explain "
            "the [checkpoint selection result](tpf-dual-seed43-768-quality.json).",
            "",
            "[Per-update summaries](stack-seed43-drift.json) · "
            "[Clipping comparison](tpf-dual-seed43-768-clip.md) · "
            "[Second-seed comparisons](stack-repeats-768.md)",
        ]
    )
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("emit", "check", "report"):
        mode.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    if args.emit:
        print(emit())
        return
    data = json.load(sys.stdin, object_pairs_hook=unique)
    if args.check:
        print(json.dumps(validate(data), allow_nan=False, separators=(",", ":")))
    else:
        print(report(data))


if __name__ == "__main__":
    main()
