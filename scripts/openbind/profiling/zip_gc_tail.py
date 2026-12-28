"""Reconcile the two clean GC panels, one verified evaluation folder at a time.

First verify its archived runner and export. From that folder, with the
campaign candidate/src on PYTHONPATH, run python3 -BS - < zip_gc_tail.py.
All shifts are scheduled minus control. The dominant selection contribution
is signed, chosen by absolute magnitude. Each omission is descriptive and
preserves the published five-seed means. No target names or scores leave.
"""

import json
import math
import sys
from pathlib import Path
from statistics import fmean, median

PANELS = {
    9511: ("repeat-39cRGPrs", 9483, 9482),
    9547: ("repeat-ZwMqyEmt", 9522, 9523),
}
SEEDS = list(range(5))


def check(ok):
    if not ok:
        raise ValueError("Unmatched clean collection panel")


def shift(control, scheduled):
    return dict(control=control, scheduled=scheduled, delta=scheduled - control)


def explain(quality, left, right):
    """Apply panel_tail's eligible-target weights in the standalone archive."""
    check(left.keys() == right.keys() and len(left) == 4)
    weights = quality["weights"]
    total = sum(weights.values())
    check(total > 0 and all(math.isfinite(v) for v in weights.values()))
    parts = dict.fromkeys(sorted(left), 0.0)
    for metric, weight in weights.items():
        eligible = quality["metrics"][metric]["targets"]
        check(
            eligible
            and len(set(eligible)) == len(eligible)
            and all(
                {t for t, row in arm.items() if metric in row} == set(eligible)
                for arm in (left, right)
            )
        )
        for t in eligible:
            parts[t] += (
                weight * (right[t][metric] - left[t][metric]) / (total * len(eligible))
            )
    score = quality["selection"]
    selection = shift(score["native"], score["candidate"])
    check(
        math.isclose(sum(parts.values()), selection["delta"], rel_tol=0, abs_tol=1e-12)
    )
    rmsd = shift(*(fmean(r["rmsd"] for r in arm.values()) for arm in (left, right)))
    changes = {t: right[t]["rmsd"] - left[t]["rmsd"] for t in parts}
    dominant = max(parts, key=lambda t: abs(parts[t]))
    worst = max(changes, key=changes.get)
    return dict(
        selection=selection,
        rmsd=rmsd,
        dominant_selection=parts[dominant],
        other_targets=sum(v for t, v in parts.items() if t != dominant),
        same_target_rmsd_delta=changes[dominant],
        max_rmsd_delta=changes[worst],
        selection_at_max_rmsd_delta=parts[worst],
        same_target=int(worst == dominant),
    )


def extract(out):
    # zip_quality.py and zip_results.py are in the evaluation directory.
    import zip_quality as panel

    check(
        Path(panel.__file__).resolve() == out / "zip_quality.py"
        and all(
            (out / name).is_file() and not (out / name).is_symlink()
            for name in ("verified", "id", "manifest.json", "result.json")
        )
    )
    job = int((out / "id").read_text())
    campaign, a, b = PANELS[job]
    result = panel.graph.read(out / "result.json")
    record = panel.graph.read(out / "manifest.json")
    (spec,) = record["pairs"]
    check(
        record["first"] == record["campaign"] == campaign
        and record["gc_clean"] is True
        and record["analysis_job"] == max(a, b)
        and record["runner"] == panel.digest(panel.__file__)
        and spec.keys() == panel.ARMS.keys()
        and [spec[arm]["job"] for arm in panel.ARMS] == [a, b]
        and spec["baseline"]["checkpoint"] != spec["candidate"]["checkpoint"]
    )
    paths = {panel.folder(out, 1, arm, s) for arm in panel.ARMS for s in SEEDS}
    for name in ("checked.json", "scores.json"):
        check(set(out.rglob(name)) == {p / name for p in paths})
    data = {key: [spec[arm]] for arm, key in panel.ARMS.items()}
    rows = []
    for seed in SEEDS:
        arms = []
        for side in panel.ARMS:
            folder = panel.folder(out, 1, side, seed)
            checked = folder / "checked.json"
            receipt = panel.check(out, record, 1, side, seed)
            check(
                not checked.is_symlink()
                and panel.zip_results.matches(
                    panel.graph.read(checked), dict(receipt, quality_job=job)
                )
            )
            arms.append(panel.graph.read(folder / "scores.json")["targets"])
        quality = panel.suite.quality(out / "round-1", dict(seeds=[seed]), data)
        rows.append(dict(seed=seed, **explain(quality, *arms)))

    def average(metric, skipped=None):
        return shift(
            *(
                fmean(row[metric][side] for row in rows if row["seed"] != skipped)
                for side in ("control", "scheduled")
            )
        )

    selection, rmsd = average("selection"), average("rmsd")
    pair = dict(
        round=1,
        control_job=a,
        scheduled_job=b,
        selection=selection,
        rmsd=rmsd,
        per_seed=[dict(seed=row["seed"], **row["selection"]) for row in rows],
    )
    check(
        panel.zip_results.matches(
            result,
            dict(
                crop=384,
                depth=12,
                world_size=8,
                cpu_job=9330,
                quality_job=job,
                train_seed=42,
                checkpoint_step=400,
                checkpoints=2,
                evaluations=10,
                targets=4,
                rollouts=5,
                seeds=SEEDS,
                pairs=[pair],
                background_delivery=True,
                gc_schedule=True,
                gc_clean=True,
            ),
        )
    )
    for row in rows:
        for metric in ("selection", "rmsd"):
            row[metric + "_delta_without_seed"] = average(metric, row["seed"])["delta"]
    shifts = [row["selection"]["delta"] for row in rows]
    return dict(
        quality_job=job,
        control_job=a,
        scheduled_job=b,
        evaluations=10,
        targets=4,
        selection=selection,
        rmsd=rmsd,
        selection_median_delta=median(shifts),
        selection_positive_seeds=sum(v > 0 for v in shifts),
        per_seed=rows,
    )


if __name__ == "__main__":
    try:
        check(len(sys.argv) == 1)
        print(json.dumps(extract(Path.cwd()), allow_nan=False, separators=(",", ":")))
    except Exception:
        sys.exit("Clean collection score verification failed")
