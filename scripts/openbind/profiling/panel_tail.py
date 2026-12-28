"""Diagnose an aggregate checkpoint outlier without publishing target scores.

Run from the verified panel folder using its original quality export environment.
Only the worst seed's largest negative contribution and the remainder leave
the evaluator. Keep all five seeds in the reported score.
"""

import json
import math
import sys
from pathlib import Path
from statistics import fmean


def check(ok):
    if not ok:
        raise ValueError("Unverified checkpoint score attribution")


def close(a, b):
    check(math.isclose(a, b, rel_tol=0, abs_tol=1e-12))


def contribution(quality, left, right, expected):
    weights = quality["weights"]
    check(left.keys() == right.keys() and len(left) == 4)
    total = sum(weights.values())
    check(total > 0 and all(math.isfinite(w) for w in weights.values()))
    parts = dict.fromkeys(sorted(left), 0.0)
    for key, weight in weights.items():
        eligible = quality["metrics"][key]["targets"]
        check(
            eligible
            and len(eligible) == len(set(eligible))
            and all(
                {t for t, metrics in arm.items() if key in metrics} == set(eligible)
                for arm in (left, right)
            )
        )
        for t in eligible:
            parts[t] += (
                weight * (right[t][key] - left[t][key]) / (len(eligible) * total)
            )
    close(sum(parts.values()), expected)
    return parts


def worst_seed(pair, seeds):
    check([r["seed"] for r in pair["per_seed"]] == list(range(5)) and len(seeds) == 5)
    deltas = [r["delta"] for r in pair["per_seed"]]
    close(fmean(deltas), pair["selection"]["delta"])
    close(fmean(r[1] for r in seeds), pair["rmsd"]["delta"])
    i = deltas.index(min(deltas))
    parts, rmsd, shifts = seeds[i]
    target = min(parts, key=parts.get)
    return dict(
        seed=i,
        delta=deltas[i],
        rmsd_delta=rmsd,
        largest_negative=parts[target],
        other_targets=sum(v for k, v in parts.items() if k != target),
        same_target_rmsd_delta=shifts[target],
        mean_other_seeds=fmean(v for j, v in enumerate(deltas) if j != i),
    )


def extract(out):
    from scripts.openbind.profiling import zip_quality as panel

    export = panel.graph.read(out / "result.json")
    record = panel.graph.read(out / "manifest.json")
    job = int((out / "id").read_text())
    check(
        job == export["quality_job"]
        and (out / "verified").is_file()
        and export["seeds"] == list(range(5))
        and export["targets"] == 4
        and export["evaluations"] == 10 * len(record["pairs"])
    )
    results = []
    for i, (pair, spec) in enumerate(
        zip(export["pairs"], record["pairs"], strict=True), 1
    ):
        seeds = []
        for row in pair["per_seed"]:
            seed = row["seed"]
            arms = []
            for side in panel.ARMS:
                folder = panel.folder(out, i, side, seed)
                receipt = panel.check(out, record, i, side, seed)
                check(
                    panel.graph.read(folder / "checked.json")
                    == dict(receipt, quality_job=job)
                )
                arms.append(panel.graph.read(folder / "scores.json")["targets"])
            data = {panel.ARMS[s]: [m] for s, m in spec.items()}
            quality = panel.suite.quality(out / f"round-{i}", dict(seeds=[seed]), data)
            score = quality["selection"]
            close(score["candidate"] - score["native"], row["delta"])
            left, right = arms
            parts = contribution(quality, left, right, row["delta"])
            shifts = {t: right[t]["rmsd"] - left[t]["rmsd"] for t in left}
            seeds.append((parts, fmean(shifts.values()), shifts))
        results.append(
            dict(jobs=[spec[k]["job"] for k in panel.ARMS], **worst_seed(pair, seeds))
        )
    return dict(quality_job=job, pairs=results)


if __name__ == "__main__":
    try:
        print(json.dumps(extract(Path.cwd()), allow_nan=False))
    except Exception:
        sys.exit("Checkpoint outlier verification failed")
