"""Compare rank-local GPU activity on the same timed updates at two placements.

Run with --emit-reader locally. Feed stdout to PYTHONPATH=candidate/src
python3 -B - ../REFERENCE from the 4×4 root. The receiver needs the staged
profiling helpers. The reader bundles the current placement verifier.

Gauges are interpolated within each rank's callback bounds, then averaged
equally over updates. Power counts pool actual NVML samples in [start, end).
Low power at 100% activity is a proxy and cannot identify a collective.
Least-active rank lists use each window's step order and -1 for ties.
"""

import json
import math
import sys
from bisect import bisect_right
from pathlib import Path
from statistics import fmean, median


def emit_reader():
    path = Path(__file__)
    verifier = path.with_name("hopper_placement.py").read_text()
    body, guard, _ = verifier.partition('\nif __name__ == "__main__":\n')
    if not guard:
        raise SystemExit("Unexpected placement verifier")
    print(body)
    print(path.read_text())


if __name__ == "__main__" and sys.argv[1:] == ["--emit-reader"]:
    emit_reader()
    raise SystemExit(0)

if __name__ == "__main__" and "report" in globals():
    # The stdin reader already contains the verifier, without its CLI.
    hp = sys.modules[__name__]
else:
    from scripts.openbind.profiling import hopper_placement as hp


def rank_readings(record, per_node):
    """Bucket readings on one local clock. Exclude warmup and the final edge."""
    _, all_rows = hp.observations.device(record, per_node)
    rows = {s: all_rows[s - 201] for s in hp.TIMED}
    edges = [t for step, t in record["bounds"] if step >= hp.TIMED[0] - 1]
    for row in rows.values():
        row.update(samples=0, full_gpu=0, full_under_200w=0)
    for reading in record["samples"]:
        t = reading["t"]
        if edges[0] <= t < edges[-1]:
            step = hp.TIMED[bisect_right(edges, t) - 1]
            row = rows[step]
            row["samples"] += 1
            if reading["gpu"] == 100:
                row["full_gpu"] += 1
                row["full_under_200w"] += reading["watts"] < 200
    return rows


def update_stats(rows):
    gpu = [r["gpu"] for r in rows]
    least = min(gpu)
    unique = sum(math.isclose(v, least, abs_tol=1e-10) for v in gpu) == 1
    return dict(
        max_rank_s=max(r["seconds"] for r in rows),
        min_gpu_pct=least,
        median_gpu_pct=median(gpu),
        max_gpu_pct=max(gpu),
        gpu_spread_pp=max(gpu) - least,
        node_cpu_pct=fmean(r["cpu"] for r in rows if "cpu" in r),
        least_active_rank=gpu.index(least) if unique else -1,
        samples=sum(r["samples"] for r in rows),
        full_gpu=sum(r["full_gpu"] for r in rows),
        full_under_200w=sum(r["full_under_200w"] for r in rows),
    )


def observations_by_step(paths, receipt):
    ranks = []
    for rank, path in enumerate(paths):
        record = hp.read(path)
        hp.check(record["rank"] == rank, "Wrong rank")
        ranks.append(rank_readings(record, receipt["per_node"]))
    hp.check(len(ranks) == hp.WORLD, "Missing rank")
    updates = {s: update_stats([r[s] for r in ranks]) for s in hp.TIMED}
    cadence = sorted(r["max_rank_s"] for r in updates.values())
    hp.check(
        all(
            sum(r[k] for r in updates.values()) == receipt["power"][k]
            for k in ("samples", "full_gpu")
        )
        and math.isclose(median(cadence), receipt["p50_max_rank_seconds"], abs_tol=1e-6)
        and math.isclose(
            cadence[math.ceil(0.95 * len(cadence)) - 1],
            receipt["p95_max_rank_seconds"],
            abs_tol=1e-6,
        ),
        "Placement statistics mismatch",
    )
    return updates


def window_stats(updates, steps):
    rows = [updates[s] for s in steps]
    result = {
        f"mean_{field}": fmean(r[field] for r in rows)
        for field in (
            "max_rank_s",
            "min_gpu_pct",
            "median_gpu_pct",
            "max_gpu_pct",
            "gpu_spread_pp",
            "node_cpu_pct",
        )
    }
    result.update(
        updates=len(rows),
        samples=sum(r["samples"] for r in rows),
        full_gpu=sum(r["full_gpu"] for r in rows),
        full_under_200w=sum(r["full_under_200w"] for r in rows),
    )
    if result["full_gpu"]:
        result["fraction_under_200w_given_full"] = (
            result["full_under_200w"] / result["full_gpu"]
        )
    if len(rows) == 9:
        result["least_active_ranks"] = [r["least_active_rank"] for r in rows]
    return result


def windows(reference, candidate):
    def worst(run):
        return sorted(hp.TIMED, key=lambda s: (-run[s]["max_rank_s"], s))[:9]

    a, b = worst(reference), worst(candidate)
    output = dict(
        reference_worst_steps=a,
        candidate_worst_steps=b,
        worst_overlap=len(set(a) & set(b)),
    )
    for name, steps in (
        ("overall", hp.TIMED),
        ("reference_worst9", a),
        ("reference_other171", [s for s in hp.TIMED if s not in a]),
        ("candidate_worst9", b),
        ("candidate_other171", [s for s in hp.TIMED if s not in b]),
    ):
        output[name] = dict(
            reference=window_stats(reference, steps),
            candidate=window_stats(candidate, steps),
        )
    return output


def spread(root, reference):
    def paths(folder):
        plan = hp.read(folder / "plan.json")
        key = "placement" if plan["case"] == "placement" else "candidate-1"
        return [
            folder / "observations" / key / f"gpu-{rank:05d}.json"
            for rank in range(hp.WORLD)
        ]

    ref, cand = paths(reference), paths(root)
    before = [hp.sha(path.read_bytes()) for path in ref + cand]
    verified = hp.report(root, reference)
    comparison = verified["comparison"]
    hp.check(
        verified["candidate"]["nodes"] == 4
        and verified["reference"]["nodes"] == 2
        and comparison["matched_samples"] == 3200
        and comparison["lr_updates"] == 200
        and comparison["same_rank_placement"] == 0,
        "Expected matched 2x8 and 4x4 continuations",
    )
    output = windows(
        observations_by_step(ref, verified["reference"]),
        observations_by_step(cand, verified["candidate"]),
    )
    hp.check(
        before == [hp.sha(path.read_bytes()) for path in ref + cand],
        "Changed sensor readings",
    )
    output["comparison"] = comparison
    for arm in ("reference", "candidate"):
        output[arm] = {
            k: verified[arm][k]
            for k in (
                "nodes",
                "per_node",
                "seconds_per_update",
                "p50_max_rank_seconds",
                "p95_max_rank_seconds",
            )
        }
    return output


if __name__ == "__main__":
    try:
        hp.check(len(sys.argv) == 2, "Expected a 2x8 reference root")
        report_data = spread(Path.cwd(), Path(sys.argv[1]).resolve())
        print(json.dumps(report_data, allow_nan=False))
    except hp.Invalid as exc:
        raise SystemExit(str(exc)) from None
    except Exception:
        raise SystemExit("Missing or invalid spread evidence") from None
