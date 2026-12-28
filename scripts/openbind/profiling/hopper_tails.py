"""Numeric training diagnostics for matched pairs and repeated controls.

Run from an isolated suite with the corresponding source on PYTHONPATH.
Only the existing ordered 200-update continuation with one sample/rank is
supported. A norm clipped to the pilot's threshold is a scalar diagnostic.
It cannot recover the direction or norm of a reduced gradient.
"""

import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from statistics import fmean, median, quantiles
from types import SimpleNamespace

from scripts.openbind.profiling.compare_runs import (
    attempt,
    clean_pair,
    load_run,
    require,
    run_path,
)

STEPS = range(201, 401)
THRESHOLD = 10.0


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def norms(batch, world):
    require(
        set(batch) == set(STEPS)
        and all(len(samples) == world for samples in batch.values()),
        "Incomplete rank coverage",
    )
    result = {
        (step, rank): sample["grad_norm"]
        for step in STEPS
        for rank, sample in enumerate(batch[step])
    }
    require(all(finite(x) and x >= 0 for x in result.values()), "Invalid norm")
    return result


def stats(table):
    data = list(table.values())
    return dict(
        count=len(data),
        mean=fmean(data),
        median=median(data),
        p95=quantiles(data, n=20)[-1],
        maximum=max(data),
        above_threshold=sum(x > THRESHOLD for x in data),
        mean_capped=fmean(min(x, THRESHOLD) for x in data),
    )


def compare_samples(control, candidate, world):
    a, b = (norms(batch, world) for batch in (control, candidate))
    ordered = sorted(a, key=lambda k: abs(b[k] - a[k]), reverse=True)

    def loss_delta(step, rank):
        x, y = (
            batch[step][rank]["components"]["loss"] for batch in (control, candidate)
        )
        require(finite(x) and finite(y), "Invalid sample loss")
        return y - x

    loss = {
        step: fmean(loss_delta(step, rank) for rank in range(world)) for step in STEPS
    }
    worst = max(loss, key=lambda k: abs(loss[k]))
    rank = max(range(world), key=lambda r: abs(loss_delta(worst, r)))
    return dict(
        control=stats(a),
        candidate=stats(b),
        threshold=THRESHOLD,
        largest_changes=[
            dict(
                step=s,
                rank=r,
                control=a[s, r],
                candidate=b[s, r],
                mean_contribution=(b[s, r] - a[s, r]) / len(a),
            )
            for s, r in ordered[:5]
        ],
        mean_absolute_loss_delta=fmean(map(abs, loss.values())),
        worst_update=dict(
            step=worst,
            loss_delta=loss[worst],
            largest_rank=rank,
            rank_loss_delta=loss_delta(worst, rank),
        ),
    )


def control_backend(plan, secondary, *, native=False):
    if native:
        require(
            not secondary and "native" in plan["arms"],
            "Expected an available native control",
        )
        return "native"
    if not secondary:
        return plan["candidate_backend"]
    require(
        plan["candidate_backend"] == "turbo"
        and plan.get("also_cueq") is True
        and "cueq" in plan["arms"],
        "Expected a secondary cuEq control",
    )
    return "cueq"


def suite_runs(root, index, secondary, *, native=False):
    plan = json.loads((root / "plan.json").read_bytes())
    if plan.get("zip_stream"):
        from scripts.openbind.profiling import zip_compare as decoder

        require(
            not secondary and not native and index in (1, 2, 3),
            "Expected one decoder pair",
        )
        decoder.validate_plan(plan)
        decoder.graph.sources(root, plan)
        ids, runs = [], []
        evidence = []
        ledger = (root / "submission/ids").read_text().splitlines()
        key = f"clean-{index}"
        for side in ("baseline", "candidate"):
            path = attempt(root, side, key)
            job = (path / "id").read_text().strip()
            require(ledger.count(f"{side} {key} {job}") == 1, "Wrong decoder job")
            folder, run = decoder.graph.receipt(root, side, key, job)
            decoder.check_attempt(run, folder, key)
            ids.append(int(job))
            runs.append(load_run(run))
            evidence.append(decoder.graph.audit(folder, run, runs[-1]))
        require(ids[0] != ids[1] and evidence[0] == evidence[1], "Decoder audit")
        return ids, runs
    backend = plan["candidate_backend"]
    require(
        plan["case"] == "suite"
        and plan.get("matched_screen")
        and backend in ("cueq", "turbo")
        and 1 <= index <= plan["pairs"],
        "Expected a matched suite",
    )
    ids, runs = [], []
    control = control_backend(plan, secondary, native=native)
    for side, arm, dispatch in (
        ("baseline", control, control),
        ("candidate", "candidate", backend),
    ):
        path = attempt(root, side, f"{arm}-{index}")
        require((path / "verified").is_file(), "Missing verification")
        job = int((path / "id").read_text())
        run = run_path(path)
        require(
            run.resolve().parent == (path.parent / "runs").resolve()
            and run.name == f"compare-{dispatch}-{plan['crop']}-{job}",
            "Run mismatch",
        )
        ids.append(job)
        runs.append(load_run(run))
    return ids, runs


def compare_verified(ids, runs):
    world = runs[0][0]["world_size"]
    require(world in (8, 16), "Unexpected world size")
    matched = clean_pair(*runs, world)
    result = compare_samples(runs[0][1], runs[1][1], world)
    for arm, run in zip(("control", "candidate"), runs, strict=True):
        require(
            math.isclose(run[0]["mean_preclip_grad_norm"], result[arm]["mean"])
            and run[0]["max_preclip_grad_norm"] == result[arm]["maximum"],
            "Summary does not match per-rank norms",
        )
    require(
        math.isclose(
            abs(result["worst_update"]["loss_delta"]),
            matched["max_loss_delta"],
            abs_tol=1e-10,
        ),
        "Loss comparison mismatch",
    )
    return dict(jobs=ids, ranks=world, updates=len(STEPS), **result)


def extract(root, index=1, secondary=False, *, native=False):
    return compare_verified(*suite_runs(root, index, secondary, native=native))


def cadence_groups(steps, summary, *, world=8):
    """Split the sum of per-update maxima and retain its excess over wall time."""
    require(
        type(world) is int
        and world in (8, 16)
        and summary.get("world_size", world) == world,
        "Unexpected rank count",
    )
    rows = {(s["step"], s["rank"]): s for s in steps if s["phase"] == "timed"}
    timed = range(221, 401)
    require(
        len(rows) == sum(s["phase"] == "timed" for s in steps) == 180 * world
        and set(rows) == {(t, r) for t in timed for r in range(world)},
        "Missing or duplicate timed observation",
    )
    for row in rows.values():
        require(
            all(finite(row[k]) for k in ("seconds", "joules", "gpu", "watts"))
            and row["seconds"] > 0
            and row["joules"] >= 0
            and 0 <= row["gpu"] <= 100
            and row["watts"] >= 0,
            "Invalid observation",
        )
    maxima = {t: max(rows[t, r]["seconds"] for r in range(world)) for t in timed}
    total = max(sum(rows[t, r]["seconds"] for t in timed) for r in range(world))
    require(
        math.isclose(total, summary["timed_seconds"], abs_tol=1e-5)
        and math.isclose(
            median(maxima.values()), summary["p50_max_rank_seconds"], abs_tol=1e-5
        )
        and math.isclose(
            sorted(maxima.values())[170], summary["p95_max_rank_seconds"], abs_tol=1e-5
        ),
        "Trainer and observation durations disagree",
    )

    def partition(values):
        selected = [row for (step, _), row in rows.items() if step in values]
        duration = sum(s["seconds"] for s in selected)

        def weighted(key):
            return (
                sum(s[key] * s["seconds"] for s in selected) / duration
                if selected
                else None
            )

        return dict(
            updates=len(values),
            rank_seconds=duration,
            activity=weighted("gpu"),
            watts=weighted("watts"),
            joules=sum(s["joules"] for s in selected),
        )

    result = dict(timed_s=total, excess_s=sum(maxima.values()) - total)
    for cap in (5, 6):
        above = {s for s, x in maxima.items() if x > cap}
        result[f"cap_{cap}"] = dict(
            above=partition(above),
            rest=partition(set(timed) - above),
            over_s=sum(max(0, x - cap) for x in maxima.values()),
            capped_s=sum(min(x, cap) for x in maxima.values()),
        )
    return result


def repeated_draws(batches):
    """Group clips at the same rank and update across three repeats per arm."""
    require(len(batches) == 6, "Expected three controls and three candidates")
    grids = [norms(batch, 8) for batch in batches]
    matrix = [[0] * 4 for _ in range(4)]
    for key in grids[0]:
        clipped = [grid[key] > THRESHOLD for grid in grids]
        matrix[sum(clipped[:3])][sum(clipped[3:])] += 1
    return matrix


def variations(root, secondary=False, decoder_details=False):
    """Report all within-arm and cross-arm gaps. The pairs share runs."""
    plan = json.loads((root / "plan.json").read_bytes())
    if decoder_details:
        require(
            plan.get("shared_graph_loop") and plan.get("zip_stream") and not secondary,
            "Expected a ZIP decoder campaign",
        )
    if plan.get("shared_graph_loop"):
        from scripts.openbind.profiling import graph_depth as graph

        require(not secondary, "Graph runs only have one control")
        if plan.get("zip_stream"):
            from scripts.openbind.profiling import zip_compare

            zip_compare.validate(root, plan)
        else:
            graph.validate(root, plan)
        ledger = (root / "submission/ids").read_text().splitlines()[:-1]
        runs = []
        for row in ledger:
            side, key, job = row.split()
            _, folder = graph.receipt(root, side, key, job)
            runs.append((side, int(key.split("-")[1]), int(job), load_run(folder)))
    else:
        require(plan["pairs"] == 3, "Expected three matched pairs")
        runs = []
        for i in (1, 2, 3):
            ids, pair = suite_runs(root, i, secondary)
            runs.extend(
                (side, i, job, data)
                for side, job, data in zip(
                    ["baseline", "candidate"], ids, pair, strict=True
                )
            )
    require(len({r[2] for r in runs}) == 6, "Expected six unique jobs")
    if decoder_details:
        from scripts.openbind.profiling import observations

        ordered = sorted(runs)
        require(
            [(side, i) for side, i, _, _ in ordered]
            == [(s, i) for s in ("baseline", "candidate") for i in (1, 2, 3)],
            "Unexpected six-run schedule",
        )
        details = []
        for side, i, job, run in ordered:
            rows = []
            rate = (
                sum(s["valid_tokens"] for t in run[3] for s in run[1][t])
                / run[0]["timed_seconds"]
            )
            observations.training(
                root,
                plan,
                f"{side}-clean-{i}",
                run[0],
                rate,
                SimpleNamespace(writerow=rows.append),
            )
            details.append(dict(job=job, **cadence_groups(rows, run[0])))
    groups = dict(baseline=[], candidate=[], matched=[], other=[])
    for (a, i, x, left), (b, j, y, right) in combinations(sorted(runs), 2):
        group = a if a == b else "matched" if i == j else "other"
        result = compare_verified([x, y], [left, right])
        groups[group].append(
            dict(
                jobs=result["jobs"],
                mean_absolute_loss_delta=result["mean_absolute_loss_delta"],
                worst_update=result["worst_update"],
                capped_delta=result["candidate"]["mean_capped"]
                - result["control"]["mean_capped"],
            )
        )
    if decoder_details:
        groups.update(
            cadence=details,
            threshold=THRESHOLD,
            clip_frequency=repeated_draws([run[1] for _, _, _, run in ordered]),
        )
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", nargs="?", type=int, default=1)
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--also-cueq", action="store_true")
    control.add_argument("--native", action="store_true")
    parser.add_argument("--variation", action="store_true")
    parser.add_argument("--decoder-details", action="store_true")
    args = parser.parse_args()
    try:
        require(not args.decoder_details or args.variation, "Use --variation")
        if args.variation:
            require(not args.native, "Native comparison is per pair")
            require(args.index == 1, "Variation always covers all three rounds")
            data = variations(Path.cwd(), args.also_cueq, args.decoder_details)
        else:
            data = extract(Path.cwd(), args.index, args.also_cueq, native=args.native)
        print(json.dumps(data, allow_nan=False))
    except Exception:
        sys.exit("Unverified per-rank measurements")
