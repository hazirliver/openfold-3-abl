"""Compare saved 768-token checkpoint scores and paired evaluation seeds."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.openbind.profiling import (
    hopper_compare,
    hopper_scorecard,
    rerun,
    zip_quality,
)
from scripts.openbind.profiling.collect import read
from scripts.openbind.profiling.compare_runs import require
from scripts.openbind.profiling.zip_results import matches

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
BASE_FILE = "stack-panel-base.json"
BASE_SHA256 = "4438699d8b9f54886514d2245ed07d83594e94bdedb14b50a5f49cfedbe56ae2"
SEEDS = list(range(5))
BATCHED_CONTROL = "Background delivery with batched optimizer"
BATCHED_ADDS = "Ordered additions with delivery and batched optimizer"
STOCK_ADDS = "Ordered attention additions with delivery"
JOINT = hopper_scorecard.JOINT
JOINT_LABEL = "Joint attention tiles with delivery"
DELIVERY = "Background delivery"
RECENT = (
    hopper_scorecard.TPF_SLOT,
    hopper_scorecard.BIAS_NORM,
    hopper_scorecard.TRI,
    hopper_scorecard.INDEX_BATCH,
    hopper_scorecard.DUAL,
)
PANELS = {
    "receive": (
        (9357, 9358, "sync", "receive", "Background delivery"),
        (9389, 9390, "sync", "receive", "Delivery with batched optimizer"),
    ),
    "kernel": (
        (9409, 9410, "stock", "packed", "Batched matrix packing"),
        (9421, 9422, "plain", "fused", "Residual fusion"),
    ),
    "extra": (
        (9459, 9460, "control", "indexed", "Ordered indexing with delivery"),
        (9472, 9473, "unfused", "gated", "BF16 gate fusion"),
    ),
    "optimizer": (
        (9490, 9491, "compiled", "batched", "Batched optimizer with delivery"),
    ),
    "adds": (
        (9518, 9519, "original", "fused", "Ordered attention additions with delivery"),
    ),
    "head": ((9543, 9544, "original", "direct", "Head-major stores with delivery"),),
    "joint": ((*JOINT.jobs, *JOINT.roles, JOINT_LABEL),),
}
GROUPS = (
    ("Synchronous compiled control", (9310, 9344, 9357, 9409, 9421, 9472)),
    ("Synchronous batched optimizer", (9343, 9389)),
    (DELIVERY, (9358, 9459, 9490, 9518, 9543, JOINT.jobs[0])),
    (BATCHED_CONTROL, (9390, 9491)),
    ("Batched matrix packing", (9410,)),
    ("Residual fusion", (9422,)),
    ("Ordered indexing with delivery", (9460,)),
    ("BF16 gate fusion", (9473,)),
    (STOCK_ADDS, (9519,)),
    ("Head-major stores with delivery", (9544,)),
    (JOINT_LABEL, (JOINT.jobs[1],)),
)


class Scores(NamedTuple):
    selection: float
    rmsd: float
    seeds: tuple


def scores(selection, rmsd, seeds):
    require(
        len(seeds) == len(SEEDS)
        and all(
            type(x) is float and math.isfinite(x) for x in (selection, rmsd, *seeds)
        )
        and rmsd >= 0
        and math.isclose(fmean(seeds), selection, abs_tol=1e-12, rel_tol=0),
        "Invalid scores or inconsistent seed mean",
    )
    return Scores(selection, rmsd, tuple(seeds))


def base(root):
    """Recheck checkpoint scores and match inputs across the two suites."""
    endpoints = {}
    anchor = None
    for experiment, first, arms in (
        ("stack-compile", 9310, (("candidate", rerun.PHASE_CORE),)),
        (
            "stack-loop",
            9343,
            (
                ("candidate", rerun.LOOP_SCREEN_CORE),
                ("turbo", rerun.LOOP_SCREEN_CONTROL),
            ),
        ),
    ):
        folder = root / f"{experiment}-prefetch-8-1x8-768"
        # The existing verifier regenerates artifacts only in a temporary copy.
        report = hopper_compare.load(folder)
        plan, quality = report["plan"], report["quality"]
        expected = dict(
            experiment=experiment,
            crop=768,
            nodes=1,
            per_node=8,
            pairs=1,
            matched_screen=True,
            candidate_backend="turbo",
            shared_prefetch=8,
            train_seed=42,
            turbo_runtime=8399,
            seeds=SEEDS,
        )
        jobs = [
            line.split()
            for line in (folder / "submission/ids").read_text().splitlines()
        ]
        require(
            matches({k: plan[k] for k in expected}, expected)
            and jobs
            == [
                [side, key, str(first + i)]
                for i, (side, key) in enumerate(
                    (
                        ("candidate", "candidate-1"),
                        ("baseline", "turbo-1"),
                        ("baseline", "native-1"),
                        ("analysis", "timing"),
                        ("analysis", "quality"),
                    )
                )
            ],
            "Unexpected stack screen or job order",
        )
        for offset, (arm, core) in enumerate(arms):
            job, side = first + offset, jobs[offset][0]
            require(plan["manifests"][side + "/core"] == core, "Changed stack source")
            summary = read(
                folder / side / "runs" / f"compare-turbo-768-{job}" / "summary.json"
            )
            curve = report["curves"][arm + "-1"]
            dispatch = report["timings"][arm][0]["dispatch"].copy()
            require(
                dispatch.pop(rerun.CLIP_CALL, 0) == int(job == 9343), "Wrong optimizer"
            )
            workload = (
                plan["reference"],
                summary["input_hashes"],
                curve["lr"],
                curve["valid_tokens"],
                *(summary["provenance"][k] for k in ("source", "data", "runtime")),
                *(
                    summary[k]
                    for k in ("precision", "torch_version", "matmul_precision")
                ),
                dispatch,
            )
            if anchor is None:
                anchor = workload
            require(
                workload == anchor, "Different training inputs, runtime or dispatch"
            )
            for seed in SEEDS:
                row = read(folder / "quality" / arm / str(seed) / "scores.json")
                signature = dict(
                    dataset=row["dataset"],
                    torch=row["torch"],
                    weights=row["weights"],
                    keys={target: sorted(m) for target, m in row["targets"].items()},
                )
                require(
                    hashlib.sha256(
                        json.dumps(signature, sort_keys=True).encode()
                    ).hexdigest()
                    == zip_quality.SIGNATURE,
                    "Changed evaluation panel",
                )
            endpoints[job] = scores(
                quality["selection"][arm],
                quality["metrics"]["rmsd"]["arms"][arm]["mean"],
                [report["by_seed"][s][arm] for s in SEEDS],
            )
    return endpoints


def _pinned(data):
    require(hashlib.sha256(data).hexdigest() == BASE_SHA256, "Changed base receipt")
    return data


def export_base(root):
    """Run the full suite checks before emitting the three public endpoints."""
    points = base(root)
    data = json.dumps(
        {job: row._asdict() for job, row in points.items()},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return _pinned((data + "\n").encode("ascii"))


def load_base(root):
    """Verify the original export byte for byte, then recheck the score means."""
    path = root / BASE_FILE
    require(path.is_file() and not path.is_symlink(), "Missing or linked base receipt")
    rows = json.loads(_pinned(path.read_bytes()))
    require(rows.keys() == {"9310", "9343", "9344"}, "Unexpected base jobs")
    return {int(job): scores(**row) for job, row in rows.items()}


def panel(name, record, *, combined=None):
    """Reconcile the public export. Per-target scores stay in the private evaluator."""
    if name in ("loop-adds", "softmax"):
        require(combined is not None, "Missing combined timing receipt")
        hopper_scorecard.panel(combined, 768, record)
        specs = ((*combined.jobs, *combined.roles, combined.name),)
    else:
        specs = PANELS[name]
    if name == "joint":
        hopper_scorecard.panel(JOINT, 768, record)
    expected = dict(
        crop=768,
        depth=8,
        world_size=8,
        reference_job=9310,
        train_seed=42,
        checkpoint_step=400,
        checkpoints=2 * len(specs),
        evaluations=2 * len(specs) * len(SEEDS),
        targets=4,
        rollouts=5,
        seeds=SEEDS,
    )
    if name in ("optimizer", "adds", "head", "joint", "loop-adds"):
        expected["background_delivery"] = True
    if name == "loop-adds":
        expected["receiver_loop"] = True
    if name == "softmax":
        expected.update(
            background_delivery=True,
            stack_softmax_pair=True,
            original_mode="ordered",
            fused_mode="softmax",
            smoke_job=9608,
        )
        if combined.loop:
            expected["receiver_loop"] = True
    job = record["quality_job"]
    require(type(job) is int and job > specs[-1][1], "Invalid quality job")
    endpoints, pairs = {}, []
    for i, ((control, trial, a, b, _), row) in enumerate(
        zip(specs, record["pairs"], strict=True), 1
    ):
        for run, role in ((control, a), (trial, b)):
            endpoints[run] = scores(
                row["selection"][role],
                row["rmsd"][role],
                [s[role] for s in row["per_seed"]],
            )

        def values(x, y, left=a, right=b):
            return {left: x, right: y, "delta": y - x}

        x, y = endpoints[control], endpoints[trial]
        pair = {
            "round": i,
            a + "_job": control,
            b + "_job": trial,
            "selection": values(x.selection, y.selection),
            "rmsd": values(x.rmsd, y.rmsd),
            "per_seed": [dict(seed=s, **values(x.seeds[s], y.seeds[s])) for s in SEEDS],
        }
        if name == "receive":
            pair["receiver_loop"] = i == 2
        pairs.append(pair)
    require(
        matches(record, dict(expected, quality_job=job, pairs=pairs)),
        "Inconsistent panel export",
    )
    return endpoints


def delivery_panel(root, spec):
    """Accept only completed pairs using the original eight-rank optimizer."""
    require(spec in RECENT, "Wrong delivery comparison")
    path = root / spec.quality
    if not path.exists() and not path.is_symlink():
        return None
    clock = root / (spec.timing + ".json")
    require(clock.is_file(), "Missing delivery timing")
    hopper_scorecard.timing(spec, 768, hopper_scorecard.read(clock), root=root)
    record = hopper_scorecard.read(path)
    hopper_scorecard.panel(spec, 768, record)
    (pair,) = record["pairs"]
    endpoints = {
        job: scores(
            pair["selection"][role],
            pair["rmsd"][role],
            [s[role] for s in pair["per_seed"]],
        )
        for role, job in zip(spec.roles, spec.jobs, strict=True)
    }
    return record["quality_job"], endpoints


def render(root, *, verified_base=False):
    points = load_base(root) if verified_base else base(root)
    contrasts = [
        (9310, 9344, "Compiled control repeat across screens"),
        (9344, 9343, "Batched optimizer"),
    ]
    jobs = [9314, 9347]
    groups = GROUPS
    for name, specs in PANELS.items():
        path = root / f"stack-{name}-768-quality.json"
        if not path.exists() and not path.is_symlink():
            continue
        if name == "joint":
            timing = root / f"{JOINT.timing}.json"
            require(timing.is_file(), "Missing joint timing receipt")
            hopper_scorecard.timing(JOINT, 768, hopper_scorecard.read(timing))
        record = hopper_scorecard.read(path)
        points.update(panel(name, record))
        jobs.append(record["quality_job"])
        contrasts.extend((a, b, label) for a, b, _, _, label in specs)
    combined = hopper_scorecard.loop_adds(root)
    if combined and (
        (root / combined.quality).exists() or (root / combined.quality).is_symlink()
    ):
        record = hopper_scorecard.read(root / combined.quality)
        points.update(panel("loop-adds", record, combined=combined))
        jobs.append(record["quality_job"])
        control, fused = combined.jobs
        contrasts.append((control, fused, BATCHED_ADDS))
        groups = tuple(
            (name, (*runs, control) if name == BATCHED_CONTROL else runs)
            for name, runs in GROUPS
        ) + ((BATCHED_ADDS, (fused,)),)
    softmax = hopper_scorecard.softmax_pair(root)
    if softmax and (root / softmax.quality).exists():
        record = hopper_scorecard.read(root / softmax.quality)
        control, fused = softmax.jobs
        require(not set(softmax.jobs).intersection(points), "Reused job")
        points.update(panel("softmax", record, combined=softmax))
        jobs.append(record["quality_job"])
        label = "Strided softmax over ordered additions with " + (
            "batched optimizer" if softmax.loop else "standard optimizer"
        )
        contrasts.append((control, fused, label))
        reference = BATCHED_ADDS if softmax.loop else STOCK_ADDS
        if not any(name == reference for name, _ in groups):
            groups += ((reference, ()),)
        groups = tuple(
            (name, (*runs, control) if name == reference else runs)
            for name, runs in groups
        ) + ((label, (fused,)),)
    for spec in RECENT:
        result = delivery_panel(root, spec)
        if result is None:
            continue
        job, ends = result
        require(not set(ends).intersection(points), "Reused training job")
        jobs.append(job)
        points.update(ends)
        control, trial = spec.jobs
        contrasts.append((control, trial, spec.name))
        groups = tuple(
            (name, (*runs, control) if name == DELIVERY else runs)
            for name, runs in groups
        ) + ((spec.name, (trial,)),)
    require(
        len(set(jobs)) == len(jobs) and not set(jobs).intersection(points), "Reused job"
    )
    lines = [
        "# Checkpoint quality at 768 tokens",
        "",
        "Each 1×8 run continued from step 200 to 400 with training seed 42 "
        "and prefetch depth 8. Five paired evaluation seeds reuse each checkpoint "
        "on four targets with five rollouts. They measure evaluation variability. "
        "All runs share one training seed.",
        "",
        "| Training path | Job | Selection ↑ | RMSD ↓ "
        "| Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    spreads = []
    for label, group in groups:
        runs = [job for job in group if job in points]
        for job in runs:
            x = points[job]
            values = " | ".join(f"{v:.6f}" for v in (x.selection, x.rmsd, *x.seeds))
            lines.append(f"| {label} | {job} | {values} |")
        if len(runs) > 1:
            selection, rmsd, *_ = zip(*(points[j] for j in runs), strict=True)
            spreads.append(
                f"{label} ({len(runs)} jobs) spans "
                f"{max(selection) - min(selection):.6f} in mean selection and "
                f"{max(rmsd) - min(rmsd):.6f} in mean RMSD."
            )
    lines.extend(
        (
            "",
            " ".join(spreads),
            "",
            "Seed columns show weighted selection. Deltas subtract the left job "
            "from the right using unrounded scores. Each treatment uses its own "
            "fresh control.",
            "",
            "| Comparison | Jobs | Δ selection | Δ RMSD "
            "| Δ seed 0 | Δ seed 1 | Δ seed 2 | Δ seed 3 | Δ seed 4 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        )
    )
    for a, b, label in contrasts:
        x, y = points[a], points[b]
        diff = [y.selection - x.selection, y.rmsd - x.rmsd]
        diff.extend(y.seeds[s] - x.seeds[s] for s in SEEDS)
        lines.append(
            f"| {label} | {a} → {b} | " + " | ".join(f"{v:+.6f}" for v in diff) + " |"
        )
    lines.extend(
        (
            "",
            "9310 and 9344 share compiled dispatch and ordered inputs. "
            "Instrumentation and placement differ. These descriptive comparisons "
            "cannot establish equivalence.",
            "",
            "Evaluation jobs " + ", ".join(map(str, jobs)) + ". "
            "The two collected suites were rechecked against score files."
            + (
                " Additional panels use aggregate exports with mean RMSD only."
                if len(jobs) > 2
                else ""
            ),
        )
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=ROOT, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--export-base",
        action="store_true",
        help="Recheck both collected suites and emit the pinned aggregate JSON.",
    )
    modes.add_argument(
        "--verified-base",
        action="store_true",
        help="Render from the pinned base receipt and the other local panel exports.",
    )
    args = parser.parse_args()
    if args.export_base:
        sys.stdout.buffer.write(export_base(args.root))
    else:
        print(render(args.root, verified_base=args.verified_base))
