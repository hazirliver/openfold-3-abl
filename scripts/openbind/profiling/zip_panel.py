"""Compare public 384-token, depth-12, one-host checkpoint panels offline."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, median
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
SEEDS = list(range(5))


class Panel(NamedTuple):
    roles: tuple
    pairs: tuple
    fixed: dict
    optional: bool = False


# Pairs are in control, trial order. Submission order is independent of role.
SUFFIX = dict(suffix_smoke_job=9034, retained_blocks=16)
GC = dict(background_delivery=True, gc_schedule=True)
PANELS = {
    "wide-12": Panel(
        ("bounded", "decoder"),
        tuple(
            (a, b, "Wide decoder", {})
            for a, b in ((9336, 9337), (9339, 9338), (9340, 9341))
        ),
        dict(quality_job=9391, analysis_job=9342),
    ),
    "receive-12": Panel(
        ("sync", "receive"),
        (
            (9360, 9361, "Background delivery", {}),
            (9412, 9411, "Background delivery", {}),
        ),
        dict(quality_job=9439),
    ),
    "wide-12-index-receiver": Panel(
        ("control", "index"),
        (
            (9437, 9438, "Indexing with delivery", dict(index_first=False)),
            (9465, 9464, "Indexing with delivery", dict(index_first=True)),
        ),
        dict(quality_job=9484, index_smoke_job=9157, index_receiver_384=True),
    ),
    "wide-12-suffix": Panel(
        ("control", "suffix"),
        (
            (9418, 9419, "Retention, synchronous", dict(suffix_receiver_384=False)),
            (9455, 9456, "Retention with delivery", dict(suffix_receiver_384=True)),
        ),
        dict(quality_job=9476, **SUFFIX),
    ),
    "wide-12-suffix-receiver-reverse": Panel(
        ("control", "suffix"),
        ((9487, 9486, "Retention with delivery", dict(suffix_receiver_384=True)),),
        dict(suffix_first=True, **SUFFIX),
        optional=True,
    ),
    "gc-schedule": Panel(
        ("control", "scheduled"),
        ((9457, 9458, "Scheduled GC, traced", {}),),
        dict(quality_job=9479, **GC),
    ),
    "gc-clean": Panel(
        ("control", "scheduled"),
        ((9483, 9482, "Scheduled GC, clean", {}),),
        dict(quality_job=9511, gc_clean=True, **GC),
    ),
    "gc-clean-forward": Panel(
        ("control", "scheduled"),
        ((9522, 9523, "Scheduled GC, clean", {}),),
        dict(gc_clean=True, **GC),
        optional=True,
    ),
    "wide-12-suffix-gc": Panel(
        ("control", "suffix"),
        ((9527, 9528, "Retention with scheduled GC", dict(suffix_receiver_384=True)),),
        dict(suffix_gc=True, **SUFFIX),
        optional=True,
    ),
    "wide-12-suffix-gc-reverse": Panel(
        ("control", "suffix"),
        ((9570, 9569, "Retention with scheduled GC", dict(suffix_receiver_384=True)),),
        dict(suffix_gc=True, suffix_first=True, **SUFFIX),
        optional=True,
    ),
}
GROUPS = (
    ("Bounded reader", (9336, 9339, 9340)),
    ("Wide, synchronous", (9337, 9338, 9341, 9360, 9412, 9418)),
    ("Wide, background delivery", (9361, 9411, 9437, 9465, 9455, 9487)),
    ("Indexed with delivery", (9438, 9464)),
    ("Retained, synchronous", (9419,)),
    ("Retained with delivery", (9456, 9486)),
    ("Traced GC control", (9457,)),
    ("Traced GC scheduled", (9458,)),
    ("Clean GC control", (9483, 9522)),
    ("Clean GC scheduled", (9482, 9523)),
    ("Retention control with scheduled GC", (9527, 9570)),
    ("Retained with scheduled GC", (9528, 9569)),
)


def _require(valid):
    if not valid:
        raise ValueError("Inconsistent single-host checkpoint panel")


def _unique(items):
    result = dict(items)
    _require(len(result) == len(items))
    return result


def _fields(row, fixed, extras=()):
    _require(
        type(row) is dict
        and row.keys() == fixed.keys() | set(extras)
        and all(type(row[k]) is type(v) and row[k] == v for k, v in fixed.items())
    )


def panel(name, record):
    """Return mean selection, mean RMSD and five selection scores per checkpoint."""
    spec = PANELS[name]
    n = len(spec.pairs)
    fixed = dict(
        depth=12,
        cpu_job=9330,
        train_seed=42,
        checkpoint_step=400,
        checkpoints=2 * n,
        evaluations=10 * n,
        targets=4,
        rollouts=5,
        **spec.fixed,
    )
    extras = {"quality_job", "seeds", "pairs"}
    if name == "wide-12":
        # The original decoder export predates explicit topology fields.
        extras.add("variation")
    else:
        fixed.update(crop=384, world_size=8)
    _fields(record, fixed, extras)
    _require(
        type(record["quality_job"]) is int
        and record["quality_job"] > max(max(a, b) for a, b, _, _ in spec.pairs)
        and record["seeds"] == SEEDS
        and all(type(s) is int for s in record["seeds"])
        and type(record["pairs"]) is list
        and len(record["pairs"]) == n
    )
    left, right = spec.roles
    keys = (left, right, "delta")
    points = {}
    for i, (a, b, _, flags) in enumerate(spec.pairs, 1):
        pair = record["pairs"][i - 1]
        _fields(
            pair,
            {left + "_job": a, right + "_job": b, "round": i, **flags},
            ("selection", "rmsd", "per_seed"),
        )
        _require(type(pair["per_seed"]) is list and len(pair["per_seed"]) == len(SEEDS))
        rows = [pair["selection"], pair["rmsd"], *pair["per_seed"]]
        for j, row in enumerate(rows):
            _fields(row, dict(seed=j - 2) if j >= 2 else {}, keys)
            x, y, delta = (row[k] for k in keys)
            _require(
                all(type(v) is float and math.isfinite(v) for v in (x, y, delta))
                and min(x, y) >= 0
                and (j == 1 or max(x, y) <= 1)
                and y - x == delta
            )
        for k in keys:
            _require(
                math.isclose(
                    rows[0][k], fmean(s[k] for s in rows[2:]), rel_tol=0, abs_tol=1e-12
                )
            )
        points[a] = tuple(row[left] for row in rows)
        points[b] = tuple(row[right] for row in rows)
    if name == "wide-12":
        variation = record["variation"]
        _fields(variation, {}, keys)
        for k in keys:
            v = [pair["selection"][k] for pair in record["pairs"]]
            _fields(variation[k], dict(min=min(v), median=median(v), max=max(v)))
    return points


def _span(values):
    return max(values) - min(values)


def render(root):
    points, jobs, comparisons = {}, [], []
    for name, spec in PANELS.items():
        path = root / f"zip-{name}-quality.json"
        if spec.optional and not path.exists() and not path.is_symlink():
            continue
        _require(path.is_file() and not path.is_symlink())
        record = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        points.update(panel(name, record))
        jobs.append(record["quality_job"])
        comparisons.extend(spec.pairs)
    training_jobs = {j for _, group in GROUPS for j in group}
    _require(len(jobs) == len(set(jobs)) and not set(jobs).intersection(training_jobs))
    _require(len(points) == 2 * len(comparisons))
    lines = [
        "# Checkpoint quality at 384 tokens on one host",
        "",
        f"All {len(points)} checkpoints come from 1×8 runs with prefetch depth 12, "
        "training seed 42 and updates 201–400. Each checkpoint was evaluated on "
        "four targets with five rollouts and the same five evaluation seeds. "
        "The evaluation seeds measure variation within each checkpoint.",
        "",
        "## Paired changes",
        "",
        "Each row subtracts its own control from the trial before rounding. "
        "First job identifies which arm ran first. Higher weighted selection "
        "and lower RMSD are better. Seed columns show selection changes.",
        "",
        "| Change | Control → trial | First job | Δ selection | Δ RMSD "
        "| Δ seed 0 | Δ seed 1 | Δ seed 2 | Δ seed 3 | Δ seed 4 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, b, label, _ in comparisons:
        delta = " | ".join(
            f"{y - x:+.6f}" for x, y in zip(points[a], points[b], strict=True)
        )
        lines.append(f"| {label} | {a} → {b} | {min(a, b)} | {delta} |")
    lines.extend(
        (
            "",
            "Retention keeps the last 16 blocks. Both garbage collection (GC) arms use "
            "background delivery, automatic collection and common drains at "
            "updates 220 and 400. The scheduled arm adds a full collection "
            "every 12 updates in between. "
            "The traced runs include observer callbacks. The clean runs omit them."
            + (
                " Both 9527 and 9528 use background delivery and scheduled GC. "
                "Only 9528 retains the last 16 blocks."
                if 9527 in points
                else ""
            )
            + (
                " Jobs 9569 and 9570 use background delivery and scheduled GC. "
                "The retained arm ran first in 9569."
                if 9570 in points
                else ""
            ),
            "",
            "## Repeated training paths",
            "",
            "Spans are maximum minus minimum. The first two compare checkpoint means. "
            "The fixed-seed column takes the largest selection span across checkpoints "
            "holding one evaluation seed constant. The last column gives the range of "
            "within-checkpoint selection spans across the five seeds.",
            "",
            "| Path | Jobs | Selection span | RMSD span | Largest fixed-seed span "
            "| Within-checkpoint spans |",
            "|---|---:|---:|---:|---:|---:|",
        )
    )
    table = []
    for label, group in GROUPS:
        runs = [j for j in group if j in points]
        if len(runs) > 1:
            selection, rmsd, *seeds = zip(*(points[j] for j in runs), strict=True)
            within = [_span(points[j][2:]) for j in runs]
            lines.append(
                f"| {label} | {len(runs)} | {_span(selection):.6f} | {_span(rmsd):.6f} "
                f"| {max(map(_span, seeds)):.6f} "
                f"| {min(within):.6f}–{max(within):.6f} |"
            )
        for j in runs:
            scores = " | ".join(f"{v:.6f}" for v in points[j])
            table.append(f"| {label} | {j} | {scores} |")
    _require(len(table) == len(points))
    lines.extend(
        (
            "",
            "Across the two indexing pairs, control selection changed by "
            f"{points[9465][0] - points[9437][0]:+.6f} (9437 to 9465) "
            "and indexed selection by "
            f"{points[9464][0] - points[9438][0]:+.6f} (9438 to 9464). "
            "Plain delivery runs span multiple comparisons. Placement, order and "
            "instrumentation can vary. These spans cannot establish equivalence.",
            "",
            "## Checkpoint scores",
            "",
            "| Training path | Job | Selection ↑ | RMSD ↓ "
            "| Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *table,
            "",
            "Evaluation jobs " + ", ".join(map(str, jobs)) + ". "
            "The public exports provide mean RMSD only. The original wide "
            "decoder export identifies the one-host 384-token runs by job number.",
        )
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    try:
        print(render(parser.parse_args().root))
    except (ValueError, OSError):
        parser.error("Missing or inconsistent single-host quality export")
