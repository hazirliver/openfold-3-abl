"""Compare the two decoder orders and optional bounded delivery and depth trials."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

SEEDS = list(range(5))
# Canonical role order is bounded, decoder, even in the reversed submission.
JOBS = ((9392, 9393), (9469, 9468))
FIXED = dict(
    crop=384,
    depth=12,
    world_size=16,
    cpu_job=9372,
    train_seed=42,
    checkpoint_step=400,
    checkpoints=2,
    evaluations=10,
    targets=4,
    rollouts=5,
)


def _require(condition):
    if not condition:
        raise ValueError("Inconsistent two-host quality panel or job order")


def _object(items):
    row = dict(items)
    _require(len(row) == len(items))
    return row


def _fields(row, fixed, extras):
    _require(
        type(row) is dict
        and row.keys() == fixed.keys() | extras
        and all(type(row[k]) is type(v) and row[k] == v for k, v in fixed.items())
    )


def validate(record, reverse, *, delivery=False, depth=False):
    """Reconcile public fields, including the per-seed weighted selection means."""
    fixed = FIXED | ({"decoder_first": True} if reverse else {"quality_job": 9435})
    jobs = JOBS[reverse]
    left, right = "bounded", "decoder"
    if delivery:
        _require(not reverse and not depth)
        fixed = dict(FIXED, zip16_bounded=True, reference_job=9392, quality_job=9545)
        jobs = (9515, 9516)
        left, right = "sync", "receive"
    if depth:
        _require(not reverse)
        # zip16_depth_quality verifies the parent and draws before exporting.
        # Its public receipt names the reference and both CPU checks.
        fixed = dict(
            FIXED,
            nodes=2,
            per_node=8,
            matched_samples=3200,
            depth_order=[16, 12],
            reference_job=9516,
            cpu_job=9548,
            decoder_cpu_job=9372,
            zip16_bounded=True,
            zip16_depth_pair=True,
        )
        del fixed["depth"]
        jobs = (9603, 9602)
        left, right = "depth12", "depth16"
    _fields(record, fixed, {"quality_job", "seeds", "pairs"})
    if depth:
        _require(all(type(d) is int for d in record["depth_order"]))
    _require(
        type(record["quality_job"]) is int
        and record["quality_job"] > max(jobs)
        and record["seeds"] == SEEDS
        and all(type(s) is int for s in record["seeds"])
        and type(record["pairs"]) is list
        and len(record["pairs"]) == 1
    )
    pair = record["pairs"][0]
    _fields(
        pair,
        {"round": 1, left + "_job": jobs[0], right + "_job": jobs[1]},
        {"selection", "rmsd", "per_seed"},
    )
    _require(type(pair["per_seed"]) is list and len(pair["per_seed"]) == len(SEEDS))
    rows = [pair["selection"], pair["rmsd"], *pair["per_seed"]]
    for i, row in enumerate(rows):
        _fields(row, {"seed": i - 2} if i >= 2 else {}, {left, right, "delta"})
        x, y, delta = row[left], row[right], row["delta"]
        _require(
            all(type(v) is float and math.isfinite(v) for v in (x, y, delta))
            and min(x, y) >= 0
            and (i == 1 or max(x, y) <= 1)
            and y - x == delta
        )
    for field in (left, right, "delta"):
        _require(
            math.isclose(
                rows[0][field],
                fmean(r[field] for r in rows[2:]),
                rel_tol=0,
                abs_tol=1e-12,
            )
        )
    return rows


def contrasts(first, reverse):
    """Each vector holds mean selection, mean RMSD and selection for seeds 0–4."""
    a, b = validate(first, False), validate(reverse, True)
    paired = list(zip(a, b, strict=True))
    return {
        "Bounded first": [x["delta"] for x in a],
        "Decoder first": [x["delta"] for x in b],
        "Order average": [fmean((x["delta"], y["delta"])) for x, y in paired],
        "Bounded repeat": [y["bounded"] - x["bounded"] for x, y in paired],
        "Decoder repeat": [y["decoder"] - x["decoder"] for x, y in paired],
    }


def _signed(x):
    if x == 0:
        return "0"
    return f"{x:+.6f}" if abs(x) >= 1e-6 else f"{x:+.3g}"


def _agreement(x, y):
    if x == 0 or y == 0:
        return "included a tie"
    if (x > 0) != (y > 0):
        return "had opposite signs"
    return "were positive in both orders" if x > 0 else "were negative in both orders"


def _table(title, rows, roles):
    lines = [
        f"| {title} | Selection | RMSD | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for role, label in roles:
        numbers = [
            _signed(r[role]) if role == "delta" else f"{r[role]:.6f}" for r in rows
        ]
        lines.append(f"| {label} | " + " | ".join(numbers) + " |")
    return lines


def render(first, reverse, delivery=None, depth=None):
    values = contrasts(first, reverse)
    a, b = values["Bounded first"], values["Decoder first"]
    settings = [
        fmean(r["pairs"][0][metric][role] for r in (first, reverse))
        for metric in ("selection", "rmsd")
        for role in ("bounded", "decoder")
    ]
    seeds = list(zip(a[2:], b[2:], strict=True))
    lower = sum(x < 0 and y < 0 for x, y in seeds)
    higher = sum(x > 0 and y > 0 for x, y in seeds)
    ties = sum(x == 0 or y == 0 for x, y in seeds)
    lines = [
        "# Two-host decoder quality at 384 tokens",
        "",
        f"Panel {first['quality_job']} evaluated 9392 → 9393. "
        f"Panel {reverse['quality_job']} evaluated 9468 → 9469. "
        "Both used step 400 checkpoints, four targets, five rollouts and "
        "evaluation seeds 0–4. Higher weighted selection and lower RMSD are better.",
        "",
        f"Across orders, mean selection was {settings[0]:.6f} for bounded and "
        f"{settings[1]:.6f} for the decoder. Mean RMSD was {settings[2]:.6f} "
        f"and {settings[3]:.6f}, respectively.",
        "",
        "Within each order the change is decoder minus bounded. The order average "
        "weights the two paired changes equally. Repeats subtract the original "
        "endpoint from the reversed run of the same setting. Seed columns show "
        "selection changes. Only aggregate RMSD is available.",
        "",
        "| Contrast | Jobs | Δ selection | Δ RMSD | Seed 0 | Seed 1 | Seed 2 | "
        "Seed 3 | Seed 4 | Lower / tied / higher |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = ("9393 − 9392", "9468 − 9469", "Both pairs", "9469 − 9392", "9468 − 9393")
    for (name, row), jobs in zip(values.items(), labels, strict=True):
        nums = " | ".join(map(_signed, row))
        down, up = sum(x < 0 for x in row[2:]), sum(x > 0 for x in row[2:])
        lines.append(f"| {name} | {jobs} | {nums} | {down} / {5 - down - up} / {up} |")
    lines += [
        "",
        f"The mean selection changes {_agreement(a[0], b[0])}. The mean RMSD "
        f"changes {_agreement(a[1], b[1])}. Across the five matched evaluation "
        f"seeds, selection was lower in both orders for {lower}, higher in both "
        f"for {higher}, opposite in sign for {5 - lower - higher - ties} and tied in "
        f"at least one order for {ties}. Signs use unrounded values.",
        "",
        "Each setting has two training endpoints from parent 8433 with training "
        "seed 42, 2×8 GPUs and prefetch depth 12. Placement matched within each "
        "pair and differed between pairs. Order, placement and run variation "
        "cannot be separated. Evaluation seeds reuse each checkpoint. These "
        "descriptive changes establish neither significance nor equivalence.",
    ]
    if delivery is not None:
        rows = validate(delivery, False, delivery=True)
        _require(delivery["quality_job"] != reverse["quality_job"])
        controls = [
            first["pairs"][0]["selection"]["bounded"],
            reverse["pairs"][0]["selection"]["bounded"],
            rows[0]["sync"],
        ]
        lines += [
            "",
            "## Background delivery with the bounded reader",
            "",
            "Panel 9545 compares 9515 → 9516. The reader is fixed at depth 12. "
            "The three synchronous bounded endpoints 9392, 9469 and 9515 span "
            f"{max(controls) - min(controls):.6f} in mean selection.",
            "",
        ]
        lines += _table(
            "Delivery",
            rows,
            (("sync", "Synchronous"), ("receive", "Background"), ("delta", "Change")),
        )
    if depth is not None:
        trial = validate(depth, False, depth=True)
        _require(reverse["quality_job"] not in (9602, 9603, depth["quality_job"]))
        lines += [
            "",
            "## Prefetch depth with bounded background delivery",
            "",
            f"Panel {depth['quality_job']} compares checkpoints trained on 3,200 "
            "matched draws across 16 ranks. Depth 16 ran first. "
            "The change subtracts the fresh "
            "depth 12 control (9603) from depth 16 (9602). The five evaluation "
            "seeds reuse one checkpoint per depth.",
            "",
        ]
        lines += _table(
            "Depth",
            trial,
            (("depth12", "12 (9603)"), ("depth16", "16 (9602)"), ("delta", "16 − 12")),
        )
        if delivery is not None:
            repeat = [_signed(trial[i]["depth12"] - rows[i]["receive"]) for i in (0, 1)]
            lines += [
                "",
                "At fixed depth 12, the two background delivery endpoints "
                f"(9603 − 9516) differed by {repeat[0]} in mean selection and "
                f"{repeat[1]} in mean RMSD. This cross-run comparison provides "
                "context for endpoint variation.",
            ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bounded_first", type=Path)
    parser.add_argument("decoder_first", type=Path)
    parser.add_argument("--delivery", type=Path)
    parser.add_argument("--depth", type=Path, help="Quality export for 9602 and 9603")
    args = parser.parse_args()

    def load(path):
        data = json.loads(path.read_text(), object_pairs_hook=_object)
        _require(type(data) is dict)
        return data

    try:
        print(
            render(
                load(args.bounded_first),
                load(args.decoder_first),
                delivery=load(args.delivery) if args.delivery else None,
                depth=load(args.depth) if args.depth else None,
            )
        )
    except (OSError, ValueError, OverflowError):
        parser.error("Expected matching two-host quality exports")


if __name__ == "__main__":
    main()
