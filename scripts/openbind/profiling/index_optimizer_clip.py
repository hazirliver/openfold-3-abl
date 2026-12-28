"""Check scalar clipping masks on the indexed and fused optimizer pair.

Save timing first. Pipe --emit to PYTHONPATH=candidate/src python3 -BS -
in repeat-ruUrHbsv. Compare --candidate-digest on two independent exports
before binding PIN. Run --check and --report locally on stdin. Exact
gradient checks apply to the separate five-update smoke only.
"""

import inspect
from unittest.mock import patch

from scripts.openbind.profiling import index_adds_clip as prior
from scripts.openbind.profiling import index_optimizer_power as power
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.stack_clip_check import digest
from scripts.openbind.profiling.stack_receiver_variation import _draws, _pair
from scripts.openbind.profiling.stack_seed_stage import replace_once

PIN = "d08e50d89c6e6a608e0266d61101e21df826ebf797d7d1e5d97ad6b85a840ef9"


def _adapter():
    return patch.multiple(
        prior,
        STEM=power.STEM,
        ROLES=power.ROLES,
        training=power.trial,
        timing_check=power.timing,
    )


def summarize(arms, runs, stamp):
    """Compact bitsets retain simultaneous clipping across all eight ranks."""
    samples = [_draws(run) for run in runs]
    result = _pair(*arms, *samples)
    result["timing_sha256"] = stamp
    masks = []
    for sample in samples:
        bits = [0] * 200
        for i in sample[3]:
            bits[i // 8] |= 1 << (i % 8)
        masks.append(bits)
    result["clip_masks"] = masks
    for i, field in enumerate(("norm", "loss")):
        a, b = (s[i] for s in samples)
        changed = [j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        result[field + "_changes"] = len(changed)
        result["first_" + field] = 201 + changed[0] // 8 if changed else None
    return result


def emit():
    with _adapter():
        code = power.adapt_reader(prior.emit(power.CAMPAIGN))
    code = replace_once(
        code, "def collect():", inspect.getsource(summarize) + "\ndef collect():"
    )
    code = replace_once(
        code,
        "return dict(_pair(*arms, *map(_draws, runs)), timing_sha256=stamp)",
        "return summarize(arms, runs, stamp)",
    )
    code = replace_once(code, "reconcile indexed additions", "reconcile optimizer runs")
    compile(code, "index-optimizer-clip", "exec")
    return code


def _verify(row):
    require(type(row) is dict)
    extras = {"clip_masks", "norm_changes", "loss_changes", "first_norm", "first_loss"}
    require(extras <= row.keys())
    with _adapter():
        pair = prior._verify({k: v for k, v in row.items() if k not in extras})
    masks = row["clip_masks"]
    require(type(masks) is list and len(masks) == 2)
    for role, bits in zip(power.ROLES, masks, strict=True):
        stats = pair[role]["preclip"]
        require(
            type(bits) is list
            and len(bits) == 200
            and all(type(m) is int and 0 <= m < 256 for m in bits)
            and sum(m.bit_count() for m in bits) == stats["above_threshold"]
            and stats["threshold"] == 10
        )
    shared = sum((a & b).bit_count() for a, b in zip(*masks, strict=True))
    require(
        shared == row["both_clipped"]
        and type(row["norm_changes"]) is int
        and row["norm_changes"] >= row["clip_disagreements"]
    )
    for field, metric in (("norm", "preclip"), ("loss", "loss")):
        count, step = row[field + "_changes"], row["first_" + field]
        peak = row[f"max_abs_rank_{metric}_delta"]
        total = 1600 * row[f"mean_abs_rank_{metric}_delta"]
        require(
            type(count) is int
            and (
                (count == 0 and step is None and peak == total == 0)
                or (
                    type(step) is int
                    and 201 <= step <= 400
                    and 0 < count <= (401 - step) * 8
                    and 0 < peak <= total + 1e-10
                    and total <= count * peak + 1e-10
                )
            )
        )
    if row["loss_changes"] and pair["comparison"]["max_abs_mean_loss_delta"]:
        require(row["first_loss"] <= pair["comparison"]["worst_step"])
    for step, (a, b) in enumerate(zip(*masks, strict=True), 201):
        if a != b:
            require(row["first_norm"] <= step)
    return pair


def check(row, *, candidate=False):
    _verify(row)
    stamp = digest(row)
    require(stamp == PIN or (candidate is True and PIN == ""))
    return stamp


def report(row):
    check(row)
    smoke = power.trial.evidence()
    opt = smoke["optimizer"]
    left, right = row["clip_masks"]
    counts = [sum(m.bit_count() for m in arm) for arm in (left, right)]
    different = sum(a != b for a, b in zip(left, right, strict=True))
    lines = [
        "# Gradient clipping with indexing, fusion and optimizer batching",
        "",
        f"[Compiled {row['left']} → batched {row['right']}]({power.STEM}-pair.json) "
        "matched 1,600 rank draws over updates 201–400 on eight H100s. Both "
        "used seed 42 and background delivery. Norms above 10 counted as clipped.",
        "",
        f"The arms clipped {counts[0]} and {counts[1]} draws, including "
        f"{row['both_clipped']} in common. Their "
        f"[clipping masks]({power.STEM}-clip.json) disagreed on "
        f"{row['clip_disagreements']} draws across {different} updates. "
        "Each byte represents one update with bit zero for rank zero.",
        "",
        "| Scalar | Changed draws | First changed update | Mean gap | Max gap |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, field, metric in (
        ("Preclip norm", "norm", "preclip"),
        ("Loss", "loss", "loss"),
    ):
        lines.append(
            f"| {label} | {row[field + '_changes']} | "
            f"{row['first_' + field] or 'None'} "
            f"| {row[f'mean_abs_rank_{metric}_delta']:.6f} "
            f"| {row[f'max_abs_rank_{metric}_delta']:.6f} |"
        )
    lines += [
        "",
        "Gaps are absolute differences. Capping each norm at 10 gives a mean of "
        f"{row['mean_abs_rank_capped_delta']:.6f}. Disagreements contribute "
        f"{prior.clips.measure(row, 'disagreement'):.6f} to this mean. "
        "Averaging losses across ranks first gives a mean absolute gap of "
        f"{row['mean_abs_mean_loss_delta']:.6f} per update.",
        "",
        f"The separate [five-update smoke]({power.STEM}-smoke.json) checked "
        f"{smoke['native_gradient_checks']:,} native gradients, "
        f"{opt['updates']} optimizer comparisons, {opt['resets']} resets, "
        f"{opt['sums']} SUM reductions and {opt['ema_fields']:,} EMA fields. "
        f"Disabled-gradient masks {opt['disabled_masks']} covered "
        f"{opt['disabled_steps']} rank draws. None of those 40 draws exceeded "
        "the clipping threshold, so this smoke leaves rescaling untested. "
        "The full runs log scalar norms only. They cannot establish gradient "
        "direction or update equivalence.",
    ]
    return "\n".join(lines)


def main():
    power.run_cli(__doc__, emit, check, report)


if __name__ == "__main__":
    main()
