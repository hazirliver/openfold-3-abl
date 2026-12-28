"""Audit gradient clipping for the two-node seed-43 indexing comparison.

After saving group-index-batch-768-2x8-seed43-pair.json, pipe --emit to
PYTHONPATH=candidate/src python3 -BS - in the verified campaign. Pass the
aggregate JSON to --check locally and save its output as
group-index-batch-768-2x8-seed43-clip.json. Use --report on the same input.
"""

from importlib.util import module_from_spec, spec_from_file_location

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_seed_check, index16_seed_quality, rerun
from scripts.openbind.summarize import require

CAMPAIGN, JOBS = index16_seed_quality.CAMPAIGN, index16_seed_quality.JOBS
STEM = card.SEED_INDEX16.timing
TEMPLATE = "1e053ae0f1c5d81a802b98fdbaae0fd0114298767669934465a682a4070a76c3"


def timing():
    record = card.read(card.ROOT / f"{STEM}.json")
    return index16_seed_check.validate(record, JOBS)


def report(row):
    check(row)
    record = timing()
    lines = [
        "# Gradient clipping with batched indexing on two nodes, seed 43",
        "",
        f"The [timing pair]({STEM}.json) ran indexed job {JOBS[1]} first, "
        f"then control {JOBS[0]}. The comparison covers all 3,200 matched draws "
        "on 16 ranks across updates 201–400, including warmup. Both jobs used "
        "background delivery and the standard optimizer. Norms strictly above "
        "10 count as clipped.",
        "",
        "| Role | Job | Clipped draws | Peak norm | Mean norm | Mean capped at 10 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for role in reader.ROLES:
        arm = record[role]
        norms = arm["preclip"]
        lines.append(
            f"| {role.title()} | {arm['job']} | {norms['above_threshold']} | "
            f"{norms['maximum']:.6f} | {norms['mean']:.6f} | "
            f"{norms['mean_capped']:.6f} |"
        )
    lines += [
        "",
        f"Clipping decisions differed on **{row['clip_disagreements']}** draws. "
        "The table shows each group's contribution to the mean absolute "
        "difference across all 3,200 draws.",
        "",
        "| Clipped in | Draws | Norm contribution | Capped contribution |",
        "|---|---:|---:|---:|",
    ]
    for name in reader.GROUPS:
        group = row["groups"][name]
        label = name.replace("_", " ").capitalize()
        lines.append(
            f"| {label} | {group['count']} | {group['norm'] / reader.N:.6f} | "
            f"{group['capped'] / reader.N:.6f} |"
        )
    lines += [
        "",
        f"The mean absolute norm gap was **{row['mean_abs_rank_preclip_delta']:.6f}** "
        f"before clipping and **{row['mean_abs_rank_capped_delta']:.6f}** "
        "after capping the scalar norms at 10. The mean absolute loss gap was "
        f"{row['mean_abs_rank_loss_delta']:.6f} per draw and "
        f"{row['mean_abs_mean_loss_delta']:.6f} across update means. "
        "Scalar norms cannot establish gradient direction or checkpoint equivalence.",
    ]
    return "\n".join(lines)


def _reader():
    """Reuse the existing collector and all its checks without changing seed 42."""
    path = rerun.HERE / "index16_pair_clip.py"
    require(
        path.resolve(strict=True) == path and rerun.sha(path) == TEMPLATE,
        "Changed two-node clipping reader",
    )
    spec = spec_from_file_location("_index16_seed43_clip", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CAMPAIGN, module.JOBS, module.STEM = CAMPAIGN, JOBS, STEM
    module.quality, module.timing = index16_seed_quality, timing
    module.report, module.__doc__ = report, __doc__
    return module


reader = _reader()
emit, check, main = reader.emit, reader.check, reader.main


if __name__ == "__main__":
    main()
