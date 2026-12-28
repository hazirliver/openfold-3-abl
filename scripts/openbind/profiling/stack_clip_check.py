"""Compare clipping positions with a frozen set of 768-token delivery controls.

Pipe --emit to PYTHONPATH=candidate/src python3 -BS - in the verified pair
directory. --check and --report run locally. Only aggregate differences leave
the directory. All distances refer to scalar norms, never gradient vectors.
"""

import argparse
import hashlib
import inspect
import json
import sys
from statistics import median

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import paired_blocks
from scripts.openbind.profiling import stack_receiver_variation as variation
from scripts.openbind.profiling.hopper_checks import require, unique

SPECS = {
    "triangle": card.TRI,
    "dual": card.DUAL,
    "overlap": card.OVERLAP,
    "index": card.INDEX_BATCH,
    "seed43": card.SEED_TRI,
    "dual43": card.SEED_DUAL,
    "overlap43": card.SEED_OVERLAP,
    "index43": card.SEED_INDEX,
}
FIRST = {
    card.SEED_TRI: card.TRI,
    card.SEED_DUAL: card.DUAL,
    card.SEED_OVERLAP: card.OVERLAP,
    card.SEED_INDEX: card.INDEX_BATCH,
}
HISTORY = "stack-variation-768-joint.json"
FIELDS = (
    ("clip_disagreements", "Clipping disagreements"),
    ("mean_abs_mean_loss_delta", "Mean loss per update"),
    ("mean_abs_rank_preclip_delta", "Norm before clipping"),
    ("trimmed", "Norm excluding largest difference"),
    ("mean_abs_rank_capped_delta", "Norm capped at 10"),
    ("disagreement", "Contribution to capped mean from disagreements"),
    ("mean_abs_unclipped_norm_delta", "Norm when neither arm clipped"),
    ("mean_abs_unclipped_loss_delta", "Loss when neither arm clipped"),
)


def digest(timing):
    raw = json.dumps(timing, sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def timing(spec):
    record = card.read(card.ROOT / (spec.timing + ".json"))
    card.timing(spec, 768, record)
    return record


def emit(spec):
    if spec in (card.TRI, card.DUAL, card.OVERLAP):
        from scripts.openbind.profiling import tpf_tri_quality

        if spec == card.OVERLAP:
            from scripts.openbind.profiling import tpf_overlap_pair

            require(len(spec.jobs) == 2)
            pins = tpf_overlap_pair.snapshot(with_reader=True)
        elif spec == card.DUAL:
            from scripts.openbind.profiling import tpf_dual_pair, tpf_dual_quality

            # The reader verifies the trial-first ledger, then exposes both
            # its keys and measurements in logical control, trial order.
            pins = tpf_dual_quality.snapshot(tpf_dual_pair)
        else:
            from scripts.openbind.profiling import tpf_tri_pair

            pins = tpf_tri_quality.snapshot(tpf_tri_pair)
        plan, helpers = pins["plan"], pins["helpers"]
        reader = tpf_tri_quality.READER
        sha = pins["files"][reader]
        sides = ("candidate", "candidate")
    elif spec in FIRST:
        from pathlib import Path
        from tempfile import TemporaryDirectory

        if spec == card.SEED_TRI:
            from scripts.openbind.profiling import tpf_tri_seed as seed
        elif spec == card.SEED_DUAL:
            from scripts.openbind.profiling import tpf_dual_seed as seed
        elif spec == card.SEED_OVERLAP:
            from scripts.openbind.profiling import tpf_overlap_seed_stage as seed
        else:
            from scripts.openbind.profiling import index_batch_seed as seed

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cfg = seed.build(root)
            plan = seed.PLAN
            helpers = cfg["manifests"]["candidate/helpers"]
            reader = seed.READER
            sha = seed.rerun.sha(root / "candidate/src" / seed.seed.TOOLS / reader)
        sides = ("baseline" if spec == card.SEED_INDEX else "candidate", "candidate")
    else:
        from scripts.openbind.profiling import index_batch_pair as pair
        from scripts.openbind.profiling import index_batch_quality as quality

        quality.snapshot()
        plan, helpers = quality.PLAN, pair.HELPERS
        reader, sha = pair.READER, pair.REPORT
        sides = ("baseline", "candidate")
    functions = "\n".join(
        inspect.getsource(f)
        for f in (
            digest,
            variation._draws,
            variation._gaps,
            variation._delta,
            variation._pair,
        )
    )
    return f"""import hashlib, json, math, sys
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

def require(value, message):
    if not value:
        raise ValueError(message)

def verified(path, expected):
    p = Path(path)
    require(p.resolve(strict=True) == p.absolute(), 'Unexpected link')
    require(hashlib.sha256(p.read_bytes()).hexdigest() == expected, 'Source changed')

verified('plan.json', {plan!r})
verified('candidate/preflight/helpers', {helpers!r})
verified('candidate/src/scripts/openbind/profiling/{reader}', {sha!r})
from scripts.openbind.profiling import {reader[:-3]} as pair
from scripts.openbind.profiling import compare_runs, receiver_pair, stack_placement
power = SimpleNamespace(stack=stack_placement)
STEPS, CAP, N = list(range(201,401)), {variation.CAP}, {variation.N}
{functions}
def collect():
    root = Path.cwd()
    report = pair.extract(root, *{spec.jobs!r})
    require(digest(report) == {digest(timing(spec))!r}, 'Timing changed')
    arms = [report[k] for k in {spec.roles!r}]
    samples = []
    for side, key, arm in zip({sides!r}, pair.KEYS, arms, strict=True):
        folder = compare_runs.attempt(root, side, key)
        data = compare_runs.load_run(compare_runs.run_path(folder))
        for name, value in receiver_pair.tails(data).items():
            require(arm[name] == value, 'Changed summary')
        samples.append(_draws(data))
    return _pair(*arms, *samples)
try:
    print(json.dumps(collect(), allow_nan=False))
except Exception:
    sys.exit('Failed to reconcile clipping with both timing jobs')
"""


def bounds(a, b, p):
    # x = min(x, cap) + max(x-cap, 0). Both summands are monotone,
    # so their absolute differences add for each matched position.
    excess = [r["preclip"]["mean"] - r["preclip"]["mean_capped"] for r in (a, b)]
    raw = p["mean_abs_rank_preclip_delta"]
    capped = p["mean_abs_rank_capped_delta"]
    lower, upper = raw - sum(excess), raw - abs(excess[0] - excess[1])
    require(min(excess) >= 0 and lower - 1e-12 <= capped <= upper + 1e-12)
    if not p["both_clipped"]:
        variation.power._close(capped, lower)
    total = variation.N * measure(p, "disagreement")
    require(-1e-9 <= total <= variation.CAP * p["clip_disagreements"] + 1e-9)


def check(spec, row):
    record = timing(spec)
    a, b = (record[k] for k in spec.roles)
    if spec in (card.SEED_DUAL, card.SEED_OVERLAP):
        require(all(r["preclip"]["threshold"] == variation.CAP for r in (a, b)))
    variation._check_pair(row, a, b)
    bounds(a, b, row)
    # The largest difference of two nonnegative series must at least
    # cover the gap between their maxima.
    x, y = (r["preclip"]["maximum"] for r in (a, b))
    require(abs(x - y) <= row["max_abs_rank_preclip_delta"] <= max(x, y))
    for key in (
        "mean_abs_mean_loss_delta",
        "max_abs_mean_loss_delta",
        "mean_abs_rank_preclip_delta",
        "max_abs_rank_preclip_delta",
        "mean_capped_norm_delta",
    ):
        variation.power._close(row[key], record["comparison"][key])
    return row


def history():
    source = variation.validate(card.read(card.ROOT / HISTORY), joint=True)
    runs, comparisons = variation._standard_controls(source)
    require(tuple(runs) == (9358, 9459, 9490, 9518, 9543, 9573))
    require(len(comparisons) == 15)
    for (a, b), row in comparisons.items():
        bounds(runs[a], runs[b], row)
    return runs, list(comparisons.values())


def blocks(stem, role, job):
    pair = card.read(card.ROOT / (stem + ".json"))
    receipt = card.read(card.ROOT / (stem + "-blocks.json"))
    paired_blocks.verify(receipt, pair)
    arm = pair[role]
    require(
        arm["job"] == job
        and pair["reference_job"] == 9310
        and arm["timed_valid_tokens"] == 810930
        and pair["depth"] == 8
    )
    return receipt["rank_seconds"][receipt["jobs"].index(job)], arm[
        "seconds_per_update"
    ]


def timing_context(spec, runs):
    """Hold the trial fixed across the same six earlier reference runs."""
    trial, speed = blocks(spec.timing, spec.roles[1], spec.jobs[1])
    _, fresh = blocks(spec.timing, spec.roles[0], spec.jobs[0])
    lines = [
        "",
        "## How much does the control change the speed estimate?",
        "",
        f"Only {spec.jobs[0]} is matched to {spec.jobs[1]}. Each row below "
        "compares that same trial with an earlier control. The last column "
        "gives the least time saved after dropping any two adjacent 15-update "
        "blocks, selecting the slowest remaining rank anew in each run.",
        "",
        "| Control | s/update | Trial throughput gain | Faster blocks | Min ms saved |",
        "|---|---:|---:|---:|---:|",
    ]
    times = []
    for item in variation.JOINT_RUNS:
        if item.job not in runs:
            continue
        stem = item.source + "-pair"
        ranks, seconds = blocks(stem, item.role, item.job)
        variation.power._close(seconds, runs[item.job]["seconds_per_update"])
        times.append(seconds)
        result = paired_blocks.summarize([ranks, trial], [seconds, speed])
        minimum = result["omissions"][1]["min_saved_ms"]
        lines.append(
            f"| [{item.job}]({stem}-blocks.json) | {seconds:.5f} "
            f"| {100 * (seconds / speed - 1):+.2f}% | {result['faster_blocks']}/12 "
            f"| {minimum:+.2f} |"
        )
    require(len(times) == len(runs) == 6)
    baseline = median(times)
    lines += [
        "",
        f"The prior median was {baseline:.5f} s/update, compared with "
        f"{fresh:.5f} for the matched control and {speed:.5f} for the trial. "
        f"Throughput changed by {100 * (baseline / speed - 1):+.2f}% against that "
        f"median and {100 * (fresh / speed - 1):+.2f}% against the matched control. "
        "These comparisons reuse the same 12 blocks and one trial. They cannot "
        "measure repeatability on another schedule or the cost of startup.",
    ]
    return lines


def measure(row, key):
    if key == "disagreement":
        # Both clipped implies zero gap after capping. Subtract the contribution
        # from positions where both were below or at the threshold.
        return row["mean_abs_rank_capped_delta"] - (
            row["mean_abs_unclipped_norm_delta"] * row["shared_unclipped"] / variation.N
        )
    if key == "trimmed":
        return (
            variation.N * row["mean_abs_rank_preclip_delta"]
            - row["max_abs_rank_preclip_delta"]
        ) / (variation.N - 1)
    return row[key]


def _seed_controls(record):
    """Only marginal clip counts are available across the seed-43 controls."""
    refs = []
    for spec in (card.SEED_TRI, card.SEED_INDEX):
        previous = timing(spec)
        arm = previous[spec.roles[0]]
        norm = arm["preclip"]
        n = norm["above_threshold"]
        require(
            previous["parent_job"] == record["parent_job"] == 9662
            and previous["audit_job"] == record["audit_job"] == 9635
            and arm["timed_valid_tokens"] == record["original"]["timed_valid_tokens"]
            and norm["count"] == variation.N
            and norm["threshold"] == variation.CAP
            and type(n) is int
            and 0 <= n <= variation.N
        )
        refs.append(f"[{arm['job']}]({spec.timing}.json) clipped {n} draws")
    return " and ".join(refs)


def report(spec, row):
    check(spec, row)
    record = timing(spec)
    a, b = [record[k]["preclip"]["above_threshold"] for k in spec.roles]
    lines = [
        f"# {spec.name} at 768 tokens · gradient clipping",
        "",
        f"[{row['left']} → {row['right']}]({spec.timing}.json) clipped {a} → {b} "
        f"of 1,600 draws across all 200 updates. The two runs shared "
        f"{row['both_clipped']} clipped and {row['shared_unclipped']:,} "
        "unclipped draws.",
        "",
        "The first row counts draws. The remaining rows use absolute differences. "
        "The trimmed mean excludes each pair’s largest gap. The contribution "
        "from disagreements divides their summed capped gaps by all 1,600 draws.",
        "",
    ]
    if spec in FIRST:
        first = FIRST[spec]
        previous = card.read(card.ROOT / f"{first.panel}-clip.json")
        check(first, previous)
        lines += [
            "| Matched measurement | Seed 42 | Seed 43 |",
            "|---|---:|---:|",
        ]
        for key, label in FIELDS:
            fmt = "d" if key == "clip_disagreements" else ".6f"
            lines.append(
                f"| {label} | {measure(previous, key):{fmt}} "
                f"| {measure(row, key):{fmt}} |"
            )
        lines += [
            "",
            "Each column compares the two arms on one training seed. "
            f"The [first comparison]({first.panel}-clip.md) used a different "
            "parent and schedule. Its historical control range applies only "
            "to that schedule. Scalar norms alone cannot establish equivalent "
            "gradients or quality.",
        ]
        if spec in (card.SEED_DUAL, card.SEED_OVERLAP):
            control, trial = spec.jobs
            lines += [
                "",
                f"The installed control ({control}) ran first on seed 43 without "
                "custom builds or hooks. Only the trial "
                f"({trial}) built both extension pairs and installed the attention "
                "and multiplication hooks. The order was reversed on seed 42.",
                "",
                "Two earlier controls used the same seed, parent 9662 and standard "
                f"optimizer. Across 1,600 draws each, {_seed_controls(record)}. "
                "Their instrumentation differed. The counts alone cannot identify "
                "shared clipping positions across comparisons.",
            ]
        return "\n".join(lines)
    runs, before = history()
    lines += [
        "| Matched measurement | Range between controls | This pair |",
        "|---|---:|---:|",
    ]
    for key, label in FIELDS:
        values = [measure(p, key) for p in before]
        fmt = "d" if key == "clip_disagreements" else ".6f"
        lines.append(
            f"| {label} | {min(values):{fmt}}–{max(values):{fmt}} "
            f"| {measure(row, key):{fmt}} |"
        )
    lines += [
        "",
        f"The [six earlier controls]({HISTORY}) use the same ordered schedule, "
        "background delivery and standard optimizer. The 15 comparisons reuse "
        "those jobs across several placements. Their range is descriptive. "
        "Capping each scalar norm at 10 cannot measure gradient direction or "
        "establish checkpoint equivalence.",
    ]
    if spec in (card.DUAL, card.OVERLAP):
        control, trial = spec.jobs
        lines += [
            "",
            f"The trial ({trial}) ran first. It built both private extension pairs "
            "and installed custom hooks for attention and multiplication. "
            f"The installed control ({control}) skipped both builds and hooks. "
            "The timed updates include hook overhead and exclude compilation. "
            "Earlier control 9573 used custom attention hooks and a private "
            "build. The historical rates below show sensitivity to control "
            "choice and cannot isolate the effect of either kernel change.",
        ]
    if spec == card.INDEX_BATCH:
        x, y = (record[k]["preclip"]["maximum"] for k in spec.roles)
        gap = row["max_abs_rank_preclip_delta"]
        # On the draw attaining y, control >= y - gap. Equality with x
        # establishes a common peak without exporting individual draws.
        require(y > x > variation.CAP and y - gap == x and row["both_clipped"] == 1)
        lines += [
            "",
            "## Do the two largest norms come from the same draw?",
            "",
            f"Yes. The trial maximum was {y:.6f}. Its paired control must "
            f"be at least that large minus the largest absolute gap ({gap:.6f}). "
            f"With unrounded values this equals the control maximum of {x:.6f}. "
            "This was the only draw clipped in both runs. It contributes "
            f"{gap / variation.N:.6f} to the mean absolute norm difference "
            "before clipping and zero to the difference after capping. "
            "This check concerns scalar magnitudes only.",
        ]
    return "\n".join(lines + timing_context(spec, runs))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=SPECS)
    mode = cli.add_mutually_exclusive_group(required=True)
    for name in ("emit", "check", "report"):
        mode.add_argument("--" + name, action="store_true")
    args = cli.parse_args()
    spec = SPECS[args.case]
    if args.emit:
        print(emit(spec))
        return
    row = json.load(sys.stdin, object_pairs_hook=unique)
    if args.check:
        print(json.dumps(check(spec, row), indent=2, allow_nan=False))
    else:
        print(report(spec, row))


if __name__ == "__main__":
    main()
