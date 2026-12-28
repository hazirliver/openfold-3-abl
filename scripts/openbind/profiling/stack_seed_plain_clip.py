"""Audit clipping for ordered FP32 additions at seed 43 with the standard optimizer.

After saving the timing pair, pipe --emit to PYTHONPATH=candidate/src
python3 -BS - in the verified campaign. Feed the resulting aggregate JSON
to --check and --report locally.
"""

import argparse
import inspect
import json
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import stack_clip_check as clips
from scripts.openbind.profiling import stack_seed_plain as training
from scripts.openbind.profiling.hopper_checks import require, unique

SPEC = card.PLAIN_ADDS
CAMPAIGN = "repeat-HVoggdRJ"
READER = "candidate/src/scripts/openbind/profiling/stack_seed_pair.py"


def _pins():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        plan = training.build(root)
        return (
            training.PLAN,
            plan["manifests"]["candidate/helpers"],
            training.rerun.sha(root / READER),
        )


def emit():
    stamp = clips.digest(clips.timing(SPEC))
    plan, helpers, reader = _pins()
    v = clips.variation
    methods = "\n".join(
        inspect.getsource(f)
        for f in (clips.digest, v._draws, v._gaps, v._delta, v._pair)
    )
    script = f"""import hashlib, json, math, sys
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

STEPS, CAP, N = list(range(201, 401)), {v.CAP}, {v.N}
power = SimpleNamespace()

def require(value, message):
    if not value:
        raise ValueError(message)

def verified(path, expected):
    require(path.resolve(strict=True) == path, "Unexpected link")
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, "Changed source")

{methods}

def collect():
    root = Path.cwd()
    require(root.name == {CAMPAIGN!r}, "Wrong campaign")
    verified(root / "plan.json", {plan!r})
    verified(root / "candidate/preflight/helpers", {helpers!r})
    reader = root / {READER!r}
    verified(reader, {reader!r})
    from scripts.openbind.profiling import stack_seed_pair as pair
    from scripts.openbind.profiling import receiver_pair
    require(Path(pair.__file__).resolve() == reader, "Wrong reader")
    power.stack = pair.stack_placement
    report = pair.extract(root, *{SPEC.jobs!r})
    require(digest(report) == {stamp!r}, "Timing changed")
    arms = [report[k] for k in {SPEC.roles!r}]
    samples = []
    for key, arm in zip(pair.KEYS, arms, strict=True):
        folder = pair.compare_runs.attempt(root, "candidate", key)
        data = pair.compare_runs.load_run(pair.compare_runs.run_path(folder))
        for name, value in receiver_pair.tails(data).items():
            require(arm[name] == value, "Changed loss or preclip norms")
        samples.append(_draws(data))
    return _pair(*arms, *samples)

try:
    print(json.dumps(collect(), allow_nan=False))
except Exception:
    sys.exit("Failed to reconcile the ordered addition pair with its timing receipt")
"""
    compile(script, "ordered-additions-clip", "exec")
    return script


def _verified(row):
    clips.check(SPEC, row)
    record = clips.timing(SPEC)
    comparison = record["comparison"]
    card.close(abs(comparison["worst_mean_loss_delta"]), row["max_abs_mean_loss_delta"])
    require(
        0 < row["shared_unclipped"] <= clips.variation.N
        and row["max_abs_rank_capped_delta"] <= row["max_abs_rank_preclip_delta"]
        and abs(comparison["worst_step_largest_rank_delta"])
        <= row["max_abs_rank_loss_delta"]
        and row["max_abs_mean_loss_delta"] <= row["max_abs_rank_loss_delta"] + 1e-12
    )
    return record


def check(row):
    _verified(row)
    return row


def report(row):
    pair = _verified(row)
    a, b = [pair[role]["preclip"]["above_threshold"] for role in SPEC.roles]
    lines = [
        "# Ordered FP32 additions at seed 43 · gradient clipping",
        "",
        f"[Original {row['left']} → fused {row['right']}]({SPEC.timing}.json) "
        f"compares 1,600 matched draws. The original job clipped {a} draws and "
        f"the fused job clipped {b}. Both jobs used the standard optimizer. "
        "The comparison includes warmup and covers eight ranks across "
        "updates 201–400. A norm strictly above 10 counts as clipped.",
        "",
        f"Clipping decisions differed on **{row['clip_disagreements']}** draws. "
        f"Both jobs clipped the same {row['both_clipped']} draws and left "
        f"{row['shared_unclipped']:,} draws unclipped.",
        "",
        "| Measurement | Mean absolute difference | Maximum absolute difference |",
        "|---|---:|---:|",
    ]
    for label, key in (
        ("Loss per update", "mean_loss"),
        ("Loss per draw", "rank_loss"),
        ("Norm before clipping", "rank_preclip"),
        ("Norm capped at 10", "rank_capped"),
    ):
        lines.append(
            f"| {label} | {row[f'mean_abs_{key}_delta']:.6f} "
            f"| {row[f'max_abs_{key}_delta']:.6f} |"
        )
    lines += [
        "",
        "Capping the scalar norm measures the change in magnitude. It cannot "
        "establish gradient direction or checkpoint equivalence.",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("emit", "check", "report"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.emit:
        print(emit())
        return
    row = json.load(sys.stdin, object_pairs_hook=unique)
    print(
        report(row)
        if args.report
        else json.dumps(check(row), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
