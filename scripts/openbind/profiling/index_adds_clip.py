"""Compare clipping and loss across the 1,600 paired indexed-addition draws.

After saving index-adds-768-pair.json, pipe --emit repeat-XXXXXXXX to
PYTHONPATH=candidate/src python3 -BS - in that campaign. Feed the aggregate
JSON to --check and --report locally. No board export is needed.
"""

import argparse
import inspect
import json
import re
import sys

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_adds_check as timing_check
from scripts.openbind.profiling import index_adds_pair as training
from scripts.openbind.profiling import stack_clip_check as clips
from scripts.openbind.profiling.hopper_checks import require, unique

STEM = "index-adds-768"
ROLES = timing_check.ROLES
variation = clips.variation


def timing():
    path = card.ROOT / f"{STEM}-pair.json"
    require(path.resolve(strict=True) == path and path.is_file())
    record = card.read(path)
    jobs = tuple(record[k]["job"] for k in ROLES)
    return timing_check.validate(record, jobs)


def emit(campaign):
    require(re.fullmatch(r"repeat-[A-Za-z0-9]{8}", campaign))
    record = timing()
    jobs = tuple(record[k]["job"] for k in ROLES)
    v = variation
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

def verify(path, pin):
    require(path.resolve(strict=True) == path, "Unexpected link")
    require(hashlib.sha256(path.read_bytes()).hexdigest() == pin, "Changed source")

{methods}

def collect():
    root = Path.cwd()
    require(root.name == {campaign!r}, "Wrong campaign")
    verify(root / "plan.json", {training.PLAN!r})
    verify(root / "run_pair.sh", {training.index.live.LAUNCH!r})
    for side in ("baseline", "candidate"):
        manifest = root / side / "preflight/helpers"
        verify(manifest, {training.HELPERS!r})
        for line in manifest.read_text().splitlines():
            pin, name = line.split("  ", 1)
            verify(root / side / "src" / name, pin)
    tools = root / "candidate/src/scripts/openbind/profiling"
    reader = tools / {training.READER!r}
    verify(reader, {training.REPORT!r})
    from scripts.openbind.profiling import stack_adds_pair as pair
    from scripts.openbind.profiling import compare_runs, receiver_pair, stack_placement
    require(Path(pair.__file__).resolve() == reader, "Wrong reader")
    power.stack = stack_placement
    report = pair.extract(root, *{jobs!r})
    stamp = digest(report)
    require(stamp == {clips.digest(record)!r}, "Timing changed")
    arms = [report[k] for k in {ROLES!r}]
    runs = []
    for key, arm in zip(pair.KEYS, arms, strict=True):
        folder = compare_runs.attempt(root, "candidate", key)
        run = compare_runs.run_path(folder)
        for rank in range(8):
            log = run / "metrics" / ("rank-%05d.jsonl" % rank)
            require(log.resolve(strict=True) == log, "Linked rank metrics")
        data = compare_runs.load_run(run)
        for name, value in receiver_pair.tails(data).items():
            require(arm[name] == value, "Changed samples")
        runs.append(data)
    compare_runs.clean_pair(*runs, 8)
    return dict(_pair(*arms, *map(_draws, runs)), timing_sha256=stamp)

try:
    print(json.dumps(collect(), allow_nan=False))
except Exception:
    sys.exit("Failed to reconcile indexed additions with the timing receipt")
"""
    compile(script, "index-adds-clip", "exec")
    return script


def _verify(row):
    record = timing()
    require(type(row) is dict and row.get("timing_sha256") == clips.digest(record))
    values = dict(row)
    del values["timing_sha256"]
    arms = [record[k] for k in ROLES]
    require(
        values.keys()
        == {
            "left",
            "right",
            "both_clipped",
            "shared_unclipped",
            "clip_disagreements",
            *variation.DISTS,
            *variation.SIGNED,
        }
    )
    variation._check_pair(values, *arms)
    clips.bounds(*arms, values)
    comparison = record["comparison"]
    for key in values.keys() & comparison.keys():
        card.close(values[key], comparison[key])
    # Two clipped norms have zero capped gap. After subtracting the draws
    # where neither clipped, only the one-sided disagreements can contribute.
    disagreement = variation.N * clips.measure(values, "disagreement")
    require(
        0 < values["shared_unclipped"] <= variation.N
        and disagreement
        <= values["clip_disagreements"] * values["max_abs_rank_capped_delta"] + 1e-9
        and values["max_abs_rank_capped_delta"] <= values["max_abs_rank_preclip_delta"]
        and abs(comparison["worst_step_largest_rank_delta"])
        <= values["max_abs_rank_loss_delta"] + 1e-12
    )
    for key in ("rank_loss", "rank_capped"):
        require(
            values[f"max_abs_{key}_delta"]
            <= variation.N * values[f"mean_abs_{key}_delta"] + 1e-12
        )
    return record


def check(row):
    _verify(row)
    return row


def report(row):
    record = _verify(row)
    a, b = [record[role]["preclip"]["above_threshold"] for role in ROLES]
    lines = [
        "# Gradient clipping with batched indexing and ordered FP32 additions",
        "",
        f"[Original {row['left']} → fused {row['right']}]({STEM}-pair.json) "
        "matched 1,600 draws on eight GPUs across updates 201–400, including "
        "warmup. Both used seed 42, the standard optimizer and background delivery.",
        "",
        f"Norms above 10 counted as clipped. The original job clipped {a} draws "
        f"and the fused job clipped {b}. Both clipped {row['both_clipped']} "
        f"of the same draws and left {row['shared_unclipped']:,} unclipped.",
        "",
        "| Measurement | Range between earlier controls | This pair |",
        "|---|---:|---:|",
    ]
    _, history = clips.history()
    for key, label in (*clips.FIELDS, ("mean_abs_rank_loss_delta", "Loss per draw")):
        older = [clips.measure(r, key) for r in history]
        fmt = "d" if key == "clip_disagreements" else ".6f"
        lines.append(
            f"| {label} | {min(older):{fmt}}–{max(older):{fmt}} "
            f"| {clips.measure(row, key):{fmt}} |"
        )
    lines += [
        "",
        "After the count, rows give mean absolute differences. The contribution "
        "from disagreements divides their summed capped differences by 1,600. "
        f"The [six earlier controls]({clips.HISTORY}) shared this schedule "
        "without batched indexing. Their 15 comparisons reuse runs. Scalar "
        "norms cannot establish gradient direction or checkpoint equivalence.",
    ]
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--emit", metavar="CAMPAIGN")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--report", action="store_true")
    args = cli.parse_args()
    if args.emit is not None:
        print(emit(args.emit))
        return
    row = json.load(sys.stdin, object_pairs_hook=unique)
    print(
        report(row)
        if args.report
        else json.dumps(check(row), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
