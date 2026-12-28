"""Audit optimizer batching on the indexed and fused eight-H100 path.

Save the timing and matched blocks before piping --emit to
PYTHONPATH=candidate/src python3 -BS - in repeat-ruUrHbsv. Compare two
independent reads with --candidate-digest, then bind MATRIX. Feed the same
JSON on stdin to --check and --report locally.
"""

import argparse
import json
import sys
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_adds_power as prior
from scripts.openbind.profiling import index_optimizer_check as timing
from scripts.openbind.profiling import index_optimizer_pair as trial
from scripts.openbind.profiling.hopper_checks import unique
from scripts.openbind.profiling.stack_seed_stage import replace_once

SPEC = card.INDEX_OPTIMIZER
STEM = SPEC.timing.removesuffix("-pair")
CAMPAIGN = "repeat-ruUrHbsv"
JOBS = SPEC.jobs
ROLES = SPEC.roles
MATRIX = "a148df1bf31c5782552856b2f16983db603709d63d9b0191ee561c49e718c539"


def _adapter():
    return patch.multiple(
        prior, STEM=STEM, ROLES=ROLES, trial=trial, timing=timing, MATRIX=MATRIX
    )


def adapt_reader(code):
    """The optimizer control and trial used different verified source trees."""
    code = replace_once(code, "stack_adds_pair as pair", "stack_optimizer_pair as pair")
    code = replace_once(
        code,
        'compare_runs.attempt(root, "candidate", key)',
        "compare_runs.attempt(root, pair.side(key), key)",
    )
    return code


def emit():
    with _adapter():
        code = adapt_reader(prior.emit(CAMPAIGN))
    compile(code, "index-optimizer-power", "exec")
    return code


def check(data, *, candidate=False):
    with _adapter():
        return prior.check(data, candidate=candidate)


def by_draw(data, recycles=None):
    with _adapter():
        row = prior.by_draw(data, recycles)
    row["compiled"] = row.pop("original")
    row["batched"] = row.pop("fused")
    return row


def report(data):
    check(data)
    with _adapter():
        pair, blocks = prior._receipts()
    a, b = (pair[k] for k in ROLES)
    lines = [
        "# H100 activity and optimizer batching with indexing and fusion",
        "",
        f"[Compiled {JOBS[0]} → batched {JOBS[1]}]({STEM}-pair.json) ran in "
        "that order on the same eight H100s with seed 42 and depth-eight "
        f"delivery. Over [12 matched blocks]({STEM}-pair-blocks.json), "
        f"{blocks['faster_blocks']} favored batching. Throughput based on the "
        "slowest cumulative rank changed by "
        f"{pair['comparison']['throughput_pct']:+.2f}% "
        f"({a['seconds_per_update']:.4f} → {b['seconds_per_update']:.4f} s/update).",
        "",
        "| Recycles | Wins | Saved ms | Min ms | p50 s | p95 s | GPU active % | "
        "Counter W/GPU | kJ/update | Full % | Full and ≥630 W % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for count in (None, 0, 1, 2, 3):
        group = by_draw(data, count)
        left, right = (group[k] for k in ROLES)
        values = []
        for key, precision in (
            ("p50", 3),
            ("p95", 3),
            ("active", 2),
            ("watts", 1),
            ("j_update", 2),
            ("full", 1),
            ("full_hot", 1),
        ):
            scale = 1000 if key == "j_update" else 1
            values.append(
                " → ".join(f"{r[key] / scale:.{precision}f}" for r in (left, right))
            )
        lines.append(
            f"| {'All' if count is None else count} | {group['wins']}/{group['n']} "
            f"| {group['saved_ms']:+.1f} | {group['min_ms']:+.1f} | "
            + " | ".join(values)
            + " |"
        )
    all_steps = by_draw(data)
    idle = [all_steps[k]["idle"] * 1000 for k in ROLES]
    active = [
        all_steps[k]["seconds"] * 1000 - ms for k, ms in zip(ROLES, idle, strict=True)
    ]
    x, y = a["power"], b["power"]
    percent = [100 * all_steps[k]["watts"] / pair[k]["power"]["limit_w"] for k in ROLES]
    lines += [
        "",
        f"[Samples]({STEM}-power.json) cover updates 221–400. Mean rank time "
        f"includes an estimated {idle[0]:.1f} → {idle[1]:.1f} ms idle and "
        f"{active[0]:.1f} → {active[1]:.1f} ms active per update. Counter "
        "watts divide energy by board time. Energy per update covers all eight "
        f"GPUs, yielding {a['telemetry']['tokens_j']:.5f} → "
        f"{b['telemetry']['tokens_j']:.5f} valid tokens/J.",
        "",
        "Mean counter power as a fraction of the 700 W limit was "
        f"{percent[0]:.1f}% → {percent[1]:.1f}%. "
        f"Sampled power peaked at {x['peak_w']:.1f} → {y['peak_w']:.1f} W. "
        f"Of 1,440 board updates per arm, {x['updates_near']} → "
        f"{y['updates_near']} averaged at least 630 W.",
        "",
        "Wins and savings use mean rank time. Min gives the smallest mean saving "
        "after omitting two adjacent blocks at a time. Percentiles use the slowest "
        "rank each update. Activity includes collective waits. Full counts samples "
        "with 100% activity. The final column also requires 90% of the 700 W limit "
        "in the same sample. Two-second polling can miss short peaks.",
    ]
    return "\n".join(lines)


def run_cli(description, reader, validate, render, *, compact=False):
    parser = argparse.ArgumentParser(description=description)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("emit", "candidate-digest", "check", "report"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.emit:
        print(reader(), end="")
        return
    data = json.load(sys.stdin, object_pairs_hook=unique)
    if args.report:
        print(render(data))
    elif args.candidate_digest:
        print(validate(data, candidate=True))
    else:
        validate(data)
        options = dict(separators=(",", ":")) if compact else dict(indent=2)
        print(json.dumps(data, allow_nan=False, **options))


def main():
    run_cli(__doc__, emit, check, report, compact=True)


if __name__ == "__main__":
    main()
