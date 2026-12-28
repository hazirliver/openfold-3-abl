"""Measure the effect of batched indexing on H100 idle time from saved logs.

Run --seed 42 or --seed 43 with --emit, then --check on the corresponding
anonymous matrix. Use --report to compare the two saved matrices together.
"""

import argparse
import inspect
import json
import sys
from statistics import fmean

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_batch_quality, index_batch_seed
from scripts.openbind.profiling import tpf_dual_power as boards
from scripts.openbind.profiling.hopper_checks import require, unique

CASES = {
    42: (card.INDEX_BATCH, index_batch_quality.PLAN, "stack_index_pair"),
    43: (card.SEED_INDEX, index_batch_seed.PLAN, "stack_index_seed_pair"),
}
PINS = {
    42: "f5d2b1f8c8c24f2087db31c0f2e0b7e7f9daef4cd882e076b7bc4712b0f3c6af",
    43: "8982a7e8f9d9f1d8a376562ae1ef772d3d6950dda3ea5882ab49627d44f621f2",
}


def emit(seed):
    spec, plan, module = CASES[seed]
    return assemble(spec, plan, module, seed)


def assemble(spec, plan, module, seed):
    require(seed in CASES)
    require(spec.roles == ("control", "indexed"))
    reader = inspect.getsource(boards.export)
    for old, new in (
        ("import stack_joint_pair as pair", f"import {module} as pair"),
        ('attempt(root, "candidate", key)', "attempt(root, pair.side(key), key)"),
    ):
        require(reader.count(old) == 1)
        reader = reader.replace(old, new)
    return boards.assemble(
        reader, spec, boards.DRAWS43 if seed == 43 else boards.DRAWS, plan
    )


def check(seed, data):
    stamp = boards._reconcile(data, card.ROOT, CASES[seed][0])
    require(stamp == PINS[seed])
    return stamp


def name(spec):
    return spec.timing.removesuffix("-pair") + "-power.json"


def by_draw(seed, data, count):
    """Compare corresponding updates, never assume rank-to-board correspondence."""
    draws = boards.DRAWS43 if seed == 43 else boards.DRAWS
    a, b, gains, omitted = boards.group_updates(
        data, CASES[seed][0].roles, draws, count
    )
    return dict(
        n=len(gains),
        wins=sum(g > 0 for g in gains),
        saved=fmean(gains),
        omitted=omitted,
        idle_saved=a["idle"] - b["idle"],
        control=a,
        trial=b,
    )


def report():
    rows, sources = [], []
    for seed, (spec, _, _) in CASES.items():
        path = card.ROOT / name(spec)
        require(path.resolve(strict=True) == path)
        data = card.read(path)
        check(seed, data)
        sources.append(
            f"[Seed {seed} matrices]({path.name}), [jobs {spec.jobs[0]} and "
            f"{spec.jobs[1]}]({spec.timing}.json), "
            f"[rank blocks]({spec.timing}-blocks.json)"
        )
        for count in (None, 0, 1, 2, 3):
            row = by_draw(seed, data, count)
            a, b = row["control"], row["trial"]
            k = "All" if count is None else count
            rows.append(
                f"| {seed} | {k} | {row['wins']}/{row['n']} "
                f"| {1000 * row['saved']:+.1f} | {1000 * min(row['omitted']):+.1f} "
                f"| {1000 * row['idle_saved']:+.1f} "
                f"| {a['active']:.2f} → {b['active']:.2f} "
                f"| {a['watts']:.1f} → {b['watts']:.1f} "
                f"| {a['full']:.1f} → {b['full']:.1f} "
                f"| {a['full_hot']:.1f} → {b['full_hot']:.1f} |"
            )
    return "\n".join(
        [
            "# H100 activity with batched indexing at 768 tokens",
            "",
            "One eight-H100 host, standard optimizer, control first on both seeds. "
            "Each row uses the same updates in both arms, grouped by recycle count. "
            "Arrows show control → indexed. Positive savings favor indexing.",
            "",
            "| Seed | Recycles | Wins | Saved ms | Min ms | Idle saved ms | "
            "GPU active % | W/GPU | Full % | Full and ≥630 W % |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "Wins compare mean rank time on an update. Savings average those "
            "differences. Min omits each adjacent pair of 15-update blocks and "
            "reports the smallest remaining mean saving. The official throughput "
            "comparison uses the slowest cumulative rank over updates 221–400.",
            "",
            "Activity is time weighted. Idle time uses its complement. Counter "
            "watts divide total energy by total board time. Full counts readings "
            "at 100% activity. The final column also requires at least 90% of "
            "the 700 W board limit in the same reading. Collectives can count as "
            "active. Two-second sampling limits resolution within one update.",
            "",
            *[f"- {source}" for source in sources],
        ]
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=tuple(CASES))
    mode = cli.add_mutually_exclusive_group(required=True)
    for key in ("emit", "check", "report"):
        mode.add_argument("--" + key, action="store_true")
    args = cli.parse_args()
    if (args.seed is None) != args.report:
        cli.error("Pass one seed except for the joint report")
    if args.report:
        print(report())
    elif args.emit:
        print(emit(args.seed))
    else:
        data = json.load(sys.stdin, object_pairs_hook=unique)
        check(args.seed, data)
        print(json.dumps(data, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
