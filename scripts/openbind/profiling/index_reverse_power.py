"""Compare the same 768-token indexing test in both orders on training seed 42.

Export the indexed-first campaign using --emit. Run --candidate-digest only
after verifying timing and blocks. Bind that digest before --check and --report.
"""

import argparse
import json
import sys
from statistics import fmean

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_batch_power as old
from scripts.openbind.profiling import index_batch_reverse as reverse
from scripts.openbind.profiling.hopper_checks import require, unique

FIRST, SECOND = card.INDEX_BATCH, card.REVERSE_INDEX
MATRIX = "bd5d62dc01f1e81cd0df4a6b1f212487a66a2f428a14a2d4ea9d66f19b2448a2"


def emit():
    require(FIRST.jobs == (9725, 9726) and SECOND.jobs == (9874, 9873))
    return old.assemble(SECOND, reverse.PLAN, "stack_index_pair", 42)


def check(data, *, candidate=False):
    stamp = old.boards._reconcile(data, card.ROOT, SECOND)
    require(stamp == MATRIX or (candidate and not MATRIX))
    return stamp


def paired(first, second, count):
    """Compare mean rank time for corresponding draws in both orders."""
    a, b = (old.by_draw(42, m, count) for m in (first, second))

    def savings(row):
        return [
            x - y
            for x, y in zip(row["control"]["times"], row["trial"]["times"], strict=True)
        ]

    both = list(zip(savings(a), savings(b), strict=True))
    return dict(
        n=len(both),
        wins=sum(x > 0 and y > 0 for x, y in both),
        losses=sum(x < 0 and y < 0 for x, y in both),
        ms=1000 * fmean(x + y for x, y in both) / 2,
        worst_ms=1000
        * min((x + y) / 2 for x, y in zip(a["omitted"], b["omitted"], strict=True)),
        idle_ms=500 * (a["idle_saved"] + b["idle_saved"]),
        active=fmean(r["trial"]["active"] - r["control"]["active"] for r in (a, b)),
        counter=fmean(r["trial"]["watts"] - r["control"]["watts"] for r in (a, b)),
    )


def report(second):
    check(second)
    first = card.read(card.ROOT / old.name(FIRST))
    old.check(42, first)
    records = card.allocations(card.ROOT)
    totals = [0.0, 0.0]
    walls = [0, 0]
    rows, details, evaluations = [], [], []
    for spec, matrix, label in ((FIRST, first, "Control"), (SECOND, second, "Indexed")):
        record = card.read(card.ROOT / f"{spec.timing}.json")
        a, b = card.timing(spec, 768, record)
        require(a.tokens == b.tokens == 810930)
        control, trial = spec.jobs
        require(bool(card.allocation_line(spec, record, records.copy())))
        before, after = (records[j]["elapsed_s"] for j in spec.jobs)
        for i, (role, elapsed) in enumerate(
            zip(spec.roles, (before, after), strict=True)
        ):
            totals[i] += record[role]["timed_seconds"]
            walls[i] += elapsed
        summary = old.by_draw(42, matrix, None)
        x, y = summary["control"], summary["trial"]
        blocks = card.read(card.ROOT / f"{spec.timing}-blocks.json")
        rows.append(
            f"| {label} | [{control} → {trial}]({spec.timing}.json) "
            f"| {a.seconds:.4f} → {b.seconds:.4f} | {b.rate / a.rate - 1:+.2%} "
            f"| [{blocks['faster_blocks']}/12]({spec.timing}-blocks.json) "
            f"| {before} → {after} | {before / after - 1:+.2%} "
            f"| {1000 * (a.p95 - b.p95):+.1f} |"
        )
        details.append(
            f"| [{label}]({old.name(spec)}) | {summary['wins']}/180 "
            f"| {x['active']:.2f} → {y['active']:.2f} "
            f"| {x['watts']:.1f} → {y['watts']:.1f} "
            f"| {x['full']:.1f} → {y['full']:.1f} "
            f"| {x['full_hot']:.1f} → {y['full_hot']:.1f} "
            f"| {1000 * summary['idle_saved']:+.1f} |"
        )
        path = card.ROOT / spec.quality
        if path.exists():
            panel = card.read(path)
            select, rmsd = card.panel(spec, 768, panel)
            (pair,) = panel["pairs"]
            positive = sum(x["delta"] > 0 for x in pair["per_seed"])
            evaluations.append(
                f"| {label} | [{panel['quality_job']}]({spec.quality}) "
                f"| {a.clips} → {b.clips} | {select:+.6f} "
                f"| {positive}/5 | {rmsd:+.6f} |"
            )

    groups = []
    for count in (None, 0, 1, 2, 3):
        r = paired(first, second, count)
        groups.append(
            f"| {count if count is not None else 'All'} | {r['wins']}/{r['n']} "
            f"| {r['losses']}/{r['n']} | {r['ms']:+.1f} | {r['worst_ms']:+.1f} "
            f"| {r['idle_ms']:+.1f} | {r['active']:+.2f} | {r['counter']:+.2f} |"
        )
    result = [
        "# Does batched indexing benefit from running second?",
        "",
        "Two orders on the same eight H100s, training seed 42, 768 tokens and "
        "standard optimizer. Arrows always read control → indexed. "
        "Over 360 timed updates per arm, throughput changed by "
        f"**{totals[0] / totals[1] - 1:+.2%}**. "
        "Including setup, warmup and verification "
        f"over 400 updates per arm, it changed by **{walls[0] / walls[1] - 1:+.2%}**. "
        "Both use pooled seconds for equal work.",
        "",
        "| Ran first | Jobs | s/update | Throughput | Faster blocks | "
        "Allocation s | Allocation gain | p95 saved ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "| Ran first | Faster draws | GPU active % | Counter W/GPU | Full % | "
        "Full and ≥630 W % | Idle saved ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *details,
        "",
        "The next table pairs each update with the same update in the other order. "
        "A win means lower mean rank time. The two counts require the same sign "
        "in both orders. Savings and hardware deltas average the two orders. "
        "Min drops the same adjacent pair of 15-update blocks from both comparisons "
        "and reports the smallest remaining saving.",
        "",
        "| Recycles | Won twice | Lost twice | Saved ms | Min ms | Idle saved ms | "
        "Δ active pp | Δ W/GPU |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        *groups,
        "",
        "Counter watts use total joules over board time. Full counts 100% activity "
        "readings. Two-second samples include collective waits. Idle time is estimated "
        "from inactive fractions. Throughput uses the slowest cumulative rank. "
        "Time and order changed together and both runs reused the same draws.",
        "",
    ]
    if len(evaluations) == 2:
        result.extend(
            [
                "| Ran first | Panel | Clips | Δ selection ↑ | Higher | Δ RMSD ↓ |",
                "|---|---:|---:|---:|---:|---:|",
                *evaluations,
                "",
                "Each panel compares the step-400 checkpoints on the same four targets "
                "and five evaluation seeds. Repetition on one training seed cannot "
                "establish quality equivalence.",
                "",
            ]
        )
    result.append(
        "[Both training seeds](group-index-batch-768-power.md) · "
        "[Allocation times](scorecard-allocations.json)"
    )
    return "\n".join(result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for key in ("emit", "candidate-digest", "check", "report"):
        mode.add_argument("--" + key, action="store_true")
    args = cli.parse_args()
    if args.emit:
        print(emit())
        return
    data = json.load(sys.stdin, object_pairs_hook=unique)
    if args.report:
        print(report(data))
    elif args.candidate_digest:
        print(check(data, candidate=True))
    else:
        check(data)
        print(json.dumps(data, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
