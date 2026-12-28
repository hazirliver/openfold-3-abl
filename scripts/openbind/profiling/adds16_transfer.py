"""Compare standard-optimizer ordered additions on one and two H100 nodes.

Use --history before the trial to characterize the existing 16-GPU controls.
The default report also needs the verified timing, allocations and panel.
"""

import argparse
from itertools import combinations
from statistics import fmean

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_transfer as transfer
from scripts.openbind.profiling import paired_blocks, stack_repeats
from scripts.openbind.profiling.hopper_scorecard import require, signed


def history(root):
    """Only completed standard-optimizer delivery runs on schedule 9007."""
    (delivery,) = (s for s in card.GROUPS[768] if s.jobs == (9551, 9552))
    optimizer = card.optimizer16_pair(root)
    require(optimizer and optimizer.jobs == (9627, 9628))
    return {
        job: (spec, transfer._load(root, spec))
        for spec, job in ((delivery, 9552), (optimizer, 9627), (card.INDEX16, 9888))
    }


def spread(controls):
    """Reselect the slowest cumulative rank in each retained interval."""
    differences = []
    for left, right in combinations(controls, 2):
        a, x, r, p = transfer._arm(*controls[left], left)
        b, y, s, q = transfer._arm(*controls[right], right)
        blocks = paired_blocks.summarize([x, y], [a, b], world=16)
        differences.append(
            dict(
                jobs=(left, right),
                saved_ms=blocks["saved_ms"],
                faster=blocks["faster_blocks"],
                selection=fmean(q) - fmean(p),
                rmsd=s - r,
            )
        )
    return differences


def _history(controls):
    lines = [
        "## Repeatability of the earlier two-node controls",
        "",
        "All three used parent 8433, seed 42, the standard optimizer, background "
        "delivery and 1,611,690 valid tokens over 180 timed updates. "
        "Placement and run conditions may differ.",
        "",
        "| Control | s/update | Valid tokens/s | Active | Counter W/GPU | "
        "Clips | Selection ↑ | RMSD ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for job, (spec, (data, arms, _, scores)) in controls.items():
        i = spec.jobs.index(job)
        arm, role = arms[i], spec.roles[i]
        watts = stack_repeats._counter(data[role], 16)
        lines.append(
            f"| [{job}]({spec.timing}.json) | {arm.seconds:.4f} | {arm.rate:.1f} | "
            f"{arm.gpu:.2f}% | {watts:.1f} | {arm.clips} | "
            f"[{scores['selection'][role]:.6f}]({spec.quality}) | "
            f"{scores['rmsd'][role]:.6f} |"
        )
    rows = spread(controls)
    top = max(abs(row["saved_ms"]) for row in rows)
    selection = max(abs(row["selection"]) for row in rows)
    rmsd = max(abs(row["rmsd"]) for row in rows)
    lines += [
        "",
        f"The widest observed gaps were **{top:.1f} ms/update**, "
        f"**{selection:.6f} selection** and **{rmsd:.6f} RMSD**. "
        "Three controls give context for run variation. They cannot establish "
        "a noise threshold or training equivalence.",
    ]
    return lines


def _scaling(one, two):
    """Keep step throughput separate from valid-token weak scaling."""
    lines = [
        "## Eight to sixteen H100s on seed 42",
        "",
        "| Path | Updates/s ratio | Valid tokens/s | Valid tokens/s per GPU | "
        "Per-GPU rate retained |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, a, b in zip(("Original", "Fused"), one[1], two[1], strict=True):
        require((a.tokens, b.tokens) == (810930, 1611690))
        lines.append(
            f"| {name} | {a.seconds / b.seconds:.3f}× | {a.rate:.1f} → {b.rate:.1f} | "
            f"{a.rate / 8:.2f} → {b.rate / 16:.2f} | "
            f"{100 * b.rate / (2 * a.rate):.2f}% |"
        )
    gap = two[2]["saved_ms"] - one[2]["saved_ms"]
    lines += [
        "",
        f"Difference in savings per update, two nodes minus one, "
        f"**{signed(gap, 1)} ms**. The global batch doubled. "
        "The parent, exact draw schedule, hardware and launch order differ. "
        "These ratios describe the measured configurations and cannot isolate "
        "network cost.",
    ]
    return lines


def _overlap(receipt):
    """Keep the first block and/or the last four, as specified during 9954."""
    data, _, blocks, _ = receipt
    require(blocks["jobs"] == [9955, 9954])
    lines = [
        "## Sensitivity to a concurrent job on another node",
        "",
        "A 44-update observer (9956) shared storage during part of 9954. "
        "The [run log](../../hopper-plan.md#27-december--prospective-test-"
        "for-periodic-stalls) "
        "specifies the intervals below. Both arms retain the same draws. "
        "Each calculation reselects the slowest cumulative rank per arm. "
        "The primary comparison retains all 180 updates.",
        "",
        "| Updates | Original s/update | Fused s/update | Saved ms | Throughput |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, selected in (
        ("221–400", range(12)),
        ("341–400", range(8, 12)),
        ("221–235 and 341–400", (0, 8, 9, 10, 11)),
    ):
        a, b = paired_blocks.costs(blocks["rank_seconds"], selected)
        lines.append(
            f"| {name} | {a:.4f} | {b:.4f} | {signed(1000 * (a - b), 1)} | "
            f"{signed(100 * (a / b - 1), 2)}% |"
        )
    lines += ["", "Delivery over all 180 timed updates", ""]
    for role in card.ADDS16.roles:
        rec = data[role]["receiver"]["timed"]
        require(rec["deliveries"] == 2880)
        lines.append(
            f"- {role.title()} had {rec['ready']:,}/2,880 batches ready at request. "
            f"Maximum wait was {rec['max_wait_ms']:.3f} ms."
        )
    lines += [
        "",
        "These windows also differ in input mix. Storage effects can outlast a "
        "job, and the comparison cannot isolate their contribution.",
    ]
    return lines


def report(root=card.ROOT, *, history_only=False):
    controls = history(root)
    if history_only:
        return "\n".join(_history(controls))
    (first,) = (s for s in card.GROUPS[768] if s.jobs == (9518, 9519))
    last = card.ADDS16
    pairs = {s: transfer._load(root, s) for s in (first, card.PLAIN_ADDS, last)}
    allocations = card.allocations(root)
    control, trial = last.jobs
    controls[control] = last, pairs[last]
    target = transfer._arm(last, pairs[last], trial)
    rows = [
        transfer._compare(spec, result, job, target)
        for job, (spec, result) in controls.items()
    ]
    return "\n".join(
        [
            "# Ordered FP32 additions at 768 tokens with the standard optimizer",
            "",
            "Both arms use the compiled loss, background delivery at depth eight, "
            "unchanged indexing and the original optimizer. On eight H100s the "
            "original ran first. On sixteen H100s the fused trial ran first.",
            "",
            "| Nodes × GPUs | Train seed | Original → fused | Saved ms | Timed gain | "
            "[Full job gain](scorecard-allocations.json) | p95 saved ms | "
            "Faster blocks | Min ms | Δ active pp | Δ W/GPU | Δ joint pp |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *(transfer._matched(s, r, allocations) for s, r in pairs.items()),
            "",
            "Timed gain uses valid tokens/s on updates 221–400. Full jobs include "
            "startup, warmup and checks. Min is the smallest saving per update "
            "after omitting two adjacent 15-update blocks. Power uses counters. "
            "Joint counts readings at 100% activity and ≥630 W on the same GPU. "
            "Both activity changes are percentage points.",
            "",
            *_scaling(pairs[first], pairs[last]),
            "",
            *_overlap(pairs[last]),
            "",
            *_history({j: v for j, v in controls.items() if j != control}),
            "",
            "## Sensitivity to the two-node control",
            "",
            f"Only {control} is matched to [{trial}]({last.timing}.json). "
            f"Every row reuses [the same fused checkpoint]({last.quality}) and "
            f"[timing blocks]({last.timing}-blocks.json). "
            "Deltas use fused minus control. The last column omits one of five "
            "paired evaluation seeds at a time.",
            "",
            "| Control | Saved ms | Timed gain | Faster blocks | Δ selection ↑ | "
            "Δ RMSD ↓ | Omit one seed, Δ selection |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *rows,
        ]
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--history", action="store_true")
    print(report(history_only=cli.parse_args().history))
