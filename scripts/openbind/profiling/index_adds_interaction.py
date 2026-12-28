"""Measure the incremental effect of ordered FP32 fusion with batched indexing."""

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_transfer as compare
from scripts.openbind.profiling import paired_blocks, stack_repeats
from scripts.openbind.profiling.hopper_scorecard import require, signed

ADDS = stack_repeats.STANDARD_ADDS
INDEX = (card.INDEX_BATCH, card.REVERSE_INDEX)


def interaction(old, new):
    """Difference in savings. Remove the identical updates from all four jobs."""

    def delta(keep):
        def gain(blocks):
            a, b = paired_blocks.costs(blocks, keep)
            return 1000 * (a - b)

        return gain(new) - gain(old)

    all_blocks = range(paired_blocks.BLOCKS)
    omitted = [
        delta([b for b in all_blocks if b not in (start, start + 1)])
        for start in range(paired_blocks.BLOCKS - 1)
    ]
    return delta(all_blocks), min(omitted), max(omitted)


def _job(spec, receipt, i):
    data, arms, _, scores = receipt
    role, a = spec.roles[i], arms[i]
    require(a.tokens == 810930 and spec.ranks == 8 and spec.parent == 0)
    watts = stack_repeats._counter(data[role], spec.ranks)
    idle = a.seconds * (1 - a.gpu / 100)
    return (
        f"| [{spec.jobs[i]}]({spec.timing}.json) | {a.seconds:.4f} | {a.rate:.1f} | "
        f"{a.gpu:.2f}% | {watts:.1f} | {100 * a.hits / a.samples:.2f}% | "
        f"{idle * 1000:.0f} | {(a.seconds - idle) * 1000:.0f} | {a.clips} | "
        f"[{scores['selection'][role]:.6f}]({spec.quality}) | "
        f"{scores['rmsd'][role]:.6f} |"
    )


def _overlap(receipt, previous):
    """Use the last four blocks fixed while the original was still running."""
    data, _, blocks, _ = receipt
    require(blocks["jobs"] == [9980, 9981] and previous["jobs"] == [9518, 9519])
    lines = [
        "## Did the timing gain persist after the evaluator finished?",
        "",
        "The [run log](../../hopper-plan.md#27-december--timing-the-combined-"
        "indexing-and-fusion-path) specified updates 341–400 before seeing "
        "the timing results. Evaluator 9982 ran on another host and completed "
        "before that window on 9980. Job 9981 ran after 9980. Full-window "
        "timing remains primary.",
        "",
        "| Updates | Original s/update | Fused s/update | Saved ms | "
        "Throughput | Extra ms saved vs original indexing |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, keep in (("221–400", range(12)), ("341–400", range(8, 12))):
        a, b = paired_blocks.costs(blocks["rank_seconds"], keep)
        x, y = paired_blocks.costs(previous["rank_seconds"], keep)
        lines.append(
            f"| {name} | {a:.4f} | {b:.4f} | {signed(1000 * (a - b), 1)} | "
            f"{signed(100 * (a / b - 1), 2)}% | "
            f"{signed(1000 * ((a - b) - (x - y)), 1)} |"
        )
    lines += ["", "Delivery across all 180 timed updates", ""]
    for role in card.INDEX_ADDS.roles:
        rec = data[role]["receiver"]["timed"]
        require(rec["deliveries"] == 1440)
        lines.append(
            f"- {role.title()} had {rec['ready']:,}/1,440 batches ready. "
            f"Maximum wait was {rec['max_wait_ms']:.3f} ms."
        )
    lines += [
        "",
        "Each arm uses its slowest cumulative rank on the selected blocks. "
        "The input mix differs between windows. This check cannot isolate "
        "effects of concurrent storage traffic or rule out other jobs.",
    ]
    return lines


def _controls(receipts):
    spec = card.INDEX_ADDS
    target = compare._arm(spec, receipts[spec], spec.jobs[1])
    controls = [(s, s.jobs[1]) for s in INDEX] + [(spec, spec.jobs[0])]
    require(
        [job for _, job in controls] == [9726, 9873, 9980]
        and spec.jobs[1] == 9981
        and all(s.ranks == 8 and s.parent == 0 for s, _ in controls)
    )
    return [
        "## Sensitivity to the indexed control",
        "",
        "Each row compares the same fused job 9981 with one indexed job. "
        "Only 9980 is matched. The table reuses the four targets and five "
        "evaluation seeds. The last column drops each evaluation seed in turn. "
        "Selection and RMSD differences use fused minus control.",
        "",
        "| Control | Saved ms | Timed gain | Faster blocks | Δ selection ↑ | "
        "Δ RMSD ↓ | Omit one seed, Δ selection |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *(compare._compare(s, receipts[s], job, target) for s, job in controls),
    ]


def report(root=card.ROOT):
    both = card.INDEX_ADDS
    specs = (ADDS, *INDEX, both)
    receipts = {s: compare._load(root, s) for s in specs}
    allocations = card.allocations(root)
    trial = receipts[both]
    full, low, high = interaction(
        receipts[ADDS][2]["rank_seconds"], trial[2]["rank_seconds"]
    )
    old_ms = receipts[ADDS][2]["saved_ms"]
    new_ms = trial[2]["saved_ms"]
    card.close(new_ms - old_ms, full)
    base = [receipts[s][1][0] for s in specs[:-1]]
    indexed = [receipts[s][1][1] for s in INDEX]
    original, fused = trial[1]
    gains = [100 * (fused.rate / a.rate - 1) for a in base]
    differences = [1000 * (original.seconds - a.seconds) for a in indexed]
    idle = [1000 * a.seconds * (1 - a.gpu / 100) for a in trial[1]]
    idle_saved = idle[0] - idle[1]
    blocks = trial[2]["faster_blocks"]
    change = signed(100 * (fused.rate / original.rate - 1), 2)
    return "\n".join(
        [
            "# Does fusion still help with batched indexing?",
            "",
            "Eight H100s, 768 tokens, seed 42, standard optimizer, compiled loss and "
            "depth-eight background delivery throughout. Each timed window includes "
            "810,930 valid tokens. The new pair changes only the additions.",
            "",
            f"On batched indexing, fusion took **{original.seconds:.4f} → "
            f"{fused.seconds:.4f} s/update** ({change}% "
            f"throughput) and improved {blocks}/12 blocks. The {signed(new_ms, 1)} ms "
            f"saving comprises an estimated {signed(idle_saved, 1)} ms of idle time "
            f"and {signed(new_ms - idle_saved, 1)} ms of GPU-active time.",
            "",
            f"Fusion saved {old_ms:.1f} ms with original indexing. The difference "
            f"in savings is **{signed(full, 1)} ms/update**. Omitting the same two "
            f"adjacent 15-update blocks on all four jobs gives {signed(low, 1)} to "
            f"{signed(high, 1)} ms. Each job reselects the slowest cumulative rank. "
            "Negative values indicate smaller savings with batched indexing. Both "
            "fusion comparisons ran the original first.",
            "",
            *_overlap(trial, receipts[ADDS][2]),
            "",
            "## Matched comparisons",
            "",
            "The two indexing pairs reverse the launch order. Full job includes the "
            "[whole allocation](scorecard-allocations.json). Min omits two adjacent "
            "blocks. Activity and joint threshold changes are percentage points.",
            "",
            "| GPUs | Seed | Control → trial | Saved ms | Timed gain | Full job | "
            "p95 saved ms | Faster blocks | Min ms | Δ active | Δ W | Δ joint |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *(compare._matched(s, receipts[s], allocations) for s in specs),
            "",
            "## Board counters and checkpoints",
            "",
            "| Job | s/update | Valid tokens/s | Active | W/GPU | Joint | Idle ms | "
            "Active ms | Clips | Selection ↑ | RMSD ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *(_job(s, receipts[s], i) for s in specs for i in range(2)),
            "",
            "Joint counts readings at 100% activity and ≥630 W on the same GPU. "
            "Activity includes collective waits. Estimated idle time multiplies wall "
            "time by the inactive fraction. Clips count preclip norms above 10 across "
            "1,600 draws. Scores cover only four targets over five evaluation seeds.",
            "",
            "## Historical sensitivity",
            "",
            "Relative to the three earlier controls (9518, 9725, 9874), the combined "
            f"trial changed throughput by {signed(min(gains), 2)} to "
            f"{signed(max(gains), 2)}%. The time differences for the new indexed "
            f"control versus 9726 and 9873 were {signed(differences[0], 1)} and "
            f"{signed(differences[1], 1)} ms/update respectively. "
            "Job placement and order can differ across pairs. These historical "
            "differences cannot establish a matched gain for the whole combination.",
            "",
            *_controls(receipts),
        ]
    )


if __name__ == "__main__":
    print(report())
