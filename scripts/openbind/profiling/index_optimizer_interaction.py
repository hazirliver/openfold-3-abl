"""Compare matched optimizer savings before and after indexing and fusion.

Print Markdown next to the timing, block and Slurm receipts. The timing
decision is independent of the subsequent checkpoint panel.
"""

import argparse

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_transfer, paired_blocks, stack_repeats
from scripts.openbind.profiling.hopper_scorecard import require, signed
from scripts.openbind.profiling.index_adds_interaction import interaction

OLD = next(s for s in card.GROUPS[768] if s.jobs == (9490, 9491))
NEW = card.INDEX_OPTIMIZER


def qualifies(saved_ms, wins, control_s, trial_s):
    """Use elapsed seconds directly to test the exact 1% throughput threshold."""
    return saved_ms >= 100 and wins >= 10 and 100 * control_s >= 101 * trial_s


def _load(root, spec):
    row = card.read(root / f"{spec.timing}.json")
    arms = card.timing(spec, 768, row, root=root)
    blocks = paired_blocks.verify(card.read(root / f"{spec.timing}-blocks.json"), row)
    require(
        spec.ranks == 8
        and spec.parent == 0
        and row["reference_job"] == 9310
        and row.get("train_seed", 42) == 42
        and row["depth"] == 8
        and all(a.tokens == 810930 for a in arms)
        and all(type(j) is int for j in blocks["jobs"])
        and type(blocks["faster_blocks"]) is int
    )
    return row, arms, blocks


def _matched(spec, receipt, elapsed):
    _, (a, b), blocks = receipt
    old, new = elapsed
    low = blocks["omissions"][1]
    return (
        f"| [{spec.jobs[0]} → {spec.jobs[1]}]({spec.timing}.json) | "
        f"{signed(blocks['saved_ms'], 1)} | {signed(blocks['throughput_pct'], 2)}% | "
        f"{signed(1000 * (a.p95 - b.p95), 1)} | "
        f"[{blocks['faster_blocks']}/12]({spec.timing}-blocks.json) | "
        f"{signed(low['min_saved_ms'], 1)} to {signed(low['max_saved_ms'], 1)} | "
        f"{old} → {new} | {signed(100 * (old / new - 1), 2)}% |"
    )


def _job(spec, receipt, i):
    row, arms, _ = receipt
    data, a = row[spec.roles[i]], arms[i]
    watts = stack_repeats._counter(data, spec.ranks)
    require(type(data["first_clip_calls"]) is int and data["first_clip_calls"] == i)
    return (
        f"| {spec.jobs[i]} | {spec.roles[i]} | {a.seconds:.5f} | {a.rate:.2f} | "
        f"{a.gpu:.2f}% | {watts:.1f} | {100 * a.hits / a.samples:.2f}% | "
        f"{data['all_updates_seconds']:.1f} | {a.clips} |"
    )


def _historical(spec, ref, trial, i):
    _, (_, first), a = ref
    _, arms, b = trial
    change = paired_blocks.summarize(
        [a["rank_seconds"][1], b["rank_seconds"][i]], [first.seconds, arms[i].seconds]
    )
    other = change["omissions"][1]
    return (
        f"| [{spec.jobs[1]}]({spec.timing}.json) → {NEW.jobs[i]} | "
        f"{signed(change['saved_ms'], 2)} | {signed(change['throughput_pct'], 2)}% | "
        f"{signed(other['min_saved_ms'], 2)} to {signed(other['max_saved_ms'], 2)} |"
    )


def _quality(root, receipts):
    """Compare to both runs of the standard indexed and fused configuration."""
    scores = {}
    for spec, receipt in receipts.items():
        data = card.read(root / spec.quality)
        card.panel(spec, 768, data)
        require(data["train_seed"] == 42 and len(data["pairs"]) == 1)
        scores[spec] = (*receipt, data["pairs"][0])
    trial = index16_transfer._arm(NEW, scores[NEW], NEW.jobs[1])
    original = index16_transfer._arm(NEW, scores[NEW], NEW.jobs[0])
    prior = card.INDEX_ADDS
    deltas = [s["delta"] for s in scores[NEW][3]["per_seed"]]
    header = [
        "| Reference | Saved ms | Timed gain | Faster blocks | Δ selection ↑ | "
        "Δ RMSD ↓ | Omit one evaluation seed, Δ selection |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    return [
        "",
        "## Step 400 checkpoint screen",
        "",
        "The first table compares 10013 against the listed reference. Only 10012 is "
        "the matched control. Job 9981 used the same configuration as 10012. "
        "All three jobs used training seed 42. The four targets and five "
        "evaluation seeds give a small screen for regressions.",
        "",
        *header,
        index16_transfer._compare(NEW, scores[NEW], NEW.jobs[0], trial),
        index16_transfer._compare(prior, scores[prior], prior.jobs[1], trial),
        "",
        f"Selection improved on {sum(v > 0 for v in deltas)}/5 evaluation seeds "
        f"against 10012. [Deltas for seeds 0–4]({NEW.quality}) were "
        + ", ".join(signed(v, 6) for v in deltas)
        + ".",
        "",
        "### Variation between controls",
        "",
        "The following row compares 10012 to 9981 with the same column definitions.",
        "",
        *header,
        index16_transfer._compare(prior, scores[prior], prior.jobs[1], original),
    ]


def report(root=card.ROOT, *, quality=False):
    record = card.softmax_pair(root)
    require(
        record is not None
        and record.jobs == (9625, 9626)
        and record.loop
        and card.INDEX_ADDS.jobs == (9980, 9981)
        and OLD.roles == NEW.roles == ("compiled", "batched")
    )
    matched = {s: _load(root, s) for s in (OLD, NEW)}
    allocations = card.allocations(root)
    elapsed = {}
    for spec, (data, _, _) in matched.items():
        require(all(j in allocations for j in spec.jobs))
        elapsed[spec] = tuple(allocations[j]["elapsed_s"] for j in spec.jobs)
        card.allocation_line(spec, data, allocations)
    old, new = matched[OLD][2], matched[NEW][2]
    delta, low, high = interaction(old["rank_seconds"], new["rank_seconds"])
    card.close(new["saved_ms"] - old["saved_ms"], delta)
    passed = qualifies(new["saved_ms"], new["faster_blocks"], *elapsed[NEW])
    indexed = _load(root, card.INDEX_ADDS)
    best = _load(root, record)
    return "\n".join(
        [
            "# Does optimizer batching still help after indexing and fusion?",
            "",
            f"**Timing criteria for a repeat {'met' if passed else 'missed'}.** "
            "Require ≥100 ms/update saved, ≥10 of 12 faster blocks and ≥1% higher "
            "throughput for the full allocation. Review numerical differences and "
            "checkpoint scores separately.",
            "",
            "Both pairs ran the standard optimizer first on eight H100s at 768 "
            "tokens, seed 42, depth eight. Each window covers 810,930 valid tokens "
            "on updates 221–400. Only the second pair uses batched indexing and "
            "fused additions.",
            "",
            "| Control → batched | Saved ms/update | Timed gain | p95 saved ms | "
            "Faster blocks | Omit 30, saved ms | [Slurm s](scorecard-allocations.json) "
            "| Full gain |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            *(_matched(s, r, elapsed[s]) for s, r in matched.items()),
            "",
            f"The change in savings was **{signed(delta, 1)} ms/update** "
            f"({signed(low, 1)} to {signed(high, 1)} ms omitting the same 30 updates "
            "from all four jobs). Positive means more saved after indexing and "
            "fusion. Each omission drops two adjacent 15-update blocks and reselects "
            "each job's slowest cumulative rank. This range measures sensitivity. "
            "The shared launch order and single seed limit attribution.",
            "",
            "| Job | Arm | s/update | Valid tokens/s | Active | W/GPU | Joint | "
            "200 updates, s | Clips |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *(_job(s, r, i) for s, r in matched.items() for i in range(2)),
            "",
            "p95 uses the slowest rank per update. Activity includes collectives. "
            "Watts use board energy counters. Joint counts samples with 100% "
            "activity and ≥630 W on the same GPU. Clips count norms above 10 in "
            "1,600 draws. Full gain includes setup, all 200 updates and checks.",
            "",
            "## Historical comparisons",
            "",
            "9981 used the same configuration as the new control. The earlier "
            "record, 9626, used batched optimizer work and a different softmax "
            "path. Positive savings favor the new run. Placement, order and other "
            "conditions can differ across jobs. Only the within-pair comparisons "
            "isolate the optimizer change.",
            "",
            "| Reference → new | Saved ms/update | Timed gain | Omit 30, saved ms |",
            "|---|---:|---:|---:|",
            *(_historical(card.INDEX_ADDS, indexed, matched[NEW], i) for i in (0, 1)),
            _historical(record, best, matched[NEW], 1),
            *(
                _quality(root, {NEW: matched[NEW], card.INDEX_ADDS: indexed})
                if quality
                else []
            ),
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", action="store_true")
    print(report(quality=parser.parse_args().quality))
