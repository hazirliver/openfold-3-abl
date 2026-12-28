"""Print the matched 768-token indexing comparisons beside the receipts.

Run python3 -BS -m scripts.openbind.profiling.index16_transfer from the repo root.
Every pair requires verified timing, rank blocks and checkpoint panels.
"""

from statistics import fmean

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import paired_blocks, stack16_seed_blocks, stack_repeats
from scripts.openbind.profiling.hopper_scorecard import require, signed

TWO_HOSTS = (card.INDEX16, card.SEED_INDEX16)
INDEX = (card.INDEX_BATCH, card.REVERSE_INDEX, card.SEED_INDEX, *TWO_HOSTS)


def _load(root, spec):
    data = card.read(root / f"{spec.timing}.json")
    arms = card.timing(spec, 768, data, root=root)
    receipt = card.read(root / f"{spec.timing}-blocks.json")
    if spec == card.SEED_OPT16:
        blocks = stack16_seed_blocks.verify(
            receipt, data, audit=card.read(root / "stack16-seed43-audit.json")
        )
    else:
        blocks = paired_blocks.verify(receipt, data)
    panel = card.read(root / spec.quality)
    card.panel(spec, 768, panel)
    require(data.get("train_seed", 42) == panel["train_seed"])
    if spec in (card.SEED_INDEX16, card.SEED_OPT16):
        require(
            (data["parent_job"], data["audit_job"], data["schedule_job"])
            == (8529, 9673, 9130)
            and data["smoke_job"] == 9695
            and arms[0].tokens == 1623053
        )
    elif spec.ranks == 16:
        require(
            (data["parent_job"], data["audit_job"], data["schedule_job"])
            == (8433, 8432, 9007)
            and data["reference_job"] == 9368
            and arms[0].tokens == 1611690
        )
    return data, arms, blocks, panel["pairs"][0]


def _pooled(pairs, allocations):
    """Sum elapsed times before taking a ratio. Both orders use equal updates."""
    tokens = sum(pairs[s][1][0].tokens for s in TWO_HOSTS)
    times = [sum(pairs[s][1][i].seconds * 180 for s in TWO_HOSTS) for i in (0, 1)]
    old, new = [
        sum(allocations[s.jobs[i]]["elapsed_s"] for s in TWO_HOSTS) for i in (0, 1)
    ]
    wins = sum(pairs[s][2]["faster_blocks"] for s in TWO_HOSTS)
    a, b = times
    return (
        f"Across the two 16-GPU comparisons, each arm processed {tokens:,} valid "
        f"tokens in 360 timed updates. Mean time was {a / 360:.3f} → {b / 360:.3f} s "
        f"or {tokens / a:.1f} → {tokens / b:.1f} valid tokens/s "
        f"({signed(100 * (a / b - 1), 2)}%). Indexing won {wins}/24 blocks. "
        f"Full allocations took {old:,} → {new:,} s "
        f"({signed(100 * (old / new - 1), 2)}% throughput). "
        "Training seed and launch order changed together on two hosts."
    )


def _matched(spec, receipt, allocations):
    data, (a, b), blocks, _ = receipt
    require(all(job in allocations for job in spec.jobs))
    old, new = (allocations[j]["elapsed_s"] for j in spec.jobs)
    card.allocation_line(spec, data, allocations)
    first, last = (
        stack_repeats._counter(data[role], spec.ranks) for role in spec.roles
    )
    seed = data.get("train_seed", 42)
    return (
        f"| {spec.ranks // 8}×8 | [{seed}]({spec.quality}) | "
        f"[{spec.jobs[0]} → {spec.jobs[1]}]({spec.timing}.json) | "
        f"{signed(1000 * (a.seconds - b.seconds), 1)} | "
        f"{signed(100 * (b.rate / a.rate - 1), 2)}% | "
        f"{signed(100 * (old / new - 1), 2)}% | {signed(1000 * (a.p95 - b.p95), 1)} | "
        f"[{blocks['faster_blocks']}/12]({spec.timing}-blocks.json) | "
        f"{signed(blocks['omissions'][1]['min_saved_ms'], 1)} | "
        f"{signed(b.gpu - a.gpu, 2)} | {signed(last - first, 2)} | "
        f"{signed(100 * (b.hits / b.samples - a.hits / a.samples), 2)} |"
    )


def _arm(spec, receipt, job):
    _, arms, blocks, scores = receipt
    i = spec.jobs.index(job)
    role = spec.roles[i]
    return (
        arms[i].seconds,
        blocks["rank_seconds"][i],
        scores["rmsd"][role],
        [row[role] for row in scores["per_seed"]],
    )


def _compare(spec, receipt, job, trial):
    a, left, r0, x = _arm(spec, receipt, job)
    b, right, r1, y = trial
    result = paired_blocks.summarize([left, right], [a, b], world=spec.ranks)
    deltas = [v - u for u, v in zip(x, y, strict=True)]
    omit = [fmean(deltas[:i] + deltas[i + 1 :]) for i in range(5)]
    return (
        f"| [{job}]({spec.timing}.json) | {signed(result['saved_ms'], 1)} | "
        f"{signed(result['throughput_pct'], 2)}% | "
        f"[{result['faster_blocks']}/12]({spec.timing}-blocks.json) | "
        f"[{signed(fmean(deltas), 6)}]({spec.quality}) | {signed(r1 - r0, 6)} | "
        f"{signed(min(omit), 6)} to {signed(max(omit), 6)} |"
    )


def report(root=card.ROOT):
    allocations = card.allocations(root)
    pairs = {s: _load(root, s) for s in INDEX}
    (delivery,) = (s for s in card.GROUPS[768] if s.jobs == (9551, 9552))
    optimizer = card.optimizer16_pair(root)
    require(optimizer is not None and optimizer.jobs == (9627, 9628))
    trial, repeat = (_arm(s, pairs[s], s.jobs[1]) for s in TWO_HOSTS)
    table = [
        "| Control | Saved ms | Timed gain | Faster blocks | Δ selection ↑ | "
        "Δ RMSD ↓ | Omit one seed, Δ selection |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    return "\n".join(
        [
            "# Batched indexing at 768 tokens",
            "",
            "All five pairs use the standard optimizer and background delivery at "
            "depth eight. The indexed trial ran first in 9874 → 9873 and 9893 → 9892. "
            "Both single-node pairs with seed 42 reuse the same draws. "
            "The two-node schedule uses a different parent and global batch.",
            "",
            _pooled(pairs, allocations),
            "",
            "| Nodes × GPUs | Train seed | Control → indexed | Saved ms | Timed gain | "
            "[Allocation gain](scorecard-allocations.json) | p95 saved ms | "
            "Faster blocks | "
            "Min ms | Δ active pp | Δ W/GPU | Δ joint pp |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *(_matched(s, r, allocations) for s, r in pairs.items()),
            "",
            "Timed gain uses valid tokens/s on updates 221–400. Allocation gain "
            "includes all 200 updates, startup and checks. Savings are per update. "
            "Min is the smallest saving after dropping two adjacent 15-update blocks. "
            "Power comes from energy counters. Joint is the fraction of readings at "
            "100% GPU activity and ≥630 W on the same board. Both activity changes "
            "are in percentage points. Positive savings mean faster updates.",
            "",
            "## Sensitivity to the two-node control on seed 42",
            "",
            "Only 9888 is matched to [9889](group-index-batch-768-2x8-pair.json). "
            "The earlier delivery runs use the same training seed and draw schedule. "
            "Placement and run conditions may differ. Blocks pair the control's "
            "rank totals with those of "
            "[9889](group-index-batch-768-2x8-pair-blocks.json). "
            "All rows reuse [one indexed checkpoint]"
            "(group-index-batch-768-2x8-quality.json). The range omits one of five "
            "paired evaluation seeds at a time. Scores show indexed minus control.",
            "",
            *table,
            _compare(delivery, _load(root, delivery), 9552, trial),
            _compare(optimizer, _load(root, optimizer), 9627, trial),
            _compare(card.INDEX16, pairs[card.INDEX16], 9888, trial),
            "",
            "## Sensitivity to the two-node control on seed 43",
            "",
            "The trial [9892](group-index-batch-768-2x8-seed43-pair.json) "
            "is matched to 9893. Job 9702 is an earlier standard-optimizer run "
            "from the same parent. Both rows use the same trial "
            "[blocks](group-index-batch-768-2x8-seed43-pair-blocks.json) and "
            "[checkpoint](group-index-batch-768-2x8-seed43-quality.json).",
            "",
            *table,
            _compare(card.SEED_OPT16, _load(root, card.SEED_OPT16), 9702, repeat),
            _compare(card.SEED_INDEX16, pairs[card.SEED_INDEX16], 9893, repeat),
        ]
    )


if __name__ == "__main__":
    print(report())
