"""Compare paired 768-token trials by seed and optimizer."""

from statistics import fmean

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import paired_blocks, stack_repeats


def sensitivity(deltas):
    """Range of the five leave-one-evaluator-out means on one checkpoint pair."""
    card.require(len(deltas) == 5)
    means = [fmean(deltas[:i] + deltas[i + 1 :]) for i in range(5)]
    return min(means), max(means)


def _plain(root):
    spec = card.PLAIN_ADDS
    timing = root / f"{spec.timing}.json"
    blocks = root / f"{spec.timing}-blocks.json"
    panel = root / spec.quality
    card.require(not any(p.is_symlink() for p in (timing, blocks, panel)))
    if not timing.exists():
        card.require(not blocks.exists() and not panel.exists())
        return None
    if not blocks.exists():
        card.timing(spec, 768, card.read(timing), root=root)
        if panel.exists():
            card.panel(spec, 768, card.read(panel))
        return None
    return spec


def _allocation(spec, pair, allocations):
    elapsed = [allocations[j]["elapsed_s"] for j in spec.jobs if j in allocations]
    if not card.allocation_line(spec, pair, allocations.copy()):
        return None
    a, b = elapsed
    return 100 * (a / b - 1)


def _difference(standard, batched):
    """Contrast savings on the same retained updates within one training seed."""
    gaps = []
    for start in range(paired_blocks.BLOCKS - 1):
        keep = [i for i in range(paired_blocks.BLOCKS) if i not in (start, start + 1)]
        a, b = paired_blocks.costs(standard["rank_seconds"], keep)
        x, y = paired_blocks.costs(batched["rank_seconds"], keep)
        gaps.append(1000 * ((x - y) - (a - b)))
    return batched["saved_ms"] - standard["saved_ms"], min(gaps), max(gaps)


def _transfer(results, gains):
    if len(results) != 4:
        return "The comparison across both optimizers and both seeds is pending."
    wins = sum(row["saved_ms"] > 0 for row in results.values())
    lines = [
        "Timed throughput increased with both optimizers on both training seeds."
        if wins == 4
        else f"Timed throughput increased in {wins}/4 comparisons."
    ]
    if None not in gains:
        lines.append(
            f"Throughput over the full job increased in {sum(g > 0 for g in gains)}/4."
        )
    lines.append("The difference in savings (batched minus standard) was")
    gaps = []
    for seed in (42, 43):
        delta, low, high = _difference(
            results[seed, "Standard"], results[seed, "Batched"]
        )
        gaps.append(
            f"{delta:+.1f} ms/update on seed {seed} ({low:+.1f} to {high:+.1f})"
        )
    lines.append(" and ".join(gaps) + ".")
    lines.append(
        "Each range drops the same 30 updates from all four runs for that seed."
    )
    return " ".join(lines)


def _pooled(results, tokens, allocations):
    """Sum matched work and seconds, keeping optimizer settings separate."""
    if len(results) != 4 or any(
        j not in allocations for row in results.values() for j in row["jobs"]
    ):
        return []
    total = sum(tokens.values())
    lines = [
        f"Each optimizer comparison covers {total:,} valid tokens per arm across "
        "the two timed windows. Rates divide total work by summed time. All four "
        "comparisons ran the original first.",
        "",
        "| Optimizer | Valid tokens/s | Timed gain | Allocation seconds | "
        "Full job gain | Faster blocks |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for opt in ("Standard", "Batched"):
        rows = [results[seed, opt] for seed in (42, 43)]
        a, b = (
            sum(row[key] * paired_blocks.COUNT for row in rows)
            for key in ("control_s", "trial_s")
        )
        x, y = (
            sum(allocations[row["jobs"][arm]]["elapsed_s"] for row in rows)
            for arm in (0, 1)
        )
        wins = sum(row["faster_blocks"] for row in rows)
        lines.append(
            f"| {opt} | {total / a:.1f} → {total / b:.1f} | "
            f"{100 * (a / b - 1):+.2f}% | {x:,} → {y:,} | "
            f"{100 * (x / y - 1):+.2f}% | {wins}/{2 * paired_blocks.BLOCKS} |"
        )
    return [*lines, ""]


def report(root=card.ROOT):
    (standard,) = (p for p in card.GROUPS[768] if p.panel == "stack-adds-768")
    batched = card.loop_adds(root)
    card.require(batched is not None and batched.jobs == (9588, 9589))
    repeat = card.seed_adds(root)
    plain = _plain(root)
    if plain and repeat:
        card.require(plain.parent == repeat.parent)
    allocations = card.allocations(root)
    results, tokens, gains = {}, {}, []
    times = [
        "# Ordered FP32 additions on eight H100s at 768 tokens",
        "",
        "Every trial changes two additions before softmax. Both arms use the "
        "same optimizer, background delivery and depth 8. Compare each trial "
        "with its own control over updates 221–400.",
        "",
        "| Train seed | Optimizer | Control → trial | s/update | Saved ms | "
        "Timed gain | Allocation gain | Faster blocks | Omit 30, ms saved | Clips |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    activity = [
        "| Jobs | Valid tokens/s | GPU active | Sampled W/GPU | Counter W/GPU | "
        "Full and ≥630 W | Estimated idle s/GPU/update |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    scores = [
        "| Jobs | Evaluation | Δ selection ↑ | Omit one evaluator seed | "
        "Positive seeds | Δ RMSD ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    trials = [
        (42, "Standard", standard),
        (42, "Batched", batched),
        (43, "Batched", repeat),
    ]
    if plain:
        trials.append((43, "Standard", plain))
    for train, opt, spec in trials:
        if spec is None:
            times.append("| 43 | Batched | Pending | — | — | — | — | — | — | — |")
            continue
        pair = card.read(root / f"{spec.timing}.json")
        a, b = card.timing(spec, 768, pair, root=root)
        card.require(tokens.setdefault(train, a.tokens) == a.tokens == b.tokens)
        blockfile = f"{spec.timing}-blocks.json"
        timing = paired_blocks.verify(card.read(root / blockfile), pair)
        results[train, opt] = timing
        gain = _allocation(spec, pair, allocations)
        gains.append(gain)
        full = "—" if gain is None else f"[{gain:+.2f}%]({card.ALLOCATIONS})"
        window = timing["omissions"][1]
        jobs = " → ".join(map(str, spec.jobs))
        times.append(
            f"| {train} | {opt} | [{jobs}]({spec.timing}.json) | "
            f"{a.seconds:.4f} → {b.seconds:.4f} | {timing['saved_ms']:.1f} | "
            f"{timing['throughput_pct']:+.2f}% | {full} | "
            f"[{timing['faster_blocks']}/12]({blockfile}) | "
            f"{window['min_saved_ms']:.1f} to {window['max_saved_ms']:.1f} | "
            f"{a.clips} → {b.clips} |"
        )
        first, last = (stack_repeats._counter(pair[k], spec.ranks) for k in spec.roles)
        activity.append(
            f"| {jobs} | {a.rate:.1f} → {b.rate:.1f} | {a.gpu:.1f}% → {b.gpu:.1f}% | "
            f"{a.watts:.1f} → {b.watts:.1f} | {first:.1f} → {last:.1f} | "
            f"{a.hits / a.samples:.1%} → {b.hits / b.samples:.1%} | "
            f"{a.seconds * (1 - a.gpu / 100):.3f} → "
            f"{b.seconds * (1 - b.gpu / 100):.3f} |"
        )
        path = root / spec.quality
        if not path.exists() and not path.is_symlink() and train == 43:
            scores.append(f"| {jobs} | Pending | — | — | — | — |")
            continue
        q = card.read(path)
        selection, rmsd = card.panel(spec, 768, q)
        deltas = [s["delta"] for s in q["pairs"][0]["per_seed"]]
        low, high = sensitivity(deltas)
        scores.append(
            f"| {jobs} | [{q['quality_job']}]({spec.quality}) | {selection:+.6f} | "
            f"{low:+.6f} to {high:+.6f} | {sum(d > 0 for d in deltas)}/5 | "
            f"{rmsd:+.6f} |"
        )
    return "\n".join(
        [
            *times,
            "",
            _transfer(results, gains),
            "",
            *_pooled(results, tokens, allocations),
            "Allocation gain uses Slurm elapsed time including startup, all 200 "
            "updates and checks. "
            "Each block covers 15 updates. The range omits two adjacent blocks "
            "at a time. One run per arm leaves placement and run order as possible "
            "contributors. Clips count preclip norms above 10 over 1,600 draws.",
            "",
            *activity,
            "",
            "Counter watts come from measured energy over timed updates. "
            "Full and ≥630 W is the fraction of sensor readings at 100% activity "
            "and at least 90% of the 700 W limit. Estimated idle time multiplies "
            "update time by the inactive fraction. Collectives can keep a GPU active.",
            "",
            *scores,
            "",
            "Each pair uses the same four targets at step 400. The five evaluator "
            "seeds rescore fixed checkpoints. Omission ranges describe sensitivity "
            "within each pair and cannot establish quality equivalence.",
        ]
    )


if __name__ == "__main__":
    print(report())
