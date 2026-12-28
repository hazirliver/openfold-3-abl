"""Print the two-seed optimizer comparison from the verified local archive.

Both training pairs, matched blocks, bound power and clipping exports, and
all four Slurm receipts are required. Checkpoint panels can arrive later.
"""

from dataclasses import dataclass
from statistics import fmean
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_adds_quality, paired_blocks
from scripts.openbind.profiling import index_optimizer_clip as clip42
from scripts.openbind.profiling import index_optimizer_interaction as interaction
from scripts.openbind.profiling import index_optimizer_power as power42
from scripts.openbind.profiling import index_optimizer_quality as panel42
from scripts.openbind.profiling import index_optimizer_seed_clip as clip43
from scripts.openbind.profiling import index_optimizer_seed_power as power43
from scripts.openbind.profiling import index_optimizer_seed_quality as panel43
from scripts.openbind.profiling import tpf_dual_power as boards
from scripts.openbind.profiling.hopper_scorecard import require, signed
from scripts.openbind.profiling.stack_seed_report import sensitivity

ROLES = ("compiled", "batched")
# Independent evaluator and canonical panel digest after two verified reads.
PANELS = {
    panel43.JOBS: (
        10055,
        "4e51cccfe29ecf6ce4d986816df1c8a03a3b08fc1aa1d06d1f244b36b9f9f582",
    ),
    card.INDEX_ADDS.jobs: (
        10006,
        "3068e18b63dec545c686e409eaae9d44a84af946c13631ce0de002d46d7bd2d7",
    ),
    panel42.JOBS: (
        10036,
        "7189f62084e563002c02039c6dd28a808c616a940ef037a483a5b2fc63ba7ebf",
    ),
}


@dataclass
class Trial:
    seed: int
    spec: card.Pair
    arms: tuple
    blocks: dict
    updates: tuple
    elapsed: tuple
    power: dict
    clips: dict
    panel: dict | None


def _panel(spec, pair, reader):
    path = card.ROOT / spec.quality
    require(not path.is_symlink())
    if not path.exists():
        return None
    data = card.read(path)
    require(spec.jobs in PANELS)
    job, digest = PANELS[spec.jobs]
    reader.validate(data, pair, job)
    require(boards.digest(data) == digest)
    return data


def _load(seed, power, clip, panel, allocations):
    spec = power.SPEC
    require(spec.roles == ROLES and spec.ranks == 8 and spec.jobs == panel.JOBS)
    pair = card.read(card.ROOT / f"{spec.timing}.json")
    arms = card.timing(spec, 768, pair, root=card.ROOT)
    require(
        pair.get("train_seed", 42) == seed
        and pair.get("trial_first", False) is (seed == 43)
        and card.allocation_line(spec, pair, allocations.copy())
    )
    blocks = paired_blocks.verify(
        card.read(card.ROOT / f"{spec.timing}-blocks.json"), pair
    )
    matrix = card.read(card.ROOT / f"{power.STEM}-power.json")
    masks = card.read(card.ROOT / f"{power.STEM}-clip.json")
    power.check(matrix)
    clip.check(masks)
    return Trial(
        seed,
        spec,
        arms,
        blocks,
        tuple(pair[k]["all_updates_seconds"] for k in ROLES),
        tuple(allocations[j]["elapsed_s"] for j in spec.jobs),
        matrix,
        masks,
        _panel(spec, pair, panel),
    )


def _gain(a, b):
    return signed(100 * (a / b - 1), 2) + "%"


def _timing(t):
    a, b = t.arms
    blocks = t.blocks
    low = blocks["omissions"][1]
    passed = interaction.qualifies(
        blocks["saved_ms"], blocks["faster_blocks"], *t.elapsed
    )
    return (
        f"| {t.seed} | [{t.spec.jobs[0]} → {t.spec.jobs[1]}]({t.spec.timing}.json) "
        f"| {a.seconds:.4f} → {b.seconds:.4f} | {a.rate:.1f} → {b.rate:.1f} "
        f"| {signed(blocks['saved_ms'], 1)} | {_gain(a.seconds, b.seconds)} "
        f"| [{blocks['faster_blocks']}/12]({t.spec.timing}-blocks.json) "
        f"| {signed(low['min_saved_ms'], 1)} to {signed(low['max_saved_ms'], 1)} "
        f"| {'Met' if passed else 'Missed'} |"
    )


def _duration(t):
    x, y = t.updates
    a, b = t.elapsed
    return (
        f"| {t.seed} | {x:.1f} → {y:.1f} | {_gain(x, y)} | "
        f"{a} → {b} | {_gain(a, b)} | {signed(a - b, 0)} |"
    )


def _pooled(trials):
    tokens = sum(t.arms[0].tokens for t in trials)
    timed = [180 * sum(t.arms[i].seconds for t in trials) for i in range(2)]
    updates = [sum(t.updates[i] for t in trials) for i in range(2)]
    elapsed = [sum(t.elapsed[i] for t in trials) for i in range(2)]
    return (
        f"Across both seeds each arm processed {tokens:,} timed valid tokens. "
        f"Pooling elapsed seconds gives **{tokens / timed[0]:.1f} → "
        f"{tokens / timed[1]:.1f} valid tokens/s ({_gain(*timed)})** during timing, "
        f"{_gain(*updates)} throughput over all 400 updates and "
        f"{_gain(*elapsed)} over both complete allocations per arm."
    )


def _scatter(t):
    spec = card.INDEX_ADDS
    pair, (_, prior), _ = interaction._load(card.ROOT, spec)
    require(spec.jobs[1] == 9981 and prior.tokens == t.arms[0].tokens)
    before = _panel(spec, pair, index_adds_quality)
    text = (
        f"Seed 42 has two runs of the same control configuration. "
        f"Relative to [9981]({spec.timing}.json), 10012 changed throughput by "
        f"{_gain(prior.seconds, t.arms[0].seconds)} "
        f"({signed(1000 * (prior.seconds - t.arms[0].seconds), 1)} ms saved/update). "
        f"Against 9981, batched job 10013 changed throughput by "
        f"{_gain(prior.seconds, t.arms[1].seconds)}."
    )
    if before and t.panel:
        old = before["pairs"][0]["selection"]["fused"]
        new = t.panel["pairs"][0]["selection"]["compiled"]
        text += (
            f" The two controls differed by "
            f"[{signed(new - old, 6)} in selection]({spec.quality})."
        )
    return text + " Placement and run order could affect these comparisons."


def _hardware(trials):
    a, b = (
        boards.power._totals(
            [cell for t in trials for rank in t.power[role] for cell in rank]
        )
        for role in ROLES
    )
    seed = "Both"
    if len(trials) == 1:
        t = trials[0]
        seed = f"[{t.seed}]({t.spec.panel}-power.json)"
    return (
        f"| {seed} | {a['gpu']:.2f} → {b['gpu']:.2f} "
        f"| {signed(b['gpu'] - a['gpu'], 2)} "
        f"| {a['counter_w']:.1f} → {b['counter_w']:.1f} "
        f"| {signed(b['counter_w'] - a['counter_w'], 1)} "
        f"| {100 * a['counter_w'] / 700:.1f} → {100 * b['counter_w'] / 700:.1f} "
        f"| {100 * a['full_gpu'] / a['samples']:.1f} → "
        f"{100 * b['full_gpu'] / b['samples']:.1f} "
        f"| {a['full_near_pct']:.2f} → {b['full_near_pct']:.2f} |"
    )


def _clipping(trials):
    a, b = [sum(t.arms[i].clips for t in trials) for i in range(2)]
    both = sum(t.clips["both_clipped"] for t in trials)
    different = sum(t.clips["clip_disagreements"] for t in trials)
    require(a + b == 2 * both + different)
    detail = ", ".join(
        f"[seed {t.seed}]({t.spec.panel}-clip.json) {t.arms[0].clips} → "
        f"{t.arms[1].clips} ({t.clips['clip_disagreements']} disagreements)"
        for t in trials
    )
    return (
        f"Over all 3,200 matched rank draws per arm, norms exceeded 10 on "
        f"{a} → {b} draws. The arms clipped {both} in common and disagreed "
        f"on {different}. By training seed, {detail}. Scalar norms cannot "
        "establish gradient equivalence."
    )


def _scores(t):
    if t.panel is None:
        return f"| {t.seed} | Pending | — | — | — | — |"
    row = t.panel["pairs"][0]
    deltas = [s["delta"] for s in row["per_seed"]]
    low, high = sensitivity(deltas)
    return (
        f"| {t.seed} | [{t.panel['quality_job']}]({t.spec.quality}) "
        f"| {signed(row['selection']['delta'], 6)} "
        f"| {sum(v > 0 for v in deltas)}/5 | {signed(low, 6)} to {signed(high, 6)} "
        f"| {signed(row['rmsd']['delta'], 6)} |"
    )


def _paired_sensitivity(trials):
    """Remove the same evaluation seed on both training seeds."""
    if any(t.panel is None for t in trials):
        return []
    deltas = []
    for t in trials:
        rows = t.panel["pairs"][0]["per_seed"]
        require([row["seed"] for row in rows] == list(range(5)))
        deltas.append([row["delta"] for row in rows])
    means = [fmean(pair) for pair in zip(*deltas, strict=True)]
    low, high = sensitivity(means)
    return [
        "",
        f"Giving both training seeds equal weight, the mean selection change "
        f"was **{signed(fmean(means), 6)}**. Omitting the same evaluation seed "
        f"from both pairs in turn gives {signed(low, 6)} to {signed(high, 6)}. "
        "This range measures sensitivity to the five evaluation seeds. "
        "It cannot establish equivalent training quality.",
    ]


def report(root=None):
    # Both pinned readers re-open timing and block receipts under card.ROOT.
    with patch.object(card, "ROOT", root or card.ROOT):
        allocations = card.allocations(card.ROOT)
        trials = [
            _load(42, power42, clip42, panel42, allocations),
            _load(43, power43, clip43, panel43, allocations),
        ]
        scatter = _scatter(trials[0])
    return "\n".join(
        [
            "# Optimizer batching on eight H100s at 768 tokens",
            "",
            _pooled(trials),
            "",
            "All arrows compare compiled → batched. The compiled arm ran first "
            "on seed 42. The batched arm ran first on seed 43. Both used batched "
            "indexing, fused additions and depth-eight background delivery. Training "
            "seed and order changed together, so their effects cannot be separated.",
            "",
            "| Seed | Jobs | s/update | Valid tokens/s | Saved ms/update | Timed gain "
            "| Faster blocks | Omit 30, saved ms | Timing criteria |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
            *map(_timing, trials),
            "",
            "Timing uses the slowest cumulative rank over updates 221–400. Each "
            "omission drops two adjacent 15-update blocks and reselects that rank. "
            "The original timing criteria require ≥100 ms/update saved, ≥10 faster "
            "blocks and ≥1% higher throughput over the full allocation.",
            "",
            f"| Seed | All 200 updates, s | Gain | [Slurm s]({card.ALLOCATIONS}) "
            "| Full gain | Full seconds saved |",
            "|---|---:|---:|---:|---:|---:|",
            *map(_duration, trials),
            "",
            scatter,
            "",
            "## GPU activity and power",
            "",
            "| Seed | Active % | Δ points | W/GPU | Δ W/GPU | % of 700 W "
            "| 100% active, % | 100% active and ≥630 W, % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            *(_hardware([t]) for t in trials),
            _hardware(trials),
            "",
            "GPU activity includes collective waits. Each GPU contributes in "
            "proportion to its timed duration. Watts equal total counter energy "
            "divided by total GPU seconds. The last two columns show shares of "
            "samples taken roughly every two seconds.",
            "",
            "## Clipping and step 400 checkpoints",
            "",
            _clipping(trials),
            "",
            "| Train seed | Evaluation | Δ selection ↑ | Positive seeds | "
            "Omit one evaluation seed, Δ selection | Δ RMSD ↓ |",
            "|---|---|---:|---:|---:|---:|",
            *map(_scores, trials),
            "",
            "Deltas subtract the matched control. Four targets and five evaluation "
            "seeds per checkpoint provide a limited screen for regressions. "
            "Omission ranges describe sensitivity to evaluation seed.",
            *_paired_sensitivity(trials),
        ]
    )


if __name__ == "__main__":
    print(report())
