"""Estimate the startup budget for adding both kernels to the fast 768 stack."""

from dataclasses import dataclass
from math import isclose

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import paired_blocks
from scripts.openbind.profiling import tpf_concurrent_report as shadow
from scripts.openbind.profiling import tpf_overlap_clock as clock
from scripts.openbind.profiling.hopper_checks import require

FAST = {42: card.INDEX_OPTIMIZER, 43: card.SEED_INDEX_OPTIMIZER}
CASES = {42: card.DUAL, 43: card.SEED_DUAL}
CAMPAIGN = "repeat-dC9JWLpN"
REVERSE = "repeat-lTx0wnfM"
COUNT = 180


@dataclass(frozen=True)
class Budget:
    elapsed: int
    saved_ms: float
    low_ms: float

    def allowance(self, stress=False):
        """Max added seconds for control/trial >= 1.01 over the allocation."""
        delta = int(stress)
        saving = (self.low_ms if stress else self.saved_ms) * COUNT / 1000
        return (self.elapsed - delta) / 1.01 - (self.elapsed + delta) + saving

    def required_ms(self, charge):
        return (self.elapsed / 101 + charge) * 1000 / COUNT


def read_pair(spec, seed, root):
    data = card.read(root / f"{spec.timing}.json")
    card.timing(spec, 768, data, root=root)
    ledger = card.allocations(root)
    require(
        card.allocation_line(spec, data, ledger.copy())
        and data.get("train_seed", 42) == seed
        and data["timed_updates"] == COUNT
    )
    blocks = paired_blocks.verify(card.read(root / f"{spec.timing}-blocks.json"), data)
    a, b = (data[key] for key in spec.roles)
    require(
        a["timed_valid_tokens"] == b["timed_valid_tokens"]
        and isclose(
            blocks["saved_ms"] * COUNT / 1000,
            a["timed_seconds"] - b["timed_seconds"],
            abs_tol=1e-6,
        )
        and blocks["omissions"][1]["omitted_updates"] == 30
    )
    return a["timed_valid_tokens"], ledger[spec.jobs[1]]["elapsed_s"], blocks


def budget(spec, seed, root):
    tokens, elapsed, _ = read_pair(FAST[seed], seed, root)
    n, _, blocks = read_pair(spec, seed, root)
    require(tokens == n)
    return Budget(elapsed, blocks["saved_ms"], blocks["omissions"][1]["min_saved_ms"])


def _row(seed, spec, b, costs):
    return (
        f"| {seed} | [{spec.jobs[0]} → {spec.jobs[1]}]({spec.timing}.json) "
        f"| [{FAST[seed].jobs[1]}]({FAST[seed].timing}.json) · {b.elapsed} "
        f"| {b.saved_ms:.2f} | {b.low_ms:.2f} "
        f"| {b.allowance():.2f} | {b.allowance(True):.2f} "
        + "".join(f"| {b.allowance() - c:+.2f} " for c in costs)
        + "|"
    )


def outside_change(rows, b):
    """Net time change, excluding just the 180 timed updates."""
    a, t = rows
    saved = a["timed_s"] - t["timed_s"]
    require(isclose(saved, COUNT * b.saved_ms / 1000, abs_tol=1e-6))
    return t["allocation_s"] - a["allocation_s"] + saved


def projected_gain(b, charge, fraction):
    """Transfer a fraction of the steady saving, charging all other time once."""
    require(0 <= fraction <= 1)
    projected = b.elapsed + charge - fraction * COUNT * b.saved_ms / 1000
    require(projected > 0)
    return 100 * (b.elapsed / projected - 1)


def concurrent_rows(root):
    from scripts.openbind.profiling import tpf_overlap_seed_clock as other

    for seed, spec, validate, campaign in (
        (42, card.OVERLAP, clock.validate, CAMPAIGN),
        (43, card.SEED_OVERLAP, other.validate, REVERSE),
    ):
        b = budget(spec, seed, root)
        data = card.read(root / f"{spec.panel}-clock.json")
        rows = validate(data, campaign, list(spec.jobs), root=root)
        charge = outside_change(rows, b)
        minimum = b.required_ms(charge)
        yield (
            f"| [{seed}]({spec.panel}-clock.md) | {FAST[seed].jobs[1]} "
            f"| {b.saved_ms:.1f} | {charge:+.2f} | {minimum:.1f} "
            f"| {projected_gain(b, charge, 0.5):+.2f}% "
            f"| {projected_gain(b, charge, 1):+.2f}% "
            f"| {b.allowance(True) - charge:+.2f} |"
        )


def report(root=card.ROOT):
    records = [
        card.read(root / f"tpf-concurrent-768-{m}.json")
        for m in shadow.prefix.gate.MODES
    ]
    require([r["job"] for r in records] == [10037, 10038])
    release, install = shadow.charges(
        *(
            shadow.checked(r, m)
            for r, m in zip(records, shadow.prefix.gate.MODES, strict=True)
        )
    )
    costs = (max(0, release), max(0, install))
    cases = [(seed, spec, budget(spec, seed, root)) for seed, spec in CASES.items()]
    lines = [
        "# Can both Hopper kernels pay for startup on the faster 768-token runs?",
        "",
        "These projections use the [indexed, fused, batched optimizer runs]"
        "(index-optimizer-seeds-768.md) as the starting point. The kernel "
        "comparisons used the standard optimizer. No run here combines the two.",
        "",
        "Assume the same milliseconds saved per timed update for 180 updates. "
        "Give the first 20 updates no credit. To gain 1% over the full job, "
        "the trial must finish within the baseline duration divided by 1.01. "
        "Budget is the extra time affordable outside the timed updates.",
        "",
        "For the stress test, use the lowest saving after omitting any two "
        "adjacent 15-update blocks, then move the baseline down one second "
        "and the projected trial up one. This tests sensitivity to timing "
        "and clock resolution. It provides no statistical confidence bound.",
        "",
        "| Seed | Kernel pair | Fast job · s | Saved ms | Low ms | Budget s "
        "| Stressed s | Release margin s | Install margin s |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *[_row(seed, spec, b, costs) for seed, spec, b in cases],
        "",
        f"The margins subtract the [five-update estimates](tpf-concurrent-768.md) "
        f"of {release:.3f} s through release or {install:.3f} s through installation "
        "from the ordinary budget. These are alternative estimates of startup.",
        "",
        f"At {release:.3f} s, seeds 42 and 43 need "
        f"{cases[0][2].required_ms(costs[0]):.2f} and "
        f"{cases[1][2].required_ms(costs[0]):.2f} ms saved per timed update. "
        "The smaller stressed allowance is "
        f"**{min(b.allowance(True) for _, _, b in cases):.2f} s**.",
    ]
    path = root / f"{card.OVERLAP.panel}-clock.json"
    if path.exists() or path.is_symlink():
        spec = card.OVERLAP
        b = budget(spec, 42, root)
        rows = clock.validate(card.read(path), CAMPAIGN, list(spec.jobs), root=root)
        outside = outside_change(rows, b)
        lines += [
            "",
            "## Concurrent compilation on the standard optimizer",
            "",
            f"[{spec.jobs[0]} → {spec.jobs[1]}]({spec.panel}-clock.md) saved "
            f"{b.saved_ms:.2f} ms per timed update. Time outside updates 221–400 "
            f"changed by {outside:+.2f} s, including warmup and postchecks. "
            "This is a net difference between runs. Do not add the startup "
            "estimates to it.",
            "",
            f"Transferring this saving to {FAST[42].jobs[1]} allows "
            f"{b.allowance():.2f} s extra outside timing, or {b.allowance(True):.2f} s "
            f"under stress. Holding the observed outside difference fixed gives "
            f"margins of {b.allowance() - outside:+.2f} and "
            f"{b.allowance(True) - outside:+.2f} s.",
        ]
    reverse = root / f"{card.SEED_OVERLAP.panel}-clock.json"
    if reverse.exists() or reverse.is_symlink():
        lines += [
            "",
            "## What if the faster configuration saves less time?",
            "",
            "Keep the observed change in time outside the steady window, including "
            "warmup. Transfer half or all of the measured milliseconds saved to "
            "the faster job on the same training seed. Both percentages project "
            "throughput for the entire allocation. The required saving per update "
            "targets a 1% gain. The last column uses the stressed allowance above "
            "with the observed change outside the steady window deducted once.",
            "",
            "| Seed | Fast job | Saved ms | Outside s | Required ms | Half | All "
            "| Stressed margin s |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *concurrent_rows(root),
            "",
            "A faster optimizer can expose different input, communication or kernel "
            "costs. These projections require a direct comparison on the combined "
            "configuration.",
        ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
