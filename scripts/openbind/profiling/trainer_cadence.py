"""Check the fixed 13.5-update timing pattern in anonymous H100 board windows.

Run offline to print the discovery report. Add --prospective only after the
two-node ordered additions matrix has passed its own checks and been pinned.
"""

import argparse
import math
from functools import partial
from statistics import mean
from typing import NamedTuple

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import (
    index16_pair_power,
    index16_seed_power,
    index_batch_power,
    index_reverse_power,
    stack_seed_plain_power,
)
from scripts.openbind.profiling import tpf_dual_power as boards
from scripts.openbind.profiling.hopper_checks import require

PERIOD = 13.5
FIT = range(90)
HOLDOUT = range(90, 180)
SCHEDULE = {42: boards.DRAWS, 43: boards.DRAWS43}
PINS = {
    42: "ec1e800df6ff40170dadc391c48bd1bdb92d3594e33fc0b3460461b2356442df",
    43: "d9384f26519529f0135ad8dd800eb8688a859ab0da6c0a91cfb0bc3105d31133",
}


class Effect(NamedTuple):
    """Sums over marked updates. Pool before computing means or ratios."""

    marked: int
    updates: int
    seconds: float
    joules: float
    idle: float

    @property
    def ms(self):
        return 1000 * self.seconds / self.marked

    @property
    def watts(self):
        return self.joules / self.seconds if self.seconds else None


class Arm(NamedTuple):
    job: int
    role: str
    seed: int
    ranks: int
    source: str
    phase: float
    peak: Effect
    shifted: Effect


def fit(seconds, recycles):
    """Estimate only the phase using steps 221–310, relative to step 221."""
    require(len(seconds) == len(recycles) == len(FIT))
    centers = {
        r: mean(seconds[i] for i in FIT if recycles[i] == r) for r in set(recycles)
    }
    residual = [seconds[i] - centers[recycles[i]] for i in FIT]
    angles = [2 * math.pi * i / PERIOD for i in FIT]
    sine = sum(math.sin(angles[i]) * residual[i] for i in FIT)
    cosine = sum(math.cos(angles[i]) * residual[i] for i in FIT)
    require(0 < math.hypot(sine, cosine) < math.inf)
    return math.atan2(sine, cosine) * PERIOD / (2 * math.pi)


def marked(phase):
    """Holdout times within a strict two-update circular distance of the peak."""
    half = PERIOD / 2
    return [i for i in HOLDOUT if abs((i - phase + half) % PERIOD - half) < 2]


def contrast(values, recycles, phase):
    selected = marked(phase)
    require(selected)
    refs = {}
    for r in {recycles[i] for i in selected}:
        unmarked = [
            values[j] for j in HOLDOUT if j not in selected and recycles[j] == r
        ]
        require(unmarked)
        refs[r] = [mean(column) for column in zip(*unmarked, strict=True)]
    return Effect(
        len(selected),
        len(HOLDOUT),
        *(
            math.fsum(values[i][k] - refs[recycles[i]][k] for i in selected)
            for k in range(3)
        ),
    )


def analyze(matrix, recycles):
    """Reduce to one observation per update, retaining mean board joules."""
    require(
        len(matrix) in (8, 16)
        and all(len(row) == 180 for row in matrix)
        and len(recycles) == 180
        and all(type(r) is int and r in range(4) for r in recycles)
    )
    values = [
        (
            mean(x[4] for x in step),
            mean(x[5] for x in step),
            mean(x[4] * (100 - x[7]) * 0.01 for x in step),
        )
        for step in zip(*matrix, strict=True)
    ]
    phase = fit([values[i][0] for i in FIT], recycles[:90])
    return (
        phase,
        contrast(values, recycles, phase),
        contrast(values, recycles, phase + PERIOD / 2),
    )


def _read(name, check):
    path = card.ROOT / name
    require(path.resolve(strict=True) == path and path.is_file())
    data = card.read(path)
    check(data)
    return data


def _pair(data, name, roles, jobs, seed, ranks):
    draws = SCHEDULE[seed]
    require(boards.digest(draws) == PINS[seed])
    arms = []
    for role, job in zip(roles, jobs, strict=True):
        matrix = data[role]
        require(len(matrix) == ranks)
        arms.append(Arm(job, role, seed, ranks, name, *analyze(matrix, draws[20:])))
    return arms


def discovery():
    """Use the original archive checks, including the numerical matrix pins."""
    sources = (
        (card.INDEX_BATCH, 42, partial(index_batch_power.check, 42)),
        (card.REVERSE_INDEX, 42, index_reverse_power.check),
        (card.DUAL, 42, boards.validate),
        (card.SEED_INDEX, 43, partial(index_batch_power.check, 43)),
        (card.PLAIN_ADDS, 43, stack_seed_plain_power.check),
        (card.SEED_DUAL, 43, partial(boards.validate, seed43=True)),
        (card.INDEX16, 42, index16_pair_power.check),
        (card.SEED_INDEX16, 43, index16_seed_power.check),
    )
    arms = []
    for spec, seed, check in sources:
        name = index_batch_power.name(spec)
        data = _read(name, check)
        arms.extend(_pair(data, name, spec.roles, spec.jobs, seed, spec.ranks))
    require(len({a.job for a in arms}) == 16)
    return arms


def prospective():
    from scripts.openbind.profiling import adds16_pair_power as trial

    if not trial.MATRIX:
        raise ValueError("Prospective board matrix has not been pinned")
    name = trial.STEM + "-power.json"
    data = _read(name, trial.check)
    pair, _ = trial._receipts()
    require(data["timing"] == boards.digest(pair))
    jobs = tuple(pair[k]["job"] for k in trial.ROLES)
    return _pair(data, name, trial.ROLES, jobs, 42, 16)


def pool(effects):
    return Effect(*(sum(values) for values in zip(*effects, strict=True)))


def _line(label, peak, shifted, phase="—"):
    watts = "—" if peak.watts is None else f"{peak.watts:+.1f}"
    return (
        f"| {label} | {phase} | {peak.marked}/{peak.updates} | {peak.ms:+.1f} "
        f"| {peak.joules / peak.marked:+.1f} | {watts} "
        f"| {1000 * peak.idle / peak.marked:+.1f} "
        f"| {1000 * peak.seconds / peak.updates:+.1f} "
        f"| {shifted.marked} | {shifted.ms:+.1f} |"
    )


def _table(arms):
    yield (
        "| Job · role · seed · GPUs | Phase | Marked | Δ ms | Δ J/GPU | ΔJ/Δs W "
        "| Δ idle ms | All ms | Shifted n | Shifted Δ ms |"
    )
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for arm in arms:
        label = f"[{arm.job}]({arm.source}) · {arm.role} · {arm.seed} · {arm.ranks}"
        yield _line(label, arm.peak, arm.shifted, f"{arm.phase:+.2f}")
    yield _line("Pooled", pool(a.peak for a in arms), pool(a.shifted for a in arms))


def report(include_prospective=False):
    prior = discovery()
    peak = pool(a.peak for a in prior)
    shifted = pool(a.shifted for a in prior)
    rows = [
        "# A 13.5-update timing pattern at 768 tokens",
        "",
        f"In the eight exploratory pairs, {peak.marked} of {peak.updates} holdout "
        f"updates fell near predicted peaks. Their mean time difference was "
        f"**{peak.ms:+.1f} ms**. Shifting by half a cycle gave {shifted.ms:+.1f} ms.",
        "",
        "Each update contributes the mean time, mean counter energy and estimated "
        "idle time across its GPUs. Idle time averages each rank’s seconds times "
        "its inactive fraction. A collective wait can register as active.",
        "",
        "For each arm, number steps 221–400 from t = 0. In steps 221–310 subtract "
        "the mean time for that recycle count. With residual y and θ = 2πt/13.5, "
        "peak phase in updates is 13.5 × atan2(Σy sin θ, Σy cos θ)/(2π).",
        "",
        "In steps 311–400 mark updates strictly within two steps of a predicted "
        "peak, wrapping every 13.5 steps. Subtract the mean of unmarked holdout "
        "updates with the same recycle count in that arm. The shifted comparison "
        "moves the peaks by 6.75 steps and recomputes its reference groups. "
        "These groups include the original peaks, so the contrasts are dependent.",
        "",
        "Deltas average over marked updates. All ms divides the summed timing "
        "contrast by all holdout updates. ΔJ/Δs divides summed energy differences "
        "by summed time differences. This ratio is unstable near zero and does "
        "not measure power during a specific phase.",
        "",
        "## Discovery arms",
        "",
        "The period was chosen after exploring these traces, including holdout "
        "steps. Arms reuse schedules and nearby updates can be correlated.",
        "",
        *_table(prior),
    ]
    if include_prospective:
        arms = prospective()
        passed = all(a.peak.ms > max(0, a.shifted.ms) for a in arms)
        verdict = "Both arms met" if passed else "At least one arm missed"
        rows.extend(
            [
                "",
                "## Prospective two-node ordered additions",
                "",
                f"{verdict} the prediction that the marked time contrast would be "
                "positive and exceed the shifted contrast. This pair stays separate "
                "from discovery.",
                "",
                *_table(arms),
            ]
        )
    rows.extend(
        [
            "",
            "Input size, host pauses, peer waits, sensor averaging and the position of "
            "host timing boundaries can affect these comparisons. The pattern does "
            "not identify a cause or establish a recoverable speedup.",
        ]
    )
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prospective", action="store_true")
    print(report(parser.parse_args().prospective))
