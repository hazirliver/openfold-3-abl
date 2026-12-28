"""Print the concentration of simultaneous 100% GPU activity and ≥630 W.

Run python3 -BS -m scripts.openbind.profiling.power_slots from the repository
root. Links are relative to the directory containing the aggregate receipts.
"""

from math import fsum
from statistics import correlation

from scripts.openbind.profiling import adds16_pair_power as additions
from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_pair_power as index
from scripts.openbind.profiling import index16_seed_power as repeat
from scripts.openbind.profiling.hopper_checks import require

CASES = (
    (card.INDEX16, index, (9888, 9889), 42),
    (card.ADDS16, additions, (9955, 9954), 42),
    (card.SEED_INDEX16, repeat, (9893, 9892), 43),
)
REFERENCE = 9888
SLOTS = range(16)


def load():
    """Recheck the pinned matrices, timings and rank blocks."""
    result = {}
    for spec, reader, jobs, seed in CASES:
        path = card.ROOT / f"{spec.panel}-power.json"
        require(path.resolve(strict=True) == path and path.is_file())
        matrix = card.read(path)
        pair = card.read(card.ROOT / f"{spec.timing}.json")
        require(
            spec.panel == reader.STEM
            and spec.roles == reader.ROLES
            and reader.check(matrix) == reader.MATRIX
            and matrix["timing"] == index.boards.digest(pair)
            and spec.jobs == jobs == tuple(pair[k]["job"] for k in spec.roles)
            and (pair["world_size"], pair["per_node"], pair["timed_updates"])
            == (16, 8, 180)
            and pair.get("train_seed", 42) == seed
        )
        if seed == 42:
            require(
                pair["reference_job"] == 9368
                and pair["same_reference_placement"] is True
                and pair["schedule_job"] == 9007
            )
        else:
            require(
                pair["same_pair_placement"] is True and pair["schedule_job"] == 9130
            )
        result.update(zip(jobs, (matrix[k] for k in spec.roles), strict=True))
    return result


def _group(matrix, slots):
    return index.power._totals([cell for s in slots for cell in matrix[s]])


def analyze(matrices):
    """Freeze the five ranks selected by energy divided by time in job 9888."""
    require(set(matrices) == {j for _, _, jobs, _ in CASES for j in jobs})
    watts = {}
    top = {}
    for job, matrix in matrices.items():
        require(len(matrix) == 16 and all(len(row) == 180 for row in matrix))
        watts[job] = [index.power._totals(row)["counter_w"] for row in matrix]
        top[job] = sorted(SLOTS, key=watts[job].__getitem__, reverse=True)[:5]
    chosen = top[REFERENCE]
    rest = [s for s in SLOTS if s not in chosen]
    results = {}
    for spec, _, jobs, seed in CASES:
        for job, role in zip(jobs, spec.roles, strict=True):
            values = watts[job]
            results[job] = dict(
                role=role,
                panel=spec.panel,
                seed=seed,
                selected=_group(matrices[job], chosen),
                remaining=_group(matrices[job], rest),
                low=min(values),
                high=max(values),
                overlap=len(set(chosen).intersection(top[job])),
                rho=correlation(watts[REFERENCE], values, method="ranked"),
                within=correlation(watts[jobs[0]], values, method="ranked"),
            )
    return chosen, results


def _share(rows, key):
    selected = sum(r["selected"][key] for r in rows)
    total = selected + sum(r["remaining"][key] for r in rows)
    require(total > 0)
    return f"{selected:,}/{total:,} ({selected / total:.1%})"


def _pooled(rows, group):
    totals = [r[group] for r in rows]
    seconds = fsum(t["seconds"] for t in totals)
    watts = fsum(t["joules"] for t in totals) / seconds
    active = fsum(t["gpu"] * t["seconds"] for t in totals) / seconds
    return watts, active


def report():
    chosen, results = analyze(load())
    out = [
        "# Which H100 slots account for readings at full activity and ≥630 W?",
        "",
        "Slots **" + ", ".join(map(str, chosen)) + "** had the highest mean "
        "counter power in job 9888 over updates 221–400. We tracked those five "
        "positions across the other jobs. Slots denote global ranks 0–7 and "
        "8–15 on two workers. A joint reading records 100% GPU activity and at "
        "least 630 W (90% of the board limit) in the same sample.",
        "",
    ]
    for seed, label in ((42, "same workers"), (43, "other workers")):
        rows = [r for j, r in results.items() if j != REFERENCE and r["seed"] == seed]
        w, active = _pooled(rows, "selected")
        other_w, other_active = _pooled(rows, "remaining")
        out.append(
            f"- Across {len(rows)} jobs on the **{label}** (seed {seed}), these "
            f"slots contributed {_share(rows, 'samples')} of samples and "
            f"**{_share(rows, 'full_near_limit')}** of joint readings. Compared "
            f"with the remaining slots, the differences were {w - other_w:+.1f} W "
            f"and {active - other_active:+.2f} percentage points of GPU activity."
        )
    out.extend(
        [
            "",
            "The pooled comparisons exclude job 9888. The table includes it to "
            "show the starting distribution.",
            "",
            "| Job | Seed | Selected samples | Selected joint readings "
            "| Slot mean W range | Top five retained | ρ vs 9888 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    activity = []
    for job, row in results.items():
        out.append(
            f"| [{job} {row['role']}]({row['panel']}-power.json) | {row['seed']} "
            f"| {_share([row], 'samples')} | {_share([row], 'full_near_limit')} "
            f"| {row['low']:.1f}–{row['high']:.1f} | {row['overlap']}/5 "
            f"| {row['rho']:.3f} |"
        )
        a, b = row["selected"], row["remaining"]
        activity.append(
            f"| {job} | {a['counter_w']:.1f} / {b['counter_w']:.1f} "
            f"| {a['gpu']:.2f} / {b['gpu']:.2f} "
            f"| {100 * a['full_gpu'] / a['samples']:.1f} / "
            f"{100 * b['full_gpu'] / b['samples']:.1f} "
            f"| {a['full_near_pct']:.2f} / {b['full_near_pct']:.2f} |"
        )
    comparisons = [
        f"{first} and {second} ({results[second]['within']:.3f})"
        for _, _, (first, second), _ in CASES
    ]
    out.extend(
        [
            "",
            "Spearman ρ compares the ordering of all 16 slots by mean counter watts. "
            "Within each pair the correlations were " + ", ".join(comparisons) + ".",
            "",
            "Each cell below compares the **selected five / remaining eleven**. "
            "Counter watts divide total joules by total GPU seconds. GPU activity is "
            "time weighted. Full and joint rates use each group’s own sample count.",
            "",
            "| Job | Counter W/GPU | GPU active % | Full % | Joint % |",
            "|---|---:|---:|---:|---:|",
            *activity,
            "",
            "The [placement check](../../hopper-plan.md#two-node-board-placement) "
            "links the seed-42 jobs to the same devices by rank. Seed 43 uses "
            "different devices at each rank, a different schedule and another "
            "parent checkpoint. These comparisons cannot separate worker, input "
            "and software effects. Two-second samples can miss short peaks and "
            "collective waits can count as activity.",
        ]
    )
    return "\n".join(out)


if __name__ == "__main__":
    print(report())
