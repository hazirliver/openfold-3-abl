"""Print Markdown beside the public 768-token Hopper timing and quality receipts.

Run python3 -BS -m scripts.openbind.profiling.stack_repeats from the repository root.
"""

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import paired_blocks, stack16_seed_blocks
from scripts.openbind.profiling import stack_softmax_spread as spread
from scripts.openbind.profiling.hopper_scorecard import require, signed

STANDARD_ADDS = next(s for s in card.GROUPS[768] if s.jobs == (9518, 9519))


def _counter(row, ranks):
    power = row["power"]
    watts = card.number(power["mean_counter_w"])
    require(
        type(power["updates"]) is int
        and power["updates"] == 180 * ranks
        and 0 < watts <= card.number(power["max_update_w"])
        and watts <= power["limit_w"]
    )
    return watts


def _quality(root, spec, timing):
    path = root / spec.quality
    require(path.is_file() and not path.is_symlink())
    panel = card.read(path)
    selection, rmsd = card.panel(spec, 768, panel)
    if spec == card.SEED_OPT16:
        from scripts.openbind.profiling import stack16_seed_quality

        stack16_seed_quality.validate(panel, timing, panel["quality_job"])
    return (
        f"[{panel['quality_job']}]({spec.quality}) | "
        f"{signed(selection, 6)} | {signed(rmsd, 6)}"
    )


def _row(root, allocations, label, seed, jobs, spec):
    require(spec is not None and spec.jobs == jobs)
    path = root / f"{spec.timing}.json"
    timing = card.read(path)
    a, b = card.timing(spec, 768, timing, root=root)
    require(timing.get("train_seed", 42) == seed)
    if spec.ranks == 8:
        smoke = {
            card.TRI: 9712,
            card.SEED_TRI: 9712,
            card.INDEX_BATCH: 9721,
            card.REVERSE_INDEX: 9721,
            card.SEED_INDEX: 9721,
            card.DUAL: 9799,
            card.SEED_DUAL: 9799,
            STANDARD_ADDS: 9513,
            card.PLAIN_ADDS: 9513,
        }.get(spec)
        if smoke is not None:
            require("receiver_loop" not in timing and timing["smoke_job"] == smoke)
        else:
            require(timing["receiver_loop"] is True)
        if seed == 43:
            require(spec.parent == 9662)
    # The scorecard checks warmup, all 200 updates and both allocation lengths.
    require(all(j in allocations for j in jobs))
    old, new = (allocations[j]["elapsed_s"] for j in jobs)
    card.allocation_line(spec, timing, allocations)
    blocks = root / f"{spec.timing}-blocks.json"
    receipt = card.read(blocks)
    if spec == card.SEED_OPT16:
        audit = card.read(root / "stack16-seed43-audit.json")
        stack16_seed_blocks.verify(receipt, timing, audit=audit)
    else:
        paired_blocks.verify(receipt, timing)
    require(type(receipt["faster_blocks"]) is int)
    first, last = (_counter(timing[k], spec.ranks) for k in spec.roles)
    return (
        f"| {label} | {seed} | [{jobs[0]} → {jobs[1]}]({path.name}) | "
        f"{signed(100 * (b.rate / a.rate - 1), 2)}% | "
        f"{signed(100 * (old / new - 1), 2)}% | "
        f"[{receipt['faster_blocks']}/12]({blocks.name}) | "
        f"{signed(b.gpu - a.gpu, 2)} | {signed(last - first, 2)} | "
        f"{_quality(root, spec, timing)} |"
    )


def _second_control(root):
    """Check sensitivity to a second delivery run with training seed 42."""
    (delivery,) = [s for s in card.GROUPS[768] if s.jobs == (9551, 9552)]
    optimizer = card.optimizer16_pair(root)
    require(optimizer.jobs == (9627, 9628))
    controls = []
    for spec, role in ((delivery, "receive"), (optimizer, "compiled")):
        record = card.read(root / f"{spec.timing}.json")
        card.timing(spec, 768, record, root=root)
        require(
            record["parent_job"] == 8433
            and record["audit_job"] == 8432
            and record["schedule_job"] == 9007
            and record["reference_job"] == 9368
            and record[role]["timed_valid_tokens"] == 1611690
        )
        values = card.read(root / spec.quality)
        card.panel(spec, 768, values)
        (pair,) = values["pairs"]
        controls.append(pair["selection"][role])
    baseline, matched = controls
    candidate = pair["selection"]["batched"]
    return (
        "At 2×8, [9552](stack16-delivery-768-quality.json) also used the standard "
        "optimizer with delivery on seed 42. Its selection score differed from "
        f"[9627]({optimizer.quality}) by {signed(baseline - matched, 6)}. "
        "The batched optimizer in 9628 scored "
        f"{signed(candidate - baseline, 6)} relative to 9552 and "
        f"{signed(candidate - matched, 6)} relative to 9627. "
        "Only 9627 is the matched control. Two controls on one training seed "
        "give limited evidence about run-to-run variation."
    )


def _other_control(
    root,
    seed,
    *,
    include_dual=False,
    include_reverse=False,
    include_adds=False,
    concurrent_only=False,
):
    """Change only which standard-optimizer control supplies the comparison."""
    specs = {
        42: (card.TRI, card.INDEX_BATCH),
        43: (card.SEED_TRI, card.SEED_INDEX),
    }[seed]
    if include_dual:
        specs += (card.DUAL if seed == 42 else card.SEED_DUAL,)
    if include_reverse:
        require(seed == 42)
        specs += (card.REVERSE_INDEX,)
    if include_adds:
        specs += (STANDARD_ADDS if seed == 42 else card.PLAIN_ADDS,)
    comparisons = [
        (i, j) for i in range(len(specs)) for j in range(len(specs)) if i != j
    ]
    if concurrent_only:
        comparisons = [(len(specs), j) for j in range(len(specs))]
        specs += (card.OVERLAP if seed == 42 else card.SEED_OVERLAP,)
    arms = []
    for spec in specs:
        timing = card.read(root / f"{spec.timing}.json")
        blocks = card.read(root / f"{spec.timing}-blocks.json")
        panel = card.read(root / spec.quality)
        metrics = card.timing(spec, 768, timing, root=root)
        paired_blocks.verify(blocks, timing)
        card.panel(spec, 768, panel)
        require(
            timing.get("train_seed", 42) == panel["train_seed"] == seed
            and timing["depth"] == 8
            and "receiver_loop" not in timing
            and all(a.tokens == (810930 if seed == 42 else 820614) for a in metrics)
        )
        (scores,) = panel["pairs"]
        arms.append(
            [
                (
                    spec.jobs[i],
                    metrics[i].seconds,
                    blocks["rank_seconds"][i],
                    scores["selection"][role],
                    scores["rmsd"][role],
                    metrics[i].gpu,
                    _counter(timing[role], spec.ranks),
                )
                for i, role in enumerate(spec.roles)
            ]
        )
    result = []
    for i, other in comparisons:
        spec = specs[i]
        control, a, left, s0, r0, gpu0, watts0 = arms[other][0]
        trial, b, right, s1, r1, gpu1, watts1 = arms[i][1]
        test = paired_blocks.summarize([left, right], [a, b])
        result.append(
            f"| {seed} | [{trial}]({spec.timing}.json) | "
            f"[{control}]({specs[other].timing}.json) | "
            f"{signed(test['throughput_pct'], 2)}% | {test['faster_blocks']}/12 | "
            f"{signed(test['omissions'][1]['min_saved_ms'], 1)} | "
            f"{signed(s1 - s0, 6)} | {signed(r1 - r0, 6)} | "
            f"{signed(gpu1 - gpu0, 2)} | {signed(watts1 - watts0, 2)} |"
        )
    return result


def concurrent_controls(root):
    """Hold each concurrent trial fixed against the prior control set."""
    return [
        row
        for seed in (42, 43)
        for row in _other_control(
            root,
            seed,
            include_dual=True,
            include_reverse=seed == 42,
            include_adds=True,
            concurrent_only=True,
        )
    ]


def _sensitivity(root):
    repeats = (card.SEED_TRI, card.SEED_INDEX)
    if not all((root / spec.quality).is_file() for spec in repeats):
        return []
    dual = (root / card.SEED_DUAL.quality).is_file()
    reverse = (root / card.REVERSE_INDEX.quality).is_file()
    adds = (root / card.PLAIN_ADDS.quality).is_file()
    count = 2 + int(dual) + int(adds)
    return [
        "## Sensitivity to a different control on the same training seed",
        "",
        f"For seed 42 there are {count + int(reverse)} trials and controls. "
        f"For seed 43 there are {count} of each. Compare each trial with "
        "every other control on its training seed. All use the standard "
        "optimizer and background delivery. "
        "Launch paths and instrumentation differ. These checks reuse trials. "
        "Use the matched controls above to estimate effects.",
        "",
        "| Train seed | Trial | Other control | Timed gain | Faster blocks "
        "| Min ms saved | Δ selection ↑ | Δ RMSD ↓ | Δ active pp | Δ counter W/GPU |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *_other_control(
            root, 42, include_dual=dual, include_reverse=reverse, include_adds=adds
        ),
        *_other_control(root, 43, include_dual=dual, include_adds=adds),
        "",
        "Minimum savings show the smallest gain left after omitting any two "
        "adjacent 15-update blocks. Each comparison uses the slowest remaining "
        "rank for each arm. Differences in compilation costs make allocation "
        "times unsuitable for these comparisons.",
        "",
    ]


def _concentration(root):
    lines = [
        "## Softmax RMSD by training seed",
        "",
        "Each comparison covers four targets and five evaluation seeds. "
        "Positive RMSD changes are worse. The last two columns give the range "
        "of means after leaving out each whole group in turn. All 20 changes "
        "remain in the primary mean.",
        "",
        "| Train seed | Mean | Median | Higher | Exclude largest increase "
        "| Omit one seed | Omit one target |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, name, pin in (
        (
            42,
            "stack-softmax-768",
            "6294a55992079e9dd17b7ff0ee5eefbab35775f67eec15949579fd4ff5044256",
        ),
        (
            43,
            "stack-seed43-softmax-768",
            "a483b3f84aa8fdd2710e30b75a71c30033634a6cbfd5b549fb4840e961c97aad",
        ),
    ):
        path = root / f"{name}-rmsd.json"
        row = spread.validate(card.read(path), card.read(root / f"{name}-quality.json"))
        require(spread.digest(row) == pin)
        one, seeds, targets = spread.omissions(row)
        lines.append(
            f"| [{seed}]({path.name}) | {signed(row['mean'], 6)} "
            f"| {signed(row['median'], 6)} | {row['higher']}/20 | {signed(one, 6)} "
            f"| {signed(seeds[0], 6)} to {signed(seeds[1], 6)} "
            f"| {signed(targets[0], 6)} to {signed(targets[1], 6)} |"
        )
    lines.extend(
        [
            "",
            "On training seed 43, one target's mean increased by 0.135114. The other "
            "three improved by 0.006199 on average. The increase in the full mean "
            "survives removing any one evaluation seed. On seed 42 even the sign of "
            "the change depends on which evaluation seed is omitted.",
        ]
    )
    return lines


def report(root=card.ROOT):
    allocations = card.allocations(root)
    pairs = (
        ("Ordered additions", 42, (9588, 9589), card.loop_adds(root)),
        ("Ordered additions", 43, (9669, 9670), card.seed_adds(root)),
        ("Incremental softmax", 42, (9625, 9626), card.softmax_pair(root)),
        ("Incremental softmax", 43, (9705, 9706), card.seed_softmax_pair(root)),
        ("2×8 optimizer batching", 42, (9627, 9628), card.optimizer16_pair(root)),
        ("2×8 optimizer batching", 43, (9702, 9703), card.SEED_OPT16),
    )
    note = "The 1×8 runs use a batched optimizer. "
    standard = []
    if (root / card.SEED_TRI.quality).is_file():
        pairs += (
            ("Triangle projections", 42, card.TRI.jobs, card.TRI),
            ("Triangle projections", 43, card.SEED_TRI.jobs, card.SEED_TRI),
        )
        standard.append("Both arms of each triangle pair pay for a private build.")
    if (root / card.SEED_INDEX.quality).is_file():
        pairs += (
            ("Batched indexing", 42, card.INDEX_BATCH.jobs, card.INDEX_BATCH),
            ("Batched indexing", 43, card.SEED_INDEX.jobs, card.SEED_INDEX),
        )
        standard.append("The indexing trials include ordering and batching.")
        if (root / card.REVERSE_INDEX.quality).is_file():
            spec = card.REVERSE_INDEX
            pairs += (("Batched indexing (trial first)", 42, spec.jobs, spec),)
            standard.append(
                "The trial-first indexing repeat uses the same seed-42 draws. "
                "See the [comparison across both orders]"
                "(group-index-batch-768-reverse-power.md)."
            )
    if (root / card.SEED_INDEX16.quality).is_file():
        for seed, spec in ((42, card.INDEX16), (43, card.SEED_INDEX16)):
            pairs += (("2×8 batched indexing", seed, spec.jobs, spec),)
        standard.append(
            "The two-host indexing trials kept the standard optimizer. "
            "Seed 42 ran the control first and seed 43 ran indexing first. "
            "See [comparisons with earlier controls]"
            "(group-index-batch-768-2x8-transfer.md)."
        )
    adds = (root / card.PLAIN_ADDS.quality).is_file()
    if adds:
        for seed, spec in ((42, STANDARD_ADDS), (43, card.PLAIN_ADDS)):
            pairs += (
                ("Ordered additions (standard optimizer)", seed, spec.jobs, spec),
            )
        standard.append(
            "See [ordered additions across both optimizers](stack-seed43-adds-768.md)."
        )
    if (root / card.SEED_DUAL.quality).is_file():
        # Preserve control → trial for every delta, including the reversed launch.
        for seed, spec in ((42, card.DUAL), (43, card.SEED_DUAL)):
            first = "trial" if spec.jobs[1] < spec.jobs[0] else "control"
            pairs += ((f"{spec.name} ({first} first)", seed, spec.jobs, spec),)
        standard.append(
            "For attention and multiplication, only the trial pays for both cold "
            "builds and installs custom hooks. Training seed and launch order "
            "change together, so we cannot separate their effects."
        )
    if standard:
        first = "first two additions rows" if adds else "additions"
        note = (
            f"On 1×8, the {first} and softmax runs use a batched optimizer. "
            "Other 1×8 runs use the standard optimizer. " + " ".join(standard) + " "
        )
    rows = [_row(root, allocations, *pair) for pair in pairs]
    return "\n".join(
        [
            "# Repeated comparisons at 768 tokens",
            "",
            "Each row compares a trial with its own control. All use background "
            f"delivery. {note}Both arms of the softmax comparison use ordered "
            "additions. Do not add gains across rows.",
            "",
            "| Change | Train seed | Control → trial | Throughput | Full allocation "
            "| Faster blocks | Δ GPU active (pp) | Δ counter W/GPU | Panel "
            "| Δ selection ↑ | Δ RMSD ↓ |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "Throughput uses valid tokens/s over updates 221–400. Each block "
            "covers 15 matched updates. The [full allocation gain]"
            f"({card.ALLOCATIONS}) divides control elapsed time by trial elapsed "
            "time and subtracts one, including setup and warmup. "
            "Deltas are trial minus control. Activity includes collectives.",
            "",
            _second_control(root),
            "",
            "Seeds 42 and 43 use different draws and parent checkpoints. The 1×8 "
            "parents are 8051 and [9662](stack-seed43-parent.json). The 2×8 parents "
            "are 8433 and [8529](stack16-seed43-audit.json). Each panel evaluates "
            "two step-400 checkpoints on four targets with five evaluation seeds. "
            "These repeats cannot establish quality equivalence.",
            "",
            *_sensitivity(root),
            *_concentration(root),
        ]
    )


if __name__ == "__main__":
    print(report())
