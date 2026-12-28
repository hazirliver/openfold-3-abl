"""Separate the 700 W gap into estimated idle and active contributions.

Run offline as scripts.openbind.profiling.power_activity. Assess an optimistic
case of removing every idle second without removing any joules. Use all complete
scorecard pairs and the two-host 384-token throughput record as context.
"""

from scripts.openbind.profiling import hopper_scorecard as card

RECORD = "zip16-wide-12-reverse"
SHOW = (9569, 10060, 10061, 9606, 9468, 9602, 9626, 9628)
LIMIT = 700


def estimate(watts, activity):
    """Conditional on these gauges, the inactive interval draws at least zero."""
    card.require(0 < watts < LIMIT and 0 < activity <= 100)
    busy = activity / 100
    active_share = max(0, (LIMIT * busy - watts) / (LIMIT - watts))
    return watts / busy, active_share


def row(crop, ranks, name, raw, arm):
    meter = raw["hardware"]["timed"] if "hardware" in raw else raw["telemetry"]
    joules = card.number(meter["joules"])
    card.close(joules, card.number(meter["j_update"]) * 180)
    card.close(arm.tokens, joules * card.number(meter["tokens_j"]))
    counter = joules / (180 * arm.seconds * ranks)
    cap, active = estimate(counter, arm.gpu)
    gauge, _ = estimate(arm.watts, arm.gpu)
    return dict(
        crop=crop,
        ranks=ranks,
        job=raw["job"],
        name=name,
        seconds=arm.seconds,
        tokens=arm.tokens,
        activity=arm.gpu,
        watts=arm.watts,
        counter=counter,
        joint=arm.hits / arm.samples,
        compressed=cap,
        gauge=gauge,
        active_share=active,
    )


def studies(root):
    result = {}
    for crop, specs in card.groups(root).items():
        for spec in specs:
            path = root / f"{spec.timing}.json"
            if spec.optional and not path.exists():
                continue
            data = card.read(path)
            arms = card.timing(spec, crop, data, root=root)
            for key, arm in zip(spec.roles, arms, strict=True):
                item = row(crop, spec.ranks, spec.timing, data[key], arm)
                card.require(item["job"] not in result)
                result[item["job"]] = item
    return result


def extra(root):
    data = card.read(root / f"{RECORD}.json")
    card.require(
        data["timed_updates"] == 180
        and data["matched_samples"] == 3200
        and data["crop"] == 384
        and data["world_size"] == 16
        and data["decoder_first"] is True
    )
    raw = data["candidate"]
    a = card.arm(data["baseline"], 9469, 16, 384)
    b = card.arm(raw, 9468, 16, 384)
    card.require(a.tokens == b.tokens)
    card.close(100 * (b.rate / a.rate - 1), data["comparison"]["throughput_pct"])
    return row(384, 16, RECORD, raw, b)


def split(a, b):
    """Estimate active and idle milliseconds saved on an average board."""
    card.require(
        all(a[k] == b[k] for k in ("tokens", "ranks", "crop", "name"))
        and a["job"] != b["job"]
    )
    before, after = (10 * run["seconds"] * run["activity"] for run in (a, b))
    elapsed = 1000 * (a["seconds"] - b["seconds"])
    busy = before - after
    gain = 100 * (a["seconds"] / b["seconds"] - 1)
    per_active = 100 * (before / after - 1)
    return gain, per_active, busy, elapsed - busy


def changes(root, runs):
    lines = []
    wins = 0
    for spec in card.groups(root)[768]:
        if spec.optional and all(job not in runs for job in spec.jobs):
            continue
        a, b = (runs[job] for job in spec.jobs)
        total, active, busy, idle = split(a, b)
        duty = b["activity"] - a["activity"]
        watts = b["counter"] - a["counter"]
        joint = 100 * (b["joint"] - a["joint"])
        wins += min(total, active, duty, watts) > 0
        lines.append(
            f"| [{a['job']} → {b['job']}]({spec.timing}.json) | {spec.ranks} | "
            f"{spec.name} | {total:+.2f}% | {active:+.2f}% | {busy:+.0f} | "
            f"{idle:+.0f} | {duty:+.2f} | {watts:+.2f} | {joint:+.2f} |"
        )
    return "\n".join(
        [
            "## Where the 768-token runs saved time",
            "",
            f"In {wins} of {len(lines)} comparisons, valid tokens per second, tokens "
            "per active GPU-second, activity and mean counter power all rose. "
            "These pairs include repeated draws and exploratory changes. "
            "Check the [checkpoint scores](stack-repeats-768.md) before adoption.",
            "",
            "| Control → trial | GPUs | Change | Tokens/s | Tokens per active "
            "GPU-second | Active ms saved | Idle ms saved | Δ active pp | Δ W/GPU "
            "| Δ full and ≥630 W pp |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
            *lines,
            "",
            "Multiply wall time by mean sampled activity to estimate active seconds "
            "per board. Divide valid tokens by the sum of these seconds across GPUs. "
            "The two savings columns partition the change in wall time per update. "
            "Negative savings mean more time. Activity includes collective waits, "
            "so these estimates cannot identify tensor-core occupancy or place "
            "the savings on a particular kernel. Counter power uses a common wall "
            "interval across ranks. Averages over individual rank times can differ "
            "slightly. The last column uses the joint "
            "sample fraction. Small changes can reflect sampling or run order.",
        ]
    )


def report(root=card.ROOT):
    runs = studies(root)
    total = len(runs)
    counter = max(r["compressed"] for r in runs.values())
    gauge = max(r["gauge"] for r in runs.values())
    active = min(r["active_share"] for r in runs.values())
    card.require(9468 not in runs)
    runs[9468] = extra(root)
    lines = [
        "# How far can removing idle time take the H100s?",
        "",
        f"Across {total} runs in {total // 2} complete [pairs](scorecard.html), "
        "compressing the same energy into the estimated active seconds gives "
        f"at most **{counter:.0f} W** per GPU. Using the direct power gauge instead "
        f"gives a maximum of {gauge:.0f} W. At least {active:.1%} of the gap to "
        "700 W falls inside active time under this model.",
        "",
        "Selected trials also include the two-host 384-token record, 9468, "
        "outside that panel. Some trials have unresolved quality regressions.",
        "",
        "| Crop | H100s | Job | Active | 100% and ≥630 W | Gauge | Counter "
        "| At full activity* | Gap during activity* |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    comparisons = (
        card.DUAL,
        card.SEED_DUAL,
        card.OVERLAP,
        card.SEED_OVERLAP,
        card.INDEX_BATCH,
        card.REVERSE_INDEX,
        card.SEED_INDEX,
        card.INDEX16,
        card.SEED_INDEX16,
        *(s for s in card.GROUPS[768] if s.jobs == (9518, 9519)),
        card.PLAIN_ADDS,
        card.ADDS16,
        card.INDEX_ADDS,
        card.INDEX_OPTIMIZER,
        card.SEED_INDEX_OPTIMIZER,
    )
    for j in (*SHOW, *(j for s in comparisons for j in s.jobs if j in runs)):
        r = runs[j]
        lines.append(
            f"| {r['crop']} | {r['ranks']} | [{j}]({r['name']}.json) "
            f"| {r['activity']:.1f}% | {r['joint']:.1%} | {r['watts']:.0f} W "
            f"| {r['counter']:.0f} W "
            f"| ≤{r['compressed']:.0f} W | ≥{r['active_share']:.1%} |"
        )
    return (
        "\n".join(lines)
        + """

The joint column counts readings at 100% GPU activity and at least 630 W on
the same board, as a percentage of all timed readings. The [scorecard](scorecard.html)
lists the counts. Sampling can miss short peaks.

\\* **Conditional estimates.** Divide board-counter joules by GPU count and
wall time over updates 221–400 for mean power P. With active fraction u, even
assigning all energy to active time gives only P/u. At most 700 × (1 − u) W
of the 700 − P gap can fall in inactive time if idle power is nonnegative.
The final column gives the remaining fraction of the gap. Values are rounded.
Activity is a sampled estimate and includes collective waits. Counter windows
and activity gauges can differ. The idle intervals can overlap work on other
ranks. This calculation neither predicts a speedup nor limits new kernels.

"""
        + changes(root, runs)
        + """

**What to target.** Continue overlapping input and CPU work. Also reduce
[time waiting for other ranks](stack-power-768-sync.md) and increase useful
work per active second in backward. The [projection replay](projection-gate-768.json)
sustained about 699 W in isolation. Verify each change with valid tokens per
second, matched replay and checkpoint comparisons."""
    )


if __name__ == "__main__":
    print(report())
