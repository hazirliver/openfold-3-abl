"""Historical TurboPairFormer comparisons with warmup and Slurm costs.

Use --collect in the main checkout on the four accounting rows documented
in RERUN.md. --report also works in a clean suite checkout. Export only the
historical aggregates and allocation lengths. Rebuild trial metrics from
verified local timing receipts whenever the table is rendered.
"""

import argparse
import csv
import hashlib
import json
import sys
from statistics import median

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import paired_blocks, tpf_joint, tpf_trimul_joint
from scripts.openbind.profiling import scorecard_allocations as ledger
from scripts.openbind.profiling.hopper_checks import require, unique

JOBS = {384: (9052, 9569), 768: (9096, 9626)}
WORK = {384: 494281, 768: 810930}
RECEIPT = "df8097ff095ac061d199e79da49a363ef692a7201161d3c8e523da0fc53dbb5a"


def historical(crop, root=card.ROOT):
    base = root / f"hybrid-attn-prefetch-8-1x8-{crop}"
    job = JOBS[crop][0]
    info = card.read(base / "comparison.json")
    plan = info["plan"]
    ids = [r.split() for r in (base / "submission/ids").read_text().splitlines()]
    require(
        [r for r in ids if r[1] == "turbo-1" or r[2] == str(job)]
        == [["baseline", "turbo-1", str(job)]]
        and plan == card.read(base / "plan.json")
        and (
            plan["experiment"],
            plan["candidate_backend"],
            plan["crop"],
            plan["shared_prefetch"],
            plan["train_seed"],
            plan["nodes"],
            plan["per_node"],
        )
        == ("hybrid-attn", "turbo", crop, 8, 42, 1, 8)
    )
    (arm,) = info["timings"]["turbo"]
    samples = info["observations"]["runs"]["turbo-1"]["timed"]
    table = (base / "training.csv").read_bytes()
    require(hashlib.sha256(table).hexdigest() == info["training_sha256"])
    steps = [
        r
        for r in csv.DictReader(table.decode().splitlines())
        if r["arm_round"] == "turbo-1"
    ]
    require(
        [int(r["step"]) for r in steps] == list(range(201, 401))
        and all(
            r["ranks"] == "8" and r["checkpoint"] == arm["checkpoint"] for r in steps
        )
        and sum(int(r["valid_tokens"]) for r in steps[20:]) == WORK[crop]
        and arm["dispatch"]["turbo_attention"] == arm["dispatch"]["turbo_trimul"] == 360
    )
    card.close(arm["tokens"] * arm["seconds"] * 180, WORK[crop])
    card.close(float(steps[-1]["elapsed_s"]), arm["total"])
    return dict(
        job=job,
        seconds=arm["seconds"],
        total=arm["total"],
        tokens=WORK[crop],
        gpu=samples["gpu"],
        watts=samples["watts"],
        peak=arm["peak"],
    )


def trial(crop, root=card.ROOT, *, job=None):
    if job is None:
        job = JOBS[crop][1]
    (spec,) = [p for p in card.groups(root)[crop] if job in p.jobs]
    record = card.read(root / (spec.timing + ".json"))
    card.timing(spec, crop, record, root=root)
    row = record[spec.roles[spec.jobs.index(job)]]
    if crop == 384:
        require(
            row["first_batch_cueq_attention"] == 344
            and row["first_batch_cueq_multiply"] == 296
            and record["depth"] == 12
        )
    arm = card.arm(row, job, 8, crop)
    require(arm.tokens == WORK[crop] and spec.ranks == 8)
    return dict(
        job=job,
        seconds=arm.seconds,
        total=row["all_updates_seconds"],
        tokens=arm.tokens,
        gpu=arm.gpu,
        watts=arm.watts,
        peak=arm.allocated,
    )


def collect(rows):
    controls = [historical(c) for c in JOBS]
    expected = {
        r["job"]: (JOBS[c], 8, r["total"])
        for c, a in zip(JOBS, controls, strict=True)
        for r in (a, trial(c))
    }
    return dict(controls=controls, allocations=ledger.extract(rows, expected)["jobs"])


def digest(data):
    body = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def compare(data):
    require(digest(data) == RECEIPT)
    current = card.read(card.ROOT / card.ALLOCATIONS)["jobs"]
    rows = {}
    for crop, a in zip(JOBS, data["controls"], strict=True):
        b = trial(crop)
        pair = []
        for item, job in zip((a, b), JOBS[crop], strict=True):
            (entry,) = [e for e in data["allocations"] if e["job"] == job]
            require(
                entry["ranks"] == 8
                and item["job"] == job
                and 180 * item["seconds"] < item["total"] < entry["elapsed_s"]
                and item["tokens"] == WORK[crop]
            )
            if job == b["job"]:
                require([r for r in current if r["job"] == job] == [entry])
            pair.append(item | dict(elapsed=entry["elapsed_s"]))
        rows[crop] = pair
    return rows


def isolated():
    """Compare full calls with the installed wheel within each timed round."""
    for label, name, job, manifest, validate in (
        (
            "Attention, captured input",
            "tpf-joint",
            9553,
            "d700a40d4129c85dca224e85b2b07c56eb4f27c702da46bf2b769ed9ec2722ba",
            tpf_joint.validate,
        ),
        (
            "Multiplication, synthetic input",
            "tpf-trimul-joint",
            9708,
            "c1b4a36d617c9068f64bd3b335a218dcd817311fe460b512f953a77cb7298504",
            tpf_trimul_joint.validate,
        ),
    ):
        file = f"{name}-768.json"
        raw = card.read(card.ROOT / file)
        require(
            raw.pop("job_id") == job
            and raw.pop("experiment") == name
            and raw.pop("manifest_sha256") == manifest
        )
        if name == "tpf-joint":
            require(raw.pop("capture_job") == 8138)
        samples = validate(raw)["samples_ms"]
        old, new = ([r[-1] for r in samples[k]] for k in ("wheel", "joint"))
        wins = sum(a > b for a, b in zip(old, new, strict=True))
        a, b = median(old), median(new)
        yield (
            f"| [{label}]({file}) | {a:.3f} → {b:.3f} | "
            f"{100 * (1 - b / a):.2f}% | {wins}/{len(old)} |"
        )


def full_stack():
    """Read the paired 48-block results separately from the 200-update comparisons."""
    from scripts.openbind.profiling import tpf_stack as stack

    path = card.ROOT / "tpf-stack-768.json"
    if not path.exists():
        return []
    row = card.read(path)
    job = row.pop("job_id")
    require(
        type(job) is int
        and job == 9781
        and row.pop("experiment") == "tpf-stack"
        and row.pop("manifest_sha256")
        == "70d96a99b646aa4ca1eabcd8ad70b83234f1e81645b43712d50dd914b2cb6bbb"
    )
    summary = stack.validate(row)["summary"]
    results = []
    for arm, name in zip(stack.ARMS, ("Installed", "Projection trial"), strict=True):
        m = summary["medians"][arm]
        results.append(
            f"| {name} | {m['forward_ms']:.2f} | {m['backward_ms']:.2f} | "
            f"{m['wall_ms']:.2f} | {m['counter_w']:.1f} | "
            f"{m['median_end_activity']:g}% | {m['peak_mib'] / 1024:.2f} |"
        )
    first = summary["median_saved_ms_by_first"]
    samples = row["samples"][stack.META["warmup_pairs"] :]
    elapsed = [sum(r[k]["wall_ms"] for r in samples) for k in stack.ARMS]
    delta = [r["installed"]["wall_ms"] - r["projections"]["wall_ms"] for r in samples]
    omit = [median(delta[:i] + delta[i + 4 :]) for i in range(0, len(delta), 4)]
    checks = row["checks"]
    gradients = []
    for key in ("repeat", "projections"):
        gradients.append(
            max(
                c[key][p]["max_relative_l2"]
                for c in checks
                for p in ("inputs", "parameters")
            )
        )
    result = "within" if summary["within_repeat_max"] else "outside"
    return [
        "## Does the gain survive a full PairFormer pass?",
        "",
        f"[Job {job}]({path.name}) timed 48 checkpointed blocks with synthetic "
        "weights and inputs at 768 tokens on one H100. Both arms used installed "
        "attention. The trial redirected the two width-128 multiplication "
        "projections. Backward includes recomputation. The table shows median "
        "CUDA phase times and synchronized wall time in ms. Watts use total "
        "energy over the timed passes. Activity is the median reading at the "
        "end of each pass.",
        "",
        "| Arm | Forward | Backward | Wall | W | End activity | Peak GiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
        f"The trial used {summary['less_time_pct']:.2f}% less median wall time "
        f"and won {summary['faster_pairs']}/{len(delta)} pairs. Median paired "
        f"savings were {summary['median_saved_ms']:.2f} ms overall, "
        f"{first['installed']:.2f} ms with the installed arm first and "
        f"{first['projections']:.2f} ms with the trial first. Leaving out each "
        f"balanced group of four pairs gives {min(omit):.2f} to {max(omit):.2f} ms.",
        "",
        f"Across all 16 pairs, throughput increased "
        f"{100 * (elapsed[0] / elapsed[1] - 1):.2f}%. This includes every slow pass.",
        "",
        "Two separate checks matched both outputs bitwise, replay order, "
        "inputs and random state. The largest relative L2 error over two input "
        f"and 2,736 parameter gradients was {gradients[1]:.3g} vs "
        f"{gradients[0]:.3g} for a repeated control. The trial was {result} "
        "the repeated control maxima when checked separately by gradient group. "
        "This excludes builds, imports, additional recycle passes, the rest "
        "of the training loop and communication.",
        "",
    ]


def combined_stack():
    """Regenerate the paired effects and the interaction from each quartet."""
    from scripts.openbind.profiling import tpf_stack_combo as combo

    path = card.ROOT / "tpf-stack-combo-768.json"
    if not path.exists():
        return []
    row = card.read(path)
    job = row.pop("job_id")
    require(
        type(job) is int
        and job == 9782
        and row.pop("experiment") == "tpf-stack-combo"
        and row.pop("manifest_sha256")
        == "49723422ce216653e8c2a18d4ffc3c5aefc8a76b923f62a72adf1de53852db53"
    )
    summary = combo.validate(row)["summary"]
    labels = ("Installed", "Attention", "Multiplication", "Both")
    times = []
    effects = []
    for arm, label in zip(combo.ARMS, labels, strict=True):
        m = summary["medians"][arm]
        times.append(
            f"| {label} | {m['forward_ms']:.2f} | {m['backward_ms']:.2f} | "
            f"{m['wall_ms']:.2f} | {m['counter_w']:.1f} | "
            f"{m['median_end_activity']:g}% | {m['peak_mib'] / 1024:.2f} |"
        )
    for i, j in combo.COMPARISONS:
        a, b = combo.ARMS[i], combo.ARMS[j]
        r = summary["effects"][a + "_to_" + b]
        lo, hi = r["omit_quartet_ms"]
        effects.append(
            f"| {labels[i]} → {labels[j]} | {r['less_time_pct']:.2f}% | "
            f"{r['median_saved_ms']:.2f} | {r['faster_rounds']}/16 | "
            f"{r['by_first_ms'][a]:.2f} / {r['by_first_ms'][b]:.2f} | "
            f"{lo:.2f} to {hi:.2f} |"
        )
    checks = row["checks"]
    exact = sum(
        all(part["different"] == 0 for part in c[arm].values())
        for arm in checks
        for c in checks[arm]
    )
    inside = sum(summary["within_repeat_max"].values())
    timed = row["samples"][combo.META["warmup_rounds"] :]
    elapsed = {k: sum(r[k]["wall_ms"] for r in timed) for k in combo.ARMS}
    old, new = elapsed["installed"], elapsed["both"]
    losses = [
        r["both"] for r in timed if r["both"]["wall_ms"] >= r["installed"]["wall_ms"]
    ]
    forwards = ", ".join(f"{r['forward_ms']:.1f}" for r in losses)
    tail = (
        f" In the {len(losses)} rounds where both changes together did not "
        f"beat the installed arm, forward times were {forwards} ms against "
        f"a median of {summary['medians']['both']['forward_ms']:.1f} ms."
        if losses
        else ""
    )
    return [
        "## How much does each change add to the other?",
        "",
        f"[Job {job}]({path.name}) ran the same synthetic 48-block pass on one "
        "H100, varying the width-32 attention kernels and width-128 multiplication "
        "projections independently. Each variant occupied each timing position "
        "once per four rounds. The installed control used neither set of hooks. "
        "Units and timing boundaries match the preceding table.",
        "",
        f"**Throughput across all {len(timed)} rounds increased "
        f"{100 * (old / new - 1):.2f}%** with both changes. Elapsed time fell "
        f"from {old / 1000:.3f} to {new / 1000:.3f} seconds.{tail}",
        "",
        "| Arm | Forward | Backward | Wall | W | End activity | Peak GiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *times,
        "",
        "| Comparison | Less time | Saved ms | Wins | By order (ms) | Omit four (ms) |",
        "|---|---:|---:|---:|---:|---:|",
        *effects,
        "",
        "Percent reductions use median wall times. Saved ms use the median of "
        "paired differences. Order shows the first variant timed first, then "
        "the second timed first. The last column drops one balanced group at a time.",
        "",
        f"The median interaction was {summary['median_interaction_ms']:+.2f} ms. "
        "Positive values mean that the combined saving exceeded the sum of the "
        "individual savings within a round. "
        f"{exact}/6 checks matched both outputs and all 2,738 gradients bitwise. "
        f"{inside}/3 changes stayed within the repeated control maxima for both "
        "gradient groups. The two draws per change repeat across arms. "
        "Training also includes input waits, additional passes and communication.",
        "",
    ]


def diagnostic():
    from scripts.openbind.profiling import tpf_stack_trace as trace

    path = card.ROOT / "tpf-stack-trace-768.json"
    if not path.exists():
        return []
    row = card.read(path)
    job = row.pop("job_id")
    require(
        type(job) is int
        and job == 9785
        and row.pop("experiment") == "tpf-stack-trace"
        and row.pop("manifest_sha256")
        == "4c370d171933a0a4a13e998b36b128e38272736ac82e44c2db5f2766afcf479e"
    )
    summary = trace.validate(row)["summary"]
    times = row["payload"]["summary"]["medians"]
    table = []
    for arm, label in zip(
        trace.combo.ARMS,
        ("Installed", "Attention", "Multiplication", "Both"),
        strict=True,
    ):
        r = summary[arm]
        table.append(
            f"| {label} | {r['samples']} | {r['mean_activity']:.1f}% | "
            f"{r['full_pct']:.1f}% | {r['full_high_pct']:.1f}% | "
            f"{times[arm]['counter_w']:.1f} | {r['gauge_w']:.1f} | "
            f"{r['slow_forwards']} | {r['slow_with_gc2']} | "
            f"{r['passes_with_gc2']} |"
        )
    gain = 100 * (summary["installed"]["wall_ms"] / summary["both"]["wall_ms"] - 1)
    return [
        "## How often was the GPU fully active?",
        "",
        f"[Diagnostic repeat {job}]({path.name}) sampled the assigned H100 "
        "throughout each of 16 measured passes per arm. The observer used "
        "a nominal 100 ms interval. Activity and gauge averages weight each "
        "sample by time. Full means 100% activity. High means full activity "
        "at 630 W or more. Counter watts use the board energy delta over "
        "all passes. The power limit was 700 W.",
        "",
        "| Arm | Samples | Active | Full | High | Counter W | Gauge W | Slow "
        "| Slow with GC | Passes with GC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "Slow counts forwards at least 100 ms above the median for that arm. "
        "GC counts a generation-two Python collection during the measured "
        "forward or backward. Overlap alone cannot establish causation. "
        "NVML averages over its own sampling windows and can miss brief gaps. "
        f"Throughput with both changes was {gain:+.2f}% relative to the "
        "installed control in this diagnostic. Keep the earlier comparison "
        "as the primary timing result.",
        "",
        *order_check(row),
    ]


def order_check(first):
    """Pool elapsed time across the two schedules, with every pause included."""
    from scripts.openbind.profiling import tpf_stack_swap as swap

    path = card.ROOT / "tpf-stack-swap-768.json"
    if not path.exists():
        return []
    second = card.read(path)
    job = second.pop("job_id")
    require(
        type(job) is int
        and job == 9786
        and second.pop("experiment") == "tpf-stack-swap"
        and second.pop("manifest_sha256")
        == "e524fa53b0da0826a4497d9e4e6a0c4a0948d30691a30451b190f0b2e6d2687a"
    )
    swap.validate(second)
    arms = ("installed", "both")
    table = []
    runs = (first, second)
    for number, run in zip((9785, job), runs, strict=True):
        summary = run["summary"]
        for arm in arms:
            rec = summary[arm]
            stamps = []
            for w in run["windows"][8:]:
                if w["arm"] != arm or not w["gc2"]:
                    continue
                draw = run["payload"]["samples"][w["round"]]
                stamps.append(f"{draw['seed']} / {1 + draw['order'].index(arm)}")
            table.append(
                f"| {number} | {arm} | {rec['wall_ms'] / 1000:.3f} | "
                f"{rec['mean_activity']:.2f}% | "
                f"{run['payload']['summary']['medians'][arm]['counter_w']:.1f} | "
                f"{rec['slow_forwards']} | {rec['gc2_ms']:.0f} | "
                f"{', '.join(stamps) or '—'} |"
            )

    def rate(r):
        return 100 * (
            r["summary"]["installed"]["wall_ms"] / r["summary"]["both"]["wall_ms"] - 1
        )

    old, new = [sum(r["summary"][k]["wall_ms"] for r in runs) for k in arms]
    order_values = [rate(r) for r in runs]
    pooled = []
    for arm in arms:
        passes = [r[arm] for run in runs for r in run["payload"]["samples"][2:]]
        counter = sum(p["energy_mj"] for p in passes) / sum(
            p["energy_ms"] for p in passes
        )
        t = sum(p["wall_ms"] for p in passes)
        observations = [run["summary"][arm] for run in runs]
        activity, full, high = [
            sum(o[m] * o["wall_ms"] for o in observations) / t
            for m in ("mean_activity", "full_pct", "full_high_pct")
        ]
        pooled.append(
            f"| {arm} | {activity:.2f}% | {full:.2f}% | {high:.2f}% | {counter:.1f} |"
        )
    exact = sum(
        all(part["different"] == 0 for part in result[arm].values())
        for run in runs
        for arm, checks in run["payload"]["checks"].items()
        for result in checks
    )
    # Twice-observed draw seeds are one group, including both timing positions.
    gaps = []
    for i in range(2, 18):
        elapsed = [
            sum(r["payload"]["samples"][i][k]["wall_ms"] for r in runs) for k in arms
        ]
        gaps.append((old - elapsed[0]) / (new - elapsed[1]))
    return [
        "## How sensitive is throughput to timing order?",
        "",
        f"[Job {job}]({path.name}) exchanged the positions of the installed "
        "and combined variants in every timed round. The two warmup rounds "
        "and the other two variants retained their original positions. "
        "The last column identifies the synthetic draw and position in the "
        "round for any generation-two collection.",
        "",
        "| Job | Arm | Total s | Active | Counter W | Slow | GC ms | Draw / position |",
        "|---|---|---:|---:|---:|---:|---:|---|",
        *table,
        "",
        f"Throughput changed by {order_values[0]:+.2f}% and {order_values[1]:+.2f}% "
        f"in the two orders. Counting all 32 passes per arm gives "
        f"{old / 1000:.3f} → {new / 1000:.3f} s and "
        f"**{100 * (old / new - 1):+.2f}% throughput**. "
        "Omitting the same draw from both schedules in turn gives "
        f"{100 * (min(gaps) - 1):+.2f}% to {100 * (max(gaps) - 1):+.2f}%. "
        "These diagnostics share inputs and do not measure training throughput.",
        "",
        "| Pooled arm | Active | Full | Full and ≥630 W | Counter W |",
        "|---|---:|---:|---:|---:|",
        *pooled,
        "",
        f"{exact}/12 numerical checks matched both outputs and all gradients "
        "bitwise. Each run repeats the same two draws for each of three "
        "changes. The pooled activity values weight passes by duration.",
        "",
    ]


def matched(spec, label):
    record = card.read(card.ROOT / f"{spec.timing}.json")
    blocks = card.read(card.ROOT / f"{spec.timing}-blocks.json")
    a, b = card.timing(spec, 768, record)
    paired_blocks.verify(blocks, record)
    independent = spec in (card.SEED_TRI, card.SEED_DUAL, card.SEED_OVERLAP)
    require(a.tokens == b.tokens == (820614 if independent else WORK[768]))
    counts = [record[key]["preclip"] for key in spec.roles]
    for c in counts:
        require(
            c["count"] == 1600
            and c["threshold"] == 10
            and type(c["above_threshold"]) is int
            and 0 <= c["above_threshold"] <= c["count"]
        )
    ledger_rows = card.read(card.ROOT / card.ALLOCATIONS)["jobs"]
    paid = []
    for job, key in zip(spec.jobs, spec.roles, strict=True):
        (row,) = [r for r in ledger_rows if r["job"] == job]
        require(
            row["ranks"] == 8 and row["elapsed_s"] > record[key]["all_updates_seconds"]
        )
        paid.append(row["elapsed_s"])
    gain = (
        f"| [{label}]({spec.timing}.json) | {spec.jobs[0]} → {spec.jobs[1]} "
        f"| {a.seconds:.4f} → {b.seconds:.4f} "
        f"| {100 * (a.seconds / b.seconds - 1):+.2f}% "
        f"| [{blocks['faster_blocks']}/12]({spec.timing}-blocks.json) "
        f"| {100 * (paid[0] / paid[1] - 1):+.2f}% "
        f"| {counts[0]['above_threshold']} → {counts[1]['above_threshold']} |"
    )
    busy = (a.seconds * a.gpu - b.seconds * b.gpu) * 10
    idle = 1000 * (a.seconds - b.seconds) - busy
    activity = (
        f"| {label} | {a.gpu:.2f}% → {b.gpu:.2f}% "
        f"| {a.watts:.0f} → {b.watts:.0f} "
        f"| {100 * a.hits / a.samples:.1f}% → {100 * b.hits / b.samples:.1f}% "
        f"| {busy:+.1f} | {idle:+.1f} |"
    )
    return gain, activity


def dual_live():
    """The replay is a prerequisite for timing, never a timing sample."""
    from scripts.openbind.profiling import tpf_dual_pair as dual

    path = card.ROOT / "tpf-dual-live-768.json"
    if not path.exists():
        return []
    dual.prior()
    return [
        "## Can both changes run on the same training inputs?",
        "",
        f"Yes. [Job {dual.SMOKE}]({path.name}) replayed five updates on eight "
        "H100s. Both operations passed their comparisons across all 40 draws. "
        "Each covered 14,976 forwards. The attention change also passed 4,160 "
        "backward comparisons. Multiplication retained the installed backward. "
        "All 34,112 random-state checks and 6,240 gradient checks passed. "
        "The installed implementation supplied the training outputs throughout "
        "this replay. The separate timing tests below measure throughput.",
        "",
    ]


def repeat_summary():
    """Pool equal work within each comparison before comparing throughput."""
    control, trial, wins = 0.0, 0.0, 0
    for spec in (card.DUAL, card.SEED_DUAL):
        data = card.read(card.ROOT / f"{spec.timing}.json")
        a, b = card.timing(spec, 768, data)
        blocks = card.read(card.ROOT / f"{spec.timing}-blocks.json")
        paired_blocks.verify(blocks, data)
        require(a.tokens == b.tokens and data["timed_updates"] == 180)
        control += data["original"]["timed_seconds"]
        trial += data["tiles"]["timed_seconds"]
        wins += blocks["faster_blocks"]
    out = [
        "",
        "## Did the combined changes repeat?",
        "",
        f"Across 360 timed updates per arm, throughput changed by "
        f"**{100 * (control / trial - 1):+.2f}%**. "
        f"The trial won {wins}/24 blocks. Seed 43 put the installed control "
        "first. Both the input schedule and the job order changed, so the "
        "two runs cannot isolate an order effect.",
    ]
    if (card.ROOT / "tpf-dual-seed43-768-clock.json").exists():
        out.extend(
            [
                "",
                "The [repeat startup breakdown](tpf-dual-seed43-768-clock.md) "
                "includes compilation on the trial alone.",
            ]
        )
    if (card.ROOT / "tpf-dual-seed43-768-power.json").exists():
        from scripts.openbind.profiling import tpf_dual_power as boards

        data = boards.validate(
            card.read(card.ROOT / "tpf-dual-seed43-768-power.json"), seed43=True
        )
        groups = [boards.summarize(data, i, seed43=True) for i in range(4)]
        r = groups[2]
        a, b = r["original"], r["tiles"]
        out.extend(
            [
                "",
                f"On [seed 43](tpf-dual-seed43-768-power.md), the trial won "
                f"{sum(x['wins'] for x in groups)}/180 updates by mean rank time. "
                f"For the {r['n']} two-recycle updates, activity was "
                f"{a['active']:.2f}% → {b['active']:.2f}% and estimated idle time "
                f"{1000 * a['idle']:.0f} → {1000 * b['idle']:.0f} ms. "
                "The first seed showed 725 → 901 ms in that group.",
            ]
        )
    spec = card.SEED_DUAL
    path = card.ROOT / spec.quality
    if path.exists():
        panel = card.read(path)
        card.panel(spec, 768, panel)
        (result,) = panel["pairs"]
        selected, rmsd = result["selection"], result["rmsd"]
        out.extend(
            [
                "",
                f"[Seed 43 checkpoint comparison]({path.name}). "
                f"Mean selection {selected['original']:.6f} → {selected['tiles']:.6f}, "
                f"mean RMSD {rmsd['original']:.6f} → {rmsd['tiles']:.6f}. "
                "Two training seeds are a limited quality screen.",
            ]
        )
    return out


def concurrent_repeat():
    """Add elapsed seconds across schedules, retaining both cold starts."""
    from scripts.openbind.profiling import power_activity

    ledger_rows = card.allocations(card.ROOT)
    wins = 0
    totals = {}
    for spec, tokens in ((card.OVERLAP, WORK[768]), (card.SEED_OVERLAP, 820614)):
        record = card.read(card.ROOT / f"{spec.timing}.json")
        arms = card.timing(spec, 768, record)
        blocks = card.read(card.ROOT / f"{spec.timing}-blocks.json")
        paired_blocks.verify(blocks, record)
        require(record["timed_updates"] == 180 and record["updates"] == 200)
        require(card.allocation_line(spec, record, ledger_rows.copy()))
        wins += blocks["faster_blocks"]
        for role, arm, job in zip(spec.roles, arms, spec.jobs, strict=True):
            require(arm.tokens == tokens)
            meter = power_activity.row(768, 8, spec.timing, record[role], arm)
            t = record[role]["timed_seconds"]
            part = dict(
                timed=t,
                updates=record[role]["all_updates_seconds"],
                cold=ledger_rows[job]["elapsed_s"],
                work=arm.tokens,
                active=arm.gpu * t,
                joules=meter["counter"] * t,
            )
            acc = totals.setdefault(role, {})
            for key, value in part.items():
                acc[key] = acc.get(key, 0) + value
    a, b = totals["original"], totals["tiles"]
    require(a["work"] == b["work"])

    def gain(key):
        return 100 * (a[key] / b[key] - 1)

    def rates(key):
        return " → ".join(f"{r[key] / r['timed']:.1f}" for r in (a, b))

    out = [
        "",
        "## Does the cold start gain repeat?",
        "",
        "The installed control ran first on seed 43. Changing the order and "
        "the draw schedule together prevents separating their effects. Each "
        "trial paid for its own build. Summing time for equal work in each pair "
        f"gives **{gain('timed'):+.2f}% steady throughput** "
        f"({rates('work')} valid tokens/s, {wins}/24 faster blocks), "
        f"{gain('updates'):+.2f}% across 400 updates including warmup and "
        f"**{gain('cold'):+.2f}% including startup** "
        f"({a['cold']} → {b['cold']} s).",
        "",
        f"Over 360 timed updates per arm, duration-weighted activity was "
        f"{rates('active')}% and counter power was {rates('joules')} W/GPU. "
        "The table above uses gauge watts. Collective waits count as activity.",
    ]
    out.extend(concurrent_evidence())
    return out


def concurrent_evidence():
    from scripts.openbind.profiling import tpf_overlap_quality, tpf_overlap_seed_quality

    spec = card.SEED_OVERLAP
    out = []
    links = [
        f"[{label}]({spec.panel}-{suffix}.md)"
        for label, suffix in (
            ("Startup", "clock"),
            ("Power", "power"),
            ("Clipping", "clip"),
        )
        if (card.ROOT / f"{spec.panel}-{suffix}.md").exists()
    ]
    if links:
        out.extend(["", " · ".join(links)])
    path = card.ROOT / spec.quality
    if path.exists() or path.is_symlink():
        panel = card.read(path)
        record = card.read(card.ROOT / f"{spec.timing}.json")
        tpf_overlap_seed_quality.validate(panel, record, panel["quality_job"])
        selection, rmsd = card.panel(spec, 768, panel)
        deltas = [row["delta"] for row in panel["pairs"][0]["per_seed"]]
        omitted = [(sum(deltas) - d) / 4 for d in deltas]
        out.extend(
            [
                "",
                f"[Seed 43 checkpoint comparison]({spec.quality}) on the same four "
                f"targets. Selection changed by {selection:+.6f} and RMSD by "
                f"{rmsd:+.6f}. Selection improved on {sum(d > 0 for d in deltas)}/5 "
                "evaluation seeds. Omitting one evaluation seed at a time gives "
                f"{min(omitted):+.6f} to {max(omitted):+.6f}. These short runs "
                "cannot establish equivalent quality over a training schedule.",
            ]
        )
        first = card.ROOT / card.OVERLAP.quality
        if first.exists() or first.is_symlink():
            control = card.read(first)
            timing = card.read(card.ROOT / f"{card.OVERLAP.timing}.json")
            tpf_overlap_quality.validate(control, timing, control["quality_job"])
            a, b = card.panel(card.OVERLAP, 768, control)
            previous = control["pairs"][0]["per_seed"]
            by_seed = [
                (x["delta"] + y) / 2 for x, y in zip(previous, deltas, strict=True)
            ]
            gaps = [(sum(by_seed) - d) / 4 for d in by_seed]
            out.extend(
                [
                    "",
                    "Giving each training seed equal weight, the mean selection "
                    f"change was {(a + selection) / 2:+.6f} and the mean RMSD change "
                    f"was {(b + rmsd) / 2:+.6f}. Dropping the same evaluation seed "
                    "from both panels in turn gives selection changes of "
                    f"{min(gaps):+.6f} to {max(gaps):+.6f}. All panels use the same "
                    "four targets.",
                ]
            )
    return out


def concurrent_summary():
    """Distinguish cold allocation timing from the steady comparison."""
    spec = card.OVERLAP
    record = card.read(card.ROOT / f"{spec.timing}.json")
    a, b = card.timing(spec, 768, record)
    ledger_rows = card.allocations(card.ROOT)
    require(card.allocation_line(spec, record, ledger_rows.copy()))
    x, y = (ledger_rows[j]["elapsed_s"] for j in spec.jobs)
    saved = (
        record["original"]["all_updates_seconds"]
        - record["tiles"]["all_updates_seconds"]
    )
    out = [
        "",
        "## Can concurrent compilation pay for itself?",
        "",
        f"With [concurrent compilation]({spec.panel}-clock.md) the trial ran "
        f"first on seed 42. Steady throughput changed by "
        f"**{100 * (a.seconds / b.seconds - 1):+.2f}%**. The 200 updates saved "
        f"{saved:.2f} s. Other costs changed by {saved - (x - y):+.2f} s. "
        f"The complete allocations took {x} → {y} s "
        f"(**{100 * (x / y - 1):+.2f}%** throughput).",
        "",
        f"[Power and activity]({spec.panel}-power.md) cover the 180 timed updates. "
        f"[Clipping]({spec.panel}-clip.md) covers all 200. "
        f"[Combining these kernels with the faster optimizer runs]"
        f"({spec.panel}-transfer.md) remains a projection.",
    ]
    path = card.ROOT / spec.quality
    if path.exists() or path.is_symlink():
        from scripts.openbind.profiling import tpf_overlap_quality

        panel = card.read(path)
        tpf_overlap_quality.validate(panel, record, panel["quality_job"])
        select, rmsd = card.panel(spec, 768, panel)
        out.extend(
            [
                "",
                f"[Step-400 checkpoint panel]({spec.quality}) on four targets and "
                f"five evaluation seeds. Selection changed by {select:+.6f} "
                f"and RMSD by {rmsd:+.6f}. One training seed leaves quality uncertain.",
            ]
        )
    return out


def render(data):
    rows = compare(data)
    tests = [
        matched(card.JOINT, "Width-32 attention · seed 42"),
        matched(card.TRI, "Width-128 multiplication projections · seed 42"),
    ]
    repeat = (card.ROOT / f"{card.SEED_TRI.timing}.json").exists()
    if repeat:
        tests.append(
            matched(card.SEED_TRI, "Width-128 multiplication projections · seed 43")
        )
    combined = (card.ROOT / f"{card.DUAL.timing}.json").exists()
    if combined:
        tests.append(matched(card.DUAL, "Both changes · seed 42 · trial first"))
    combined_repeat = (card.ROOT / f"{card.SEED_DUAL.timing}.json").exists()
    if combined_repeat:
        require(combined)
        tests.append(matched(card.SEED_DUAL, "Both changes · seed 43 · control first"))
    concurrent = (card.ROOT / f"{card.OVERLAP.timing}.json").exists()
    if concurrent:
        tests.append(matched(card.OVERLAP, "Both changes · concurrent build · seed 42"))
    reversed_build = (card.ROOT / f"{card.SEED_OVERLAP.timing}.json").exists()
    if reversed_build:
        require(concurrent)
        tests.append(
            matched(card.SEED_OVERLAP, "Both changes · concurrent build · seed 43")
        )
    out = [
        "# Training throughput against historical TurboPairFormer",
        "",
        "One node with eight H100s per run. Each comparison covers the same number "
        "of updates. Timed throughput includes input waits over updates 221–400. "
        "All 200 includes warmup. The allocation also includes setup and validation, "
        "excluding queue time. Gains use the ratio of elapsed times for equal work.",
        "",
        "| Tokens | Jobs | Seconds/update | Timed gain | All 200 (s) | Gain "
        "| Allocation (s) | Gain |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    gauges = []
    comparisons = []
    allocation = card.allocations(card.ROOT)
    for crop, spec, jobs, depth in (
        (384, card.RETAINED_INDEX, (10060, 10061), 12),
        (768, card.INDEX_OPTIMIZER, (10012, 10013), 8),
    ):
        comparisons.append((crop, rows[crop]))
        record = card.read(card.ROOT / (spec.timing + ".json"))
        require(spec.jobs == jobs and record["depth"] == depth)
        latest = trial(crop, job=spec.jobs[1])
        require(all(job in allocation for job in spec.jobs))
        latest["elapsed"] = allocation[latest["job"]]["elapsed_s"]
        card.allocation_line(spec, record, allocation)
        require(180 * latest["seconds"] < latest["total"] < latest["elapsed"])
        comparisons.append((crop, (rows[crop][0], latest)))
    for crop, (a, b) in comparisons:
        parts = [f"| {crop} | {a['job']} → {b['job']} "]
        for key, fmt in (("seconds", ".4f"), ("total", ".1f"), ("elapsed", "d")):
            x, y = a[key], b[key]
            parts.append(f"| {x:{fmt}} → {y:{fmt}} | {100 * (x / y - 1):+.2f}% ")
        out.append("".join(parts) + "|")
        idle = [r["seconds"] * (1 - r["gpu"] / 100) for r in (a, b)]
        gauges.append(
            f"| {crop} | {b['job']} | {a['tokens']:,} "
            f"| {a['gpu']:.1f} → {b['gpu']:.1f}% "
            f"| {a['watts']:.0f} → {b['watts']:.0f} | {idle[0]:.2f} → {idle[1]:.2f} "
            f"| {a['peak']:.2f} → {b['peak']:.2f} |"
        )
    out.extend(
        [
            "",
            "| Crop | Trial | Timed tokens | Active | W per GPU "
            "| Estimated idle s/update | Peak GiB |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            *gauges,
            "",
            "Idle time estimates use one minus sampled GPU activity. Collective waits "
            "can count as activity. Watts are the timed gauge average. These metrics "
            "do not measure Tensor Core utilization.",
            "",
            "The [historical jobs](tpf-progress.json) used both TurboPairFormer "
            "operators at prefetch depth 8. [9569](zip-wide-12-suffix-gc-reverse.json) "
            "used cuEq for both triangle operators, depth 12 and retained activations. "
            "It increased memory and clipping "
            "against its own control. [10061](zip-index-384-retained-waits.md) "
            "kept retention and batched the indexing checks. "
            "[9626](stack-softmax-768-pair.json) and "
            "[10013](index-optimizer-768-interaction.md) kept depth 8 and still "
            "used TurboPairFormer in the trunk. Both 768 rows reuse the same "
            "baseline. Several components changed. "
            "Equal work counts alone cannot establish equal quality or isolate a "
            "specific kernel. Use the [matched pairs](scorecard.html) for attribution.",
            "",
            "## How fast were the individual operations?",
            "",
            "Median forward plus backward time at 768 tokens on one H100. "
            "Each round compared the installed TurboPairFormer package with "
            "the modified operation. The percentages measure reductions in "
            "call time. A training update includes other work.",
            "",
            "| Operation | Median ms | Less time | Faster rounds |",
            "|---|---:|---:|---:|",
            *isolated(),
            "",
            *full_stack(),
            *combined_stack(),
            *diagnostic(),
            *dual_live(),
            "## What changed when we replaced only selected TurboPairFormer calls?",
            "",
            "Each comparison at 768 tokens used eight H100s with a fresh "
            "control, depth 8, background delivery and the standard optimizer. "
            "Blocks cover 15 timed updates each. Clipped draws include all 1,600 "
            "rank updates per arm. Compare each trial with its own control.",
            "",
            "| Change | Jobs | Seconds/update | Timed gain | Faster blocks "
            "| Allocation gain | Clipped draws |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *(gain for gain, _ in tests),
            "",
            "| Change | Active | W per GPU | 100% active and ≥630 W "
            "| Active ms saved | Idle ms saved |",
            "|---|---:|---:|---:|---:|---:|",
            *(activity for _, activity in tests),
            "",
            "The joint threshold counts simultaneous readings as a fraction "
            "of all samples. The last two columns estimate time saved per "
            "GPU per update from the activity readings. A negative value "
            "means time increased. Tested separately on seed 42, both changes "
            "reduced estimated active time. Only multiplication also reduced "
            "estimated idle time.",
            "",
            "For the individual changes, both arms paid for a private build. "
            "On seed 42, charging compilation "
            "to the trial alone would erase the short-run gains on both "
            "[attention](stack-build-clock.md) and "
            "[multiplication](tpf-tri-768-clock.md) under the measured startup "
            "estimates. These trials used a different configuration from the fastest "
            "run. Timing alone cannot establish equivalent quality.",
        ]
    )
    if repeat:
        out.extend(
            [
                "",
                "On [seed 43](tpf-tri-seed43-768-clock.md), the multiplication "
                "trial also paid for compilation alongside its control. See the "
                "separate [clipping comparison](tpf-tri-seed43-768-clip.md) for "
                "the two schedules. Each seed used a different parent checkpoint "
                "and draw order. Both controls ran first.",
            ]
        )
    if combined:
        out.extend(
            [
                "",
                "In the first combined test the installed control ran second, with "
                "no extra build or custom hooks. Only the trial paid for both "
                "builds. The [startup breakdown](tpf-dual-768-clock.md) separates "
                "the measured cold allocation from an estimate with build reuse. "
                "The change in order and control overhead limits comparisons "
                "with the individual tests. See the [paired results](scorecard.html) "
                "for the checkpoint comparison.",
            ]
        )
        if (card.ROOT / "tpf-dual-768-power.json").exists():
            from scripts.openbind.profiling import tpf_dual_power as boards

            raw = boards.validate(card.read(card.ROOT / "tpf-dual-768-power.json"))
            groups = [boards.summarize(raw, i) for i in range(4)]
            wins = sum(r["wins"] for r in groups)
            savings = [
                1000 * (r["original"]["seconds"] - r["tiles"]["seconds"])
                for r in groups
            ]
            out.extend(
                [
                    "",
                    f"The [per-update measurements](tpf-dual-768-power.md) "
                    f"showed lower mean rank time for {wins}/180 updates. "
                    "At zero, one, two and three recycles the mean savings were "
                    + ", ".join(f"{x:.0f}" for x in savings)
                    + " ms respectively. All four groups improved. "
                    "Only the zero-recycle group saw higher GPU activity.",
                ]
            )
        path = card.ROOT / card.DUAL.quality
        if path.exists():
            quality = card.read(path)
            card.panel(card.DUAL, 768, quality)
            (result,) = quality["pairs"]
            selected, rmsd = result["selection"], result["rmsd"]
            out.extend(
                [
                    "",
                    f"[Checkpoint comparison]({path.name}) on four targets and "
                    "five paired evaluation seeds. Mean selection moved from "
                    f"{selected['original']:.6f} to {selected['tiles']:.6f}. "
                    f"Mean RMSD rose from {rmsd['original']:.6f} to "
                    f"{rmsd['tiles']:.6f}. Lower RMSD is better. Both differences "
                    "fall inside the [observed control spread](stack-panel.md). "
                    "This first comparison alone leaves quality equivalence open.",
                ]
            )
    if combined_repeat:
        out.extend(repeat_summary())
    if concurrent:
        out.extend(concurrent_summary())
    if reversed_build:
        out.extend(concurrent_repeat())
        if (card.ROOT / card.SEED_OVERLAP.quality).exists():
            from scripts.openbind.profiling import stack_repeats

            out.extend(
                [
                    "",
                    "## How sensitive are the concurrent results to the control?",
                    "",
                    "Each row reuses one of the two concurrent trials and substitutes "
                    "an earlier [standard optimizer control](stack-repeats-768.md) "
                    "on the same training seed. The controls differ in startup and "
                    "instrumentation. Only the two matched comparisons above measure "
                    "the effect including startup. Min ms is the smallest per-update "
                    "saving after removing two adjacent blocks.",
                    "",
                    "| Seed | Trial | Other control | Steady gain | Faster blocks "
                    "| Min ms | Δ selection ↑ | Δ RMSD ↓ | Δ active pp | Δ W/GPU |",
                    "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                    *stack_repeats.concurrent_controls(card.ROOT),
                ]
            )
    return "\n".join(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    for name in ("collect", "report"):
        group.add_argument("--" + name, action="store_true")
    args = cli.parse_args()
    if args.collect:
        data = collect(sys.stdin)
        compare(data)
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        print(render(json.load(sys.stdin, object_pairs_hook=unique)))


if __name__ == "__main__":
    main()
