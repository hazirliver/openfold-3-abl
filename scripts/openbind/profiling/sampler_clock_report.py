"""Measure the sampler together with preparation and the next synchronization."""

import argparse
import json
import sys
from statistics import fmean

from scripts.openbind.profiling import sampler_clock as clock
from scripts.openbind.profiling.hopper_checks import require, unique

# Exclusive durations. Include embedding and the first downstream alignment.
GROUP = (
    "transfer",
    "run_trunk",
    "_rollout",
    "sample_diffusion",
    "aux_embedding",
    "aux_heads",
    "post_rollout",
    "index_call",
)
ALL = tuple(range(1, 24))  # The first interval has no preceding exit.
SENSITIVITY = tuple(i for i in ALL if 221 + i not in (240, 241))
MS = 1_000_000


def reference(job=10007):
    entry = clock.entry
    raw = entry.audit.budget.card.read(entry.audit.ROOT / f"{entry.STEM}-{job}.json")
    data = entry.audit.reference(job)
    timing, _ = entry.phase.read(job)
    return dict(data, entry=entry.check(raw, job)["rank_ns"], windows=timing)


def replay_coverage(data):
    """Bind the first five decisions on each rank to the independent replay."""
    replay = clock.base.budget.card.read(clock.windows.ROOT / "sampler-768-smoke.json")
    require(clock.base.budget.digest(replay) == clock.PROOF)
    proof = clock.sampler_smoke.coverage(replay, 10039)
    require(proof["complete_coverage"] and data["job"] > proof["job"])
    coverage = clock.sampler_counts.validate(data["sampler"])
    for timed, checked in zip(data["sampler"], replay["sampler"], strict=True):
        for record, baseline in zip(timed[:5], checked, strict=True):
            row = record["proof"]
            reuse = baseline["reuse"]
            require(
                record["step"] == baseline["step"]
                and record["rank"] == baseline["rank"]
                and all(
                    row[k] == baseline[k]
                    for k in ("atoms", "mask", "transfer", "schedule")
                )
                and all(
                    row[k] == reuse[k]
                    for k in ("atom_hits", "encoder_hits", "decoder_hits")
                )
                and row["payload_bytes"] == reuse["atom_bytes"] + reuse["norm_bytes"]
            )
    return coverage


def offsets(data, i):
    return data["sensitivity"]["steps"][i]["stream"]["offset_ns"]


def work(data, names, i):
    matrix = data["windows"]["intervals_ns"]
    return [sum(matrix[k][i][r] for k in names) for r in range(8)]


def elapsed(data, i):
    """Exact last-arrival to last-arrival distance, reconstructed eight ways."""
    previous, current = offsets(data, i - 1), offsets(data, i)
    exits = data["partition"]["steps"][i - 1]["sync_ns"]
    totals = work(data, data["windows"]["intervals_ns"], i)
    times = [previous[r] + exits[r] + totals[r] - current[r] for r in range(8)]
    require(len(set(times)) == 1 and times[0] > 0)
    return times[0]


def exit_lag(data, i):
    """Last sync exit relative to the last arrival, allowing a rank change."""
    durations = data["partition"]["steps"][i]["sync_ns"]
    lag = max(t + dt for t, dt in zip(offsets(data, i), durations, strict=True))
    require(lag > 0)
    return lag


def through_sync(data, i):
    duration = elapsed(data, i) + exit_lag(data, i) - exit_lag(data, i - 1)
    require(duration > 0)
    return duration


def substitution(origin, other):
    """Substitute only selected spans, then reselect the latest rank."""
    require(len(origin) == len(other) == 8 and max(origin) == 0)
    return -max(a + b for a, b in zip(origin, other, strict=True))


def changes(control, trial, names, steps):
    """Forward and reverse substitutions expose sensitivity to the other work."""
    left, right, per_rank = [], [], []
    for i in steps:
        diff = [
            new - old
            for old, new in zip(
                work(control, names, i), work(trial, names, i), strict=True
            )
        ]
        left.append(substitution(offsets(control, i), diff))
        right.append(-substitution(offsets(trial, i), [-v for v in diff]))
        per_rank.append(-fmean(diff))
    return tuple(fmean(col) / MS for col in (per_rank, left, right))


def summary(data):
    a, b, host = zip(*(row for rank in data["entry"] for row in rank), strict=True)
    phases = data["windows"]["phases"]
    sampler = phases["sample_diffusion"]
    stream = sampler["seconds"] * 1e3 / 192
    require(abs((fmean(host) + fmean(b) - fmean(a)) / MS - stream) < 1e-6)
    return (
        f"| {data['job']} | {fmean(host) / MS:.2f} | {stream:.2f} | "
        f"{fmean(a) / MS:.2f} | {fmean(b) / MS:.2f} | {sampler['activity_pct']:.2f}% | "
        f"{sampler['watts']:.0f} W |"
    )


def telemetry(data):
    total = data["total"]
    sample = data["windows"]["phases"]["sample_diffusion"]
    return (
        f"| {data['job']} | {total['activity_pct']:.2f}% | {total['watts']:.1f} W | "
        f"{total['direct_w']:.1f} W | "
        f"{total['full_and_90pct']:,}/{total['samples']:,} | "
        f"{sample['direct_w']:.1f} W | "
        f"{sample['full_and_90pct']:,}/{sample['samples']:,} |"
    )


def activity(data):
    """Approximate active and idle time per GPU using each span's own clock."""
    sample = data["windows"]["phases"]["sample_diffusion"]
    cells = []
    for row in (sample, data["total"]):
        mean_ms = row["seconds"] * 1000 / (24 * 8)
        active = mean_ms * row["activity_pct"] / 100
        cells.extend((active, mean_ms - active))
    return f"| {data['job']} | " + " | ".join(f"{v:.2f}" for v in cells) + " |"


def phase_usage(data):
    """Partition board time, energy and joint samples over the same intervals."""
    windows = data["windows"]
    phases = windows["phases"]
    groups = {
        "Sampler": ["sample_diffusion"],
        "Preparation and downstream work": sorted(set(GROUP) - {"sample_diffusion"}),
        "PairFormer": ["pairformer_stack"],
        "Backward": ["backward"],
        "Gradient synchronization": ["_sync_and_average_grads"],
    }
    named = [k for names in groups.values() for k in names]
    require(len(named) == len(set(named)) and set(named) < phases.keys())
    groups["Other work"] = sorted(set(phases) - set(named))
    total = data["total"]
    rows = {}
    for label, names in groups.items():
        seconds = sum(phases[k]["seconds"] for k in names)
        joules = sum(phases[k]["joules"] for k in names)
        active = sum(
            phases[k]["seconds"] * phases[k]["activity_pct"] / 100 for k in names
        )
        idle = [
            sum(
                phases[k]["alignment_seconds"] - windows["active_s"][k][i]
                for k in names
            )
            for i in range(3)
        ]
        rows[label] = dict(
            ms=1000 * seconds / 192,
            watts=joules / seconds,
            pct=100 * active / seconds,
            idle=1000 * (seconds - active) / 192,
            low=1000 * min(idle) / 192,
            high=1000 * max(idle) / 192,
            joint=sum(phases[k]["full_and_90pct"] for k in names),
            count=sum(phases[k]["samples"] for k in names),
        )
    require(
        sum(v["joint"] for v in rows.values()) == total["full_and_90pct"]
        and sum(v["count"] for v in rows.values()) == total["samples"]
        and abs(sum(v["ms"] for v in rows.values()) * 192 / 1000 - total["seconds"])
        < 1e-6
    )
    return rows


def phase_table(control, trial):
    old, new = map(phase_usage, (control, trial))
    lines = [
        "## Where GPU time changed",
        "",
        "Each row covers a disjoint share of board time. Values show control → "
        "trial. The last column shifts the activity sensor by one sampling period "
        "in either direction on the same covered intervals. Bounds allow different "
        "shifts in the two jobs. Positive values mean less idle time in the trial.",
        "",
        "| Phase | ms/GPU | Active % | Counter W | Joint | Idle ms | "
        "Idle ms saved, shifted |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, a in old.items():
        b = new[name]
        lines.append(
            f"| {name} | {a['ms']:.1f} → {b['ms']:.1f} | "
            f"{a['pct']:.1f} → {b['pct']:.1f} | {a['watts']:.0f} → {b['watts']:.0f} | "
            f"{a['joint']}/{a['count']} → {b['joint']}/{b['count']} | "
            f"{a['idle']:.1f} → {b['idle']:.1f} | "
            f"{a['low'] - b['high']:+.1f} to {a['high'] - b['low']:+.1f} |"
        )
    return lines


def headroom(control, trial):
    """Compare savings against the 1% target for the same clean training core."""
    card = clock.base.budget.card
    spec = card.INDEX_ADDS
    row = card.read(clock.windows.ROOT / (spec.timing + ".json"))
    _, clean = card.timing(spec, 768, row, root=clock.windows.ROOT)
    require(spec.jobs[1] == 9981 and clean.tokens == 810930)
    needed = 1000 * clean.seconds / 101
    lines = [
        "## Sensitivity of the sampler estimate",
        "",
        f"At the [9981 training rate]({spec.timing}.json) of {clean.seconds:.5f} "
        f"s/update, a 1% throughput gain requires **{needed:.2f} ms** saved per "
        "update. Use sampling, preparation and downstream work together. "
        "The range below removes one more interval at a time and covers both "
        "choices of rank offsets. It measures sensitivity to individual intervals "
        "and other work on each rank.",
        "",
        "| Intervals | Lower estimate ms | Upper estimate ms | Omit one more, ms |",
        "|---:|---:|---:|---:|",
    ]
    for steps in (ALL, SENSITIVITY):
        _, left, right = changes(control, trial, GROUP, steps)
        omitted = [
            saved
            for i in steps
            for saved in changes(
                control, trial, GROUP, tuple(j for j in steps if j != i)
            )[1:]
        ]
        lines.append(
            f"| {len(steps)} | {min(left, right):.2f} | {max(left, right):.2f} | "
            f"{min(omitted):.2f} to {max(omitted):.2f} |"
        )
    return lines


def comparison(control, trial):
    rows = [
        "| Job | Host ms | Stream ms | Entry delay ms | Exit delay ms | "
        "Sampler active | Counter power |",
        "|---|---:|---:|---:|---:|---:|---:|",
        summary(control),
        summary(trial),
        "",
        "| Job | Overall active | Counter power | Direct power | Overall joint | "
        "Sampler direct power | Sampler joint |",
        "|---|---:|---:|---:|---:|---:|---:|",
        telemetry(control),
        telemetry(trial),
        "",
        "Power from energy counters and direct sensor readings can differ on "
        "short phases. Joint counts readings with 100% GPU activity and at "
        "least 630 W of direct power on the same GPU. Whole-window readings "
        "include collective waits. These observations cover 24 updates on "
        "eight GPUs and do not measure Tensor Core utilization.",
        "",
        "| Job | Sampler active ms | Sampler idle ms | Overall active ms | "
        "Overall idle ms |",
        "|---|---:|---:|---:|---:|",
        activity(control),
        activity(trial),
        "",
        "These estimates multiply mean wall time per GPU per update by the "
        "sampled activity or inactivity fraction. Sampler time is part of the "
        "overall time. Idle periods can overlap useful work on other ranks.",
        "",
        "Positive values below mean less time in the second job. The two "
        "substitutions replace only the named spans on matching ranks and "
        "reselect the last arrival, holding other work fixed first in the "
        "control, then in the trial. These are estimates. Rows overlap.",
        "",
        "| Intervals | Included spans | Mean ms/GPU saved | Control offsets ms | "
        "Trial offsets ms |",
        "|---:|---|---:|---:|---:|",
    ]
    for steps in (ALL, SENSITIVITY):
        for name, labels in (
            ("Sampling only", ("sample_diffusion",)),
            ("Sampling, preparation and downstream work", GROUP),
            (
                "All work outside gradient synchronization",
                tuple(control["windows"]["intervals_ns"]),
            ),
        ):
            mean, forward, reverse = changes(control, trial, labels, steps)
            rows.append(
                f"| {len(steps)} | {name} | {mean:.2f} | "
                f"{forward:.2f} | {reverse:.2f} |"
            )
    rows += [
        "",
        "## Time between successive gradient synchronizations",
        "",
        "Last arrival to last arrival includes the previous synchronization. "
        "Last exit to last exit includes the current synchronization, including "
        "the final one at update 244. The latest rank can change at either "
        "boundary. Both measurements include unrelated work. The 21-interval "
        "sensitivity omits intervals ending at 240 and 241 due to the "
        "recorded sync tail in 10007.",
        "",
        "| Intervals | Boundary | Control ms | Trial ms | Saved | Faster |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for steps in (ALL, SENSITIVITY):
        for label, measure in (("Last arrival", elapsed), ("Last exit", through_sync)):
            left, right = [
                [measure(data, i) for i in steps] for data in (control, trial)
            ]
            delta = [a - b for a, b in zip(left, right, strict=True)]
            rows.append(
                f"| {len(steps)} | {label} | {fmean(left) / MS:.2f} | "
                f"{fmean(right) / MS:.2f} | **{fmean(delta) / MS:+.2f} ms** | "
                f"{sum(t > 0 for t in delta)}/{len(steps)} |"
            )
    rows += [
        "",
        "Preparation and downstream work include the exclusive transfer, "
        "trunk input, parent rollout, sampler, auxiliary heads, alignment "
        "and indexing intervals. The host and CUDA clocks cover 24 updates "
        "on eight ranks. Check the exit delay for work carried into the next "
        "phase. Only a clean matched pair can establish a training gain.",
        "",
        *headroom(control, trial),
        "",
        *phase_table(control, trial),
    ]
    return "\n".join(rows)


def report(data, job):
    clock.validate(data, job)
    coverage = replay_coverage(data)
    return "\n".join(
        [
            "# Sampling with checked input packing and reuse",
            "",
            "The first 40 rank updates matched [replay 10039](sampler-768-smoke.json) "
            "on atom counts, mask and transfer decisions, schedule usage, cache "
            "hits and payload. The timing path has no output replay.",
            "",
            f"Across 44 updates trial {job} had {coverage['indexed']} indexed "
            f"broadcasts, {coverage['fallbacks']} fallback calls, "
            f"{coverage.get('mask_omitted', 0)} mask omissions, "
            f"{coverage['builds']} schedule builds and {coverage['hits']} cache hits. "
            "Atom, encoder norm and decoder norm hits were "
            f"{coverage['atom_hits']:,}, {coverage['encoder_hits']:,} and "
            f"{coverage['decoder_hits']:,}. The largest cache held "
            f"{coverage['max_bytes'] / 2**20:.2f} MiB excluding allocator overhead.",
            "",
            f"Timing compares the last 24 updates of 10007 and {job}.",
            "",
            comparison(reference(), data),
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=int)
    print(
        report(json.load(sys.stdin, object_pairs_hook=unique), parser.parse_args().job)
    )
