"""Compare the short sampler clocks and a separate collection observer offline."""

from collections import Counter
from hashlib import sha256
from statistics import fmean
from typing import NamedTuple

from scripts.openbind.profiling import gc768_probe as gc
from scripts.openbind.profiling import (
    index_adds_power,
    sampler_clock,
    stack_step_collectives,
    trainer_cadence,
)
from scripts.openbind.profiling import sampler_clock_report as clock
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.sampler_clock_report import ALL, MS

ROOT = sampler_clock.windows.ROOT
CARD = sampler_clock.base.budget.card
GC_PIN = "de29ae14c88780c60639e90c2d92bbd088feeb46dccbf45d481149798f6ea129"
TRIAL = 10040
JOBS = (9718, 9723, 10007, TRIAL)


class Event(NamedTuple):
    job: int
    i: int  # Interval ending at update 221+i.
    rank: int
    phase: str
    ns: int


def sources():
    cases = {job: clock.reference(job) for job in JOBS[:-1]}
    trial = CARD.read(ROOT / "sampler-768-clock.json")
    sampler_clock.validate(trial, TRIAL)
    clock.replay_coverage(trial)
    cases[TRIAL] = trial
    require(all(row["job"] == job for job, row in cases.items()))
    return cases


def events(cases, cutoff=500, *, second=False):
    """Screen exclusive spans at fixed step, rank and phase. Keep gaps separate."""
    grids = {j: v["windows"]["intervals_ns"] for j, v in cases.items()}
    names = grids[TRIAL].keys()
    require(tuple(cases) == JOBS and all(m.keys() == names for m in grids.values()))
    flagged, gaps = [], []
    for i in ALL:
        for rank in range(8):
            for name in sorted(names):
                values = {j: m[name][i][rank] for j, m in grids.items()}
                baseline = sorted(values.values())[int(second)]
                target = gaps if name == "unassigned" else flagged
                for job, ns in values.items():
                    if ns - baseline > cutoff * MS:
                        target.append(Event(job, i, rank, name, ns - baseline))
            for job, data in cases.items():
                lag = clock.offsets(data, i)[rank]
                lag += data["partition"]["steps"][i]["sync_ns"][rank]
                if lag > cutoff * MS:
                    flagged.append(Event(job, i, rank, "sync exit", lag))
    return flagged, gaps


def cadence():
    """Use the phase learned on clean job 9981, without fitting these short runs."""
    name = "index-adds-768-power.json"
    data = trainer_cadence._read(name, index_adds_power.check)
    spec = CARD.INDEX_ADDS
    _, trial = trainer_cadence._pair(data, name, spec.roles, spec.jobs, 42, 8)
    require(trial.job == 9981)
    return trial.phase


def marked(phase):
    period = trainer_cadence.PERIOD
    return {i for i in ALL if abs((i - phase + period / 2) % period - period / 2) < 2}


def collections():
    path = ROOT / "trainer-gc-768.json"
    require(sha256(path.read_bytes()).hexdigest() == GC_PIN)
    data = gc.validate(CARD.read(path), 9956)
    total = sum(rank["ns"] for rank in data["ranks"])
    count = sum(rank["timed_counts"][2] for rank in data["ranks"])
    require(count > 0 and not any(rank["tail_ns"] for rank in data["ranks"]))
    overlap = {
        i
        for i, row in enumerate(data["steps"])
        if any(c[2] + c[7] for c in row["ranks"])
    }
    require(overlap <= set(ALL))
    return count, total / count / MS, overlap


def savings(a, b, indices):
    """Compare complete intervals as measured, without subtracting events."""
    require(indices and set(indices) <= set(ALL))
    arrival = [clock.elapsed(a, i) - clock.elapsed(b, i) for i in indices]
    end = [clock.through_sync(a, i) - clock.through_sync(b, i) for i in indices]
    return fmean(arrival) / MS, fmean(end) / MS, sum(dt > 0 for dt in end)


def event_table(cases):
    lines = [
        "| Reference | Cutoff ms | 9718 | 9723 | 10007 | 10040 | Twice per rank |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for second in (False, True):
        for limit in (400, 500, 600):
            found, _ = events(cases, limit, second=second)
            counts = Counter(e.job for e in found)
            pairs = Counter((e.job, e.rank) for e in found)
            label = "Second fastest" if second else "Fastest"
            cells = " | ".join(str(counts[j]) for j in JOBS)
            twice = sum(n == 2 for n in pairs.values())
            lines.append(f"| {label} | {limit} | {cells} | {twice}/32 |")
    return lines


def trace_context():
    trace = stack_step_collectives.validate(
        CARD.read(ROOT / "stack-step-collectives.json")
    )
    timings = [row[-1] for row in trace["events"] if row[4] == "broadcast"]
    return (
        "A separate [rank 0 trace from job 9359](stack-step-collectives.json) "
        "shows one NCCL broadcast issued between EMA and the input wait in each "
        "of five windows, plus six all-reduces during gradient synchronization. "
        f"The broadcasts took {min(timings) / 1000:.0f}–{max(timings) / 1000:.0f} µs "
        f"each on that GPU ({sum(timings) / MS:.3f} ms total). This shows where "
        "ranks could wait for each other. It cannot tell us how long other "
        "ranks waited in the four profiles above."
    )


def report():
    cases = sources()
    a, b = cases[10007], cases[TRIAL]
    found, gaps = events(cases)
    by_step = {e.i for e in found}
    distances = Counter()
    for job in JOBS:
        for rank in range(8):
            times = sorted(e.i for e in found if e.job == job and e.rank == rank)
            if len(times) == 2:
                distances[times[1] - times[0]] += 1
    spacing = ", ".join(
        f"{k} updates for {n} pairs" for k, n in sorted(distances.items())
    )
    phase = cadence()
    peaks = marked(phase)
    shifted = marked(phase + trainer_cadence.PERIOD / 2)
    count, mean, gc_steps = collections()
    lines = [
        "# Large delays around the H3 sampler comparison",
        "",
        "For each of 23 intervals ending at updates 222–244, compare each named "
        "phase on each rank with its fastest time at that position across four "
        "profiles. Count excesses strictly above the cutoff. For synchronization "
        "count exits later than the cutoff after the final arrival. Track "
        "unassigned time separately because ranks may wait for one another.",
        "",
        *event_table(cases),
        "",
        "Second fastest drops the shortest phase time at each position. "
        "At 500 ms with the fastest reference, the intervals between flags "
        f"on the same rank in the same job were {spacing}. The profiles "
        "differ in indexing, additions and sampler execution. A long phase "
        "does not identify a slow kernel or the cause of a host delay.",
        "",
        "| Job | 222–233 | 234–244 | PairFormer | Sampler | Other |",
        "|---|---|---|---:|---:|---:|",
    ]
    for job in JOBS:
        hits = [e for e in found if e.job == job]
        file = "sampler-768-clock" if job == TRIAL else f"index-phase-windows-{job}"
        counts = Counter(e.phase for e in hits)
        pf, sample = counts["pairformer_stack"], counts["sample_diffusion"]
        waves = []
        for late in (False, True):
            freq = Counter(221 + e.i for e in hits if (e.i > 12) == late)
            waves.append(", ".join(f"{i}×{n}" for i, n in sorted(freq.items())))
        lines.append(
            f"| [{job}]({file}.json) | {' | '.join(waves)} | "
            f"{pf} | {sample} | {len(hits) - pf - sample} |"
        )
    lines += [
        "",
        "Entries show update × flag count. Positive savings below favor "
        "10040 over 10007. Each endpoint independently selects the last rank. "
        "The largest phase difference compares that trial arrival rank to the "
        "same rank in 10007. It need not equal the wall time change.",
        "",
        "| Update | Last arrival rank | Arrival saved ms | Exit saved ms | "
        "Largest phase difference, ms |",
        "|---:|---|---:|---:|---|",
    ]
    for i in sorted(by_step):
        old, new = (clock.offsets(row, i).index(0) for row in (a, b))
        left, right = (row["windows"]["intervals_ns"] for row in (a, b))
        diff = {k: (left[k][i][new] - right[k][i][new]) / MS for k in left}
        name = max(diff, key=lambda k: abs(diff[k]))
        arr, end, _ = savings(a, b, [i])
        lines.append(
            f"| {221 + i} | {old} → {new} | {arr:+.1f} | {end:+.1f} | "
            f"`{name}` {diff[name]:+.1f} |"
        )
    lines += [
        "",
        "## Sensitivity to interval selection",
        "",
        f"The [13.5-update cadence](trainer-cadence-768.md) uses a phase of "
        f"{phase:.2f} updates from 221, fitted to steps 221–310 of "
        "[9981](index-adds-768-power.json). Steps strictly within two updates "
        "of a peak are marked. The shifted window moves the peaks half a cycle.",
        "",
        f"Separate [observer 9956](trainer-gc-768.md) measured {count} full "
        f"Python collections averaging {mean:.1f} ms of overlap. Only its "
        "affected step numbers are used below. No collection time has been "
        "subtracted from any job. The four clocks have no collection observer.",
        "",
        "| Intervals | Count | Flags | Arrival saved ms | Exit saved ms | "
        "Faster exits |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, steps in [
        ("All", set(ALL)),
        ("Near peaks", peaks),
        ("Near shifted peaks", shifted),
        ("Outside peaks", set(ALL) - peaks),
        ("Outside flagged updates", set(ALL) - by_step),
        ("Outside 9956 overlaps", set(ALL) - gc_steps),
    ]:
        arr, end, wins = savings(a, b, steps)
        n = sum(e.i in steps for e in found)
        lines.append(
            f"| {label} | {len(steps)} | {n} | {arr:+.2f} | "
            f"{end:+.2f} | {wins}/{len(steps)} |"
        )
    lines += [
        "",
        "These exclusions change the mix of updates. Keep the full comparison "
        "for decisions. The [sampler report](sampler-768-clock.md) also "
        "accounts for preparation, following work and rank changes.",
        "",
        "## Unassigned time over 500 ms above the reference",
        "",
        "| Job | Step | Ranks | Extra ms per rank | Adjacent rank and phase |",
        "|---:|---:|---|---:|---|",
    ]
    coincident = 0
    groups = sorted({(e.job, e.i) for e in gaps})
    for job, i in groups:
        rows = [e for e in gaps if e.job == job and e.i == i]
        rank = min(e.rank for e in rows)
        extra = [e.ns / MS for e in rows]
        neighbor = [
            e
            for e in found
            if e.job == job
            and e.rank == rank - 1
            and e.i + (e.phase == "sync exit") == i
        ]
        if neighbor and [e.rank for e in rows] == list(range(rank, 8)):
            coincident += 1
        cell = ", ".join(f"{e.rank} `{e.phase}` at {221 + e.i}" for e in neighbor)
        ranks = ", ".join(str(e.rank) for e in rows)
        lines.append(
            f"| {job} | {221 + i} | {ranks} | "
            f"{min(extra):.0f}–{max(extra):.0f} | {cell} |"
        )
    lines += [
        "",
        f"In {coincident}/{len(groups)} groups the ranks through rank 7 form a "
        "continuous sequence with a flag on the preceding rank number, "
        "counting the prior sync exit for work after synchronization. "
        "This is consistent with a shared delay. Only a trace of host calls "
        "and dependencies could establish how it spread.",
        "",
        trace_context(),
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
