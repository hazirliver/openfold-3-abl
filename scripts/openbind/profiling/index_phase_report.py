"""Compare sampled activity and estimated exposure using registered phase windows."""

import hashlib
import json
from statistics import fmean

from scripts.openbind.profiling import index_phase_windows as audit
from scripts.openbind.profiling.hopper_checks import finite, require, unique

SIDE = {
    "stack-compile-768-kernels": (
        "71a0901ec54abb73abea62e400637a0d3a8951db64e6037bd1288288c1e5f219"
    ),
    "rollout-amp-768": (
        "497d8fe9b2971df0cb71ca552f6e363847e24da8620d3d419445f94eeb82998e"
    ),
    "rollout-graph-768": (
        "1778a122cae9378dd301d278c23174451268943d0d12cae25c956238603c1eee"
    ),
    "index-adds-768-pair": (
        "e2e2a81f45bad131b4869df80920dbc69d95f9cb435290f16d5c748a4aab0ad1"
    ),
}
SAMPLE = "sample_diffusion"
STACK = "pairformer_stack"
BACK = "backward"
SYNC = audit.SYNC
STEPS = tuple(range(222, 245))
OMIT = tuple(i for i in STEPS if i not in (240, 241))


def side(name):
    path = audit.ROOT / (name + ".json")
    require(path.resolve(strict=True) == path)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SIDE[name])
    return json.loads(raw, object_pairs_hook=unique)


def fixture_savings(name):
    rows = side(name)["records"]
    (summary,) = [r for r in rows if r.get("pairs") == 8]
    return summary["median_saved_ms"]


def advance(offsets, times, fraction):
    """Move entries independently, with other phases and preceding exits fixed."""
    require(
        len(offsets) == len(times) == 8
        and max(offsets) == 0
        and all(type(x) is int for x in offsets)
        and all(type(t) is int and t >= 0 for t in times)
        and finite(fraction)
        and 0 <= fraction <= 1
    )
    return min(t * fraction - o for o, t in zip(offsets, times, strict=True)) / 1e6


def required(fn, target):
    """Least phase-time reduction reaching the target in the fixed-work model."""
    require(target > 0)
    if fn(1.0) < target:
        return None
    low, high = 0.0, 1.0
    for _ in range(36):
        mid = (low + high) / 2
        if fn(mid) < target:
            low = mid
        else:
            high = mid
    return high


def read(job):
    path = audit.ROOT / f"{audit.STEM}-{job}.json"
    row = audit.check(audit.budget.card.read(path), job)
    ref = audit.reference(job)
    offsets = [s["stream"]["offset_ns"] for s in ref["sensitivity"]["steps"]]
    return row["windows"], offsets


def savings(profile, label, fraction, steps=STEPS):
    data, offsets = profile
    times = data["intervals_ns"][label]
    return fmean(advance(offsets[s - 221], times[s - 221], fraction) for s in steps)


def inactive(row):
    return 1000 * row["seconds"] * (1 - row["activity_pct"] / 100) / 192


def sensitivity(data, name):
    seconds = data["phases"][name]["alignment_seconds"]
    values = [(seconds - v) * 1000 / 192 for v in data["active_s"][name]]
    return min(values), max(values)


def report():
    cases = {job: read(job) for job in audit.JOBS}
    data, offsets = cases[10007]
    stats = data["phases"]
    sampler = stats[SAMPLE]
    other = sum(inactive(row) for k, row in stats.items() if k not in (SYNC, BACK))
    total = sum(map(inactive, stats.values()))
    target = side("index-adds-768-pair")["fused"]["seconds_per_update"] * 1000 / 101
    roll = fixture_savings("rollout-amp-768")
    graph = fixture_savings("rollout-graph-768")
    trace = side("stack-compile-768-kernels")
    count = len(trace["steps"])
    require(trace["job"] == 9359 and trace["rank"] == 0 and count == 5)
    calls = trace["phases"][SAMPLE]
    lines = [
        "# Where can the next 1% come from at 768 tokens?",
        "",
        f"Sampling was the largest source of low GPU activity in all three profiles. "
        "With indexing and fusion it averaged "
        f"**{sampler['seconds'] * 1000 / 192:.1f} ms** "
        f"per GPU at **{sampler['activity_pct']:.1f}%** activity. "
        f"The [matched clean run](index-adds-768-pair.json) would need "
        f"**{target:.2f} ms** less time per update for 1% more throughput.",
        "",
        "## Last arrival at gradient synchronization",
        "",
        "Each row uses a separate 44-update run on eight H100s. The baseline "
        "has the original indexing, 9723 batches indexing, and 10007 also fuses "
        "the ordered additions. None uses the batched optimizer.",
        "",
        "| Job | Sampling ms | Activity | Low activity ms | Shifted range ms | "
        "10% shorter sampling | 5% shorter PairFormer | 2% shorter backward |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for job, p in cases.items():
        window = p[0]
        phases = window["phases"]
        row = phases[SAMPLE]
        lo, hi = sensitivity(window, SAMPLE)
        require(max(phases, key=lambda n: inactive(phases[n])) == SAMPLE)
        lines.append(
            f"| [{job}]({audit.STEM}-{job}.json) | {row['seconds'] * 1000 / 192:.1f} | "
            f"{row['activity_pct']:.1f}% | {inactive(row):.1f} | {lo:.1f}–{hi:.1f} | "
            f"{savings(p, SAMPLE, 0.1):.2f} ms | {savings(p, STACK, 0.05):.2f} ms | "
            f"{savings(p, BACK, 0.02):.2f} ms |"
        )
    lines.extend(
        [
            "",
            "The final three columns estimate time saved. For each rank, shorten only "
            "the named phase between the preceding sync exit and the next entry. "
            "Select the last arrival again. This keeps the previous exit times, all "
            "other work and the common sync cost fixed. It assumes no new waits or "
            "overhead. The estimates overlap and cannot be added.",
            "",
            "The 23 complete intervals end at updates 222–244. Each includes "
            "post-sync optimizer work from the preceding update. The first partial "
            "interval and final tail contribute only to sensor totals. Each interval "
            "reconstructs the same elapsed nanoseconds between last arrivals from "
            "all eight rank clocks.",
            "",
            "| Phase in 10007 | Last rank ms | Estimated saving | Omit 240 and 241 | "
            "Reduction needed for 1% |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, fraction in ((BACK, 0.02), (STACK, 0.05), (SAMPLE, 0.1)):
        times = data["intervals_ns"][name]
        last = fmean(times[i][offsets[i].index(0)] / 1e6 for i in range(1, 24))
        threshold = required(lambda f, n=name: savings(cases[10007], n, f), target)
        require(threshold is not None)
        lines.append(
            f"| \x60{name}\x60 at −{fraction:.0%} | {last:.2f} | "
            f"{savings(cases[10007], name, fraction):.2f} ms | "
            f"{savings(cases[10007], name, fraction, OMIT):.2f} ms | {threshold:.2%} |"
        )
    lines.extend(
        [
            "",
            f"Earlier synthetic CUDA Graph tests saved [{roll:.2f} ms for the sampler]"
            f"(rollout-amp-768.json) and [{graph:.2f} ms for its transformer]"
            "(rollout-graph-768.json). These overlap and both fall short of the 1% "
            "target. Prioritize backward and PairFormer for the next timing test. "
            "For sampling, measure the cost outside the captured transformer before "
            "expanding graph coverage.",
            "",
            "## Activity and power in 10007",
            "",
            f"The [original Other bucket](index-adds-768-clock.md) contributes "
            f"{other:.1f} of {total:.1f} ms per GPU update below full activity. "
            "Low activity ms weights each exclusive duration by one minus its "
            "integrated "
            "GPU utilization fraction. This is a sensor estimate. Activity includes "
            "waiting collectives. Counter power uses board joules over the same spans.",
            "",
            "| Phase | ms/GPU | GPU activity | Low activity ms | Shifted range ms | "
            "Counter W | Full and ≥630 W |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in sorted(stats, key=lambda k: -inactive(stats[k])):
        row = stats[name]
        lo, hi = sensitivity(data, name)
        lines.append(
            f"| \x60{name}\x60 | {row['seconds'] * 1000 / 192:.1f} | "
            f"{row['activity_pct']:.1f}% | {inactive(row):.1f} | {lo:.1f}–{hi:.1f} | "
            f"{row['watts']:.1f} | {row['full_and_90pct']:,}/{row['samples']:,} |"
        )
    lines.extend(
        [
            "",
            "These means use all 192 rank-updates per job. The last column counts "
            "samples at full activity with a direct reading of at least 90% of the "
            "700 W limit. The range shifts the activity signal by one median sample "
            f"period in either direction ({fmean(data['period_ns']) / 1e6:.1f} ms "
            "on average) "
            "and includes zero shift. All three estimates use the same interior time, "
            "dropping one period at each end of the trace. This tests alignment "
            "sensitivity only. Short spans can inherit activity from nearby phases.",
            "",
            "In the earlier [single-rank Nsight trace](stack-compile-768-kernels.md), "
            f"sampling launched {calls['kernels'] / count:,.0f} kernels per update "
            f"and the marker contained {calls['gap_ms'] / count:.1f} ms with no "
            f"recorded device work. Its {calls['sync_calls'] / count:.0f} sync API "
            f"calls averaged {calls['sync_api_ms'] / count:.1f} ms in total per "
            "update, potentially overlapping device work. Instrumentation, host marker "
            "boundaries and the training configuration differ. That gap cannot be "
            "counted as a saving in this run. See also the [sync carryover check]"
            "(index-sync-carryover.md).",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
