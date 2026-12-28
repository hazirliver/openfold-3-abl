"""Estimate synchronization impact from two 44-step indexing probes."""

import json
import sys
from statistics import mean, median

from scripts.openbind.profiling import index_batch_clock as batch
from scripts.openbind.profiling import index_clock_probe as stock
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.hopper_checks import require, unique

CONTROL = "e2296d1e4a7b7da4947896347cf8104d71af0d393cbc6b3355577e253cf44a48"
FILE = "stack-compile-768-index-clock.json"


def reference():
    path = rerun.ROOT / "docs/research/profiling/hopper-20261225" / FILE
    require(path.resolve(strict=True) == path and rerun.sha(path) == CONTROL)
    return stock.validate(json.loads(path.read_bytes(), object_pairs_hook=unique), 9718)


def estimate(control, candidate, span, axis):
    """Apply paired rank duration changes to the original arrival schedule."""
    require(span in ("index_call", "post_rollout") and axis in ("host", "stream"))
    field = span + "_ns"
    last, gains, changes = [], [], 0
    for step, old, new in zip(range(221, 245), control, candidate, strict=True):
        require(old["step"] == new["step"] == step)
        offset = old[axis]["offset_ns"]
        first = offset.index(0)
        delta = [
            (a - b) for a, b in zip(old[axis][field], new[axis][field], strict=True)
        ]
        advances = [d - t for d, t in zip(delta, offset, strict=True)]
        last.append(delta[first] / 1e6)
        gains.append(min(advances) / 1e6)
        changes += advances.index(min(advances)) != first
    return dict(
        fixed=mean(last),
        mean=mean(gains),
        median=median(gains),
        wins=sum(s > 0 for s in gains),
        changes=changes,
    )


def compare(data, job):
    a, b = reference(), batch.validate(data, job)
    effects = {
        (span, axis): estimate(
            a["sensitivity"]["steps"], b["sensitivity"]["steps"], span, axis
        )
        for span in ("index_call", "post_rollout")
        for axis in ("host", "stream")
    }
    eligible = (
        b["coverage"]["batch_groups"] > 0
        and min(e["mean"] for e in effects.values()) >= 100
    )
    return a, b, effects, eligible


def sharing(steps, heights, axis):
    """Project the earlier height rule on this clock. Offsets have no origin."""
    from scripts.openbind.profiling import stack_rank_balance as balance

    require(axis in ("host", "stream"))
    cases, gaps, hits = [], [], 0
    for n, step, size in zip(range(221, 245), steps, heights, strict=True):
        offsets = step[axis]["offset_ns"]
        require(n == step["step"] and len(offsets) == 8 and max(offsets) == 0)
        pairs = balance._pairs(size)
        hits += offsets.index(0) in {a for a, _ in pairs}
        gaps.append(-mean(offsets) / 1e6)
        # Translation leaves all differences unchanged. As in the earlier
        # screen, assume 200 ms of independent work is available per donor.
        origin = min(offsets)
        entries = [200 + (t - origin) / 1e6 for t in offsets]
        cases.append((entries, pairs))
    gains = [balance.project(e, p, 200, 50) for e, p in cases]
    dropped = [mean(gains[:i] + gains[i + 1 :]) for i in range(len(gains))]
    return dict(
        hits=hits,
        gap=mean(gaps),
        gain=mean(gains),
        faster=sum(x > 0 for x in gains),
        low=min(dropped),
        high=max(dropped),
        budget=balance.overhead_budget(cases, 200, 100),
    )


def balance_report(data, job):
    from scripts.openbind.profiling import stack_power_height as height

    a, b, _, _ = compare(data, job)
    raw, _ = height.validated(height.card.read(height.card.ROOT / height.FILE))
    heights = list(zip(*raw["heights"], strict=True))[20:44]
    rows = []
    for item in (a, b):
        proof = item["sensitivity"]
        for axis in ("host", "stream"):
            result = sharing(proof["steps"], heights, axis)
            budget = result["budget"]
            fee = "none" if budget is None else f"{budget:.1f}"
            limit = []
            for span in ("index_call", "post_rollout"):
                cut = proof["scenarios"][span][axis][-1]
                require(cut["percent"] == 100)
                limit.append(cut["reselected_ms"])
            rows.append(
                f"| {item['job']} | {axis} | {result['gap']:.1f} "
                f"| {limit[0]:.1f} | {limit[1]:.1f} | {result['hits']}/24 "
                f"| {result['gain']:+.1f} | {result['faster']}/24 "
                f"| {result['low']:+.1f} to {result['high']:+.1f} | {fee} |"
            )
    return "\n".join(
        [
            "# How much imbalance remains after batching index checks?",
            "",
            f"[9718]({FILE}) and [{job}](group-index-batch-768-clock.json) cover "
            "updates 221–244 of the same audited eight-rank schedule. All times are "
            "milliseconds per update. Gap measures the last arrival at gradient "
            "synchronization minus the mean arrival. Index and outer show the "
            "projected savings if the corresponding interval disappeared on each "
            "rank and we selected the latest rank again. The outer interval includes "
            "the index call.",
            "",
            f"The [input heights]({height.FILE}) select the three tallest ranks on "
            "each update. Hits count how often the latest rank was among them. "
            "The [earlier sharing rule](stack-rank-balance.md) moves 200 ms of work "
            "from each to a shorter rank and charges 50 ms per participant. Omit one "
            "shows the range of means when dropping one update. Budget gives the "
            "largest cost per participant consistent with a mean 100 ms gain.",
            "",
            "| Job | Clock | Gap | Index | Outer | Hits | Sharing | Faster "
            "| Omit one | Budget |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "Only the gap and hits are observations. The projections assume divisible "
            "work with no dependency delay and unchanged timing elsewhere. The "
            "clocks observe the same updates. Combining these estimates would "
            "double count work.",
        ]
    )


def report(data, job):
    a, b, effects, eligible = compare(data, job)
    counts = b["coverage"]
    decision = (
        "The projected savings clear the 100 ms screen for a matched training pair."
        if eligible
        else "Hold the full training comparison pending a stronger timing result."
    )
    rows = [
        f"| {span} | {axis} | {s['fixed']:.2f} | {s['mean']:.2f} "
        f"| {s['median']:.2f} | {s['wins']}/24 | {s['changes']}/24 |"
        for (span, axis), s in effects.items()
    ]
    readings = []
    for label in ("index_call", "total"):
        for r in (a, b):
            v = r[label]
            readings.append(
                f"| {r['job']} | {label} | {v['seconds'] * 1000 / 192:.2f} "
                f"| {v['activity_pct']:.2f}% | {v['direct_w']:.1f} | {v['watts']:.1f} |"
            )
    return "\n".join(
        [
            "# Batched indexing and the last rank at 768 tokens",
            "",
            f"[9718]({FILE}) and [{job}](group-index-batch-768-clock.json) each "
            "verified 352 draws against 9310 and 11,264 compiled calls. Over the "
            f"192 rank updates the batched checks covered {counts['batch_groups']:,} "
            f"of {counts['batch_tables']:,} keys. "
            f"{counts['batch_fallbacks']:,} of "
            f"{counts['batch_calls'] + counts['batch_fallbacks']:,} decisions "
            "fell back to per-table checks.",
            "",
            "## Observed means per rank update",
            "",
            "| Job | Interval | ms | GPU active | Gauge W | Counter W |",
            "|---|---|---:|---:|---:|---:|",
            *readings,
            "",
            "The current-stream interval includes host waits. Power sensors can "
            "sample outside short intervals. The total includes the index call.",
            "",
            "## Projected advance in gradient synchronization",
            "",
            "| Span | Clock | Fixed rank ms | Reselected ms | Median ms "
            "| Wins | Rank changes |",
            "|---|---|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "For each step from 221 through 244, subtract the observed duration "
            "change at each rank from its original arrival time. Reselect the "
            "latest arrival. The first two columns of times are means. "
            "The outer span contains the index call. Both clocks see the same "
            "work. Timing changes can reflect unrelated noise between runs.",
            "",
            decision + " Only a clean comparison can establish training speed.",
        ]
    )


if __name__ == "__main__":
    require(len(sys.argv) >= 2 and sys.argv[2:] in ([], ["--balance"]))
    render = balance_report if sys.argv[2:] else report
    print(render(json.load(sys.stdin, object_pairs_hook=unique), int(sys.argv[1])))
