"""Check whether a late sync exit carries over to the next update.

Read only the three archived 768-token clocks and their pinned partitions.
Run as a module to print index-sync-carryover.md beside those receipts.
"""

from statistics import fmean, median

from scripts.openbind.profiling import index_adds_clock as fused
from scripts.openbind.profiling import index_sync_budget as budget
from scripts.openbind.profiling.hopper_checks import require

FILES = {
    9718: f"{budget.STEM}-9718.json",
    9723: f"{budget.STEM}-9723.json",
    10007: "index-adds-768-clock.json",
}
MS = 1_000_000


def advance(exits, offsets, cap):
    """Advance the next latest entry after shortening individual late exits."""
    require(
        type(exits) is list
        and type(offsets) is list
        and len(exits) == len(offsets) == 8
        and all(type(n) is int for n in exits + offsets)
        and min(exits) > 0
        and max(offsets) == 0
        and type(cap) in (float, int)
        and min(exits) <= cap <= max(exits)
    )
    return (
        min(
            max(0, exit_ns - cap) - offset
            for exit_ns, offset in zip(exits, offsets, strict=True)
        )
        / MS
    )


def transitions(job):
    """Join consecutive stream offsets by rank within a verified job."""
    data = budget.card.read(budget.card.ROOT / FILES[job])
    if job == 10007:
        ref = fused.validate(data, job)
        partition = data["partition"]
    else:
        ref = budget.reference(job)
        require(budget.digest(data) == budget.PINS[job])
        budget.reconcile(data, job, ref)
        partition = data
    records = {}
    for arrival, spans in zip(
        ref["sensitivity"]["steps"], partition["steps"], strict=True
    ):
        step = arrival["step"]
        require(step == spans["step"] == 221 + len(records))
        offsets = arrival["stream"]["offset_ns"]
        exits = [o + d for o, d in zip(offsets, spans["sync_ns"], strict=True)]
        require(exits.count(max(exits)) == 1 and offsets.count(0) == 1)
        records[step] = offsets, exits
    require(len(records) == 24)
    rows = []
    for step in range(221, 244):
        _, exits = records[step]
        offsets, following = records[step + 1]
        rank = exits.index(max(exits))
        second = sorted(exits)[-2]
        rows.append(
            dict(
                step=step,
                rank=rank,
                next_entry=offsets.index(0),
                next_exit=following.index(max(following)),
                gap=(max(exits) - second) / MS,
                spread=(max(exits) - min(exits)) / MS,
                early=-offsets[rank] / MS,
                next_exit_lead=(max(following) - following[rank]) / MS,
                last=advance(exits, offsets, second),
                median=advance(exits, offsets, median(exits)),
                first=advance(exits, offsets, min(exits)),
            )
        )
    return rows


def report():
    series = {j: transitions(j) for j in FILES}
    event = next(r for r in series[10007] if r["step"] == 240)
    lines = [
        "# Does the last rank out of gradient sync delay the next update?",
        "",
        f"In job 10007 rank {event['rank']} exited sync **{event['gap']:.2f} ms** "
        "after the next latest peer on update 240. At 241 the same rank entered "
        f"sync **{event['early']:.2f} ms before** rank {event['next_entry']}, "
        f"the last arrival. It exited {event['next_exit_lead']:.2f} ms before "
        f"rank {event['next_exit']}, the last exit.",
        "",
        "## Measured across adjacent updates",
        "",
        "Each 768-token profile covers eight H100s on one node. The 23 transitions "
        "run from 221→222 through 243→244. Update 244 has no measured successor, "
        "so it appears only as a destination. Spread is the mean time between the "
        "first and last exits on the starting updates. Counts track how often "
        "the last rank out was also last at the next sync boundary.",
        "",
        "| Job | Exit spread, ms | Last to enter next | Last to exit next |",
        "|---|---:|---:|---:|",
    ]
    for job, rows in series.items():
        same_entry = sum(r["rank"] == r["next_entry"] for r in rows)
        same_exit = sum(r["rank"] == r["next_exit"] for r in rows)
        lines.append(
            f"| [{job}]({FILES[job]}) | {fmean(r['spread'] for r in rows):.2f} "
            f"| {same_entry}/23 | {same_exit}/23 |"
        )
    lines += [
        "",
        "## How much earlier could all ranks reach the next sync?",
        "",
        "Cap each rank’s exit time at the second latest, median or earliest exit. "
        "Advance each rank’s next entry by its own excess, then select the latest "
        "entry again. Each transition starts from observed timings. Values are "
        "mean ms per transition. The last row excludes only 240→241.",
        "",
        "| Job | Transitions | Second latest | Median | Earliest |",
        "|---|---:|---:|---:|---:|",
    ]
    for job, rows in [
        *series.items(),
        ("10007 sensitivity", [r for r in series[10007] if r["step"] != 240]),
    ]:
        values = " | ".join(
            f"{fmean(r[k] for r in rows):.2f}" for k in ("last", "median", "first")
        )
        lines.append(f"| {job} | {len(rows)} | {values} |")
    lines += [
        "",
        f"At 240→241 removing only the last rank’s excess projects "
        f"{event['last']:.2f} ms saved. Moving every exit to the first projects "
        f"{event['first']:.2f} ms. Deprioritize a fix limited to the isolated exit.",
        "",
        "This model leaves the common sync interval intact. It assumes unchanged "
        "rank-local work and no intervening dependencies that propagate the delay "
        "to peers. Stream calibration can affect close races. A host stall, "
        "collective wait and local processing cannot be separated from these "
        "offsets alone. Keep these estimates separate from the "
        "[whole sync tail](index-adds-768-clock.md) and clean throughput results.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
