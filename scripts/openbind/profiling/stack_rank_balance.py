"""Screen height-based work sharing with verified per-rank arrival clocks.

Do not reorder samples. This is an optimistic budget before dependency,
transfer, or determinism costs. No training program is changed or dispatched.
"""

import math
from statistics import fmean

from scripts.openbind.profiling import tpf_slot_share_screen as screen
from scripts.openbind.profiling.hopper_checks import require

arrival = screen.arrival
sync = arrival.sync
PINS = {
    9333: "c800a99ff13e91ea1f255895bad9e0651b244a5b43227be507e9df8b1ab38f61",
    9349: "6cb8e7abdc53f8a9866fce0786bb0066cd9181f177033f02c9dfd5f8419fc80f",
    9672: "ae02add9bab1299ade0ca4f49c99b25b6f599a67f0fde1c3dd0bad3728073188",
    9677: "2f883d798b29f8deaa71e0713096bf560d2ffa78defdef652c63e4ab3a1a5026",
}
WORK = (100, 200, 300)


def _pairs(height):
    require(len(height) == 8 and all(type(n) is int and n > 0 for n in height))
    order = sorted(range(8), key=height.__getitem__)
    return list(zip(order[-3:][::-1], order[:3], strict=True))


def project(entries, pairs, work, cost):
    """Move work from each first rank to its partner and recompute the last rank."""
    require(
        len(entries) == 8
        and len(pairs) == 3
        and all(len(pair) == 2 for pair in pairs)
        and len({v for pair in pairs for v in pair}) == 6
        and all(type(v) is int and v in range(8) for p in pairs for v in p)
        and all(
            type(v) in (int, float) and math.isfinite(v) and v >= 0
            for v in (*entries, work, cost)
        )
    )
    after = list(entries)
    for donor, helper in pairs:
        require(entries[donor] >= work)
        after[donor] += cost - work
        after[helper] += cost + work
    require(math.isclose(sum(after), sum(entries) + 6 * cost, abs_tol=1e-9))
    return max(entries) - max(after)


def idle_only(entries, pairs, suffix, work, cost):
    """Optimistic bound with donor dependencies and no helper preemption.

    The helper is free at its observed entry. The donor needs its result
    before the final suffix of serial work. Each side pays cost and the
    donor waits for the later of local and peer completion. An oracle can
    drop unprofitable moves. Peer work is assumed ready at helper entry.
    """
    project(entries, pairs, work, cost)
    require(
        len(suffix) == len(entries)
        and all(
            type(t) in (float, int) and 0 <= t <= e
            for t, e in zip(suffix, entries, strict=True)
        )
    )
    after = list(entries)
    for i, j in pairs:
        if entries[i] - suffix[i] < work:
            continue
        local = entries[i] - work + cost
        peer = entries[j] + work + cost
        finish = max(local, peer + suffix[i])
        if finish < entries[i]:
            after[i], after[j] = finish, peer
    return max(entries) - max(after)


def cutoff(cases, cost):
    """Last whole millisecond of extra serial work for a 100 ms mean saving."""
    require(cases)

    def average(extra):
        return fmean(
            idle_only(e, p, [t + extra for t in clip], 200, cost)
            for e, p, clip in cases
        )

    if average(0) < 100:
        return None
    # Restrict to suffix lengths available on every rank in this window.
    low = 0
    high = 1 + math.floor(
        min(t - c for e, _, clip in cases for t, c in zip(e, clip, strict=True))
    )
    while high - low > 1:
        mid = (low + high) // 2
        if average(mid) >= 100:
            low = mid
        else:
            high = mid
    return low


def deadlines(root, assignments):
    lines = [
        "",
        "## Can a GPU waiting for gradient sync do this work?",
        "",
        "Assume the helper can start at its original sync entry. Each donor "
        "needs the result before a final stretch of serial work. The model "
        "allows 200 ms of independent work per pair, a 50 ms cost per side "
        "and immediate availability. It skips moves that would slow the donor. "
        "These optimistic savings depend on actual arrival times, which would "
        "be unknown at dispatch.",
        "",
        "| Job | Due at sync | Before clipping | 500 ms left | 1 s left "
        "| Before backward | Minimum lateness for forward work |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    require(sync.shape.COLUMNS[0] == "backward")
    require(sync.shape.COLUMNS[6] == "clip_and_accumulate")
    delivery = []
    for job in (9333, 9349):
        _, archive = arrival._published(root, job)
        gains, late = [], []
        for (_, _, rows), pairs in zip(archive["windows"], assignments, strict=True):
            require(pairs == _pairs([r[0] for r in rows]))
            entries = [r[1] / 1e6 for r in rows]
            clip = [r[8] / 1e6 for r in rows]
            if job == 9349:
                delivery.append((entries, pairs, clip))
            end = [(r[2] + r[8]) / 1e6 for r in rows]
            tails = [[0] * 8, clip, [500] * 8, [1000] * 8, end]
            gains.append([idle_only(entries, pairs, t, 200, 50) for t in tails])
            late.extend(entries[j] - (entries[i] - end[i]) for i, j in pairs)
        require(len(late) == 72)
        cells = " | ".join(f"{fmean(col):.1f}" for col in zip(*gains, strict=True))
        lines.append(f"| {job} | {cells} | {min(late):.1f} ms |")
    lines += [
        "",
        "Figures are mean milliseconds saved except the last column. The "
        "[training order](../../../../openfold3/projects/of3_all_atom/runner.py) "
        "requires the loss before backward and clipping. Subtracting just those "
        "two intervals gives a latest possible forward deadline. Even the "
        "earliest helper relative to its donor misses that deadline before "
        "any transfer. For these updates, using spare time at sync requires "
        "work due late in backward. Forward work would require scheduling "
        "earlier, while the peer still has local work.",
        "",
        "In 9349, moving 200 ms per pair must save at least 100 ms on average "
        "to justify the next test. Charge the measured clipping interval to "
        "each donor. The table shows how much additional serial work can "
        "remain after the result is needed. This assumes the peer is ready "
        "and the schedule can skip bad moves with perfect foresight.",
        "",
        "| Cost per side | Maximum time remaining before clipping |",
        "|---:|---:|",
    ]
    for cost in (0, 25, 50):
        budget = cutoff(delivery, cost)
        require(budget is not None)
        lines.append(f"| {cost} ms | {budget} ms |")
    return lines


def overhead_budget(cases, work, target):
    """Maximum symmetric overhead per participant to retain the mean saving."""
    require(cases and type(target) in (int, float) and 0 <= target <= work)

    def mean(cost):
        return fmean(project(e, p, work, cost) for e, p in cases)

    if mean(0) < target:
        return None
    # An untouched rank may remain last for much longer than the work moved.
    low, high = 0, max(max(e) for e, _ in cases) + work + 1
    for _ in range(52):
        mid = (low + high) / 2
        if mean(mid) >= target:
            low = mid
        else:
            high = mid
    return low


def evidence(root=screen.ROOT):
    raw = sync.safe_read(root / sync.height.FILE)
    sync.height.validated(raw, root)
    heights = [list(ns) for ns in zip(*raw["heights"], strict=True)][20:44]
    screen._windows(9677, root)
    runs = {}
    for job, pin in PINS.items():
        data = sync.safe_read(root / f"tpf-slot-arrival-{job}.json")
        require(sync.height.digest(data) == pin)
        proof, original = (
            arrival._published(root, job)
            if job != 9677
            else (screen.window(job, root), None)
        )
        steps = arrival._reconcile(data, proof, original)["steps"]
        if original is not None:
            require(
                [[row[0] for row in group] for _, _, group in original["windows"]]
                == heights
            )
        require(len(steps) == len(heights) == 24)
        runs[job] = [[row[1] / 1e6 for row in group] for _, _, group in steps]
    return runs, heights


def report(root=screen.ROOT):
    runs, heights = evidence(root)
    assignments = list(map(_pairs, heights))
    # Assign permanent roles using only heights observed before the test segment.
    fixed = _pairs([sum(x) for x in zip(*heights[:12], strict=True)])
    lines = [
        "# Can input height predict where to share work at 768 tokens?",
        "",
        "For each update pair the three tallest inputs with the three shortest, "
        "largest with smallest. The signal is the compiled loss input height. "
        "No measured arrival time enters the assignment. The four clocks use "
        "the same 24 updates (221–244) on eight H100s. They are repeated "
        "observations of one schedule.",
        "",
        "## Measured rank skew",
        "",
        "The last arrival is the latest entry into gradient synchronization. "
        "The gap to the mean is the most that perfect balancing could save "
        "at unchanged total work before that barrier.",
        "",
        "| Job | Tallest last | Last in top three | Mean gap, ms | Sync time, ms |",
        "|---|---:|---:|---:|---:|",
    ]
    for job, steps in runs.items():
        last = [e.index(max(e)) for e in steps]
        top = sum(i == p[0][0] for i, p in zip(last, assignments, strict=True))
        three = sum(
            i in {s for s, _ in p} for i, p in zip(last, assignments, strict=True)
        )
        gap = fmean(max(e) - fmean(e) for e in steps)
        src = f"tpf-slot-arrival-{job}.json"
        windows = sync.safe_read(root / src)["steps"]
        wait = fmean(r[5] for _, _, group in windows for r in group) / 1e6
        lines.append(
            f"| [{job}]({src}) | {top}/24 | {three}/24 | {gap:.1f} | {wait:.1f} |"
        )
    lines += [
        "",
        "## Projected change in last arrival",
        "",
        "Move the same number of milliseconds from each selected rank to its "
        "partner. Add overhead to both partners and reselect the last rank across "
        "all eight. Positive means earlier arrival. The three cost-free columns "
        "assume no waiting for inputs, transfers or results. The next two "
        "charge each of six ranks 50 ms with 200 ms moved per pair. Each donor "
        "must have that much work available. With uniform costs and work, only "
        "the donor and helper sets matter. The choice of partner within a set "
        "has no effect in this model.",
        "",
        "| Job | 100 ms | 200 ms | 300 ms | 200 + overhead | Faster updates |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for job, steps in runs.items():
        cases = list(zip(steps, assignments, strict=True))
        ideal = [fmean(project(e, p, w, 0) for e, p in cases) for w in WORK]
        net = [project(e, p, 200, 50) for e, p in cases]
        columns = " | ".join(f"{v:+.1f}" for v in [*ideal, fmean(net)])
        lines.append(f"| {job} | {columns} | {sum(t > 0 for t in net)}/24 |")
    lines += [
        "",
        "## Fixed assignment check",
        "",
        "Select fixed pairs from the sum of heights on updates 221–232. "
        "Compare to fresh height ordering on 233–244 under the same 200 ms "
        "transfer and 50 ms overhead assumptions.",
        "",
        "| Job | Fixed ms saved | Per-update ms saved |",
        "|---|---:|---:|",
    ]
    for job, steps in runs.items():
        later = steps[12:]
        base = fmean(project(e, fixed, 200, 50) for e in later)
        rank = fmean(
            project(e, p, 200, 50) for e, p in zip(later, assignments[12:], strict=True)
        )
        lines.append(f"| {job} | {base:+.1f} | {rank:+.1f} |")
    cases = list(zip(runs[9349], assignments, strict=True))
    lines += [
        "",
        "## Overhead budget with delivery",
        "",
        "Each participant pays the same overhead. The first threshold preserves "
        "the mean last arrival and the second saves 100 ms per update. A dash "
        "means that even free transfers miss the target.",
        "",
        "| Work moved per pair | Break-even cost | Cost for 100 ms saving |",
        "|---:|---:|---:|",
    ]
    for work in WORK:
        fees = [overhead_budget(cases, work, t) for t in (0, 100)]
        labels = ["—" if v is None else f"{v:.1f} ms" for v in fees]
        lines.append(f"| {work} ms | {labels[0]} | {labels[1]} |")
    lines += [
        "",
        "9349 used background delivery. 9333, 9672 and 9677 used synchronous "
        "input, including any loader stalls. The sync interval includes local "
        "work and communication. The model changes arrival times only, leaving "
        "synchronization and later work unchanged. Actual tasks need an early "
        "release point, disjoint work, and compatible random and reduction order. "
        "No measured throughput gain follows from this calculation.",
    ]
    lines.extend(deadlines(root, assignments))
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
