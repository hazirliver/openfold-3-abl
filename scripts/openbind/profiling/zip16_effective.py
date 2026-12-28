"""Replay CPU arrival gaps on archived 384-token two-host request clocks.

Run offline with python3 -BS -m scripts.openbind.profiling.zip16_effective.
No job submission. The outputs are sensitivities to clock and source choices.
"""

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import lead_cpu
from scripts.openbind.profiling import zip16_pace as pace
from scripts.openbind.profiling import zip16_service as service

OLD = "zip16-bounded-receive-cpu-timings.json"
NEW = "zip16-bounded-service-timings.json"
HISTORY = "2673ed29377c84ded1c3a9504145ef4d0a3af436b831e6fd494b289d7370885f"
CURRENT = "088d66701980f6c1717465a8f469041d1b938d10f0cdb14dc5062eb95a9677ad"
PREVIOUS = "3cc7e5c89c6fd32a76fad98a833c07f7b6b75c92a887a32a9a3ebafc730afad0"
MANIFEST = "03e5b2266b9ba32d770970953228ec2071359559061ee626dfd067a96c1a7c5b"
EXPOSURE = (0.5, 1.0)
check = pace.check


def intervals(rows, depth, *, cpu):
    """Return one effective gap per draw. The first receipt is an anchor."""
    arrivals, returns, gaps = [], [], []
    target = 0
    for i, row in enumerate(rows):
        if cpu:
            span, lag, slip, wait = row
            ready, done = target + lag, target + slip + wait
            target += span
        else:
            request, lag, wait = row
            ready, done = request + lag, request + wait
        start = arrivals[-1] if i else ready
        if i >= depth:
            start = max(start, returns[i - depth])
        check(start <= ready <= done)
        gaps.append(ready - start)
        arrivals.append(ready)
        returns.append(done)
    return gaps


def matrix(arm, *, cpu):
    return [intervals(row, arm["depth"], cpu=cpu) for row in arm["ranks"]]


def replay(arm, gaps, *, depth, exposure):
    """zip16_pace.simulate with per-draw service and a separate target depth."""
    rows = arm["ranks"]
    check(
        type(depth) is int
        and depth > 0
        and exposure in EXPOSURE
        and len(rows) == len(gaps) > 0
        and all(
            len(g) == len(r) == 200
            and g[0] == 0
            and all(type(t) is int and t >= 0 for t in g)
            for r, g in zip(rows, gaps, strict=True)
        )
    )
    arrivals = [0] * len(rows)
    ends = [[] for _ in rows]
    shift = warm = late = 0
    for i in range(200):
        old = new = 0
        for rank, draws in enumerate(rows):
            request, lag, wait = draws[i]
            now = request - shift
            if i:
                check(now >= ends[rank][-1])
                start = arrivals[rank]
                if i >= depth:
                    start = max(start, ends[rank][i - depth])
                arrivals[rank] = start + gaps[rank][i]
            else:
                arrivals[rank] = request + lag
            delay = max(0, arrivals[rank] - now)
            ends[rank].append(now + delay + wait - max(0, lag))
            old, new = max(old, lag), max(new, delay)
            late += int(i >= 20 and delay > 0)
        shift += round(exposure * (old - new))
        if i == 19:
            warm = shift
    return dict(timed_ms=(shift - warm) / 180e6, late=late, total_s=shift / pace.NS)


def relative(training, control, trial):
    """Apply paired effective service ratios to training gaps within each window."""
    result = []
    for row, a, b in zip(training, control, trial, strict=True):
        scaled = [0]
        for lo, hi in ((1, 20), (20, 44), (44, 200)):
            base, changed = sum(a[lo:hi]), sum(b[lo:hi])
            check(base > 0 and changed > 0)
            scaled.extend(round(t * changed / base) for t in row[lo:hi])
        result.append(scaled)
    return result


def contrast(arm, left, right, *, depths=None):
    """Positive deltas favor the right-hand service trace."""
    d0, d1 = depths or (arm["depth"], arm["depth"])
    results = []
    for exposure in EXPOSURE:
        a = replay(arm, left, depth=d0, exposure=exposure)
        b = replay(arm, right, depth=d1, exposure=exposure)
        results.append(dict(ms=b["timed_ms"] - a["timed_ms"], before=a, after=b))
    return results


def sources(root):
    clocks = pace.inputs(root)
    path = root / OLD
    old = card.read(path)
    check(service.sha(path.read_bytes()) == HISTORY)
    lead_cpu.validate(old, job=9548, manifest=PREVIOUS)
    path = root / NEW
    trial = card.read(path)
    check(service.sha(path.read_bytes()) == CURRENT)
    # Includes both tensor and generator checks and the archive volume cross-check.
    service.report(trial, 9648, MANIFEST)
    return clocks, old, trial


def scenarios(arm, old, trial):
    observed = matrix(arm, cpu=False)
    a, b = (matrix(trial[k], cpu=True) for k in service.DEPTHS)
    s, t = (matrix(old[k], cpu=True) for k in service.DEPTHS)
    plan = round(trial["overlap"]["201_400"]["baseline"]["total"]["plan_ns"] / 3200)
    stripped = [[0, *(g - plan for g in row[1:])] for row in a]
    return {
        "9648 foreground → helper": contrast(arm, a, b),
        "9648 charge planning only to helper": contrast(arm, stripped, b),
        "9648 rank and window ratios": contrast(
            arm, observed, relative(observed, a, b)
        ),
        "9548 same decoder, different sources": contrast(arm, s, t),
        "9548 D16 gaps, change queue depth": contrast(arm, t, t, depths=(12, 16)),
        "Training gaps, change queue depth": contrast(
            arm, observed, observed, depths=(12, 16)
        ),
    }


def report(root=card.ROOT):
    clocks, old, trial = sources(root)
    pair = card.read(root / f"{pace.STEM}.json")
    measured = pair["comparison"]["seconds_saved_per_update"] * 1000
    plan = trial["overlap"]["201_400"]["baseline"]["total"]["plan_ns"] / 3200e6
    lines = [
        "# CPU service on two historical training schedules",
        "",
        f"**Measured training** saved {measured:.1f} ms/update when increasing "
        "[queue depth from 12 to 16](zip16-bounded-depth.json). "
        "The helper ran [only on CPUs](zip16-bounded-service.md).",
        "",
        "**Hold the helper.** At depth 16 the per-draw replay and rank-window "
        "ratios disagree on the direction of the change. Both predict a slowdown "
        "at depth 12. The same-decoder comparison produces a larger apparent "
        "effect than either helper estimate.",
        "",
        "**Projections only.** Positive values favor the second case over updates "
        "221–400. Each cell shows half / full exposure of changes in the longest "
        "delivery delay across ranks. Late counts are simulated rank deliveries.",
        "",
        "| Training clock | Scenario | Late before | Late after | ms saved/update "
        "| All 200 s saved |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key, _, job, depth in pace.ARMS:
        for name, (x, y) in scenarios(clocks[key], old, trial).items():
            lines.append(
                f"| {job} · D{depth} | {name} | {x['before']['late']} / "
                f"{y['before']['late']} | {x['after']['late']} / "
                f"{y['after']['late']} | {x['ms']:+.1f} / {y['ms']:+.1f} "
                f"| {x['after']['total_s'] - x['before']['total_s']:+.1f} / "
                f"{y['after']['total_s'] - y['before']['total_s']:+.1f} |"
            )
    lines.extend(
        [
            "",
            "For each rank, reconstruct readiness from the CPU target and lag. "
            "Subtract the later of the preceding arrival and the refill request’s "
            "return, including request slip. Replay these gaps in order on each "
            "[training clock](zip16-bounded-depth-pace.md), preserving its first "
            "arrival and handoff overhead. Gaps include processing, I/O and IPC. "
            "Every scenario uses the training clock’s queue depth unless changing "
            "the depth explicitly.",
            "",
            "Both CPU arms plan archives. As a sensitivity check, subtract the "
            f"mean {plan:.2f} ms planning cost from each foreground gap. "
            "The ratio scenario instead scales observed training gaps by the helper "
            "to foreground ratio of total gaps per rank over updates 202–220, "
            "221–244 and 245–400.",
            "",
            "The [9548](zip16-bounded-receive-cpu-timings.json) same-decoder "
            "comparison swaps gaps from its D12 and D16 arms at fixed simulated "
            "depth. Any apparent gain there can arise from source depth, contention "
            "or order. The depth checks hold the gaps fixed and switch only the "
            "queue from 12 to 16. These checks cannot bound prediction errors.",
            "",
            "CPU runs used one host with independent clocks and historical waits. "
            "The helper ran second and may have seen warmer files. Each scenario "
            "holds startup fixed. Any later speed claim needs a matched two-host "
            "training comparison and checkpoint quality checks.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
