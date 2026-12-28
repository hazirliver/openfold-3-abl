"""Compare the 15 full collection periods in jobs 9457 and 9458.

Stream --emit-reader output to PYTHONPATH=candidate/src python3 -BS - 9457 9458
from the private campaign. Recheck with --verify BLOCKS.json zip-gc-schedule.json.

rank_seconds[arm][rank][i] is the host cadence for update 221+i. Wall time
selects the slowest cumulative rank again for every subset. Step maxima can
switch ranks on every update and are reported separately. Positive savings
favor scheduled collection. The omission and drain sensitivities hold all
other durations fixed. They cannot predict changes to overlap or queueing.
"""

import json
import math
import sys
from pathlib import Path
from statistics import median

JOBS = (9457, 9458)
ROLES = ("control", "scheduled")
FIRST, WIDTH, COUNT, WORLD = 221, 12, 180, 8
ALL = range(COUNT)
ENDS = range(WIDTH - 1, COUNT, WIDTH)


def check(ok):
    if not ok:
        raise ValueError("Invalid scheduled collection timings")


def number(x):
    check(type(x) in (float, int) and math.isfinite(x))
    return x


def close(a, b, tol=1e-7):
    check(math.isclose(number(a), number(b), abs_tol=tol, rel_tol=0))


def validate_arm(times, activity, role, job):
    """Cross-check the offline rank array against the archived schedule."""
    pair, stats = activity["pair"][role], activity[role]
    schedule = stats["schedule"]
    expected = 2 if role == "control" else 16
    rows = schedule["ranks"]
    check(
        pair["job"] == job
        and stats["checked_rank_updates"] == 1600
        and stats["timed_rank_updates"] == 1440
        and schedule["samples_per_rank"] == 16
        and schedule["timed_explicit_count"] == WORLD * expected
        and type(times) is list
        and len(times) == len(rows) == WORLD
    )
    costs = ("terminal_ms", "residual_ms", "intermediate_ms", "timed_explicit_ms")
    for r, (steps, row) in enumerate(zip(times, rows, strict=True)):
        check(
            type(steps) is list
            and len(steps) == COUNT
            and all(0 < number(t) < 24 * 3600 for t in steps)
            and row["rank"] == r
            and row["timed_explicit_count"] == expected
        )
        terminal, residual, middle, total = [number(row[k]) for k in costs]
        check(
            min(terminal, residual) > 0
            and terminal + residual < 1000 * steps[-1]
            and (
                middle == 0
                if expected == 2
                else 0 < middle < 1000 * math.fsum(steps[i] for i in ENDS[:-1])
            )
        )
        close(terminal + residual + middle, total)
    for key in costs:
        close(math.fsum(row[key] for row in rows), schedule[key], 1e-6)
    maxima = sorted(max(col) for col in zip(*times, strict=True))
    elapsed = [math.fsum(t) for t in times]
    close(max(elapsed), pair["timed_seconds"])
    close(max(elapsed) / COUNT, pair["seconds_per_update"])
    close(max(elapsed) * 1000 / COUNT, stats["trainer_ms_per_update"])
    close(
        math.fsum(elapsed) * 1000 / (COUNT * WORLD),
        stats["groups"]["all"]["rank_ms"],
        1e-6,
    )
    close(median(maxima), pair["p50_max_rank_seconds"])
    close(maxima[math.ceil(0.95 * COUNT) - 1], pair["p95_max_rank_seconds"])


def contrast(n, a, b):
    check(min(a, b) > 0)
    return dict(
        updates=n,
        control_s=a,
        scheduled_s=b,
        saved_s=a - b,
        saved_ms_per_update=(a - b) * 1000 / n,
    )


def summarize(times, activity):
    pair = activity["pair"]
    check(
        tuple(activity["jobs"]) == JOBS
        and activity["crop"] == pair["crop"] == 384
        and activity["depth"] == pair["depth"] == 12
        and activity["world_size"] == pair["world_size"] == WORLD
        and pair["updates"] == 200
        and pair["timed_updates"] == COUNT
        and pair["comparison"]["matched_samples"] == 1600
        and pair["comparison"]["lr_updates"] == 200
        and type(times) is dict
        and times.keys() == set(ROLES)
    )
    maxima = {}
    for role, job in zip(ROLES, JOBS, strict=True):
        validate_arm(times[role], activity, role, job)
        maxima[role] = [max(col) for col in zip(*times[role], strict=True)]

    def wall(steps, remove=()):
        def elapsed(role):
            rows = activity[role]["schedule"]["ranks"]
            return max(
                math.fsum(t[i] for i in steps)
                - math.fsum(row[k] for k in remove) / 1000
                for t, row in zip(times[role], rows, strict=True)
            )

        a, b = map(elapsed, ROLES)
        return dict(**contrast(len(steps), a, b), throughput_pct=100 * (a / b - 1))

    def step_sums(steps):
        return contrast(
            len(steps), *(math.fsum(maxima[role][i] for i in steps) for role in ROLES)
        )

    full = wall(ALL)
    close(full["throughput_pct"], pair["comparison"]["throughput_pct"])
    close(full["saved_s"] / COUNT, pair["comparison"]["seconds_saved_per_update"])
    periods = []
    for end in ENDS:
        steps = range(end - WIDTH + 1, end + 1)
        periods.append(
            dict(
                first=FIRST + steps.start,
                last=FIRST + end,
                wall=wall(steps),
                max_rank_step_sums=dict(
                    ending=step_sums([end]), intervening=step_sums(steps[:-1])
                ),
            )
        )

    omissions = []
    for size in (WIDTH, 2 * WIDTH):
        windows = [
            dict(
                first=FIRST + i,
                last=FIRST + i + size - 1,
                **wall([j for j in ALL if not i <= j < i + size]),
            )
            for i in range(0, COUNT - size + 1, WIDTH)
        ]
        savings = [w["saved_ms_per_update"] for w in windows]
        omissions.append(
            dict(
                omitted_updates=size,
                windows=windows,
                min_saved_ms_per_update=min(savings),
                max_saved_ms_per_update=max(savings),
            )
        )
    return dict(
        jobs=list(JOBS),
        crop=384,
        depth=12,
        world_size=WORLD,
        rank_seconds=times,
        wall=full,
        faster_periods=sum(p["wall"]["saved_s"] > 0 for p in periods),
        periods=periods,
        omissions=omissions,
        max_rank_step_sums=dict(
            ending=step_sums(ENDS),
            ending_before_400=step_sums(ENDS[:-1]),
            intervening=step_sums([i for i in ALL if i not in ENDS]),
        ),
        terminal=dict(
            without_step_400=wall(ALL[:-1]),
            without_first_drain=wall(ALL, ("terminal_ms",)),
            without_residual=wall(ALL, ("residual_ms",)),
            without_both_drains=wall(ALL, ("terminal_ms", "residual_ms")),
        ),
    )


def verify(receipt, activity):
    """Rebuild every aggregate from rank durations and the original GC report."""
    expected = summarize(receipt["rank_seconds"], activity)
    check(
        json.dumps(receipt, sort_keys=True, allow_nan=False)
        == json.dumps(expected, sort_keys=True, allow_nan=False)
    )
    return receipt


def emit_reader():
    from textwrap import indent

    src = Path(__file__)
    body, marker, _ = (
        src.with_name("zip_gc_activity.py")
        .read_text()
        .partition('\nif __name__ == "__main__":')
    )
    check(marker and "def extract(" in body)
    print("def _embedded():")
    print(indent(body, "    "))
    print("    return extract")
    print(src.read_text())


def extract(root, jobs):
    from scripts.openbind.profiling import compare_runs, zip_receive
    from scripts.openbind.summarize import read_rank

    check(tuple(jobs) == JOBS and all(type(j) is int for j in jobs))
    if embedded := globals().get("_embedded"):
        read_activity = embedded()
    else:
        from scripts.openbind.profiling.zip_gc_activity import extract as read_activity

    # Verifies both schedules, every GC/sensor/trainer interval, and receiver,
    # hardware, audit and provenance for both members of the matched pair.
    activity = read_activity(root, JOBS)
    times = {}
    for role, key, job in zip(ROLES, zip_receive.KEYS, JOBS, strict=True):
        attempt = compare_runs.attempt(root, "candidate", key)
        check((attempt / "id").read_text().strip() == str(job))
        run = compare_runs.run_path(attempt)
        times[role] = []
        for rank in range(WORLD):
            _, rows, epochs, timed = read_rank(
                run / f"metrics/rank-{rank:05d}.jsonl", rank, WORLD
            )
            check(timed == list(range(FIRST, 401)))
            seconds = [rows[s]["seconds"] for s in timed]
            close(math.fsum(seconds), epochs[0][1])
            times[role].append(seconds)
    return summarize(times, activity)


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--emit-reader"]:
            emit_reader()
            sys.exit(0)
        if len(sys.argv) == 4 and sys.argv[1] == "--verify":
            report, original = (json.loads(Path(p).read_bytes()) for p in sys.argv[2:])
            result = verify(report, original)["wall"]
        else:
            result = extract(Path.cwd(), list(map(int, sys.argv[1:])))
        print(json.dumps(result, allow_nan=False))
    except Exception:
        sys.exit("Invalid scheduled collection timings")
