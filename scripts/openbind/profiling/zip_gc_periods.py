"""Reconstruct both clean 384-token collection comparisons, one pair at a time.

Stream this file from the campaign root using PYTHONPATH=candidate/src
python3 -BS - 9483 9482 (or 9522 9523). Locally recheck the resulting JSON
with zip_gc_periods.py --verify REPORT.json PAIR.json.

Each rank has four columns indexed by step minus 201 and 15 full-generation
collection counts indexed by period. The 220 warmup drain is outside all
timed periods. Update 400 includes both terminal drains. The clean jobs
record counts only. Step costs cannot isolate the time spent collecting.

Wall reselects the slowest cumulative rank on every subset. Only sums of
step maxima and rank time are additive. Positive savings favor the schedule.
Activity integrates sampled NVML utilization, not kernel residency. Watts
from energy differences and time-weighted power gauges are separate.
"""

import json
import math
import sys
from pathlib import Path
from statistics import fmean, median
from types import SimpleNamespace

JOBS = ((9483, 9482), (9522, 9523))
ROLES = ("control", "scheduled")
WORLD, WIDTH = 8, 12
ALL, TIMED = range(201, 401), range(221, 401)
ENDS = TIMED[WIDTH - 1 :: WIDTH]
COLUMNS = ("seconds", "gpu_pct", "gauge_w", "joules")


def check(ok):
    if not ok:
        raise ValueError("Invalid clean collection period evidence")


def number(x):
    check(type(x) in (float, int) and math.isfinite(x))
    return x


def close(a, b):
    check(math.isclose(number(a), number(b), abs_tol=1e-7, rel_tol=1e-9))


def valid_jobs(jobs):
    check(all(type(j) is int for j in jobs) and tuple(jobs) in JOBS)


def totals(rows, steps):
    """Elapsed board time, activity and energy on the same rank-local boundaries."""
    indices = [s - 201 for s in steps]

    def total(key):
        return math.fsum(r[key][i] for r in rows for i in indices)

    def weighted(key):
        return math.fsum(r["seconds"][i] * r[key][i] for r in rows for i in indices)

    seconds = total("seconds")
    active = min(seconds, weighted("gpu_pct") / 100)
    joules = total("joules")
    scale = 1000 / (len(rows) * len(steps))
    return dict(
        rank_s=seconds,
        active_rank_s=active,
        inactive_rank_s=seconds - active,
        active_ms_per_rank_update=active * scale,
        inactive_ms_per_rank_update=(seconds - active) * scale,
        activity_pct=100 * active / seconds,
        joules=joules,
        j_update=joules / len(steps),
        counter_w=joules / seconds,
        gauge_w=weighted("gauge_w") / seconds,
    )


def validate_arm(rows, arm, scheduled):
    check(type(rows) is list and len(rows) == WORLD)
    for row in rows:
        check(type(row) is dict and row.keys() == set(COLUMNS) | {"gen2", "residual"})
        for key in COLUMNS:
            values = row[key]
            check(type(values) is list and len(values) == len(ALL))
            check(all(number(x) >= 0 for x in values))
        check(
            min(row["seconds"]) > 0
            and max(row["seconds"]) < 2700
            and max(row["gpu_pct"]) <= 100
            and min(row["joules"]) > 0
            and type(row["gen2"]) is list
            and len(row["gen2"]) == len(ENDS)
            and all(
                type(v) is int and v >= (2 if end == 400 else int(scheduled))
                for end, v in zip(ENDS, row["gen2"], strict=True)
            )
            and type(row["residual"]) is int
            and row["residual"] >= 0
        )
    counts = arm["gen2"]
    expected = dict(
        explicit=(16 if scheduled else 2) * WORLD,
        total=sum(sum(r["gen2"]) for r in rows),
        residual=sum(r["residual"] for r in rows),
    )
    check(counts == expected and all(type(v) is int for v in counts.values()))
    check(
        arm["receiver"]["timed"]["deliveries"] == 1440
        and arm["power"]["limit_w"] == 700
    )
    maxima = [max(col) for col in zip(*(r["seconds"] for r in rows), strict=True)]
    close(maxima[0], arm["first_update_seconds"])
    close(median(maxima[20:]), arm["p50_max_rank_seconds"])
    close(
        sorted(maxima[20:])[math.ceil(0.95 * len(TIMED)) - 1],
        arm["p95_max_rank_seconds"],
    )
    close(
        max(r["joules"][i] / r["seconds"][i] for r in rows for i in range(20, 200)),
        arm["power"]["max_rank_update_w"],
    )
    # The stored gauges average eight per-rank means with equal weight.
    by_rank = [totals([r], TIMED) for r in rows]
    gauges = arm["telemetry"]
    activity = [t["activity_pct"] for t in by_rank]
    close(fmean(activity), gauges["gpu"])
    close(max(activity) - min(activity), gauges["gpu_spread"])
    close(fmean(t["gauge_w"] for t in by_rank), gauges["watts"])
    joules = math.fsum(t["joules"] for t in by_rank)
    close(joules, gauges["joules"])
    close(joules / len(TIMED), gauges["j_update"])
    close(number(arm["timed_valid_tokens"]) / joules, gauges["tokens_j"])
    close(
        arm["timed_valid_tokens"] / number(arm["timed_seconds"]),
        arm["valid_tokens_per_second"],
    )
    return maxima


def contrast(n, a, b):
    return dict(
        updates=n,
        control_s=a,
        scheduled_s=b,
        saved_s=a - b,
        saved_ms_per_update=1000 * (a - b) / n,
        throughput_pct=100 * (a / b - 1),
    )


def summarize(ranks, pair):
    jobs = [pair[k]["job"] for k in ROLES]
    valid_jobs(jobs)
    comparison = pair["comparison"]
    check(
        pair["cpu_job"] == 9330
        and pair["depth"] == 12
        and pair["crop"] == 384
        and pair["world_size"] == WORLD
        and pair["updates"] == len(ALL)
        and pair["timed_updates"] == len(TIMED)
        and comparison["matched_samples"] == 1600
        and comparison["lr_updates"] == 200
        and pair["control"]["timed_valid_tokens"]
        == pair["scheduled"]["timed_valid_tokens"]
        and type(ranks) is dict
        and ranks.keys() == set(ROLES)
    )
    maxima = {k: validate_arm(ranks[k], pair[k], k == "scheduled") for k in ROLES}

    def wall(steps):
        def elapsed(k):
            return max(
                math.fsum(row["seconds"][s - 201] for s in steps) for row in ranks[k]
            )

        return contrast(len(steps), *map(elapsed, ROLES))

    def step_sums(steps):
        return contrast(
            len(steps), *(math.fsum(maxima[k][s - 201] for s in steps) for k in ROLES)
        )

    def group(steps):
        a, b = (totals(ranks[k], steps) for k in ROLES)
        return dict(
            wall=wall(steps),
            max_rank_step_sums=step_sums(steps),
            control=a,
            scheduled=b,
            active_saved_ms_per_rank_update=a["active_ms_per_rank_update"]
            - b["active_ms_per_rank_update"],
            inactive_saved_ms_per_rank_update=a["inactive_ms_per_rank_update"]
            - b["inactive_ms_per_rank_update"],
            joules_saved=a["joules"] - b["joules"],
        )

    full, warmup, timed = wall(ALL), wall(ALL[:20]), wall(TIMED)
    for k in ROLES:
        close(full[k + "_s"], pair[k]["all_updates_seconds"])
        close(warmup[k + "_s"], pair[k]["warmup_seconds"])
        close(timed[k + "_s"], pair[k]["timed_seconds"])
        close(timed[k + "_s"] / len(TIMED), pair[k]["seconds_per_update"])
    close(timed["throughput_pct"], comparison["throughput_pct"])
    close(timed["control_s"] / timed["scheduled_s"], comparison["speedup"])
    close(
        pair["control"]["p95_max_rank_seconds"]
        - pair["scheduled"]["p95_max_rank_seconds"],
        comparison["p95_saved_s"],
    )
    close(timed["saved_s"] / len(TIMED), comparison["seconds_saved_per_update"])
    close(full["saved_s"], comparison["all_updates_saved_s"])

    periods = []
    for i, end in enumerate(ENDS):
        steps = range(end - WIDTH + 1, end + 1)
        periods.append(
            dict(
                first=steps.start,
                last=end,
                **group(steps),
                ending=step_sums([end]),
                remainder=step_sums(steps[:-1]),
                gen2={k: sum(row["gen2"][i] for row in ranks[k]) for k in ROLES},
            )
        )
    omissions = []
    for size in (WIDTH, 2 * WIDTH):
        windows = [
            dict(
                first=start,
                last=start + size - 1,
                **wall([s for s in TIMED if not start <= s < start + size]),
            )
            for start in range(TIMED.start, TIMED.stop - size + 1, WIDTH)
        ]
        gains = [w["saved_ms_per_update"] for w in windows]
        omissions.append(
            dict(
                omitted_updates=size,
                windows=windows,
                min_saved_ms_per_update=min(gains),
                max_saved_ms_per_update=max(gains),
            )
        )
    return dict(
        jobs=jobs,
        crop=384,
        depth=12,
        world_size=WORLD,
        ranks=ranks,
        wall=timed,
        all_updates=full,
        warmup=warmup,
        warmup_drain=group([220]),
        groups=dict(
            all=group(TIMED),
            intermediate=group(ENDS[:-1]),
            drain=group([400]),
            remainder=group([s for s in TIMED if s not in ENDS]),
        ),
        without_step_400=wall(TIMED[:-1]),
        periods=periods,
        omissions=omissions,
        faster_periods=sum(p["wall"]["saved_s"] > 0 for p in periods),
    )


def verify(report, pair):
    expected = summarize(report["ranks"], pair)
    check(
        json.dumps(report, sort_keys=True, allow_nan=False)
        == json.dumps(expected, sort_keys=True, allow_nan=False)
    )
    return report


def extract(root, jobs):
    from scripts.openbind.profiling import compare_runs, observations, zip_receive
    from scripts.openbind.summarize import read_rank

    valid_jobs(jobs)
    pair = zip_receive.extract(root, *jobs)
    read = zip_receive.graph.read
    plan = read(root / "plan.json")
    check(
        "gc_counts_sha256" in plan
        and plan.get("receiver_first", False) is (jobs[0] > jobs[1])
    )
    ranks = {}
    for key, role, job in zip(zip_receive.KEYS, ROLES, jobs, strict=True):
        attempt = compare_runs.attempt(root, "candidate", key)
        check(
            (attempt / "id").read_text().strip() == str(job) == str(pair[role]["job"])
        )
        run = compare_runs.run_path(attempt)
        summary, _, _, timed, _ = compare_runs.load_run(run)
        check(timed == list(TIMED))
        sensors = []
        observations.training(
            root,
            plan,
            f"candidate-{key}",
            summary,
            pair[role]["valid_tokens_per_second"],
            SimpleNamespace(writerow=sensors.append),
        )
        by_step = {(s["rank"], s["step"]): s for s in sensors}
        check(len(by_step) == len(sensors) == WORLD * len(ALL))
        ranks[role] = []
        for r in range(WORLD):
            _, updates, epochs, timed = read_rank(
                run / f"metrics/rank-{r:05d}.jsonl", r, WORLD
            )
            check(timed == list(TIMED) and list(updates) == list(ALL))
            close(math.fsum(updates[s]["seconds"] for s in TIMED), epochs[0][1])
            # zip_receive already checked the complete per-rank collection records.
            counts = read(attempt / f"rank-{r}/gc-counts.json")["counts"]
            row = dict(
                gen2=[
                    b[1] - a[1] for a, b in zip(counts[:-1], counts[1:], strict=True)
                ],
                residual=counts[-1][-1],
                **{k: [] for k in COLUMNS},
            )
            for s in ALL:
                sample = by_step[r, s]
                check(sample["phase"] == ("warmup" if s <= 220 else "timed"))
                close(sample["seconds"], updates[s]["seconds"])
                check(0 <= number(sample["gpu"]) <= 100 + 1e-10)
                row["seconds"].append(updates[s]["seconds"])
                row["gpu_pct"].append(min(100, sample["gpu"]))
                row["gauge_w"].append(sample["watts"])
                row["joules"].append(sample["joules"])
            ranks[role].append(row)
    return summarize(ranks, pair)


if __name__ == "__main__":
    try:
        if len(sys.argv) == 4 and sys.argv[1] == "--verify":
            report, original = (json.loads(Path(p).read_bytes()) for p in sys.argv[2:])
            result = verify(report, original)["wall"]
        else:
            result = extract(Path.cwd(), list(map(int, sys.argv[1:])))
        print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    except Exception:
        sys.exit("Invalid clean collection period evidence")
