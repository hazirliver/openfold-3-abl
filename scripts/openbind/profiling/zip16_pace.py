"""Model ordered delivery on the two measured 16-rank depth schedules.

Stream this module on stdin to the completed 9602/9603 campaign with
PYTHONPATH=candidate/src python3 -BS - --extract. Only request-relative
nanosecond triplets leave the campaign. Run locally as a module to recheck
the full matrices and generate the report.
"""

import json
import sys
from pathlib import Path
from statistics import fmean, median, quantiles

ARMS = (("depth16", "baseline", 9602, 16), ("depth12", "candidate", 9603, 12))
NS = 10**9
ROOT = "docs/research/profiling/hopper-20261225"
STEM = "zip16-bounded-depth"
READER = "9f2a438a255b80f3b4e643af372258c4cf6ee321233d72cbc888f4124a273a88"


def check(condition):
    if not condition:
        raise ValueError("Inconsistent two-host delivery timings")


def extract(root):
    from scripts.openbind.profiling import compare_runs
    from scripts.openbind.profiling import zip16_depth as depth

    reader = root / "candidate/src/scripts/openbind/profiling/zip16_depth.py"
    check(
        reader == Path(depth.__file__).resolve() and depth.rerun.sha(reader) == READER
    )
    pair = depth.extract(root, 9602, 9603)
    result = {}
    for key, side, job, d in ARMS:
        check(pair[key]["job"] == job and pair[key]["depth"] == d)
        attempt = compare_runs.attempt(root, side, depth.KEY)
        ranks = []
        for rank in range(16):
            directory = attempt / f"rank-{rank}"
            check(not directory.is_symlink())
            log = depth.read(directory / "receiver.json")["deliveries"]
            observation = depth.zip16_depth_rank.validate(
                depth.read(directory / "depth.json"), log, rank, d
            )
            lag = [x["ready_minus_request_ns"] for x in log["draws"]]
            ranks.append(
                list(
                    zip(
                        observation["requests_ns"],
                        lag,
                        observation["waits_ns"],
                        strict=True,
                    )
                )
            )
        result[key] = dict(job=job, depth=d, ranks=ranks)
    return result


def validate(data, pair, waits):
    from scripts.openbind.profiling import zip16_wait as history

    check(data.keys() == {k for k, *_ in ARMS})
    for key, _, job, d in ARMS:
        ranks = data[key]["ranks"]
        source = pair[key]
        check(
            data[key] == dict(job=job, depth=d, ranks=ranks)
            and type(data[key]["job"]) is type(data[key]["depth"]) is int
            and source["job"] == waits[key]["job"] == job
            and source["depth"] == waits[key]["depth"] == d
            and len(ranks) == 16
        )
        for rows in ranks:
            check(type(rows) is list and len(rows) == 200 and rows[0][0] == 0)
            done, prior = 0, -600 * NS
            for i, row in enumerate(rows):
                check(
                    type(row) is list
                    and len(row) == 3
                    and all(type(v) is int for v in row)
                )
                request, lag, wait = row
                ready = request + lag
                check(
                    request >= done
                    and request <= 3600 * NS
                    and prior <= ready <= request + wait
                    and 0 <= wait < 600 * NS
                    and (i < d or ready >= rows[i - d][0])
                )
                done, prior = request + wait, ready
        for label, first, stop in (("warmup", 0, 20), ("timed", 20, 200)):
            receiver = source["receiver"][label]
            sample = [v for rank in ranks for v in rank[first:stop]]
            wait_ms = [v[2] / 1e6 for v in sample]
            check(
                len(sample) == receiver["deliveries"]
                and sum(v[1] <= 0 for v in sample) == receiver["ready"]
                and fmean(wait_ms) == receiver["wait_ms"]
                and max(wait_ms) == receiver["max_wait_ms"]
                and median(wait_ms) == receiver["median_wait_ms"]
                and quantiles(wait_ms, n=20, method="inclusive")[-1]
                == receiver["p95_wait_ms"]
                and median(v[1] / 1e6 for v in sample)
                == receiver["median_ready_minus_request_ms"]
            )
        changes = source["handoff"]["221_400"]
        check(
            [sum(lag > 0 for _, lag, _ in rows[20:]) for rows in ranks]
            == changes["late_by_rank"]
            and abs(
                sum(max(r[i][2] for r in ranks) for i in range(20, 200)) / NS
                - changes["sum_step_max_wait_s"]
            )
            < 1e-8
        )
        for event in waits["events"]:
            step = event["step"]
            check(
                [i for i, rows in enumerate(ranks) if rows[step - 201][1] > 0]
                == event[key]["late"]
            )
            for arrival in event["arrivals"]:
                req, lag, wait = zip(*ranks[arrival["rank"]], strict=True)
                previous = arrival[key]
                role = dict(
                    request=req,
                    lag=lag,
                    wait=wait,
                    seconds={step: previous["rank_update_s"]},
                )
                check(history._event(role, step, d) == previous)
    return data


def simulate(arm, *, exposure=1.0, head_s=0, service_pct=0, step_ms=0, focus=None):
    """Advance the shared trainer clock only after exposed delays change.

    Replay one effective ordered producer on each rank. A free slot is
    eligible at the end of the corresponding next() call. This choice
    treats the observed gap after prior readiness and refill as service,
    including overhead outside the CPU worker. Preserve delivery overhead.
    """
    rows = arm["ranks"]
    d = arm["depth"]
    check(
        0 < exposure <= 1
        and 0 <= head_s <= 30
        and 0 <= service_pct <= 20
        and 0 <= step_ms <= 200
    )
    chosen = set(range(len(rows))) if focus is None else set(focus)
    check(chosen <= set(range(len(rows))))
    ends = [[] for _ in rows]
    arrivals = [0] * len(rows)
    shift, warm = 0, 0
    late = [0] * len(rows)
    for i in range(200):
        old = new = 0
        for r, rank in enumerate(rows):
            request, lag, wait = rank[i]
            ready = request + lag
            now = request - shift
            if i:
                check(now >= ends[r][-1])
                prior = rank[i - 1][0] + rank[i - 1][1]
                start = arrivals[r]
                if i >= d:
                    release, _, duration = rank[i - d]
                    prior = max(prior, release + duration)
                    start = max(start, ends[r][i - d])
                gap = ready - prior
                check(gap >= 0)
                saved = round(gap * service_pct / 100) if r in chosen else 0
                arrivals[r] = start + gap - saved
            else:
                arrivals[r] = ready - (round(head_s * NS) if r in chosen else 0)
            now_lag = max(0, arrivals[r] - now)
            old = max(old, lag)
            new = max(new, now_lag)
            # Wait includes IPC handling after both prerequisites are met.
            ends[r].append(now + now_lag + wait - max(0, lag))
            late[r] += int(i >= 20 and now_lag > 0)
        shift += round(exposure * (old - new))
        if i == 19:
            warm = shift
        elif i >= 20:
            shift += round(step_ms * 1e6)
    return dict(
        warmup_s=warm / NS,
        timed_ms=(shift - warm) / 180e6,
        total_s=shift / NS,
        late=sum(late),
        late_by_rank=late,
    )


def inputs(root):
    import hashlib

    from scripts.openbind.profiling import hopper_scorecard as card

    path = root / f"{STEM}-pace.json"
    check(
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "e08b6e384f12ac1a29e8f4dbeb90ee10b0acb359f116deb46ff6808e28cb6746"
    )
    pair = card.read(root / f"{STEM}.json")
    card.timing(card.depth_pair(root), 384, pair)
    return validate(card.read(path), pair, card.read(root / f"{STEM}-waits.json"))


def report(root):
    records = inputs(root)
    scenarios = (
        ("Unchanged", {}),
        ("First delivery 1 s earlier", dict(head_s=1)),
        ("First delivery 30 s earlier", dict(head_s=30)),
        ("Shorten service 1%", dict(service_pct=1)),
        ("Shorten service 2%", dict(service_pct=2)),
        ("Shorten service 5%", dict(service_pct=5)),
        ("Shorten service 5% only on ranks 8 and 9", dict(service_pct=5, focus=(8, 9))),
        ("Save 50 ms on trainer", dict(step_ms=50)),
        ("Save 100 ms on trainer", dict(step_ms=100)),
        (
            "Shorten service 5% and save 50 ms on trainer",
            dict(service_pct=5, step_ms=50),
        ),
    )
    out = [
        "# How a faster trainer changes input stalls on two hosts",
        "",
        "[Jobs 9602 and 9603](zip16-bounded-depth.json) each have "
        "[3,200 ordered deliveries](zip16-bounded-depth-pace.json) on 16 ranks. "
        "Unchanged rows replay [observed late draws](zip16-bounded-depth-waits.md). "
        "All other rows are projections.",
        "",
        "At each step, advance subsequent requests on every rank by the assumed "
        "trainer saving and the exposed change in the longest delivery delay. "
        "Columns show half and full exposure. These cases measure sensitivity. "
        "Positive values favor the change.",
        "",
        "| Job · depth | Change | Late draws, ½ / full | Timed ms saved per update, "
        "½ / full | All 200 s saved, ½ / full |",
        "|---|---|---:|---:|---:|",
    ]
    for key, _, job, d in ARMS:
        arm = records[key]
        for label, kwargs in scenarios:
            a, b = (simulate(arm, exposure=e, **kwargs) for e in (0.5, 1))
            out.append(
                f"| {job} · {d} | {label} | {a['late']} / {b['late']} | "
                f"{a['timed_ms']:.1f} / {b['timed_ms']:.1f} | "
                f"{a['total_s']:.1f} / {b['total_s']:.1f} |"
            )
    out.extend(
        [
            "",
            "A producer starts each draw after the previous arrival and the return "
            "of the request that freed its slot. Service is the remaining gap to "
            "arrival. It includes CPU work, I/O and transfer of storage handles. "
            "The model keeps post-arrival overhead fixed and uses relative clocks "
            "within each rank. Actual service can change with contention.",
            "",
            "Advancing the first delivery preserves later service durations. "
            "A 30 s lead is hypothetical. Worker initialization and the available "
            "overlap were not observed. Service savings apply after the first draw, "
            "including warmup. Trainer savings begin at step 221. Ranks 8 and 9 "
            "were chosen after observing stalls. Only a fresh training comparison "
            "can establish a speedup.",
        ]
    )
    return "\n".join(out)


if __name__ == "__main__":
    if sys.argv[1:] == ["--extract"]:
        try:
            print(
                json.dumps(extract(Path.cwd()), allow_nan=False, separators=(",", ":"))
            )
        except Exception as exc:
            tb = exc.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            sys.exit(f"Read failed in {tb.tb_frame.f_code.co_name} at {tb.tb_lineno}")
    else:
        check(len(sys.argv) == 1)
        print(report(Path(ROOT)))
