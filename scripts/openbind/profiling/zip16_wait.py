"""Localize late D16 vs D12 handoffs. Use PYTHONPATH=candidate/src
python3 -BS - 9602 9603 with this file on stdin in the completed campaign.
Use --compare-cpu locally to print the archived rank and step comparison.

Each draw maps to the same numbered update on the sized, in-order loader.
A positive ready_minus_request_s means the result thread received storage
handles after the consumer requested the batch. The ordered worker refills
the slot for draw i in the call consuming draw i-depth. Its exact start,
archive cost per draw and IPC service time were never recorded. The archive
clocks cover all 180 timed draws of each worker. All timing is rank-local.

Step sets partition each job's slowest cumulative rank. Their wall deltas
sum to the measured wall difference. Maxima are separate diagnostics.
Coincidence or absence of lateness on the other arm cannot identify a
causal delay, an idle GPU interval or a saving from yet another depth.
"""

import json
import math
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__ and sys.argv[1:] == ["--compare-cpu"]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import compare_runs
from scripts.openbind.profiling import zip16_depth as depth
from scripts.openbind.summarize import read_rank, require

READER = "9f2a438a255b80f3b4e643af372258c4cf6ee321233d72cbc888f4124a273a88"
RANKS = range(16)
STEPS = range(221, 401)
NS = 10**9


def _rank(attempt, run, rank, d):
    folder = attempt / f"rank-{rank}"
    require(not folder.is_symlink(), "Linked receiver evidence")
    draws = depth.read(folder / "receiver.json")["deliveries"]
    clock = depth.zip16_depth_rank.validate(
        depth.read(folder / "depth.json"), draws, rank, d
    )
    _, rows, epochs, timed = read_rank(run / f"metrics/rank-{rank:05d}.jsonl", rank, 16)
    require(
        timed == list(STEPS)
        and [r["ordinal"] for r in draws["draws"]] == list(range(1, 201)),
        "Wrong delivery schedule",
    )
    # Both arms ran the bounded worker, so both sets use baseline filenames.
    worker = [
        depth.read(attempt / f"zip-stream/baseline-{rank}-{n}.json") for n in (20, 200)
    ]
    return dict(
        request=clock["requests_ns"],
        wait=clock["waits_ns"],
        lag=[r["ready_minus_request_ns"] for r in draws["draws"]],
        seconds={s: rows[s]["seconds"] for s in timed},
        timed=epochs[0][1],
        archive_s=(worker[1]["elapsed_ns"] - worker[0]["elapsed_ns"]) / NS,
        archive_cpu_s=(worker[1]["cpu_ns"] - worker[0]["cpu_ns"]) / NS,
    )


def _event(rank, s, d):
    """Return post-IPC intervals. No clocks cross a rank or job boundary."""
    t, lag, wait = rank["request"], rank["lag"], rank["wait"]
    i = s - 201
    j = i - d
    ready = [a + b for a, b in zip(t, lag, strict=True)]
    # Request k had the full lookahead ready if even its newest scheduled
    # draw had already arrived. Limit this search to the refill for i.
    full = [k for k in range(j + 1) if ready[k + d - 1] <= t[k]]
    return dict(
        wait_s=wait[i] / NS,
        ready_minus_request_s=lag[i] / NS,
        rank_update_s=rank["seconds"][s],
        previous_ready_minus_request_s=lag[i - 1] / NS,
        request_interval_s=(t[i] - t[i - 1]) / NS,
        ready_interval_s=(ready[i] - ready[i - 1]) / NS,
        refill_step=s - d,
        refill_wait_s=wait[j] / NS,
        previous_ready_minus_refill_end_s=(ready[i - 1] - t[j] - wait[j]) / NS,
        refill_request_to_ready_s=(ready[i] - t[j]) / NS,
        last_full_request_step=201 + full[-1] if full else None,
    )


def _arm(ranks, report):
    d = report["depth"]
    slow = max(RANKS, key=lambda r: ranks[r]["timed"])
    by_rank = []
    for r, data in enumerate(ranks):
        late = [s for s in STEPS if data["lag"][s - 201] > 0]
        by_rank.append(
            dict(
                rank=r,
                late=len(late),
                first=min(late, default=None),
                last=max(late, default=None),
                late_wait_s=sum(data["wait"][s - 201] for s in late) / NS,
                archive_s=data["archive_s"],
                archive_cpu_s=data["archive_cpu_s"],
            )
        )
    steps = {}
    for s in STEPS:
        i = s - 201
        maximum = max(RANKS, key=lambda r: ranks[r]["seconds"][s])
        steps[s] = dict(
            late=[r for r in RANKS if ranks[r]["lag"][i] > 0],
            max_wait_s=max(r["wait"][i] for r in ranks) / NS,
            max_update_s=ranks[maximum]["seconds"][s],
            max_update_rank=maximum,
            timed_rank_update_s=ranks[slow]["seconds"][s],
        )
    late = [s for s in STEPS if steps[s]["late"]]
    handoff = report["handoff"]["221_400"]
    result = dict(
        job=report["job"],
        depth=d,
        timed_rank=slow,
        timed_s=ranks[slow]["timed"],
        sum_step_max_wait_s=math.fsum(x["max_wait_s"] for x in steps.values()),
        sum_step_max_update_s=math.fsum(x["max_update_s"] for x in steps.values()),
        late_draws=sum(v["late"] for v in by_rank),
        late_steps=len(late),
        first=min(late, default=None),
        last=max(late, default=None),
        by_rank=by_rank,
    )
    require(
        result["timed_s"] == report["timed_seconds"]
        and result["late_draws"] == handoff["late"]
        and result["late_steps"] == handoff["late_steps"]
        and [v["late"] for v in by_rank] == handoff["late_by_rank"]
        and math.isclose(result["sum_step_max_wait_s"], handoff["sum_step_max_wait_s"])
        and math.isclose(
            result["sum_step_max_update_s"], 180 * handoff["mean_max_rank_seconds"]
        )
        and math.isclose(
            sum(x["archive_s"] for x in by_rank), report["archive_elapsed_s"]
        )
        and math.isclose(
            sum(x["archive_cpu_s"] for x in by_rank), report["archive_cpu_s"]
        ),
        "Inconsistent delivery clocks",
    )
    return result, steps


def _bucket(steps, a, b):
    """Partition updates, including the rare case of several late ranks."""
    result = dict(steps=len(steps))
    for name, rows in (("depth16", a), ("depth12", b)):
        result[name] = {
            k: math.fsum(rows[s][k] for s in steps)
            for k in ("timed_rank_update_s", "max_wait_s", "max_update_s")
        }
    result["wall_delta_s"] = (
        result["depth12"]["timed_rank_update_s"]
        - result["depth16"]["timed_rank_update_s"]
    )
    return result


def compare(ranks16, ranks12, pair):
    left, a = _arm(ranks16, pair["depth16"])
    right, b = _arm(ranks12, pair["depth12"])
    groups = dict(both=[], depth12_only=[], depth16_only=[], neither=[])
    events = []
    same = 0
    for step in STEPS:
        x, y = set(a[step]["late"]), set(b[step]["late"])
        if not x and not y:
            groups["neither"].append(step)
            continue
        groups["both" if x and y else "depth16_only" if x else "depth12_only"].append(
            step
        )
        same += len(x & y)
        events.append(
            dict(
                step=step,
                depth16=a[step],
                depth12=b[step],
                arrivals=[
                    dict(
                        rank=r,
                        depth16=_event(ranks16[r], step, 16),
                        depth12=_event(ranks12[r], step, 12),
                    )
                    for r in sorted(x | y)
                ],
            )
        )
    buckets = {k: _bucket(ss, a, b) for k, ss in groups.items()}
    for name, result in (("depth16", left), ("depth12", right)):
        require(
            math.isclose(
                math.fsum(row[name]["timed_rank_update_s"] for row in buckets.values()),
                result["timed_s"],
                abs_tol=1e-5,
            ),
            "Inconsistent timed rank",
        )
    return dict(
        version=1,
        timed_steps=180,
        depth16=left,
        depth12=right,
        wall_delta_s=right["timed_s"] - left["timed_s"],
        sum_step_max_wait_delta_s=right["sum_step_max_wait_s"]
        - left["sum_step_max_wait_s"],
        shared_late_rank_steps=same,
        depth12_only_rank_steps=right["late_draws"] - same,
        depth16_only_rank_steps=left["late_draws"] - same,
        groups=buckets,
        events=events,
    )


def extract(root, job16, job12):
    root = Path(root).resolve()
    reader = root / "candidate/src/scripts/openbind/profiling/zip16_depth.py"
    require(
        reader == Path(depth.__file__).resolve() and depth.rerun.sha(reader) == READER,
        "Expected the staged depth reader",
    )
    pair = depth.extract(root, job16, job12)
    ranks = []
    for side, d in (("baseline", 16), ("candidate", 12)):
        attempt = compare_runs.attempt(root, side, depth.KEY)
        run = compare_runs.run_path(attempt)
        ranks.append([_rank(attempt, run, r, d) for r in RANKS])
    return compare(*ranks, pair)


def _paced(rows, i, d):
    """Previous arrival gap and refill lead, both in seconds, and lateness."""
    # Readiness and request slip use the same open-loop target. Each new
    # target advances by the previous span, including any historical wait.
    j = i - d
    _, lag, slip, _ = rows[i]
    span, previous, _, _ = rows[i - 1]
    gap = span + lag - previous
    previous_arrival = sum(r[0] for r in rows[j : i - 1]) + previous
    refill_return = rows[j][2] + rows[j][3]
    return gap / NS, (previous_arrival - refill_return) / NS, lag > slip


def _selected(record):
    draws = {}
    for event in record["events"]:
        step = event["step"]
        for row in event["arrivals"]:
            rank = row["rank"]
            if rank not in event["depth16"]["late"]:
                continue
            require(
                rank in RANKS and step in STEPS and (rank, step) not in draws,
                "Unexpected selection",
            )
            for d in (16, 12):
                x = row[f"depth{d}"]
                gap = x["ready_interval_s"]
                require(
                    x["refill_step"] == step - d
                    and (x["ready_minus_request_s"] > 0)
                    == (rank in event[f"depth{d}"]["late"])
                    and math.isclose(
                        gap,
                        x["request_interval_s"]
                        + x["ready_minus_request_s"]
                        - x["previous_ready_minus_request_s"],
                        abs_tol=1e-9,
                    )
                    and math.isclose(
                        x["refill_request_to_ready_s"] - gap - x["refill_wait_s"],
                        x["previous_ready_minus_refill_end_s"],
                        abs_tol=1e-9,
                    ),
                    "Inconsistent receiver intervals",
                )
            draws[rank, step] = row
    require(
        record["version"] == 1
        and record["timed_steps"] == 180
        and record["depth16"]["job"] == 9602
        and record["depth12"]["job"] == 9603
        and len(draws) == record["depth16"]["late_draws"] == 8,
        "Wrong late delivery selection",
    )
    return draws


def compare_cpu():
    """Use only the published local receipts. Never read private job trees."""
    from scripts.openbind.profiling import lead_cpu

    root = (
        Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
    )

    def read(name, sha):
        path = root / name
        require(lead_cpu.sha(path) == sha, "Changed timing archive")
        return json.loads(path.read_bytes())

    waits = read(
        "zip16-bounded-depth-waits.json",
        "6b07621a62e7fd2c630e3439d1c66f19bd6f6cc6791629ce784f3346c0f4098c",
    )
    selected = _selected(waits)
    lines = [
        "### Arrival gaps at the eight late deliveries in job 9602",
        "",
        "Each row uses the same eight rank and update pairs. The gap measures "
        "seconds between consecutive receiver arrivals. A positive refill lead "
        "means the call that queued this draw returned before the previous arrival.",
        "",
        "| Run | Reader | Eight gaps, sum (s) | Refill lead, min–max (s) "
        "| Late of 8 | Late of 2,880 | Refill first of 2,880 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    def add(job, label, rows, late, early):
        gaps, leads, flags = zip(*rows, strict=True)
        require(len(gaps) == 8 and min(leads) > 0, "Unexpected selected refill order")
        lines.append(
            f"| {job} | {label} | {math.fsum(gaps):.3f} | "
            f"{min(leads):.2f}–{max(leads):.2f} | {sum(flags)} | {late} | {early} |"
        )

    for d in (16, 12):
        name = f"depth{d}"
        arm = waits[name]
        rows = [row[name] for row in selected.values()]
        add(
            arm["job"],
            f"Training, bounded D{d}",
            [
                (
                    x["ready_interval_s"],
                    x["previous_ready_minus_refill_end_s"],
                    x["ready_minus_request_s"] > 0,
                )
                for x in rows
            ],
            arm["late_draws"],
            "—",
        )
    for job, archive, digest, manifest, labels in (
        (
            9548,
            depth.TIMINGS,
            depth.MARKERS["zip16_depth_cpu_sha256"],
            depth.CPU_MANIFEST,
            ("bounded D12", "bounded D16"),
        ),
        (
            9557,
            "zip16-wide-overlap-cpu-timings.json",
            "1f49c869848a0d4fd88b381284bd11a7cb7eb7550cb1a711be8980353dc197c2",
            "c5381febfeb411ac0672844b4abdba0fc2694d43f4ced41a854819e5be58a5e6",
            ("wide D12", "wide D12 with overlap"),
        ),
    ):
        replay = read(archive, digest)
        proof = lead_cpu.validate(
            replay, job=job, manifest=manifest, overlap=job == 9557
        )
        for side, label in zip(("baseline", "candidate"), labels, strict=True):
            arm = replay[side]
            all_draws = {
                (r, s): _paced(arm["ranks"][r], s - 201, arm["depth"])
                for r in RANKS
                for s in STEPS
            }
            require(
                len(all_draws) == proof[side]["timed"]["draws"] == 2880,
                "Incomplete CPU timing window",
            )
            add(
                job,
                f"CPU, {label}",
                [all_draws[p] for p in selected],
                sum(x[2] for x in all_draws.values()),
                sum(x[1] > 0 for x in all_draws.values()),
            )
    lines.extend(
        [
            "",
            "All eight refills returned before the previous arrival in every run. "
            "Training retained paired refill intervals only on affected steps. "
            "Late means the batch arrived after the actual request.",
            "",
            "The eight cases were selected after observing stalls on ranks 8 and 9. "
            "CPU runs replayed "
            "job 9516 on one host with fixed deadlines and no rank barriers. "
            "Arrival gaps include worker and IPC time together. Summing them "
            "across ranks cannot establish a training speedup.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--compare-cpu"]:
            print(compare_cpu())
            sys.exit(0)
        require(len(sys.argv) == 3, "Expected D16 D12 jobs")
        print(json.dumps(extract(Path.cwd(), *map(int, sys.argv[1:])), allow_nan=False))
    except Exception as error:
        tb = error.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(f"Wait check failed in {tb.tb_frame.f_code.co_name}:{tb.tb_lineno}")
