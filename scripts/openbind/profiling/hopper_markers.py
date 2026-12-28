"""Export one verified 1x8 cuEq 384 depth-8 marker attempt without identifiers.

PYTHONPATH="$C/src" python3 -B - "$attempt" < hopper_markers.py

Host intervals are relative to the earliest previous batch-end boundary, in ms.
EMA is from the previous update. Last arrival refers to the first reduction
inside gradient averaging. Slowest callback maximizes the per-update metric
duration. Neither changing-rank sum gives throughput. Use timed_seconds from
the longest complete rank window. Telemetry includes startup and shutdown.
Optional rank-local gc rows are [start_ms, end_ms, process_cpu_ms, generation,
collected, uncollectable]. Use the same origin as the surrounding intervals.
"""

import csv
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

from scripts.openbind.profiling.timeline import extract
from scripts.openbind.summarize import load_run, read_rank

RANKS = range(8)
TIMED = range(221, 401)
PHASES = (
    "ema",
    "wait",
    "transfer",
    "run_trunk",
    "_rollout",
    "_train_diffusion",
    "loss",
    "backward",
    "clip_and_accumulate",
    "_sync_and_average_grads",
    "adam",
    "reset_accumulator",
)
WORKER = (
    "create_structure_features",
    "create_msa_features",
    "create_template_features",
)
CADENCE = (
    "timed_seconds",
    "warmup_seconds",
    "all_updates_seconds",
    "first_update_seconds",
    "seconds_per_update",
    "crops_per_second",
    "p50_max_rank_seconds",
    "p95_max_rank_seconds",
    "peak_allocated_bytes",
    "peak_reserved_bytes",
)


class Invalid(ValueError):
    """Only fixed diagnostic messages can reach stderr."""


def check(condition, message):
    if not condition:
        raise Invalid(message)


def number(x):
    check(type(x) in (int, float) and math.isfinite(x), "Invalid numeric field")
    return x


def stats(values):
    values = sorted(map(number, values))
    n = len(values)
    check(n, "Empty distribution")
    return dict(
        count=n,
        mean=round(statistics.fmean(values), 4),
        p50=round(statistics.median(values), 4),
        p95=round(values[math.ceil(n * 0.95) - 1], 4),
        max=round(values[-1], 4),
    )


def read(path):
    return json.loads(path.read_bytes())


def verify(attempt):
    check((attempt / "verified").is_file(), "Missing verification")
    check(
        (attempt / "config").read_text().split()
        == ["cueq", "384", "markers", "232", "238", "400", "0"],
        "Unexpected marker configuration",
    )
    log = (attempt / "job.log").read_text(errors="replace")
    markers = re.findall(
        r"OF3_PREFETCH rank=([0-7]) workers=1 depth=8 persistent=False\b", log
    )
    check(
        len(markers) == log.count("OF3_PREFETCH") and set(markers) == set("01234567"),
        "Unverified loader depth",
    )

    # Resolve the basename inside the campaign so copied attempts are portable.
    name = Path((attempt / "run").read_text().strip()).name
    check(re.fullmatch(r"compare-cueq-384-\d+", name), "Unexpected run")
    run = attempt.parent / "runs" / name
    check(
        (attempt / "id").read_text().strip() == name.rsplit("-", 1)[1], "Mismatched run"
    )
    runner = (run / "runner.yaml").read_text()
    for key, value in (("devices", "8"), ("num_nodes", "1")):
        check(
            re.findall(rf"(?m)^ *{key}: *(\d+) *$", runner) == [value],
            "Expected one eight-device node",
        )
    summary, samples, _, timed, _ = load_run(run)
    saved = read(run / "summary.json")
    expected = dict(
        run=name,
        world_size=8,
        distinct_devices=8,
        start_step=200,
        end_step=400,
        updates=200,
        timed_updates=180,
        crops=1600,
        diffusion_samples=32,
        matmul_precision="high",
        precision="bf16-mixed",
        turbo_backend=None,
    )
    check(
        all(summary[k] == saved[k] == v for k, v in expected.items())
        and timed == list(TIMED)
        and all(s["complete"] is True and s["finite"] is True for s in (summary, saved))
        and "H100" in summary["device"]
        and summary["requested_backends"]["use_cueq_triangle_kernels"] is True
        and summary["provenance"]["dispatch_observed"] is True
        and saved["input_hashes"] == summary["input_hashes"]
        and saved["provenance"] == summary["provenance"],
        "Workload or provenance mismatch",
    )
    for field in CADENCE:
        check(
            number(summary[field]) > 0
            and math.isclose(summary[field], number(saved[field])),
            "Timing or memory mismatch",
        )

    checkpoint = read(run / "verified.json")
    check(
        checkpoint["global_step"] == 400
        and checkpoint["next_epoch"] == 2
        and all(
            number(checkpoint[k]["trunk_max_abs"]) > 0
            for k in ("online_delta", "ema_delta")
        ),
        "Checkpoint mismatch",
    )
    audit = read(attempt / "audit.json")
    epoch = audit["epochs"][1]
    valid_counts = [[m["valid_tokens"] for m in samples[s]] for s in sorted(samples)]
    check(
        audit["matches"] == [dict(run=name, epoch=1, matched_samples=1600)]
        and epoch["epoch"] == 1
        and epoch["samples"] == 1600
        and epoch["input_hashes"]["valid_tokens"]
        == hashlib.sha256(json.dumps(valid_counts).encode()).hexdigest()
        and all(
            epoch["input_hashes"][k] == summary["input_hashes"][k]
            for k in ("tokens", "crop_sha256", "pdb_id", "preferred_chain_or_interface")
        ),
        "Audit mismatch",
    )
    callback = {step: [] for step in TIMED}
    for rank in RANKS:
        start, rows, epochs, measured = read_rank(
            run / "metrics" / f"rank-{rank:05d}.jsonl", rank, 8
        )
        check(
            start["epoch"] == 1 and measured == timed and len(epochs) == 1,
            "Epoch mismatch",
        )
        for step, row in rows.items():
            (sample,) = row["microbatches"]
            check(
                row["finite"] is True
                and number(row["seconds"]) > 0
                and number(row["grad_norm"]) == number(sample["grad_norm"]) >= 0
                and number(row["loss"]) == number(sample["components"]["loss"])
                and all(math.isfinite(number(x)) for x in sample["components"].values())
                and sample["tokens"] == 384
                and 0 < number(sample["valid_tokens"]) <= 384
                and sample["recycles"] in range(4),
                "Incomplete or invalid update",
            )
            if step in TIMED:
                callback[step].append(1000 * row["seconds"])
        elapsed = sum(callback[u][rank] for u in TIMED) / 1000
        check(
            math.isclose(elapsed, number(epochs[0][1]), abs_tol=1e-5),
            "Rank window mismatch",
        )
    valid = sum(x["valid_tokens"] for step in TIMED for x in samples[step])
    result = dict(
        depth=8,
        crop=384,
        world_size=8,
        timed_updates=180,
        checked_updates=200,
        matched_samples=1600,
        finite=True,
        valid_tokens=valid,
        tokens_per_second=valid / summary["timed_seconds"],
        **{k: summary[k] for k in CADENCE},
    )
    return result, callback, samples


def ordered(intervals, start, stop):
    for a, b in intervals:
        check(
            start - 0.002 <= number(a) <= number(b) <= stop + 0.002,
            "Unordered or out-of-window interval",
        )
        start = b


def duration(pair):
    return pair[1] - pair[0]


def phases(row):
    worker = row["worker"]
    request, acquired = row["wait"]
    ready = worker["collate"][1]
    lag = max(0, min(ready, acquired) - request)
    msa_start, msa_end = worker["create_msa_features"]
    reductions = sum(map(duration, row["reduce"]))
    return {
        **{p: duration(row[p]) for p in PHASES},
        "unknown": row["unknown"],
        "elapsed": row["elapsed"],
        **{p: duration(worker[p]) for p in (*WORKER, "create_all_features", "collate")},
        # These are nested, not additional intervals.
        "wait_until_collated": lag,
        "wait_after_collated": acquired - request - lag,
        "wait_during_msa": max(0, min(acquired, msa_end) - max(request, msa_start)),
        "reduce": reductions,
        "average_outside_reduce": duration(row["_sync_and_average_grads"]) - reductions,
    }


def analyze(timeline, callback, samples):
    check(list(timeline) == list(TIMED), "Incomplete marker window")
    groups = dict(all=[], last_arrival=[], slowest_callback=[])
    skew = []
    longest = waiting = same = 0
    latest_worker = [-math.inf] * 8
    bounds = [0.0] * 8
    origin = 0.0
    for step, entry in timeline.items():
        rows = entry["ranks"]
        check([r["rank"] for r in rows] == list(RANKS), "Rank mismatch")
        for i, row in enumerate(rows):
            # timeline.extract builds a numeric record, except for sample counts.
            row.pop("sample", None)
            check(
                row["cycles"] == samples[step][i]["recycles"] + 1,
                "Cycle count mismatch",
            )
            end = number(row["end"])
            start = end - number(row["elapsed"])
            ordered([row[p] for p in PHASES], start, end)
            check(
                abs(
                    row["elapsed"]
                    - sum(duration(row[p]) for p in PHASES)
                    - number(row["unknown"])
                )
                < 0.02,
                "Host coverage mismatch",
            )
            check(
                len(row["reduce"]) == 3 and row["arrival"] == row["reduce"][0][0],
                "Incomplete reduction markers",
            )
            ordered(row["reduce"], *row["_sync_and_average_grads"])
            worker = row["worker"]
            ordered([worker[p] for p in WORKER], *worker["create_all_features"])
            ordered(
                [worker["create_all_features"], worker["collate"]],
                latest_worker[i] - origin,
                row["wait"][1] + 1,
            )
            latest_worker[i] = origin + worker["collate"][1]
            bounds[i] += row["elapsed"]
        origin += min(r["end"] for r in rows)
        by_rank = list(map(phases, rows))
        late = max(RANKS, key=lambda r: rows[r]["arrival"])
        slow = max(RANKS, key=callback[step].__getitem__)
        skew.append(entry["skew"])
        longest += by_rank[late]["wait"] == max(r["wait"] for r in by_rank)
        waiting += by_rank[late]["wait_until_collated"] > 0
        same += late == slow
        groups["all"].extend(by_rank)
        groups["last_arrival"].append(by_rank[late])
        groups["slowest_callback"].append(by_rank[slow])
    # The marker timestamp is immediately after the metrics callback. Compare
    # complete windows, since individual callback writes can move a boundary.
    differences = [abs(bounds[i] - sum(v[i] for v in callback.values())) for i in RANKS]
    check(max(differences) < 250, "Marker and callback windows disagree")
    return dict(
        phase_ms={
            k: {p: stats(r[p] for r in rows) for p in rows[0]}
            for k, rows in groups.items()
        },
        arrival_spread_ms=stats(skew),
        last_arrival_longest_wait=longest,
        last_arrival_waited_for_collate=waiting,
        last_arrival_slowest_callback=same,
        max_boundary_difference_ms=round(max(differences), 3),
    )


def telemetry(path):
    fields = (
        "sm_mhz",
        "mem_mhz",
        "temperature_c",
        "power_w",
        "limit_w",
        "used_mib",
        "gpu_pct",
    )
    rows = []
    skipped = 0
    devices = set()
    with path.open() as f:
        reader = csv.reader(f)
        next(reader)
        for line in reader:
            # The rank wrapper can stop nvidia-smi during the final record.
            if len(line) != 9 or any(not v.strip()[:1].isdigit() for v in line[2:]):
                skipped += 1
                continue
            devices.add(int(line[1]))
            values = [number(float(x.split()[0])) for x in line[2:]]
            check(0 <= values[-1] <= 100 and values[4] > 0, "Invalid telemetry values")
            rows.append(values)
    check(devices == set(RANKS), "Missing device telemetry")
    return dict(
        samples=len(rows),
        skipped=skipped,
        gpu_ge_95_fraction=sum(v[-1] >= 95 for v in rows) / len(rows),
        power_ge_90_limit_fraction=sum(v[3] >= 0.9 * v[4] for v in rows) / len(rows),
        **{k: stats(v[i] for v in rows) for i, k in enumerate(fields)},
    )


def handoff(attempt, timeline):
    """Validate all 1,600 trainer receives before exporting the timed window."""
    phases = ("queue", "poll", "recv", "unpickle", "detach", "refill")
    fields = {"elapsed_ns", "thread_ns", "wire_bytes", "detach_max_ns"}
    fields.update(k + suffix for k in phases for suffix in ("_ns", "_calls"))
    for rank in RANKS:
        received = read(attempt / f"rank-{rank}/handoff.json")
        check(len(received) == 200, "Missing trainer fetch")
        for step, entry in enumerate(received, 201):
            check(
                set(entry) == fields | {"step", "rank"}
                and all(type(v) is int and v >= 0 for v in entry.values())
                and entry["rank"] == rank
                and entry["step"] == step,
                "Invalid trainer fetch",
            )
            check(
                entry["queue_calls"] == entry["poll_calls"] >= 1
                and entry["unpickle_calls"] == entry["recv_calls"] == 1
                and entry["refill_calls"] == 1
                and entry["detach_calls"] > 0
                and entry["wire_bytes"] > 0
                and 0
                < entry["detach_max_ns"]
                <= entry["detach_ns"]
                <= entry["unpickle_ns"]
                and sum(entry[k + "_ns"] for k in ("poll", "recv", "unpickle"))
                <= entry["queue_ns"]
                and entry["queue_ns"] + entry["refill_ns"] <= entry["elapsed_ns"],
                "Invalid nested IPC intervals",
            )
            if step in TIMED:
                row = timeline[step]["ranks"][rank]
                check(
                    entry["elapsed_ns"] * 1e-6 <= duration(row["wait"]) + 0.002,
                    "IPC time exceeds trainer wait",
                )
                row["ipc"] = {
                    (k[:-3] + "_ms" if k.endswith("_ns") else k): (
                        entry[k] * 1e-6 if k.endswith("_ns") else entry[k]
                    )
                    for k in sorted(fields)
                }
    windows = [v["ranks"] for v in timeline.values()]
    groups = {
        "all": [r for rows in windows for r in rows],
        "last_arrival": [max(rows, key=lambda r: r["arrival"]) for rows in windows],
    }
    result = {
        group: {k: stats(r["ipc"][k] for r in rows) for k in rows[0]["ipc"]}
        for group, rows in groups.items()
    }
    # A fixed-schedule sensitivity only. A different rank can become last.
    result["potential_ms"] = stats(
        max(r["arrival"] for r in rows)
        - max(r["arrival"] - r["ipc"]["detach_ms"] for r in rows)
        for rows in windows
    )
    return result


def collections(attempt, timeline, plan):
    """Validate every boundary, including warmup, before dropping absolute times."""
    # Older snapshots do not have trainer_gc. Import only for an explicit probe.
    from scripts.openbind.profiling import suite, trainer_gc
    from scripts.openbind.profiling.timeline import ms, one
    from scripts.openbind.profiling.timeline import read as read_trace

    check(
        plan["measure_gc"] is True
        and plan["case"] == "candidate-markers"
        and plan["jobs"] == [["candidate", "candidate-markers", "markers"]]
        and plan["experiment"] == "graph-loop"
        and plan["shared_prefetch"] == 8
        and not plan.get("measure_handoff"),
        "Unexpected GC marker plan",
    )
    run = attempt.parent / "runs" / Path((attempt / "run").read_text().strip()).name
    suite.check_graph_loop(plan, "candidate", read(run / "dispatch.json"))
    bounds = []
    for rank in RANKS:
        trace = read_trace(attempt / f"rank-{rank}/trainer.jsonl", rank)
        stamps = {
            step: one(phases, "boundary")["time"]
            for step, phases in trace.items()
            if "boundary" in phases
        }
        check(
            set(stamps) == set(range(201, 401))
            and all(type(k) is type(v) is int for k, v in stamps.items()),
            "Incomplete trainer GC boundaries",
        )
        bounds.append(stamps)
    origins = {step: min(b[step - 1] for b in bounds) for step in TIMED}
    generations = [
        dict(count=0, wall_ms=0, cpu_ms=0, collected=0, uncollectable=0)
        for _ in range(3)
    ]
    for rank, stamps in enumerate(bounds):
        payload = read(attempt / f"rank-{rank}/gc.json")
        events = trainer_gc.validate(payload, rank)
        check(
            payload["boundaries"] == [stamps[s] for s in range(201, 401)],
            "GC and trainer boundaries differ",
        )
        for step in TIMED:
            row = timeline[step]["ranks"][rank]
            check(
                row["end"] == ms(stamps[step] - origins[step])
                and row["elapsed"] == ms(stamps[step] - stamps[step - 1]),
                "GC timeline origin mismatch",
            )
            row["gc"] = []
        for event in events:
            step = event["step"]
            check(event["end"] <= stamps[step], "GC spans an update boundary")
            if step not in TIMED:
                continue
            # Keep ns precision for short collections and sums over many events.
            start, end = event["start"], event["end"]
            gen = event["generation"]
            timeline[step]["ranks"][rank]["gc"].append(
                [
                    (start - origins[step]) / 1e6,
                    (end - origins[step]) / 1e6,
                    event["cpu"] / 1e6,
                    gen,
                    event["collected"],
                    event["uncollectable"],
                ]
            )
            total = generations[gen]
            total["count"] += 1
            total["wall_ms"] += end - start
            total["cpu_ms"] += event["cpu"]
            for field in ("collected", "uncollectable"):
                total[field] += event[field]
    for total in generations:
        for field in ("wall_ms", "cpu_ms"):
            total[field] /= 1e6
    return dict(
        checked_rank_updates=1600, timed_rank_updates=1440, generations=generations
    )


def report(attempt):
    summary, callback, samples = verify(attempt)
    timeline = extract(attempt, 221, 400)
    summary.update(analyze(timeline, callback, samples))
    path = attempt.parent.parent / "plan.json"
    plan = read(path) if path.is_file() else {}
    if plan.get("measure_handoff"):
        summary["handoff"] = handoff(attempt, timeline)
    if plan.get("measure_gc") or any(
        (attempt / f"rank-{r}/gc.json").exists() for r in RANKS
    ):
        check(plan.get("measure_gc") is True, "Missing GC marker plan")
        summary["gc"] = collections(attempt, timeline, plan)
    summary["telemetry_full_run"] = telemetry(attempt / "rank-0/telemetry.csv")
    return dict(summary=summary, timeline=timeline)


def main(argv):
    try:
        check(len(argv) == 1, "Expected one marker attempt")
        result = json.dumps(
            report(Path(argv[0])), allow_nan=False, separators=(",", ":")
        )
    except Invalid as exc:
        raise SystemExit(str(exc)) from None
    except Exception:
        # Paths and exception messages from metrics validation can be private.
        raise SystemExit("Incomplete or inconsistent marker artifacts") from None
    print(result)


if __name__ == "__main__":
    main(sys.argv[1:])
