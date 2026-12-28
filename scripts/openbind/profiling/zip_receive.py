"""Verify one clean depth-12 ZIP worker or compare both completed arms.

The worker runs this module with RUN ATTEMPT KEY before writing verified.
For anonymous results, pass the synchronous and background job numbers in
that order on stdin via PYTHONPATH=candidate/src python3 -B - SYNC RECEIVE,
including when the background job was scheduled first.
Both jobs use the same native candidate decoder and worker counters.
"""

import json
import math
import re
import sys
from pathlib import Path
from statistics import fmean, median

if __package__ or __name__ == "__main__":
    from scripts.openbind.profiling import zip_compare
else:
    # Local rerun.py can import this module directly from its own directory.
    import zip_compare

graph = zip_compare.graph
rerun = zip_compare.rerun
require = graph.require
KEYS = ("clean-1", "clean-2")
JOBS = [["candidate", key, "off"] for key in KEYS]
# The original synchronous-first reader used this entry point for 9360/9361.
LEGACY_RANK = "51357e724f94e62ff0cfb58be26ab6f15477798c25504b936c38fac8fc5f2158"


def check_order(plan):
    """Keep job keys bound to their roles under either submission order."""
    require(
        type(plan) is dict
        and ("receiver_first" not in plan or plan["receiver_first"] is True)
        and plan.get("jobs") == (JOBS[::-1] if plan.get("receiver_first") else JOBS),
        "Unexpected depth-12 receiver order",
    )


def validate_plan(plan):
    """Keep the three-pair ZIP validator strict for its original campaigns."""
    check_order(plan)
    require(
        plan.get("experiment") == "zip-wide-12"
        and plan.get("receiver_pair_384") is True
        and plan.get("receiver_sha256") == rerun.ZIP_RECEIVER_SHA256
        and graph.digest(plan["receiver_sha256"]),
        "Expected exactly the two depth-12 receiver jobs",
    )
    legacy = dict(plan, jobs=graph.JOBS)
    del legacy["receiver_pair_384"], legacy["receiver_sha256"]
    if "gc_counts_sha256" in plan:
        require(
            not {
                "gc_rank_sha256",
                "trainer_gc_sha256",
                "gc_schedule_sha256",
                "gc_schedule_rank_sha256",
            }.intersection(plan)
            and legacy.pop("gc_counts_sha256") == rerun.GC_COUNTS,
            "Expected clean collection pair without observers",
        )
    if "gc_rank_sha256" in plan or "trainer_gc_sha256" in plan:
        require(
            "receiver_first" not in plan
            and graph.digest(plan.get("gc_rank_sha256"))
            and plan["gc_rank_sha256"] == rerun.ZIP_GC_RANK_SHA256
            and plan.get("trainer_gc_sha256") == rerun.TRAINER_GC_SHA256,
            "Unexpected collection observer",
        )
        del legacy["gc_rank_sha256"], legacy["trainer_gc_sha256"]
        if "gc_schedule_sha256" in plan:
            require(
                legacy.pop("gc_schedule_sha256") == rerun.GC_SCHEDULE
                and legacy.pop("gc_schedule_rank_sha256", None)
                == rerun.GC_SCHEDULE_RANK,
                "Changed schedule or rank wrapper",
            )
    legacy.pop("receiver_first", None)
    return zip_compare.validate_plan(legacy)


def check_gc_files(tools, plan):
    for name, key in (
        ("zip_gc_clean_rank.py", "gc_counts_sha256"),
        ("zip_gc_schedule.py", "gc_schedule_sha256"),
        ("zip_gc_scheduled_rank.py", "gc_schedule_rank_sha256"),
    ):
        path = tools / name
        require(
            not path.is_symlink()
            and (rerun.sha(path) == plan[key] if key in plan else not path.exists()),
            "Unexpected collection schedule files",
        )
    entry = tools / "zip_gc_rank.py"
    if "gc_rank_sha256" not in plan:
        require(not entry.exists(), "Unexpected collection observer on a clean arm")
        return
    require(
        not entry.is_symlink()
        and rerun.sha(entry) == plan["gc_rank_sha256"]
        and rerun.sha(tools / "trainer_gc.py") == plan["trainer_gc_sha256"]
        and rerun.sha(tools / "zip_receive_rank.py") == rerun.ZIP_RECEIVE_RANK_SHA256,
        "Changed collection observer",
    )


def _stage(root):
    from scripts.openbind.profiling import queue_thread

    plan = graph.read(root / "plan.json")
    mode = validate_plan(plan)
    graph.sources(root, plan)
    src = root / "candidate/src"
    tools = src / "scripts/openbind/profiling"
    entry = rerun.sha(tools / "zip_receive_rank.py")
    check_gc_files(tools, plan)
    require(
        rerun.sha(tools / "queue_thread.py") == plan["receiver_sha256"]
        and rerun.sha(Path(queue_thread.__file__)) == plan["receiver_sha256"]
        and rerun.sha(tools / "receive_rank.py") == rerun.RECEIVE_RANK_SHA256
        and (
            "receiver_first" not in plan
            if entry == LEGACY_RANK
            else entry == rerun.ZIP_RECEIVE_RANK_SHA256
        ),
        "Unmatched depth-12 receiver tools",
    )
    return plan, zip_compare.check_helpers(src, mode.experiment)


def _workers(attempt, expected):
    """Both loaders have the candidate decoder, including the sync control."""
    folder = attempt / "zip-stream"
    zip_compare.check_stream(folder, "candidate", expected)
    peaks = zip_compare.rss(attempt, "candidate")
    traffic = []
    elapsed, cpu = [], []
    for rank in range(8):
        rows = [
            graph.read(folder / f"candidate-{rank}-{n}.json") for n in (20, 44, 200)
        ]
        # Preserve rank and window order while comparing member/byte counts.
        traffic.append([[r[k] for k in zip_compare.VOLUME] for r in rows])
        elapsed.append((rows[-1]["elapsed_ns"] - rows[0]["elapsed_ns"]) / 1e9)
        cpu.append((rows[-1]["cpu_ns"] - rows[0]["cpu_ns"]) / 1e9)
    return traffic, dict(
        worker_peak_kib=max(peaks),
        archive_elapsed_s=sum(elapsed),
        archive_cpu_s=sum(cpu),
        median_worker_elapsed_s=median(elapsed),
        max_worker_elapsed_s=max(elapsed),
    )


def _measurements(root, plan, run, key, data, *, side="candidate"):
    from scripts.openbind.profiling import stack_placement as stack
    from scripts.openbind.summarize import read_rank

    summary, samples, _, timed, _ = data
    require(side in zip_compare.SIDES, "Unexpected observation side")
    name = f"{side}-{key}"
    hw = zip_compare.hardware(root, plan, name, run)
    require(
        timed == stack.TIMED
        and summary["torch_version"] == "2.10.0+cu128"
        and hw["limit_w"] == 700
        and summary["peak_allocated_bytes"] <= summary["peak_reserved_bytes"]
        and all(stack.number(summary[k]) > 0 for k in stack.CADENCE),
        "Unexpected device, memory or timing",
    )
    for rank in range(8):
        start, rows, epochs, _ = read_rank(
            run / f"metrics/rank-{rank:05d}.jsonl", rank, 8
        )
        sensor = graph.read(root / "observations" / name / f"gpu-{rank:05d}.json")
        bounds = dict(sensor["bounds"])
        require(
            start["epoch"] == 1
            and len(epochs) == 1
            and graph.digest(start["device_assignment"])
            and math.isclose(
                sum(rows[s]["seconds"] for s in timed), epochs[0][1], abs_tol=1e-5
            ),
            "Unverified rank clock",
        )
        for step, row in rows.items():
            (m,) = row["microbatches"]
            allocated = stack.number(row["peak_allocated_bytes"])
            require(
                row["finite"] is True
                and 0 < allocated <= stack.number(row["peak_reserved_bytes"])
                and stack.number(row["lr"]) > 0
                and stack.number(row["seconds"]) > 0
                and math.isclose(
                    row["seconds"], bounds[step] - bounds[step - 1], abs_tol=1e-6
                )
                and m["batch_idx"] == step - 201
                and type(m["valid_tokens"]) is int
                and 0 < m["valid_tokens"] <= 384
                and graph.digest(m["crop_sha256"])
                and type(m["recycles"]) is int
                and m["recycles"] in range(4)
                and stack.number(row["grad_norm"]) == stack.number(m["grad_norm"]) >= 0
                and stack.number(row["loss"]) == stack.number(m["components"]["loss"])
                and all(
                    math.isfinite(stack.number(v)) for v in m["components"].values()
                ),
                "Inconsistent rank update",
            )
    return dict(
        **{k: stack.number(summary[k]) for k in stack.CADENCE},
        timed_valid_tokens=sum(m["valid_tokens"] for s in timed for m in samples[s]),
        valid_tokens_per_second=stack.number(hw["tokens_s"]),
        telemetry=hw["timed"],
        power={
            k: stack.number(hw[k])
            for k in (
                "limit_w",
                "samples",
                "full_activity",
                "full_and_90pct",
                "intervals",
                "intervals_90pct",
                "max_rank_update_w",
            )
        },
    )


def check_gc_observations(attempt, plan):
    paths = sorted(attempt.glob("rank-*/trainer-gc.json"))
    if "gc_rank_sha256" not in plan:
        require(not paths, "Observed collections on a clean receiver pair")
        return
    from scripts.openbind.profiling import zip_gc_rank

    require(
        paths == [attempt / f"rank-{i}/trainer-gc.json" for i in range(8)]
        and rerun.sha(Path(zip_gc_rank.__file__)) == plan["gc_rank_sha256"],
        "Incomplete collection receipts",
    )
    thresholds = []
    for rank, path in enumerate(paths):
        require(
            not path.is_symlink() and not path.parent.is_symlink(),
            "Linked collection receipt",
        )
        data = zip_gc_rank.validate(graph.read(path), rank)
        require(data["enabled"] and not data["changed"], "Changed collection policy")
        thresholds.append(tuple(data["thresholds"]))
    require(len(set(thresholds)) == 1, "Mixed GC policies")


def schedule_receipts(attempt, plan, key):
    files = sorted(attempt.glob("rank-*/gc-schedule.json"))
    if "gc_schedule_sha256" not in plan:
        require(not files, "Unexpected explicit collection evidence")
        return []
    from scripts.openbind.profiling import zip_gc_schedule

    require(
        key in KEYS
        and rerun.sha(Path(zip_gc_schedule.__file__)) == plan["gc_schedule_sha256"]
        and files == [attempt / f"rank-{r}/gc-schedule.json" for r in range(8)]
        and all(not p.is_symlink() and not p.parent.is_symlink() for p in files),
        "Missing or changed collection schedule",
    )
    return [
        zip_gc_schedule.validate(
            graph.read(path),
            rank,
            key == "clean-2",
            graph.read(path.with_name("trainer-gc.json")),
        )
        for rank, path in enumerate(files)
    ]


def clean_counts(attempt, plan, key):
    paths = sorted(attempt.glob("rank-*/gc-counts.json"))
    if "gc_counts_sha256" not in plan:
        require(not paths, "Unexpected collection counts")
        return {}
    from scripts.openbind.profiling import zip_gc_clean_rank

    require(
        key in KEYS
        and rerun.sha(Path(zip_gc_clean_rank.__file__)) == plan["gc_counts_sha256"]
        and paths == [attempt / f"rank-{r}/gc-counts.json" for r in range(8)]
        and all(not p.is_symlink() and not p.parent.is_symlink() for p in paths),
        "Missing clean collection measurements",
    )
    counts = [
        zip_gc_clean_rank.validate(graph.read(path), rank, key == "clean-2")
        for rank, path in enumerate(paths)
    ]
    return {"gen2": {k: sum(c[k] for c in counts) for k in counts[0]}}


def _arm(root, plan, expected, run, attempt, key):
    from scripts.openbind.profiling import compare_runs, receiver_pair, suite
    from scripts.openbind.profiling import stack_placement as stack

    require(
        key in KEYS
        and attempt.parent == root / "candidate"
        and re.fullmatch(r"cueq-384-off\.[A-Za-z0-9]+", attempt.name)
        and not attempt.is_symlink()
        and compare_runs.attempt(root, "candidate", key) == attempt,
        "Unexpected ZIP receiver attempt",
    )
    job = (attempt / "id").read_text().strip()
    node = (attempt / "node").read_text().strip()
    require(
        re.fullmatch(r"[1-9][0-9]*", job)
        and node
        and node != "auto"
        and "," not in node
        and run == root / "candidate/runs" / f"compare-cueq-384-{job}"
        and run.resolve() == run
        and compare_runs.run_path(attempt) == run
        and (attempt / "config").read_text().split()
        == ["cueq", "384", "off", "232", "238", "400", "0"],
        "Wrong run, node or instrumentation",
    )
    dispatch = graph.read(run / "dispatch.json")
    require(
        all(type(v) is int and v >= 0 for v in dispatch.values())
        and all(
            dispatch.get(k) == v
            for k, v in {
                graph.GRAPH: 20,
                graph.CLIP: 1,
                "_cueq_triangle_attn": 376,
                "_cueq_triangle_mult": 328,
            }.items()
        ),
        "Unexpected first-batch dispatch",
    )
    suite.check_prefetch((attempt / "job.log").read_text(errors="replace"), 12, 8)
    suite.compiler_stats(run, 8, False)
    traffic, workers = _workers(attempt, expected)
    resources = receiver_pair.resources(
        attempt,
        key == "clean-2" or "gc_schedule_sha256" in plan or "gc_counts_sha256" in plan,
    )
    check_gc_observations(attempt, plan)
    schedule_receipts(attempt, plan, key)
    data = compare_runs.load_run(run)
    summary = data[0]
    audit, hashes = graph.audit(attempt, run, data)
    require(
        audit == "audit-8047"
        and summary["provenance"]["dispatch_observed"] is True
        and all(graph.digest(v) for v in summary["input_hashes"].values()),
        "Wrong parent audit or input evidence",
    )
    config = stack.runner(root, plan, run, summary["provenance"])
    result = dict(
        job=int(job),
        **clean_counts(attempt, plan, key),
        **workers,
        **resources,
        **receiver_pair.tails(data),
        **_measurements(root, plan, run, key, data),
    )
    return result, data, (node, dispatch, config, hashes, traffic)


def check_attempt(run, attempt, key):
    """Worker postcheck. The verified marker is written only after success."""
    root = attempt.parent.parent
    plan, expected = _stage(root)
    _arm(root, plan, expected, run, attempt, key)


def extract(root, sync_job, receive_job):
    from scripts.openbind.profiling import compare_runs

    root = Path(root).resolve()
    plan, expected = _stage(root)
    jobs = (sync_job, receive_job)
    by_key = dict(zip(KEYS, jobs, strict=True))
    ledger = [
        line.split() for line in (root / "submission/ids").read_text().splitlines()
    ]
    require(
        all(type(j) is int and j > 0 for j in jobs)
        and sync_job != receive_job
        and ledger == [[side, k, str(by_key[k])] for side, k, _ in plan["jobs"]]
        and not (root / "submission/profiles").exists(),
        "Wrong synchronous and background jobs",
    )
    arms = []
    for key, job in zip(KEYS, jobs, strict=True):
        attempt, run = graph.receipt(root, "candidate", key, str(job))
        arms.append(_arm(root, plan, expected, run, attempt, key))
    (sync, a, identity), (receive, b, other) = arms
    require(
        identity == other, "Placement, dispatch, config, CPU audit or traffic changed"
    )
    paired = compare_runs.clean_pair(a, b)
    deltas = {s: b[2][s] - v for s, v in a[2].items()}
    worst = max(deltas, key=lambda s: abs(deltas[s]))
    rank_gaps = [
        y["components"]["loss"] - x["components"]["loss"]
        for x, y in zip(a[1][worst], b[1][worst], strict=True)
    ]
    comparison = dict(
        matched_samples=1600,
        lr_updates=len(a[4]),
        throughput_pct=paired["throughput_pct"],
        speedup=paired["baseline"] / paired["candidate"],
        seconds_saved_per_update=paired["baseline"] - paired["candidate"],
        p95_saved_s=sync["p95_max_rank_seconds"] - receive["p95_max_rank_seconds"],
        all_updates_saved_s=sync["all_updates_seconds"]
        - receive["all_updates_seconds"],
        mean_abs_mean_loss_delta=fmean(map(abs, deltas.values())),
        max_abs_mean_loss_delta=paired["max_loss_delta"],
        worst_step=worst,
        worst_mean_loss_delta=deltas[worst],
        worst_step_largest_rank_delta=max(rank_gaps, key=abs),
        mean_capped_norm_delta=receive["preclip"]["mean_capped"]
        - sync["preclip"]["mean_capped"],
    )
    return dict(
        depth=12,
        crop=384,
        world_size=8,
        updates=200,
        timed_updates=180,
        cpu_job=zip_compare.WIDE_JOB,
        candidate_traffic_per_run=expected,
        **(
            dict(control=sync, scheduled=receive)
            if "gc_schedule_sha256" in plan or "gc_counts_sha256" in plan
            else dict(sync=sync, receive=receive)
        ),
        comparison=comparison,
    )


if __name__ == "__main__":
    try:
        if __package__:
            require(len(sys.argv) == 4, "Expected run, attempt and key")
            check_attempt(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
        else:
            require(len(sys.argv) == 3, "Expected sync and receive jobs")
            print(
                json.dumps(
                    extract(Path.cwd(), int(sys.argv[1]), int(sys.argv[2])),
                    allow_nan=False,
                )
            )
    except Exception as err:
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"ZIP receiver verification failed in {name} at line {tb.tb_lineno}")
