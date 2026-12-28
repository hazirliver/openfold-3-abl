"""Read one completed receiver or BMM pair from its private campaign.

Feed this file to PYTHONPATH=candidate/src python3 -B - FIRST_JOB SECOND_JOB.
Pass synchronous then receiver, or stock then packed, in submission order.
Job 9310 anchors the draw schedule, compiler inputs and source.
Throughput compares the two new continuations on the same ordered devices.
"""

import json
import math
import re
import sys
from pathlib import Path
from statistics import fmean, median, quantiles

from scripts.openbind.profiling import compare_runs, queue_thread, rerun, suite
from scripts.openbind.profiling import stack_placement as stack
from scripts.openbind.profiling.graph_depth import read, sources
from scripts.openbind.summarize import compare, require

KEYS = ("candidate-sync", "candidate-receive")


def campaign(root, jobs):
    plan = read(root / "plan.json")
    packing = plan.get("case") == "bmm-pair"
    if packing:
        rerun.validate_bmm_pair(plan)
        keys = rerun.BMM_KEYS
    else:
        # Older staged snapshots predate the BMM helpers and plan fields.
        rerun.validate_receiver_pair(plan)
        keys = KEYS
    ledger = [
        line.split() for line in (root / "submission/ids").read_text().splitlines()
    ]
    require(
        all(type(n) is int and n > 0 for n in jobs)
        and len({*jobs, stack.REFERENCE}) == 3
        and ledger
        == [["candidate", k, str(j)] for k, j in zip(keys, jobs, strict=True)]
        and not (root / "submission/profiles").exists(),
        "Wrong paired submission",
    )
    sources(root, plan)
    base = root / "candidate/src/scripts/openbind"
    require(
        rerun.sha(root / "candidate.patch") == plan["patch_sha256"]
        and rerun.sha(base / "dispatch.py") == rerun.STACK_HOOKS
        and rerun.sha(base / "profiling/compile_chunk.py") == rerun.CHUNK_SHA256,
        "Unmatched stack helpers",
    )
    tools = base / "profiling"
    if packing:
        rerun.check_bmm_files(tools)
        require(not (tools / "receive_rank.py").exists(), "Unexpected receiver")
    else:
        require(
            rerun.sha(tools / "queue_thread.py") == plan["receiver_sha256"]
            and rerun.sha(tools / "receive_rank.py") == rerun.RECEIVE_RANK_SHA256,
            "Unmatched receiver helpers",
        )
    return plan


def resources(folder, receive):
    files = [folder / f"rank-{r}/resource-check.json" for r in range(8)]
    require(
        sorted(folder.glob("rank-*/resource-check.json")) == files
        and (receive or not any(folder.glob("rank-*/receiver.json"))),
        "Unexpected resource or receiver coverage",
    )
    if receive:
        observed = queue_thread.prefix_stats(folder, count=200)
    snapshots = []
    for path in files:
        require(
            not path.is_symlink() and not path.parent.is_symlink(), "Linked receipt"
        )
        rows = read(path)
        queue_thread.validate_resources(rows, count=200)
        if receive:
            require(
                rows == read(path.with_name("receiver.json"))["resources"],
                "Receiver resource observations disagree",
            )
        snapshots.extend(rows)
    limits = [s["fd_limit"] for s in snapshots if s["fd_limit"] != -1]
    result = dict(
        max_open_fds=max(s["fds"] for s in snapshots),
        min_fd_limit=min(limits, default=-1),
        min_free_shm_gib=min(s["shared_free"] for s in snapshots) / 2**30,
        peak_trainer_gib=max(s["peak_kib"] for s in snapshots) / 2**20,
    )
    if not receive:
        return dict(resources=result)
    require(
        observed["warmup"]["deliveries"] == 160
        and observed["timed"]["deliveries"] == 1440
        and all(
            (observed[k] if observed[k] is not None else -1) == v
            for k, v in result.items()
        ),
        "Incomplete receiver coverage",
    )
    return dict(
        resources=result, receiver={k: observed[k] for k in ("warmup", "timed")}
    )


def tails(data):
    """All 200 updates, including warmup, matching hopper_tails conventions."""
    norms = [m["grad_norm"] for batch in data[1].values() for m in batch]
    losses = list(data[2].values())
    return dict(
        loss=dict(
            mean=fmean(losses),
            first20=fmean(losses[:20]),
            last20=fmean(losses[-20:]),
            p95=quantiles(losses, n=20)[-1],
            maximum=max(losses),
        ),
        preclip=dict(
            count=len(norms),
            mean=fmean(norms),
            median=median(norms),
            p95=quantiles(norms, n=20)[-1],
            maximum=max(norms),
            threshold=10,
            above_threshold=sum(n > 10 for n in norms),
            mean_capped=fmean(min(10, n) for n in norms),
        ),
    )


def arm(root, plan, key, job, reference, identity):
    folder = compare_runs.attempt(root, "candidate", key)
    run = compare_runs.run_path(folder)
    host = (folder / "node").read_text().strip()
    require(
        folder.parent == root / "candidate"
        and re.fullmatch(r"turbo-768-off\.[a-zA-Z0-9]+", folder.name)
        and not folder.is_symlink()
        and run == root / "candidate/runs" / f"compare-turbo-768-{job}"
        and run.resolve() == run
        and host
        and host != "auto"
        and "," not in host
        and (folder / "verified").is_file()
        and (folder / "id").read_text().strip() == str(job)
        and (folder / "config").read_text().split()
        == ["turbo", "768", "off", "232", "238", "400", "0"],
        "Unverified continuation",
    )
    suite.check_prefetch((folder / "job.log").read_text(errors="replace"), 8, 8)
    calls, heights = suite.receiver_evidence(plan, run)
    data = compare_runs.load_run(run)
    summary, samples, _, timed, _ = data
    config = stack.runner(root, plan, run, summary["provenance"])
    valid, seconds, checkpoint = stack.training(run, folder, data)
    matched = compare(data, reference)
    require(
        (config, valid, calls, heights) == identity
        and all(type(n) is int and n >= 0 for n in calls.values())
        and all(matched["input_matches"].values())
        and all(matched["provenance_matches"].values())
        and matched["lr_matches"]
        and (matched["speedup"] or matched["cross_node_ratio"]),
        "Unmatched 9310 run identity, ordered draws or compiled heights",
    )
    count = sum(m["valid_tokens"] for step in timed for m in samples[step])
    rate = count / summary["timed_seconds"]
    sensors = stack.telemetry(root, plan, key, summary, rate, seconds)
    result = dict(
        job=job,
        timed_valid_tokens=count,
        valid_tokens_per_second=rate,
        checkpoint=checkpoint,
        telemetry=sensors["telemetry"],
        power=sensors["power"],
        **{k: stack.number(summary[k]) for k in stack.CADENCE},
        **resources(folder, key == KEYS[1]),
        **tails(data),
    )
    if plan["case"] == "bmm-pair":
        from scripts.openbind.profiling import bmm_rank

        require(key in rerun.BMM_KEYS, "Wrong BMM role")
        result["coverage"] = bmm_rank.coverage(folder, key == rerun.BMM_KEYS[1])
    return result, data, host


def extract(root, sync_job, receive_job):
    root = Path(root).resolve()
    plan = campaign(root, (sync_job, receive_job))
    archive = root.parents[1] / rerun.PHASE_PROBE_REFERENCE
    _, reference, identity = stack.arm(archive.parents[2], stack.REFERENCE)
    if plan.get("receiver_loop"):
        config, valid, calls, heights = identity
        calls = calls.copy()
        clip = calls.pop(rerun.CLIP_CALL, 0)
        require(
            type(clip) is int and clip == 0, "Unexpected optimizer dispatch on 9310"
        )
        identity = config, valid, calls, heights
    packing = plan["case"] == "bmm-pair"
    keys = rerun.BMM_KEYS if packing else KEYS
    first, a, host = arm(root, plan, keys[0], sync_job, reference, identity)
    second, b, other = arm(root, plan, keys[1], receive_job, reference, identity)
    pair = compare(b, a)
    require(
        host == other
        and pair["same_rank_placement"]
        and pair["cross_node_ratio"] is None
        and stack.number(pair["speedup"]) > 0,
        "Expected the same ordered H100 assignments",
    )
    deltas = {s: b[2][s] - v for s, v in a[2].items()}
    worst = max(deltas, key=lambda s: abs(deltas[s]))
    rank_gaps = [
        y["components"]["loss"] - x["components"]["loss"]
        for x, y in zip(a[1][worst], b[1][worst], strict=True)
    ]
    require(
        math.isclose(abs(deltas[worst]), pair["max_abs_mean_loss_delta"]),
        "Loss comparison mismatch",
    )
    comparison = dict(
        matched_samples=1600,
        matched_rank_heights=1600,
        compiled_calls_per_run=51200,
        graphs_per_rank=1,
        lr_updates=len(a[4]),
        speedup=pair["speedup"],
        throughput_pct=100 * (pair["speedup"] - 1),
        seconds_saved_per_update=first["seconds_per_update"]
        - second["seconds_per_update"],
        p95_saved_s=first["p95_max_rank_seconds"] - second["p95_max_rank_seconds"],
        all_updates_saved_s=first["all_updates_seconds"]
        - second["all_updates_seconds"],
        mean_abs_mean_loss_delta=fmean(map(abs, deltas.values())),
        max_abs_mean_loss_delta=abs(deltas[worst]),
        worst_step=worst,
        worst_mean_loss_delta=deltas[worst],
        worst_step_largest_rank_delta=max(rank_gaps, key=abs),
        mean_capped_norm_delta=second["preclip"]["mean_capped"]
        - first["preclip"]["mean_capped"],
    )
    return dict(
        reference_job=stack.REFERENCE,
        **({"receiver_loop": True} if plan.get("receiver_loop") else {}),
        depth=8,
        crop=768,
        world_size=8,
        updates=200,
        timed_updates=180,
        **(
            dict(stock=first, packed=second)
            if packing
            else dict(sync=first, receive=second)
        ),
        comparison=comparison,
    )


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 3, "Expected two jobs in submission order")
        print(
            json.dumps(
                extract(Path.cwd(), int(sys.argv[1]), int(sys.argv[2])), allow_nan=False
            )
        )
    except Exception as err:
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"Receiver verification failed in {name} at line {tb.tb_lineno}")
