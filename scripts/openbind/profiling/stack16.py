"""Verify one 16-rank 768 smoke or clean run and emit anonymous aggregates.

From the campaign root, pass this file to PYTHONPATH=candidate/src python3 -B - JOB.
The archived 384-token run supplies only the learning-rate and recycle schedule.
All 768-token inputs are checked against the independent 768 audit.
"""

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import fmean, quantiles
from types import SimpleNamespace

from scripts.openbind import check_audit as audit
from scripts.openbind.profiling import compare_runs, observations, rerun, suite
from scripts.openbind.profiling.graph_depth import digest, read, sources
from scripts.openbind.summarize import load_run, provenance, read_rank, require

RANKS = range(16)
PARENT = "runs/parent-native-384-8433"
RUNTIME = "runtime-8399.sha256"
TIMED = list(range(221, 401))


def number(v):
    require(type(v) in (int, float) and math.isfinite(v), "Invalid measurement")
    return v


def schedule(stage):
    """Check both epochs in rank order before accepting 9007 as schedule evidence."""
    stage = Path(stage)
    parent, ref = stage / PARENT, stage / rerun.GRAPH_REFERENCE
    runtime = (stage / "env" / RUNTIME).read_bytes()
    receipt = read(ref / "verified.json")
    source = read(parent / "verified.json")["sha256"]
    require(
        runtime
        and (parent / RUNTIME).read_bytes() == (ref / RUNTIME).read_bytes() == runtime
        and receipt["global_step"] == 400
        and receipt["next_epoch"] == 2
        and receipt["sha256"] == rerun.GRAPH_REFERENCE_SHA256
        and [
            s.split("  ", 1)[0]
            for s in (ref / "inputs.sha256").read_text().splitlines()
            if s.endswith(".ckpt")
        ]
        == [source],
        "Wrong runtime or schedule checkpoint",
    )
    # The standalone reader need not inherit the training job's environment.
    previous, audit.RANKS = audit.RANKS, 16
    try:
        original, _ = audit.load_audit(stage / "audit-8431", 2)
        expected, epochs = audit.load_audit(stage / "audit-8432", 2)
        audit.preflight(parent, original, 384, 42)
        audit.preflight(parent, expected, 768, 42)
        audit.compare(original, parent, 0)
        audit.compare(original, ref, 1)
    finally:
        audit.RANKS = previous
    keys = ("datapoint_index", "pdb_id", "preferred_chain_or_interface")
    require(
        all(
            type(a["datapoint_index"]) is type(b["datapoint_index"]) is int
            and all(a[k] == b[k] for k in keys)
            for rank in RANKS
            for a, b in zip(original[rank], expected[rank], strict=True)
        ),
        "CPU draw identity or order changed across crops",
    )
    summary, draws, _, timed, lr = load_run(ref)
    saved = read(ref / "summary.json")
    require(
        summary["finite"]
        and summary["world_size"] == summary["distinct_devices"] == 16
        and summary["torch_version"] == "2.10.0+cu128"
        and summary["provenance"]["source"] == source
        and summary["input_hashes"] == saved["input_hashes"]
        and timed == TIMED
        and all(number(v) > 0 for v in lr.values())
        and all(
            type(m["recycles"]) is int and m["recycles"] in range(4)
            for batch in draws.values()
            for m in batch
        ),
        "Invalid archived schedule",
    )
    return expected, epochs, draws, lr


def campaign(root, job, smoke):
    plan = read(root / "plan.json")
    rerun.validate_stack16(plan)
    key = "candidate-smoke" if smoke else "candidate-scale"
    ledger = (root / "submission/ids").read_text().splitlines()
    require(
        plan["case"] == key
        and ledger == [f"candidate {key} {job}"]
        and not (root / "submission/profiles").exists(),
        "Unexpected submission",
    )
    sources(root, plan)
    base = root / "candidate"
    tools = base / "src/scripts/openbind"
    folder = compare_runs.attempt(root, "candidate", key)
    run = compare_runs.run_path(folder)
    mode = "markers" if smoke else "off"
    hosts = (folder / "node").read_text().strip().split(",")
    config = "markers 202 204 205" if smoke else "off 232 238 400"
    require(
        rerun.sha(root / "candidate.patch") == rerun.STACK_PLACEMENT_PATCH
        and rerun.sha(tools / "dispatch.py") == rerun.STACK_HOOKS
        and rerun.sha(tools / "profiling/compile_chunk.py") == rerun.CHUNK_SHA256
        and re.fullmatch(rf"turbo-768-{mode}\.[a-zA-Z0-9]+", folder.name)
        and folder.parent == base
        and not folder.is_symlink()
        and run == run.resolve() == base / "runs" / f"compare-turbo-768-{job}"
        and len(set(hosts)) == len(hosts) == 2
        and all(h and h != "auto" for h in hosts)
        and (folder / "id").read_text().strip() == str(job)
        and (folder / "config").read_text().strip() == f"turbo 768 {config} 0"
        and (folder / ("partial-verified" if smoke else "verified")).is_file()
        and not any(p.is_symlink() for p in run.glob("chunk-*.json")),
        "Wrong sources or unverified attempt",
    )
    suite.check_prefetch((folder / "job.log").read_text(errors="replace"), 8, 16)
    suite.compiler_stats(run, 16, False)
    calls = read(run / "dispatch.json")
    suite.check_hybrid(plan, "candidate", calls)
    heights = suite.check_chunks(plan, "candidate", calls, run, smoke=smoke)
    return plan, folder, run, calls, heights


def runner(root, run, start, devices):
    stage = root.parents[1]
    parent = stage / PARENT
    source = read(parent / "verified.json")["sha256"]
    hashes = provenance(run, start, devices)
    hooks = {
        name + ".py": rerun.sha(root / f"candidate/src/scripts/openbind/{name}.py")
        for name in ("metrics", "dispatch", "pilot_rank", "replay", "turbo")
    }
    require(
        hashes["source"] == source
        and hashes["data"] == rerun.sha(stage / "pilot.sha256")
        and hashes["instrumentation"]
        == hashlib.sha256(json.dumps(hooks, sort_keys=True).encode()).hexdigest()
        and hashes["dispatch_observed"]
        and (run / RUNTIME).read_bytes() == (stage / "env" / RUNTIME).read_bytes()
        and f"{source}  {parent}/checkpoints/last.ckpt"
        in (run / "inputs.sha256").read_text().splitlines(),
        "Wrong data, checkpoint, runtime or instrumentation",
    )
    config = (run / "runner.yaml").read_text()
    settings = dict(
        output_dir=run,
        restart_checkpoint_path=(parent / "checkpoints/last.ckpt").resolve(),
        seed=42,
        data_seed=42,
        batch_size=1,
        num_workers=1,
        epoch_len=3200,
        devices=8,
        num_nodes=2,
    )
    require(
        all(
            re.findall(rf"(?m)^  {k}: (.*)$", config) == [str(v)]
            for k, v in settings.items()
        ),
        "Wrong runner config",
    )
    return re.sub(r"(?m)^  output_dir: .*$", "", config)


def metrics(root, run, evidence, smoke):
    expected, _, draws, lr = evidence
    suffix = ".jsonl.partial" if smoke else ".jsonl"
    files = [run / f"metrics/rank-{r:05d}{suffix}" for r in RANKS]
    require(sorted((run / "metrics").glob("rank-*")) == files, "Wrong rank evidence")
    devices, seconds, allocated, reserved = [], {}, [], []
    for rank, path in enumerate(files):
        if smoke:
            # trace_rank stops at the next batch boundary. The metrics callback
            # records the exception name before the profiler handles it.
            start, *updates, end = map(json.loads, path.read_text().splitlines())
            require(
                len(updates) == 5
                and end == dict(event="error", rank=rank, exception="PrefixComplete"),
                "Wrong prefix length or termination",
            )
        else:
            start, rows, epochs, timed = read_rank(path, rank, 16)
            require(
                len(epochs) == 1
                and timed == TIMED
                and math.isclose(
                    sum(rows[s]["seconds"] for s in timed), epochs[0][1], abs_tol=1e-5
                ),
                "Wrong training window",
            )
            updates = rows.values()
        devices.append(start["device_assignment"])
        require(
            not path.is_symlink()
            and start["event"] == "start"
            and start["rank"] == rank
            and start["world_size"] == 16
            and start["epoch"] == 1
            and start["step"] == 200
            and "H100" in start["device"]
            and digest(devices[-1])
            and start["torch_version"] == "2.10.0+cu128"
            and start["precision"] == "bf16-mixed"
            and start["matmul_precision"] == "high"
            and start["diffusion_samples"] == 32
            and start["turbo_backend"] == "turbo"
            and start["requested_backends"]
            == dict(
                use_cueq_triangle_kernels=False,
                use_deepspeed_evo_attention=False,
                use_triton_triangle_kernels=False,
            ),
            "Wrong rank settings",
        )
        for step, row in enumerate(updates, 201):
            (m,) = row["microbatches"]
            allocated.append(number(row["peak_allocated_bytes"]))
            reserved.append(number(row["peak_reserved_bytes"]))
            seconds[rank, step] = number(row["seconds"])
            require(
                row["rank"] == rank
                and row["event"] == "update"
                and row["epoch"] == 1
                and row["step"] == step
                and row["local_step"] == step - 200
                and row["finite"] is True
                and seconds[rank, step] > 0
                and 0 < allocated[-1] <= reserved[-1]
                and number(row["grad_norm"]) == number(m["grad_norm"]) >= 0
                and number(row["loss"]) == number(m["components"]["loss"])
                and all(math.isfinite(number(v)) for v in m["components"].values())
                and row["lr"] == lr[step]
                and type(m["recycles"]) is int
                and m["recycles"] == draws[step][rank]["recycles"]
                and all(
                    m[k] == expected[rank][step - 1][k]
                    for k in ("batch_idx", *audit.FIELDS)
                ),
                "Invalid update, CPU crop, recycle or LR mismatch",
            )
    require(len(set(devices)) == 16, "Repeated GPU assignment")
    config = runner(root, run, start, devices)
    return (
        config,
        seconds,
        dict(
            peak_allocated_bytes=max(allocated),
            peak_reserved_bytes=max(reserved),
            first_update_seconds=max(seconds[r, 201] for r in RANKS),
        ),
    )


def checks(folder, run, calls):
    from scripts.openbind.profiling import pair_layout, verify_pair_grad

    pair = read(folder / "rank-0/pair-layout.json")
    require(
        read(folder / "prefix.json") == dict(first=201, last=205, ranks=16, matched=80)
        and pair_layout.validate(pair, 768) == calls[rerun.NORM_CALL]
        and sum(
            r["count"]
            for r in pair["records"]
            if r["edge"] == "in"
            and r["site"].endswith(".layer_norm")
            and r["dtype"] == "bfloat16"
        )
        == calls[rerun.GRAD_CALL],
        "Wrong smoke evidence or rank-zero layout",
    )
    grads, chunks, count = [], [], 0
    for rank in RANKS:
        out = folder / f"rank-{rank}"
        rows = read(out / "update-checks.json")
        count += verify_pair_grad.validate(rows, rank)
        require(
            int((out / "prefix").read_text()) == 205 and rows[0]["crop"] == 768,
            "Incomplete gradient smoke",
        )
        grads.extend(rows)
        chunks.extend(read(run / f"chunk-{rank:05d}.json"))
    return dict(
        backward_checks=count,
        backward_l2_max={
            k: max(r["relative_l2"][k] for r in grads)
            for k in ("input", "weight", "bias")
        },
        chunk_checks=len(chunks),
        chunk_errors_max={
            k: max(r[k] for r in chunks)
            for k in ("loss_l2", "loss_max_abs", "grad_l2", "grad_max_abs")
        },
    )


def telemetry(root, plan, summary, rate, seconds):
    key = plan["case"]
    update_watts = []

    def reconcile(row):
        duration = seconds.pop((row["rank"], row["step"]))
        require(math.isclose(row["seconds"], duration, abs_tol=1e-6), "Observer drift")
        if row["step"] > 220:
            update_watts.append(row["joules"] / row["seconds"])

    obs = observations.training(
        root, plan, key, summary, rate, SimpleNamespace(writerow=reconcile)
    )
    require(not seconds and len(update_watts) == 2880, "Missing observer updates")
    samples = []
    for rank in RANKS:
        path = root / "observations" / key / f"gpu-{rank:05d}.json"
        sensor = read(path)
        require(
            not path.is_symlink()
            and all(r["limit_w"] == 700 for r in sensor["samples"]),
            "Wrong H100 limit",
        )
        bounds = dict(sensor["bounds"])
        samples.extend(
            r for r in sensor["samples"] if bounds[220] <= r["t"] < bounds[400]
        )
    power = dict(
        limit_w=700,
        samples=len(samples),
        full_gpu=sum(r["gpu"] == 100 for r in samples),
        full_near_limit=sum(r["gpu"] == 100 and r["watts"] >= 630 for r in samples),
        p95_w=quantiles((r["watts"] for r in samples), n=20, method="inclusive")[-1],
        updates=len(update_watts),
        updates_near=sum(w >= 630 for w in update_watts),
        max_update_w=max(update_watts),
        mean_counter_w=fmean(row["joules"] / row["seconds"] for row in obs["gpus"]),
    )
    return dict(telemetry=obs["timed"], node_telemetry=obs["nodes"], power=power)


def clean(root, plan, folder, run, epochs, seconds):
    summary, samples, _, timed, lr = load_run(run)
    saved = read(run / "summary.json")
    receipt = read(run / "verified.json")
    require(
        all(
            math.isclose(number(saved[k]), v, rel_tol=1e-12)
            if type(v) is float
            else saved[k] == v
            for k, v in summary.items()
        )
        and read(folder / "audit.json")
        == dict(
            audit="audit-8432",
            epochs=epochs,
            matches=[dict(run=run.name, epoch=1, matched_samples=3200)],
        )
        and receipt["global_step"] == 400
        and receipt["next_epoch"] == 2
        and digest(receipt["sha256"])
        and receipt["model_entries"] == receipt["ema_entries"] == 4890
        and receipt["adam_slots"] == 4147
        and receipt["lr"] == lr[400] > 0
        and all(
            number(receipt[k]["trunk_max_abs"]) > 0
            for k in ("online_delta", "ema_delta")
        )
        and not any(folder.glob("rank-*/update-checks.json")),
        "Unverified training summary, audit or checkpoint",
    )
    tokens = sum(m["valid_tokens"] for step in timed for m in samples[step])
    rate = tokens / summary["timed_seconds"]
    fields = (
        "all_updates_seconds",
        "warmup_seconds",
        "timed_seconds",
        "seconds_per_update",
        "p50_max_rank_seconds",
        "p95_max_rank_seconds",
        "crops_per_second",
        "mean_preclip_grad_norm",
        "max_preclip_grad_norm",
        "mean_loss",
    )
    return dict(
        **{k: number(summary[k]) for k in fields},
        timed_updates=180,
        timed_crops=2880,
        timed_valid_tokens=tokens,
        valid_tokens_per_second=rate,
        valid_tokens_per_second_per_gpu=rate / 16,
        checkpoint_step=400,
        lr=receipt["lr"],
        **telemetry(root, plan, summary, rate, seconds),
    )


def extract(root, job):
    require(type(job) is int and job > 0, "Wrong job")
    root = Path(root).resolve()
    stage = root.parents[1]
    evidence = schedule(stage)
    smoke = read(root / "plan.json")["case"] == "candidate-smoke"
    plan, folder, run, calls, heights = campaign(root, job, smoke)
    config, seconds, stats = metrics(root, run, evidence, smoke)
    flat = [h for row in heights for h in row]
    result = dict(
        job=job,
        nodes=2,
        per_node=8,
        ranks=16,
        crop=768,
        depth=8,
        train_seed=42,
        parent_job=8433,
        audit_job=8432,
        schedule_job=9007,
        cross_crop_identities=6400,
        updates=len(flat) // 16,
        matched_samples=len(flat),
        compiled_calls=32 * len(flat),
        graphs_per_rank=1,
        minimum_height=min(flat),
        maximum_height=max(flat),
        distinct_heights=len(set(flat)),
        **stats,
    )
    if smoke:
        result.update(checks(folder, run, calls))
    else:
        prior = stage / plan["stack16_smoke_reference"]
        prev, smoke_job = prior.parents[2], int(prior.name.split("-")[-1])
        _, old, previous, dispatch, prefix = campaign(prev, smoke_job, True)
        checks(old, previous, dispatch)
        require(
            previous == prior
            and smoke_job != job
            and calls == dispatch
            and prefix == [row[:5] for row in heights]
            and metrics(prev, previous, evidence, True)[0] == config,
            "Unmatched smoke inputs, chunk heights or dispatch",
        )
        result.update(
            smoke_job=smoke_job,
            matched_prefix_heights=80,
            **clean(root, plan, folder, run, evidence[1], seconds),
        )
    return result


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 2, "Expected job")
        print(json.dumps(extract(Path.cwd(), int(sys.argv[1])), allow_nan=False))
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(f"Stack check failed in {tb.tb_frame.f_code.co_name}:{tb.tb_lineno}")
