"""Read the clean 2×4 continuation and its fixed 1×8 reference from the stage.

From the new campaign root with this file on stdin, run
PYTHONPATH=candidate/src python3 -B - JOB

The reference/candidate time ratio describes different physical allocations.
All elapsed times and integrated powers use boundaries from the same rank.
Only validated aggregates leave the stage. Checkpoints are never loaded.
"""

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import fmean, median, quantiles
from types import SimpleNamespace

from scripts.openbind.profiling import compare_runs, observations, rerun, suite
from scripts.openbind.profiling.graph_depth import digest, read, sources
from scripts.openbind.summarize import compare, read_rank, require

REFERENCE = 9310
TIMED = list(range(221, 401))
CADENCE = (
    "first_update_seconds",
    "warmup_seconds",
    "all_updates_seconds",
    "timed_seconds",
    "seconds_per_update",
    "p50_max_rank_seconds",
    "p95_max_rank_seconds",
    "crops_per_second",
    "peak_allocated_bytes",
    "peak_reserved_bytes",
)


def number(v):
    require(type(v) in (int, float) and math.isfinite(v), "Invalid measurement")
    return v


def campaign(root, job):
    plan = read(root / "plan.json")
    ledger = [r.split() for r in (root / "submission/ids").read_text().splitlines()]
    if job == REFERENCE:
        key = "candidate-1"
        require(
            plan["case"] == "suite"
            and plan["experiment"] == "stack-compile"
            and plan["reference"] == plan["candidate_head"] == rerun.BASE
            and plan["matched_screen"] is True
            and plan["observe"] == 1
            and (plan["nodes"], plan["per_node"], plan["train_seed"]) == (1, 8, 42)
            and plan["jobs"].count(["candidate", key, "off"]) == 1
            and plan["manifests"]["candidate/core"] == rerun.PHASE_CORE
            and plan["manifests"]["baseline/core"] == rerun.STACK_CONTROL_CORE
            and plan["patch_sha256"] == rerun.STACK_PLACEMENT_PATCH
            and not plan.get("expandable"),
            "Wrong reference suite",
        )
        ledger = [r for r in ledger if r[:2] == ["candidate", key] or r[-1] == str(job)]
        if (root / "comparison.json").exists():
            saved = read(root / "comparison.json")
            require(
                saved["plan"] == plan
                and saved["observation_sha256"] == observations.fingerprints(root),
                "Changed archived observations",
            )
    else:
        key = "candidate-placement"
        rerun.validate_stack_placement(plan)
        require(not (root / "submission/profiles").exists(), "Unexpected profiles")
    require(ledger == [["candidate", key, str(job)]], "Wrong submission")
    sources(root, plan)
    base = root / "candidate"
    hooks = base / "src/scripts/openbind"
    require(
        rerun.sha(root / "candidate.patch") == plan["patch_sha256"]
        and rerun.sha(hooks / "dispatch.py") == rerun.STACK_HOOKS
        and rerun.sha(hooks / "profiling/compile_chunk.py") == rerun.CHUNK_SHA256,
        "Wrong patch or hooks",
    )
    folder = compare_runs.attempt(root, "candidate", key)
    run = compare_runs.run_path(folder)
    hosts = (folder / "node").read_text().strip().split(",")
    require(
        folder.parent == base
        and re.fullmatch(r"turbo-768-off\.[a-zA-Z0-9]+", folder.name)
        and not folder.is_symlink()
        and run == base / "runs" / f"compare-turbo-768-{job}"
        and run.resolve() == run
        and len(set(hosts)) == len(hosts) == plan["nodes"]
        and all(h and h != "auto" for h in hosts)
        and (folder / "verified").is_file()
        and (folder / "id").read_text().strip() == str(job)
        and (folder / "config").read_text().split()
        == ["turbo", "768", "off", "232", "238", "400", "0"],
        "Unverified clean attempt",
    )
    suite.check_prefetch((folder / "job.log").read_text(errors="replace"), 8, 8)
    suite.compiler_stats(run, 8, False)
    calls = read(run / "dispatch.json")
    suite.check_hybrid(plan, "candidate", calls)
    suite.check_chunks(plan, "candidate", calls, run)
    heights = []
    for rank in range(8):
        path = run / f"chunk-{rank:05d}.json"
        require(not path.is_symlink(), "Linked chunk evidence")
        heights.append([r["height"] for r in read(path)])
    return plan, key, folder, run, calls, heights


def runner(root, plan, run, provenance, *, world=8):
    """Check the actual pilot hooks and normalize only the placement fields."""
    require(
        type(world) is int
        and world in (8, 16)
        and plan["nodes"] * plan["per_node"] == world,
        "Unexpected runner world size",
    )
    stage = root.parents[1]
    parent = (
        stage
        / "runs"
        / ("parent-native-384-8433" if world == 16 else "parent-cueq-384-8051")
    )
    receipt = read(parent / "verified.json")
    hooks = {
        name + ".py": rerun.sha(
            root / "candidate/src/scripts/openbind" / (name + ".py")
        )
        for name in ("metrics", "dispatch", "pilot_rank", "replay", "turbo")
    }
    runtime = "runtime-8399.sha256"
    require(
        receipt["global_step"] == 200
        and receipt["next_epoch"] == 1
        and receipt["sha256"] == provenance["source"]
        and provenance["data"] == rerun.sha(stage / "pilot.sha256")
        and provenance["instrumentation"]
        == hashlib.sha256(json.dumps(hooks, sort_keys=True).encode()).hexdigest()
        and (run / runtime).read_bytes() == (stage / "env" / runtime).read_bytes()
        and f"{receipt['sha256']}  {parent}/checkpoints/last.ckpt"
        in (run / "inputs.sha256").read_text().splitlines(),
        "Wrong parent, runtime, data or instrumentation",
    )
    config = (run / "runner.yaml").read_text()
    for field, value in dict(
        output_dir=run,
        restart_checkpoint_path=(parent / "checkpoints/last.ckpt").resolve(),
        devices=plan["per_node"],
        num_nodes=plan["nodes"],
        seed=42,
        data_seed=42,
        batch_size=1,
        epoch_len=200 * world,
        num_workers=1,
    ).items():
        require(
            re.findall(rf"(?m)^  {field}: (.*)$", config) == [str(value)],
            "Wrong runner configuration",
        )
    return re.sub(r"(?m)^  (devices|num_nodes|output_dir): .*$", "", config)


def training(run, folder, data):
    summary, draws, _, timed, lr = data
    saved = read(run / "summary.json")
    expected = dict(
        world_size=8,
        distinct_devices=8,
        updates=200,
        crops=1600,
        start_step=200,
        end_step=400,
        timed_updates=180,
        diffusion_samples=32,
        precision="bf16-mixed",
        matmul_precision="high",
        turbo_backend="turbo",
        torch_version="2.10.0+cu128",
    )
    p = summary["provenance"]
    require(
        all(
            math.isclose(number(saved[k]), v, rel_tol=1e-12)
            if type(v) is float
            else saved[k] == v
            for k, v in summary.items()
        )
        and all(summary[k] == v for k, v in expected.items())
        and summary["finite"] is summary["complete"] is True
        and timed == TIMED
        and "H100" in summary["device"]
        and not any(summary["requested_backends"].values())
        and p["dispatch_observed"] is True
        and all(
            digest(p[k])
            for k in ("source", "data", "runtime", "instrumentation", "placement")
        )
        and all(map(digest, summary["input_hashes"].values()))
        and all(number(summary[k]) > 0 for k in CADENCE),
        "Unmatched training summary",
    )
    valid = [[m["valid_tokens"] for m in batch] for batch in draws.values()]
    hashes = dict(summary["input_hashes"])
    hashes.pop("recycles")  # Compared by summarize.compare across both GPU runs.
    hashes["valid_tokens"] = hashlib.sha256(json.dumps(valid).encode()).hexdigest()
    audit = read(folder / "audit.json")
    epoch = audit["epochs"][1]
    require(
        audit["audit"] == "audit-8050"
        and audit["matches"] == [dict(run=run.name, epoch=1, matched_samples=1600)]
        and epoch["epoch"] == 1
        and epoch["samples"] == 1600
        and epoch["input_hashes"] == hashes,
        "Unmatched CPU draws",
    )
    ckpt = read(run / "verified.json")
    require(
        ckpt["global_step"] == 400
        and ckpt["next_epoch"] == 2
        and digest(ckpt["sha256"])
        and ckpt["model_entries"] == ckpt["ema_entries"] == 4890
        and ckpt["adam_slots"] == 4147
        and number(ckpt["lr"]) == lr[400] > 0
        and all(
            number(ckpt[k]["trunk_max_abs"]) > 0 for k in ("online_delta", "ema_delta")
        ),
        "Invalid checkpoint receipt",
    )
    seconds = {}
    for rank in range(8):
        start, rows, epochs, _ = read_rank(
            run / f"metrics/rank-{rank:05d}.jsonl", rank, 8
        )
        require(
            start["epoch"] == 1
            and digest(start["device_assignment"])
            and len(epochs) == 1,
            "Bad rank",
        )
        for step, row in rows.items():
            (m,) = row["microbatches"]
            require(
                row["finite"] is True
                and number(row["lr"]) > 0
                and number(row["seconds"]) > 0
                and 0
                < number(row["peak_allocated_bytes"])
                <= number(row["peak_reserved_bytes"])
                and number(row["grad_norm"]) == number(m["grad_norm"]) >= 0
                and number(row["loss"]) == number(m["components"]["loss"])
                and all(math.isfinite(number(v)) for v in m["components"].values())
                and m["batch_idx"] == step - 201
                and m["tokens"] == 768
                and type(m["valid_tokens"]) is int
                and 0 < m["valid_tokens"] <= 768
                and type(m["recycles"]) is int
                and m["recycles"] in range(4)
                and digest(m["crop_sha256"]),
                "Bad rank-update",
            )
            seconds[rank, step] = row["seconds"]
        require(
            math.isclose(
                sum(seconds[rank, s] for s in timed), epochs[0][1], abs_tol=1e-5
            ),
            "Rank duration mismatch",
        )
    return (
        valid,
        seconds,
        dict(
            step=400,
            lr=ckpt["lr"],
            model_entries=4890,
            adam_slots=4147,
            online_trunk_max_abs=ckpt["online_delta"]["trunk_max_abs"],
            ema_trunk_max_abs=ckpt["ema_delta"]["trunk_max_abs"],
        ),
    )


def telemetry(root, plan, key, summary, rate, seconds):
    """Match hopper_report's half-open pool and complete counter intervals."""
    updates = []

    def reconcile(row):
        expected = seconds.pop((row["rank"], row["step"]))
        require(math.isclose(row["seconds"], expected, abs_tol=1e-6), "Observer drift")
        if row["step"] > 220:
            updates.append(number(row["joules"] / row["seconds"]))

    obs = observations.training(
        root, plan, key, summary, rate, SimpleNamespace(writerow=reconcile)
    )
    require(not seconds and len(updates) == 1440, "Missing updates")
    samples, intervals, spacing = [], [], []
    for rank in range(8):
        record = read(root / "observations" / key / f"gpu-{rank:05d}.json")
        bounds = dict(record["bounds"])
        rows = [s for s in record["samples"] if bounds[220] <= s["t"] < bounds[400]]
        require(
            len(rows) >= 2
            and all(
                r["limit_w"] == 700 and type(r["reasons"]) is int and r["reasons"] >= 0
                for r in record["samples"]
            ),
            "Incomplete H100 power data",
        )
        samples.extend(rows)
        for a, b in zip(rows, rows[1:], strict=False):
            dt = b["t"] - a["t"]
            intervals.append(number((b["mj"] - a["mj"]) / (1000 * dt)))
            spacing.append(dt)
    watts = [s["watts"] for s in samples]
    power = dict(
        limit_w=700,
        samples=len(samples),
        full_gpu=sum(s["gpu"] == 100 for s in samples),
        near_limit=sum(w >= 630 for w in watts),
        full_near_limit=sum(s["gpu"] == 100 and s["watts"] >= 630 for s in samples),
        p95_w=quantiles(watts, n=20, method="inclusive")[-1],
        peak_w=max(watts),
        limited_samples=sum(bool(s["reasons"] & ~1) for s in samples),
        power_cap_samples=sum(bool(s["reasons"] & 4) for s in samples),
        median_interval_s=median(spacing),
        intervals=len(intervals),
        intervals_near=sum(w >= 630 for w in intervals),
        updates=len(updates),
        updates_near=sum(w >= 630 for w in updates),
        max_update_w=max(updates),
        mean_counter_w=fmean(g["joules"] / g["seconds"] for g in obs["gpus"]),
    )
    return dict(telemetry=obs["timed"], node_telemetry=obs["nodes"], power=power)


def arm(root, job):
    plan, key, folder, run, calls, heights = campaign(root, job)
    data = compare_runs.load_run(run)
    summary, samples, _, timed, _ = data
    config = runner(root, plan, run, summary["provenance"])
    valid, seconds, checkpoint = training(run, folder, data)
    count = sum(m["valid_tokens"] for step in timed for m in samples[step])
    rate = count / summary["timed_seconds"]
    result = dict(
        job=job,
        nodes=plan["nodes"],
        per_node=plan["per_node"],
        crop=768,
        depth=8,
        timed_crops=1440,
        timed_valid_tokens=count,
        valid_tokens_per_second=rate,
        checkpoint=checkpoint,
        **telemetry(root, plan, key, summary, rate, seconds),
    )
    for k in (
        *CADENCE,
        "updates",
        "timed_updates",
        "world_size",
        "distinct_devices",
        "mean_loss",
        "mean_loss_first",
        "mean_loss_last",
        "mean_preclip_grad_norm",
        "max_preclip_grad_norm",
    ):
        result[k] = number(summary[k])
    return result, data, (config, valid, calls, heights)


def extract(root, job):
    require(type(job) is int and job > 0 and job != REFERENCE, "Wrong job")
    root = Path(root).resolve()
    archive = root.parents[1] / rerun.PHASE_PROBE_REFERENCE
    candidate, data, identity = arm(root, job)
    reference, ref, other = arm(archive.parents[2], REFERENCE)
    paired = compare(data, ref)
    require(
        identity == other
        and all(paired["input_matches"].values())
        and all(paired["provenance_matches"].values())
        and paired["lr_matches"]
        and not paired["same_rank_placement"]
        and paired["speedup"] is None
        and number(paired["cross_node_ratio"]) > 0,
        "Unmatched placement comparison",
    )
    heights = identity[-1]
    gaps = [abs(v - ref[2][s]) for s, v in data[2].items()]
    comparison = dict(
        matched_samples=1600,
        matched_rank_heights=sum(map(len, heights)),
        distinct_heights=len({h for rank in heights for h in rank}),
        compiled_calls=51200,
        graphs_per_rank=1,
        lr_updates=len(data[4]),
        mean_abs_mean_loss_delta=fmean(gaps),
        max_abs_mean_loss_delta=max(gaps),
        cross_node_ratio=paired["cross_node_ratio"],
        all_updates_ratio=reference["all_updates_seconds"]
        / candidate["all_updates_seconds"],
    )
    return dict(candidate=candidate, reference=reference, comparison=comparison)


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 2, "Expected a placement job")
        print(json.dumps(extract(Path.cwd(), int(sys.argv[1])), allow_nan=False))
    except Exception as err:
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"Placement verification failed in {name} at line {tb.tb_lineno}")
