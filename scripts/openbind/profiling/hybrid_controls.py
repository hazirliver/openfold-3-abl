"""Read-only dispersion check for the five original 1×8 hybrid controls.

Pass campaign directories in job order 9095, 9199, 9234, 9280, 9302.
Use a campaign's baseline/src on PYTHONPATH when running via stdin.
Updates 201–400 supply the rank norms and losses. Timings use 221–400.
Absolute loss gaps compare the mean across eight ranks at each update.
The capped norm is a scalar sensitivity check, unrelated to gradient direction.
Pairs share runs. Hardware can vary. These are descriptive comparisons only.
"""

import hashlib
import json
import math
import re
import sys
from itertools import combinations
from pathlib import Path
from statistics import fmean, median, quantiles

from scripts.openbind.summarize import load_run, read_rank, require

JOBS = {
    9095: "hybrid-attn",
    9199: "pair-norm",
    9234: "pair-bf16",
    9280: "pair-grad",
    9302: "bias-copy",
}
STEPS = range(201, 401)
TIMED = list(range(221, 401))
THRESHOLD = 10.0
CORE = "571c247798f8a1cdd954cc33fee3bb7a0562e5049e53d4fe8f3dd6f974496592"
BASE = "3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569"
# The dispatch observer added support for shared graph comparisons. Check
# observed first-batch counts independently on every selected hybrid run.
OBSERVERS = {
    "3e710a0305e1ed6b039a38dfdde56510c70cc341e9b9f2c435ae3df2c2a16c75",
    "4d0035f1315ec7535bd2b4ba4ca39b5489a2c4c4d55b76c64bc6fbedaa9d6e8b",
}
CALLS = dict(
    _attention=818,
    _combine_projections=16,
    _cueq_triangle_attn=16,
    turbo_attention=360,
    turbo_trimul=360,
    turbo_trimul_fallback=16,
)
HOOKS = ("metrics", "pilot_rank", "replay", "turbo", "dispatch")


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def campaign(root, job):
    """Public metadata shared by the archive checks and private reader."""
    plan = read(root / "plan.json")
    side, arm = ("candidate", "candidate") if job == 9095 else ("baseline", "turbo")
    key = arm + "-1"
    expected = dict(
        case="suite",
        experiment=JOBS[job],
        candidate_backend="turbo",
        reference=BASE,
        candidate_head=BASE,
        turbo_runtime=8399,
        pairs=1,
        crop=768,
        nodes=1,
        per_node=8,
        train_seed=42,
        shared_prefetch=8,
        matched_screen=True,
    )
    ledger = [
        line.split() for line in (root / "submission/ids").read_text().splitlines()
    ]
    require(
        all(type(plan.get(k)) is type(v) and plan[k] == v for k, v in expected.items())
        and not any(plan.get(k) for k in ("shared_readinto", "compile_triangles"))
        and [side, key, "off"] in plan["jobs"]
        and [r for r in ledger if r[:2] == [side, key]] == [[side, key, str(job)]]
        and sum(r[-1] == str(job) for r in ledger) == 1,
        "Wrong campaign, scope or control",
    )
    base = root / side
    run = base / "runs" / f"compare-turbo-768-{job}"
    calls = read(run / "dispatch.json")
    require(
        calls == CALLS and all(type(v) is int for v in calls.values()),
        "Unexpected first-batch dispatch",
    )
    manifests = plan["manifests"]
    require(manifests[f"{side}/core"] == CORE, "Expected original hybrid source")
    files = {}
    for name in ("core", "helpers"):
        data = (base / "preflight" / name).read_bytes()
        require(digest(data) == manifests[f"{side}/{name}"], "Manifest changed")
        for line in data.decode().splitlines():
            value, path = line.split("  ", 1)
            require(sha(value) and path not in files, "Invalid manifest entry")
            files[path] = value
    hooks = {f"{k}.py": files[f"scripts/openbind/{k}.py"] for k in HOOKS}
    require(hooks["dispatch.py"] in OBSERVERS, "Unknown dispatch observer")
    return base, key, run, files, hooks


def metadata(run, attempt, hooks, summary):
    """Check the completed run, CPU audit and checkpoint verification receipt."""
    require(
        summary["run"] == run.name
        and summary["complete"] is summary["finite"] is True
        and summary["world_size"] == summary["distinct_devices"] == 8
        and summary["start_step"] == 200
        and summary["end_step"] == 400
        and summary["updates"] == 200
        and summary["timed_updates"] == 180
        and summary["crops"] == 1600
        and summary["diffusion_samples"] == 32
        and summary["precision"] == "bf16-mixed"
        and summary["matmul_precision"] == "high"
        and "H100" in summary["device"]
        and summary["turbo_backend"] == "turbo"
        and not any(summary["requested_backends"].values()),
        "Unexpected trainer settings",
    )
    prov = summary["provenance"]
    require(
        all(sha(prov[k]) for k in ("placement", "source", "data", "runtime"))
        and prov["instrumentation"]
        == digest(json.dumps(hooks, sort_keys=True).encode())
        and prov["dispatch_observed"] is True,
        "Missing provenance or changed trainer hooks",
    )
    cpu = read(attempt / "audit.json")
    epoch = cpu["epochs"][1]
    hashes = epoch["input_hashes"]
    observed = dict(summary["input_hashes"], valid_tokens=hashes["valid_tokens"])
    del observed["recycles"]
    require(
        cpu["audit"] == "audit-8050"
        and cpu["matches"] == [dict(run=run.name, epoch=1, matched_samples=1600)]
        and epoch["epoch"] == 1
        and epoch["samples"] == 1600
        and sha(hashes["valid_tokens"])
        and all(sha(v) for v in summary["input_hashes"].values())
        and hashes == observed,
        "Missing or inconsistent CPU audit",
    )
    ckpt = read(run / "verified.json")
    require(
        ckpt["global_step"] == 400
        and ckpt["next_epoch"] == 2
        and ckpt["model_entries"] == ckpt["ema_entries"] == 4890
        and ckpt["adam_slots"] == 4147
        and sha(ckpt["sha256"])
        and all(
            finite(ckpt[k]["trunk_max_abs"]) and ckpt[k]["trunk_max_abs"] > 0
            for k in ("online_delta", "ema_delta")
        ),
        "Invalid checkpoint receipt",
    )
    return hashes["valid_tokens"], ckpt["lr"]


def trainer(base, key, run, files, job):
    """Validate the private attempt, exact sources and runner settings."""
    src = base / "src"
    actual = {}
    for path in src.rglob("*"):
        require(not path.is_symlink(), "Unexpected source link")
        if path.is_file() and "__pycache__" not in path.parts:
            actual[str(path.relative_to(src))] = digest(path.read_bytes())
    require(actual == files, "Source differs from manifest")
    attempt = Path((base / "plan" / key).read_text().splitlines()[-1])
    require(
        attempt.parent == base
        and not attempt.is_symlink()
        and (attempt / "id").read_text().strip() == str(job)
        and Path((attempt / "run").read_text().strip()) == run
        and (attempt / "verified").is_file()
        and (attempt / "config").read_text().split()
        == ["turbo", "768", "off", "232", "238", "400", "0"]
        and (run / "runtime-8399.sha256").is_file()
        and re.search(
            r"(?m)^[a-f0-9]{64}  .*/parent-cueq-384-8051/checkpoints/last\.ckpt$",
            (run / "inputs.sha256").read_text(),
        ),
        "Unverified attempt",
    )
    log = (attempt / "job.log").read_text(errors="replace")
    markers = re.findall(
        r"OF3_PREFETCH rank=(\d+) workers=1 depth=8 persistent=False\b", log
    )
    require(
        len(markers) == log.count("OF3_PREFETCH")
        and set(markers) == set(map(str, range(8))),
        "Unexpected loader settings",
    )
    config = (run / "runner.yaml").read_text().splitlines()
    config.remove(f"  output_dir: {run}")
    require(
        all(
            f"  {s}" in config
            for s in (
                "seed: 42",
                "data_seed: 42",
                "devices: 8",
                "num_nodes: 1",
                "num_workers: 1",
                "epoch_len: 1600",
                "batch_size: 1",
            )
        ),
        "Unexpected runner configuration",
    )
    return attempt, config


def control(root, job):
    base, key, run, files, hooks = campaign(Path(root).resolve(), job)
    attempt, config = trainer(base, key, run, files, job)
    summary, samples, losses, timed, lr = load_run(run)
    saved = read(run / "summary.json")
    require(
        all(
            math.isclose(saved[k], v, rel_tol=1e-12)
            if type(v) is float
            else saved[k] == v
            for k, v in summary.items()
        ),
        "Saved summary differs from rank metrics",
    )
    valid, last_lr = metadata(run, attempt, hooks, summary)
    require(
        list(samples) == list(STEPS)
        and timed == TIMED
        and all(finite(v) and v > 0 for v in lr.values())
        and last_lr == lr[400]
        and all(
            len(batch) == 8
            and all(
                m["tokens"] == 768
                and 0 < m["valid_tokens"] <= 768
                and m["batch_idx"] == step - 201
                and sha(m["crop_sha256"])
                and type(m["recycles"]) is int
                and m["recycles"] in range(4)
                and finite(m["grad_norm"])
                and m["grad_norm"] >= 0
                and all(finite(v) for v in m["components"].values())
                for m in batch
            )
            for step, batch in samples.items()
        )
        and valid
        == digest(
            json.dumps(
                [[m["valid_tokens"] for m in batch] for batch in samples.values()]
            ).encode()
        ),
        "Invalid draw, learning rate, norm or loss",
    )
    for rank in range(8):
        start, rows, windows, _ = read_rank(
            run / "metrics" / f"rank-{rank:05d}.jsonl", rank, 8
        )
        require(
            start["epoch"] == 1
            and sha(start["device_assignment"])
            and all(
                row["finite"] is True
                and finite(row["seconds"])
                and row["seconds"] > 0
                and row["loss"] == samples[s][rank]["components"]["loss"]
                and row["grad_norm"] == samples[s][rank]["grad_norm"]
                for s, row in rows.items()
            )
            and len(windows) == 1
            and math.isclose(
                windows[0][1],
                math.fsum(rows[s]["seconds"] for s in TIMED),
                rel_tol=1e-9,
            ),
            "Inconsistent trainer clock or sample",
        )
    prov = summary["provenance"]
    common = (
        config,
        lr,
        valid,
        summary["input_hashes"],
        summary["torch_version"],
        summary["device"],
        *(prov[k] for k in ("source", "data", "runtime")),
        *(hooks[f"{k}.py"] for k in HOOKS if k != "dispatch"),
    )
    return (
        common,
        summary,
        list(losses.values()),
        [m["grad_norm"] for batch in samples.values() for m in batch],
    )


def distribution(values):
    return dict(
        mean=fmean(values),
        median=median(values),
        p95=quantiles(values, n=20)[-1],
        maximum=max(values),
    )


def gaps(a, b):
    return distribution([abs(x - y) for x, y in zip(a, b, strict=True)])


def extract(roots):
    require(len(roots) == len(JOBS), "Expected exactly five control campaigns")
    data = {job: control(root, job) for root, job in zip(roots, JOBS, strict=True)}
    runs, pairs = [], []
    for job, (common, summary, _, norms) in data.items():
        require(
            common == data[9095][0],
            "Different inputs, runtime, settings, hooks or schedule",
        )
        runs.append(
            dict(
                job=job,
                seconds_per_update=summary["seconds_per_update"],
                p95_max_rank_seconds=summary["p95_max_rank_seconds"],
                all_updates_seconds=summary["all_updates_seconds"],
                mean_loss=summary["mean_loss"],
                preclip=dict(
                    **distribution(norms),
                    above_threshold=sum(x > THRESHOLD for x in norms),
                    mean_capped=fmean(min(x, THRESHOLD) for x in norms),
                ),
            )
        )
    for a, b in combinations(runs, 2):
        _, _, x, u = data[a["job"]]
        _, _, y, v = data[b["job"]]
        pairs.append(
            dict(
                jobs=[a["job"], b["job"]],
                absolute_seconds_per_update_gap=abs(
                    a["seconds_per_update"] - b["seconds_per_update"]
                ),
                absolute_update_loss_gap=gaps(x, y),
                absolute_sample_norm_gap=gaps(u, v),
                absolute_mean_norm_gap=abs(a["preclip"]["mean"] - b["preclip"]["mean"]),
                absolute_mean_capped_gap=abs(
                    a["preclip"]["mean_capped"] - b["preclip"]["mean_capped"]
                ),
                threshold_crossings=sum(
                    (m > THRESHOLD) != (n > THRESHOLD)
                    for m, n in zip(u, v, strict=True)
                ),
            )
        )
    times = [r["seconds_per_update"] for r in runs]
    return dict(
        ranks=8,
        updates=200,
        timed_updates=180,
        samples_per_run=1600,
        threshold=THRESHOLD,
        distinct_rank_placements=len(
            {d[1]["provenance"]["placement"] for d in data.values()}
        ),
        instrumentation_versions=len(
            {d[1]["provenance"]["instrumentation"] for d in data.values()}
        ),
        timing_range_pct=100 * (max(times) / min(times) - 1),
        controls=runs,
        pairs=pairs,
    )


if __name__ == "__main__":
    try:
        print(json.dumps(extract(sys.argv[1:]), allow_nan=False))
    except Exception as error:
        # Retain the failing check without echoing private data or paths.
        tb = error.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"Control validation failed in {name} at line {tb.tb_lineno}")
