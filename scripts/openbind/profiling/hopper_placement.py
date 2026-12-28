"""Verify one 16-rank depth-8 continuation, optionally against a 2×8 run.

From an isolated root, use PYTHONPATH=candidate/src python3 -B - [../REF]
with this script on stdin. Read receipts only. No checkpoint deserialization.
The ratio is reference seconds divided by candidate seconds. A comparison
across GPU assignments is descriptive. Paired speedup requires the same GPUs.
"""

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import fmean, quantiles
from types import SimpleNamespace

from scripts.openbind.profiling import observations, suite
from scripts.openbind.profiling.compare_runs import attempt, run_path
from scripts.openbind.summarize import compare, load_run, read_rank

WORLD = 16
TIMED = list(range(221, 401))
LOADER = "openfold3/core/data/framework/data_module.py"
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


class Invalid(ValueError):
    """Only local, fixed validation messages may reach stderr."""


def check(ok, reason):
    if not ok:
        raise Invalid(reason)


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(x):
    return re.fullmatch("[0-9a-f]{64}", x)


def number(x):
    check(type(x) in (float, int) and math.isfinite(x), "Invalid number")
    return x


def sources(root, plan):
    # collect.py is not part of the staged worker. Check its source receipts
    # here, allowing only the loader change within each isolated root.
    manifests = plan["manifests"]
    trees = []
    for side in ("baseline", "candidate"):
        for kind in ("core", "helpers"):
            data = (root / side / "preflight" / kind).read_bytes()
            check(sha(data) == manifests[f"{side}/{kind}"], "Manifest mismatch")
            lines = data.decode().splitlines()
            tree = dict(line.split("  ", 1)[::-1] for line in lines)
            check(
                len(tree) == len(lines) and all(map(digest, tree.values())),
                "Bad source receipt",
            )
            if kind == "core":
                trees.append(tree)
    a, b = trees
    change = {
        k: [a.get(k), b.get(k)] for k in a.keys() | b.keys() if a.get(k) != b.get(k)
    }
    check(
        change == plan["changes"] == {LOADER: [a[LOADER], b[LOADER]]}
        and sha((root / "candidate.patch").read_bytes()) == plan["patch_sha256"]
        and manifests["baseline/helpers"] == manifests["candidate/helpers"],
        "Unexpected source change",
    )
    return manifests["baseline/core"], manifests["candidate/core"], plan["patch_sha256"]


def locate(root, plan):
    nodes, per = plan["nodes"], plan["per_node"]
    expected = dict(
        crop=384,
        train_seed=42,
        experiment="prefetch-8",
        observe=1,
        candidate_backend="cueq",
        turbo_runtime=8399,
        parent_job=8433,
        audit_job=8431,
    )
    check(
        all(plan[k] == v for k, v in expected.items())
        and (nodes, per) in ((4, 4), (2, 8))
        and not plan.get("compile_triangles")
        and not plan.get("expandable"),
        "Unexpected workload",
    )
    if plan["case"] == "placement":
        key = "placement"
        check(
            plan["backend"] == "cueq"
            and plan["stop"] == 400
            and plan["jobs"] == [["candidate", key, "off"]],
            "Invalid placement plan",
        )
    else:
        key = "candidate-1"
        check(
            plan["case"] == "suite"
            and nodes == 2
            and plan["jobs"].count(["candidate", key, "off"]) == 1,
            "Invalid suite",
        )
    folder = attempt(root, "candidate", key)
    job = (folder / "id").read_text().strip()
    run = run_path(folder)
    check(
        re.fullmatch("[1-9][0-9]*", job)
        and run.resolve()
        == (root / "candidate/runs" / f"compare-cueq-384-{job}").resolve()
        and (folder / "verified").is_file()
        and (folder / "config").read_text().split()
        == ["cueq", "384", "off", "232", "238", "400", "0"],
        "Wrong attempt or missing verification",
    )
    suite.check_prefetch((folder / "job.log").read_text(errors="replace"), 8, WORLD)
    suite.compiler_stats(run, WORLD, False)
    return key, folder, run


def runner(run, plan):
    config = (run / "runner.yaml").read_text()
    for k, v in dict(
        num_nodes=plan["nodes"],
        devices=plan["per_node"],
        data_seed=42,
        seed=42,
        batch_size=1,
        num_workers=1,
        epoch_len=3200,
    ).items():
        check(re.findall(rf"(?m)^  {k}: (\d+)$", config) == [str(v)], "Runner mismatch")
    check(
        (run / "runtime-8399.sha256").is_file()
        and re.search(
            r"(?m)^[a-f0-9]{64}  .*/parent-native-384-8433/checkpoints/last\.ckpt$",
            (run / "inputs.sha256").read_text(),
        ),
        "Wrong runtime or parent",
    )
    # The generated YAML differs only in placement and output path.
    return re.sub(r"(?m)^  (devices|num_nodes|output_dir): .*?$", "", config)


def validate(run, folder, data):
    summary, samples, _, timed, lr = data
    expected = dict(
        world_size=WORLD,
        distinct_devices=WORLD,
        updates=200,
        start_step=200,
        end_step=400,
        timed_updates=180,
        crops=3200,
        diffusion_samples=32,
        precision="bf16-mixed",
        matmul_precision="high",
        turbo_backend=None,
        torch_version="2.10.0+cu128",
    )
    provenance = summary["provenance"]
    saved = read(run / "summary.json")
    # The pilot and the offline interpreter can use different float summation.
    for field, value in summary.items():
        match = (
            math.isclose(value, number(saved[field]))
            if type(value) is float
            else value == saved[field]
        )
        check(match, "Training summary mismatch")
    check(
        all(summary[k] == v for k, v in expected.items())
        and timed == TIMED
        and summary["finite"] is True
        and summary["complete"] is True
        and "H100" in summary["device"]
        and summary["requested_backends"]["use_cueq_triangle_kernels"] is True
        and {k for k, v in summary["requested_backends"].items() if v}
        == {"use_cueq_triangle_kernels"}
        and provenance["dispatch_observed"] is True
        and all(
            digest(provenance[k])
            for k in ("runtime", "instrumentation", "placement", "source", "data")
        )
        and all(map(digest, summary["input_hashes"].values()))
        and all(number(summary[k]) > 0 for k in CADENCE),
        "Incomplete or inconsistent continuation",
    )
    checkpoint = read(run / "verified.json")
    check(
        checkpoint["global_step"] == 400
        and checkpoint["next_epoch"] == 2
        and digest(checkpoint["sha256"])
        and number(checkpoint["lr"]) == lr[400] > 0
        and checkpoint["model_entries"] == checkpoint["ema_entries"] > 0
        and checkpoint["adam_slots"] > 0
        and all(
            number(checkpoint[k]["trunk_max_abs"]) > 0
            for k in ("online_delta", "ema_delta")
        ),
        "Incomplete checkpoint receipt",
    )
    audit = read(folder / "audit.json")
    epoch = audit["epochs"][1]
    valid = [[m["valid_tokens"] for m in batch] for batch in samples.values()]
    hashes = dict(summary["input_hashes"], valid_tokens=sha(json.dumps(valid).encode()))
    del hashes["recycles"]  # The CPU audit only observes materialized draws.
    check(
        audit["audit"] == "audit-8431"
        and audit["matches"] == [dict(run=run.name, epoch=1, matched_samples=3200)]
        and epoch["epoch"] == 1
        and epoch["samples"] == 3200
        and epoch["input_hashes"] == hashes,
        "Audit mismatch",
    )
    seconds = {}
    for rank in range(WORLD):
        start, rows, epochs, _ = read_rank(
            run / f"metrics/rank-{rank:05d}.jsonl", rank, WORLD
        )
        check(
            start["epoch"] == 1
            and len(epochs) == 1
            and digest(start["device_assignment"]),
            "Unverified rank",
        )
        for step, row in rows.items():
            (m,) = row["microbatches"]
            check(
                row["finite"] is True
                and number(row["seconds"]) > 0
                and number(row["lr"]) > 0
                and number(row["grad_norm"]) == number(m["grad_norm"]) >= 0
                and number(row["loss"]) == number(m["components"]["loss"])
                and all(math.isfinite(number(v)) for v in m["components"].values())
                and m["batch_idx"] == step - 201
                and m["tokens"] == 384
                and 0 < number(m["valid_tokens"]) <= 384
                and m["recycles"] in range(4)
                and digest(m["crop_sha256"]),
                "Incomplete update",
            )
            seconds[rank, step] = row["seconds"]
        check(
            math.isclose(
                sum(seconds[rank, s] for s in timed), epochs[0][1], abs_tol=1e-5
            ),
            "Rank duration mismatch",
        )
    receipt = dict(
        step=checkpoint["global_step"],
        lr=checkpoint["lr"],
        adam_slots=number(checkpoint["adam_slots"]),
        model_entries=number(checkpoint["model_entries"]),
        online_trunk_max_abs=checkpoint["online_delta"]["trunk_max_abs"],
        ema_trunk_max_abs=checkpoint["ema_delta"]["trunk_max_abs"],
    )
    return valid, seconds, receipt


def power(root, key):
    """Pool readings during 221–400. Time-weighted means are under telemetry."""
    rows = []
    have_limits = None
    for rank in range(WORLD):
        record = read(root / "observations" / key / f"gpu-{rank:05d}.json")
        bounds = dict(record["bounds"])
        for reading in record["samples"]:
            if have_limits is None:
                have_limits = "limit_w" in reading
            check(("limit_w" in reading) == have_limits, "Incomplete power limits")
            if have_limits:
                check(number(reading["limit_w"]) > 0, "Invalid power limits")
            if bounds[220] <= reading["t"] < bounds[400]:
                rows.append(reading)
    watts = [r["watts"] for r in rows]
    result = dict(
        samples=len(rows),
        full_gpu=sum(r["gpu"] == 100 for r in rows),
        peak_w=max(watts),
        p95_w=quantiles(watts, n=20, method="inclusive")[-1],
    )
    if have_limits:
        ratios = [r["watts"] / r["limit_w"] for r in rows]
        result.update(
            min_limit_w=min(r["limit_w"] for r in rows),
            max_limit_w=max(r["limit_w"] for r in rows),
            mean_limit_fraction=fmean(ratios),
            p95_limit_fraction=quantiles(ratios, n=20, method="inclusive")[-1],
            near_limit=sum(v >= 0.9 for v in ratios),
            full_near_limit=sum(
                v >= 0.9 and r["gpu"] == 100 for r, v in zip(rows, ratios, strict=True)
            ),
        )
    return result


def extract(root):
    plan = read(root / "plan.json")
    key, folder, run = locate(root, plan)
    identity = sources(root, plan), runner(run, plan)
    data = load_run(run)
    summary, samples, _, timed, _ = data
    valid, seconds, checkpoint = validate(run, folder, data)
    count = sum(m["valid_tokens"] for s in timed for m in samples[s])
    rate = count / summary["timed_seconds"]

    def reconcile(row):
        measured = seconds.pop((row["rank"], row["step"]))
        check(
            math.isclose(row["seconds"], measured, abs_tol=1e-6),
            "Unmatched update clocks",
        )

    telemetry = observations.training(
        root, plan, key, summary, rate, SimpleNamespace(writerow=reconcile)
    )
    check(not seconds, "Incomplete telemetry")
    if plan.get("observation_hashes") and (root / "comparison.json").is_file():
        receipt = read(root / "comparison.json")
        check(
            receipt["plan"] == plan
            and receipt["observation_sha256"] == observations.fingerprints(root),
            "Changed telemetry",
        )
    result = dict(
        nodes=plan["nodes"],
        per_node=plan["per_node"],
        crop=384,
        depth=8,
        matched_samples=3200,
        timed_crops=len(timed) * WORLD,
        timed_valid_tokens=count,
        valid_tokens_per_second=rate,
        checkpoint=checkpoint,
        telemetry=telemetry["timed"],
        node_telemetry=telemetry["nodes"],
        power=power(root, key),
    )
    for field in (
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
        result[field] = number(summary[field])
    return result, data, identity, valid


def report(root, reference=None):
    candidate, data, identity, valid = extract(root)
    if reference is None:
        return dict(candidate=candidate)
    baseline, ref, other, ref_valid = extract(reference)
    check(
        baseline["nodes"] == 2 and data[0]["run"] != ref[0]["run"],
        "Expected an independent 2x8 reference",
    )
    check(
        identity == other and valid == ref_valid,
        "Source, runner or valid-token mismatch",
    )
    matched = compare(data, ref)
    same = matched["same_rank_placement"]
    field = "speedup" if same else "cross_node_ratio"
    check(
        all(matched["input_matches"].values())
        and all(matched["provenance_matches"].values())
        and matched["lr_matches"]
        and matched[field] is not None
        and (not same or candidate["nodes"] == baseline["nodes"]),
        "Unmatched continuations",
    )
    deltas = {s: abs(loss - ref[2][s]) for s, loss in data[2].items()}
    comparison = dict(
        same_rank_placement=int(same),
        matched_samples=3200,
        lr_updates=len(data[4]),
        max_abs_mean_loss_delta=matched["max_abs_mean_loss_delta"],
        mean_abs_mean_loss_delta=fmean(deltas.values()),
        worst_step=max(deltas, key=deltas.get),
        all_updates_ratio=baseline["all_updates_seconds"]
        / candidate["all_updates_seconds"],
        **{field: number(matched[field])},
    )
    return dict(candidate=candidate, reference=baseline, comparison=comparison)


if __name__ == "__main__":
    try:
        check(len(sys.argv) in (1, 2), "Expected at most one reference root")
        result = report(
            Path.cwd(), Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else None
        )
        print(json.dumps(result, allow_nan=False, indent=2))
    except Invalid as exc:
        raise SystemExit(str(exc)) from None
    except Exception:
        raise SystemExit("Missing or invalid placement evidence") from None
