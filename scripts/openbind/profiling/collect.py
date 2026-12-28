"""Fetch a finished suite, check its receipts and rebuild the offline report."""

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.openbind.profiling import dashboard, raw_profiles, rerun, suite
from scripts.openbind.profiling.compare_runs import require


def read(path):
    return json.loads(path.read_text())


def check_sources(root, plan):
    loop = plan.get("experiment") == "stack-loop"
    if loop:
        rerun.validate_stack_screen(plan)
    if "patch_sha256" in plan:
        require(
            hashlib.sha256((root / "candidate.patch").read_bytes()).hexdigest()
            == plan["patch_sha256"],
            "Candidate patch changed",
        )
    trees = {}
    for side in ("baseline", "candidate"):
        for key in ("core", "helpers"):
            manifest = root / side / "preflight" / key
            require(
                hashlib.sha256(manifest.read_bytes()).hexdigest()
                == plan["manifests"][f"{side}/{key}"],
                "Manifest changed",
            )
        trees[side] = {
            path: digest
            for digest, path in (
                line.split("  ", 1)
                for line in (root / side / "preflight/core").read_text().splitlines()
            )
        }
    a, b = trees.values()
    trial = plan.get("experiment")
    if "sdpa_upstream_sha256" in plan:
        rerun.validate_sdpa_upstream(plan)
        for side in ("baseline", "candidate"):
            manifest = (root / side / "preflight/helpers").read_text().splitlines()
            for name, digest in (
                ("sdpa_upstream", rerun.SDPA_UPSTREAM),
                ("bias_sdpa", rerun.SDPA_OBSERVER),
            ):
                require(
                    manifest.count(
                        f"{digest}  scripts/openbind/profiling/verify_{name}.py"
                    )
                    == 1,
                    "Changed SDPA smoke helpers",
                )
    fields = {k.replace("-", "_") + "_sha256" for k in rerun.BIAS_TRIALS}
    if trial in rerun.BIAS_TRIALS or (fields | {"bias_observer_sha256"}) & plan.keys():
        require(trial in rerun.BIAS_TRIALS, "Unexpected bias configuration")
        _, digest, observer = rerun.BIAS_ROUTES[trial]
        key = trial.replace("-", "_")
        field = f"{key}_sha256"
        source = rerun.EXPERIMENTS[trial]
        head = rerun.EXPERIMENTS["hybrid-attn"]
        helpers = dict(
            line.split("  ", 1)[::-1]
            for line in (root / "baseline/preflight/helpers").read_text().splitlines()
        )
        require(
            fields & plan.keys() == {field}
            and set(plan["changes"]) == {source}
            and a.get(source) == rerun.BIAS_BASE
            and b.get(source) == plan.get(field) == digest
            and a.get(head)
            == b.get(head)
            == plan.get("hybrid_sha256")
            == rerun.HYBRID_SHA256
            and helpers.get(f"scripts/openbind/profiling/verify_{key}.py")
            == plan.get("bias_observer_sha256")
            == observer,
            "Unexpected bias source or hybrid control",
        )
    stack = plan.get("experiment") in rerun.STACK_TRIALS
    if stack or "stack_norm_sha256" in plan:
        norm = rerun.EXPERIMENTS["pair-grad"]
        require(
            stack
            and a.get(norm)
            == b.get(norm)
            == plan.get("stack_norm_sha256")
            == rerun.STACK_NORM
            and plan.get("candidate_backend") == "turbo"
            and plan.get("turbo_runtime") == 8399
            and plan.get("crop") == 768
            and plan.get("reference") == rerun.BASE
            and not plan.get("also_cueq")
            and not plan.get("compile_triangles")
            and plan["manifests"]["baseline/helpers"]
            == plan["manifests"]["candidate/helpers"],
            "Unexpected shared stack or instrumented helper manifests",
        )
    if (
        plan.get("experiment") in rerun.CHUNK_TRIALS
        or "chunk_sha256" in plan
        or "chunk_dispatch_sha256" in plan
    ):
        helpers = dict(
            line.split("  ", 1)[::-1]
            for line in (root / "baseline/preflight/helpers").read_text().splitlines()
        )
        source = rerun.EXPERIMENTS["loss-compile"]
        hooks = rerun.STACK_HOOKS if stack else rerun.CHUNK_HOOKS
        if loop:
            require(
                a.get(source) == b.get(source) == rerun.LOOP_CHUNK_SOURCE
                and plan["changes"] == rerun.STACK_LOOP_CHANGES,
                "Unexpected compiled stack or optimizer delta",
            )
        else:
            require(
                a.get(source) == rerun.CHUNK_BASE
                and b.get(source) == rerun.CHUNK_SOURCE
                and set(plan["changes"]) == {source},
                "Wrong compiled chunk source",
            )
        require(
            plan.get("experiment") in rerun.CHUNK_TRIALS
            and helpers.get("scripts/openbind/profiling/compile_chunk.py")
            == plan.get("chunk_sha256")
            == rerun.CHUNK_SHA256
            and helpers.get("scripts/openbind/dispatch.py")
            == plan.get("chunk_dispatch_sha256")
            == (rerun.LOOP_STACK_HOOKS if loop else hooks),
            "Wrong compiled chunk source",
        )
    if (
        (stack or plan.get("experiment") in rerun.NORM_EXPERIMENTS)
        or "norm_sha256" in plan
        or "direct_sha256" in plan
        or "grad_sha256" in plan
    ):
        head = rerun.EXPERIMENTS["hybrid-attn"]
        helpers = dict(
            line.split("  ", 1)[::-1]
            for line in (root / "baseline/preflight/helpers").read_text().splitlines()
        )
        direct = stack or plan.get("experiment") in rerun.BF16_CALLS
        grad = stack or plan.get("experiment") == "pair-grad"
        require(
            (stack or plan.get("experiment") in rerun.NORM_EXPERIMENTS)
            and (
                helpers.get("scripts/openbind/profiling/pair_norm_bf16.py")
                == plan.get("direct_sha256")
                == (rerun.DIRECT_SHA256 if direct else None)
            )
            and (
                helpers.get("scripts/openbind/profiling/pair_norm_grad.py")
                == plan.get("grad_sha256")
                == (rerun.GRAD_SHA256 if grad else None)
            )
            and not plan.get("shared_readinto")
            and plan.get("shared_prefetch") == 8
            and a.get(head)
            == b.get(head)
            == plan.get("hybrid_sha256")
            == rerun.HYBRID_SHA256
            and helpers.get("scripts/openbind/profiling/pair_norm.py")
            == plan.get("norm_sha256")
            == rerun.NORM_SHA256
            and (
                loop or set(plan["changes"]) == {rerun.EXPERIMENTS[plan["experiment"]]}
            ),
            "Mismatched hybrid control or normalization kernel",
        )
    if plan.get("shared_readinto") or "reader_sha256" in plan:
        archive = rerun.EXPERIMENTS["msa-readinto"]
        require(
            plan.get("shared_readinto") is True
            and rerun.reader_depth(plan.get("experiment"), plan.get("shared_prefetch"))
            and plan.get("turbo_runtime") == 8399
            and a.get(archive)
            == b.get(archive)
            == plan.get("reader_sha256")
            == rerun.READER_SHA256,
            "Shared archive reader sources differ",
        )
    if plan.get("shared_prefetch"):
        loader = "openfold3/core/data/framework/data_module.py"
        require(
            rerun.shared_loaders(plan, a[loader], b[loader]),
            "Shared prefetch sources differ",
        )
    changes = {
        p: [a.get(p), b.get(p)] for p in a.keys() | b.keys() if a.get(p) != b.get(p)
    }
    require(changes == plan["changes"], "Source delta differs from plan")
    require(
        plan["manifests"]["baseline/helpers"] == plan["manifests"]["candidate/helpers"],
        "Different helpers",
    )


def verify(root):
    plan = read(root / "plan.json")
    report = read(root / "comparison.json")
    require(
        plan == report["plan"] and plan["case"] == "suite" and report["quality"],
        "Incomplete suite or mismatched plan",
    )
    check_sources(root, plan)
    jobs = [row.split() for row in (root / "submission/ids").read_text().splitlines()]
    profiles = root / "submission/profiles"
    if plan.get("experiment") == "stack-loop":
        require(not profiles.exists(), "Unexpected optimizer replay jobs")
    ledger = jobs + (
        [row.split() for row in profiles.read_text().splitlines()]
        if profiles.exists()
        else []
    )
    require(
        all(len(row) == 3 and re.fullmatch(r"[1-9][0-9]*", row[2]) for row in ledger)
        and len({row[2] for row in ledger}) == len(ledger),
        "Invalid or repeated job ID",
    )
    require(
        [row[:2] for row in jobs]
        == [j[:2] for j in plan["jobs"]]
        + [["analysis", "timing"], ["analysis", "quality"]],
        "Incomplete job chain",
    )
    data = report["timings"]
    world = plan.get("nodes", 1) * plan.get("per_node", 8)
    require(
        set(data) == set(plan.get("arms", suite.ARMS))
        and all(len(v) == plan["pairs"] for v in data.values()),
        "Missing arms or rounds",
    )
    suite.check_loss_deltas(data)
    if plan.get("experiment") == "ckpt-suffix":
        require(
            plan["crop"] == 384
            and plan["candidate_backend"] == "cueq"
            and all(
                row.get("retained_blocks") == (16 if arm == "candidate" else 0)
                for arm, rounds in data.items()
                for row in rounds
            ),
            "Missing all-rank checkpoint check",
        )
    if suite.expected_prefetch(plan, "candidate"):
        for arm, rounds in data.items():
            depth = suite.expected_prefetch(plan, arm)
            require(
                all(row.get("prefetch") == depth for row in rounds),
                "Missing all-rank prefetch check",
            )
    audits = {
        m["run"]: (m, receipt["epochs"][1]["input_hashes"])
        for path in root.glob("*/*-off.*/audit.json")
        for receipt in [read(path)]
        for m in receipt["matches"]
    }
    records = {}
    heights = {}
    anchor = None
    for side, key, job in jobs[:-2]:
        arm, index = key.split("-")
        backend = plan["candidate_backend"] if arm == "candidate" else arm
        directory = root / side / "runs" / f"compare-{backend}-{plan['crop']}-{job}"
        summary = read(directory / "summary.json")
        records[key] = summary
        verified = read(directory / "verified.json")
        row = data[arm][int(index) - 1]
        audit, inputs = audits.get(directory.name, ({}, {}))
        require(
            all(
                inputs.get(field) == summary["input_hashes"][field]
                for field in (
                    "tokens",
                    "crop_sha256",
                    "preferred_chain_or_interface",
                    "pdb_id",
                )
            ),
            "CPU audit and GPU inputs disagree",
        )
        require(
            audit.get("matched_samples") == world * 200 and audit["epoch"] == 1,
            "Missing sample audit",
        )
        require(
            summary["run"] == directory.name
            and summary["complete"]
            and summary["finite"]
            and summary["world_size"] == summary["distinct_devices"] == world
            and summary["timed_updates"] == 180
            and summary["updates"] == 200
            and summary["start_step"] == 200
            and summary["end_step"] == 400
            and summary["crops"] == world * 200,
            "Invalid run summary",
        )
        require(
            verified["global_step"] == 400 and verified["sha256"] == row["checkpoint"],
            "Wrong checkpoint",
        )
        dispatch = read(directory / "dispatch.json")
        require(
            summary["provenance"]["dispatch_observed"] and row["dispatch"] == dispatch,
            "Unverified dispatch",
        )
        if plan.get("experiment") == "stack-loop":
            require(
                all(type(v) is int for v in dispatch.values())
                and summary.get("turbo_backend")
                == (None if arm == "native" else "turbo")
                and summary["precision"] == "bf16-mixed"
                and summary["matmul_precision"] == "high"
                and summary["diffusion_samples"] == 32
                and "H100" in summary["device"]
                and not any(summary["requested_backends"].values()),
                "Wrong stack-loop backend or dispatch evidence",
            )
        suite.check_hybrid(plan, arm, row["dispatch"])
        heights[arm] = suite.check_chunks(plan, arm, row["dispatch"], directory)
        suite.check_graph_loop(plan, arm, row["dispatch"])
        if arm == "candidate":
            for call in plan.get("expected_calls", []):
                require(row["dispatch"].get(call, 0) > 0, "Candidate call missing")
        stats = suite.compiler_stats(
            directory, world, arm == "candidate" and plan.get("compile_triangles")
        )
        require(row.get("compiler") == stats, "Compiler receipts disagree")
        matched = (
            summary["provenance"],
            summary["input_hashes"],
            summary["precision"],
            summary["torch_version"],
        )
        if anchor is None:
            anchor = matched
        require(anchor == matched, "Placement, input or runtime mismatch")
        native = data["native"][int(index) - 1]
        require(
            row["seconds"] == summary["seconds_per_update"]
            and math.isclose(row["speed"], native["seconds"] / row["seconds"]),
            "Wrong timing or speed",
        )
        require(
            len(row["loss"]) == 200
            and math.isclose(statistics.fmean(row["loss"]), summary["mean_loss"])
            and row["grad_norm"] == summary["mean_preclip_grad_norm"]
            and row["peak"] == summary["peak_allocated_bytes"] / 2**30,
            "Loss, gradients or memory disagree with run",
        )
        if "warmup" in row:
            for field, source in (
                ("warmup", "warmup_seconds"),
                ("total", "all_updates_seconds"),
                ("first", "first_update_seconds"),
            ):
                require(row[field] == summary[source], "Incorrect cold timing")
        if arm == "native" and index == "1":
            (root / "native-summary.json").write_bytes(
                (directory / "summary.json").read_bytes()
            )
    if plan.get("experiment") == "stack-loop":
        coverage = suite.stack_chunk_coverage(heights)
        require(
            "chunk_coverage" not in data["native"][0]
            and all(
                data[arm][0].get("chunk_coverage") == coverage
                and all(
                    type(data[arm][0]["chunk_coverage"][k]) is type(v)
                    for k, v in coverage.items()
                )
                for arm in ("turbo", "candidate")
            ),
            "Compiled stack-loop coverage differs from timing",
        )
    from scripts.openbind.profiling import training

    training.load(root, report)
    if (root / "steps.csv").exists():
        dashboard.check_curves(root, report)
    scores = suite.quality(root, plan, data)
    require(scores == report["quality"], "Recomputed quality differs")
    if plan.get("observe"):
        from scripts.openbind.profiling import observations

        if plan.get("observation_hashes") or "observation_sha256" in report:
            require(
                observations.fingerprints(root) == report.get("observation_sha256"),
                "Changed observation files",
            )
        require(
            observations.inspect(root, plan, data, records) == report["observations"],
            "Infrastructure measurements disagree",
        )
    dashboard.check_curves(root, report)
    suite.report(root, plan, data, scores)
    if plan.get("observe"):
        from scripts.openbind.profiling.verify_observations import verify as cross_check

        print(json.dumps(cross_check(root), sort_keys=True))
    print(
        f"Verified {len(jobs) - 2} continuations and "
        f"{len(data) * len(plan['seeds'])} checkpoint/seed scores"
    )


def fetch(experiment, output, host, stage):
    require(
        host
        and not host.startswith("-")
        and stage
        and re.fullmatch(r"/[A-Za-z0-9_./-]+", stage),
        "Set OF3_HOST and OF3_STAGE",
    )
    require(
        re.fullmatch(r"repeat-[A-Za-z0-9]{8}", experiment),
        "Use the short repeat-XXXXXXXX directory name",
    )
    require(not output.exists(), "Choose an unused output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    script = f"""set -eu
cd {shlex.quote(stage)}/profiling/{experiment}
test -s comparison.json
shopt -s nullglob
files=(plan.json comparison.json submission/ids
       {{baseline,candidate}}/preflight/{{core,helpers}} */*-off.*/audit.json
       */runs/compare-*/{{summary,verified,dispatch,compiler-*,chunk-*}}.json
       quality/*/*/scores.json)
if [[ -d observations ]]; then
    files+=(observations/*/gpu-*.json observations/*-profile.json)
fi
if [[ -f training.csv ]]; then files+=(training.csv); fi
if [[ -d views ]]; then files+=(views/*-profile-*.json); fi
if [[ -f submission/profiles ]]; then files+=(submission/profiles); fi
if [[ -f candidate.patch ]]; then files+=(candidate.patch); fi
tar -cf - "${{files[@]}}"
"""
    with (
        tempfile.TemporaryDirectory(dir=output.parent, prefix=".fetch-") as tmp,
        tempfile.TemporaryFile() as stream,
    ):
        subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                host,
                shlex.join(["bash", "-c", script]),
            ],
            stdout=stream,
            check=True,
        )
        stream.seek(0)
        root = Path(tmp) / "report"
        with tarfile.open(fileobj=stream, mode="r:") as archive:
            require(
                all(m.isfile() for m in archive),
                "Only regular report files are allowed",
            )
            archive.extractall(root, filter="data")
        verify(root)
        (root / "cluster-id").write_text(experiment + "\n")
        root.rename(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument(
        "--fetch",
        metavar="repeat-XXXXXXXX",
        help="Download into a new directory using OF3_HOST and OF3_STAGE",
    )
    p.add_argument(
        "--raw",
        action="store_true",
        help="Also retrieve private Nsight files and SQLite exports",
    )
    p.add_argument(
        "--dashboard-root",
        type=Path,
        help="History directory (default: parent of report)",
    )
    args = p.parse_args()
    history = args.dashboard_root or args.directory.parent
    if not args.directory.resolve().is_relative_to(history.resolve()):
        p.error("The report must be inside --dashboard-root")
    if args.fetch:
        fetch(args.fetch, args.directory, os.getenv("OF3_HOST"), os.getenv("OF3_STAGE"))
    else:
        verify(args.directory)
    print(args.directory / "comparison.html")
    try:
        if args.raw:
            raw_profiles.download(
                args.directory, os.getenv("OF3_HOST"), os.getenv("OF3_STAGE")
            )
    finally:
        print(dashboard.build(history))


if __name__ == "__main__":
    main()
