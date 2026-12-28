"""Score the two seed-43 ordered addition checkpoints on one baseline evaluator.

From the private evaluation directory, use the training campaign's baseline/src
on PYTHONPATH. Report fused minus original. Seeds 0..4 repeat evaluation only.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs
from scripts.openbind.profiling import zip_quality as panel
from scripts.openbind.summarize import require

# From the approved timing root, sha256sum the six files in this order, then
# sha256sum that output. This pins the staged reader, rank and receiver together.
SNAPSHOT = "10246405aea0c54e2f367cd2d1da691c5d5a94c15d13841f25e6b05f85b25eb5"
FILES = (
    "baseline/preflight/core",
    "baseline/preflight/helpers",
    "candidate/preflight/core",
    "candidate/preflight/helpers",
    "run_pair.sh",
    "candidate.patch",
)
CORE = "4d0522c20049facab515c8c5e4cb4f0be8bf25e0518e4e03cff6a964bd9be98a"
LOOP = "43964b46b3040562d82a27e51bc206eaabfb16dbccedbc784f8365bdff389f71"
PATCH = "fc5e0f55d989213be3952d316861bf0ea629ee31aea866fd20d460e8436182bb"
TOOLS = Path("scripts/openbind/profiling")
ROLES = ("original", "fused")
KEYS = tuple("candidate-adds-" + role for role in ROLES)
QUEUE = [slot for slot in panel.QUEUE if slot[0] == 1]


def snapshot(root):
    require(
        all((root / f).resolve() == root / f for f in FILES), "Linked training source"
    )
    rows = "".join(f"{panel.digest(root / f)}  {f}\n" for f in FILES)
    return hashlib.sha256(rows.encode()).hexdigest()


def request(out):
    path = out / "config"
    match = re.fullmatch(
        r"(repeat-[a-zA-Z0-9]{8}) ([1-9][0-9]{0,8}) ([1-9][0-9]{0,8})\n",
        path.read_text(),
    )
    require(not path.is_symlink() and match, "Invalid seed-43 panel request")
    name, first, last = match.groups()
    jobs = int(first), int(last)
    require(9635 < jobs[0] < jobs[1], "Wrong job order")
    return panel.campaign(out, name), jobs


def check_workload(plan, report, jobs):
    parent = plan["parent_job"]
    require(type(parent) is int and 9635 < parent < jobs[0], "Wrong parent job")
    identity = dict(
        train_seed=43,
        parent_job=parent,
        audit384_job=9634,
        audit_job=9635,
        receiver_loop=True,
        crop=768,
    )
    expected_plan = dict(
        **identity,
        case="stack-adds-pair",
        nodes=1,
        per_node=8,
        turbo_runtime=8399,
        shared_prefetch=8,
        adds_smoke_job=9513,
        jobs=[["candidate", key, "off"] for key in KEYS],
    )
    expected_result = dict(
        **identity,
        world_size=8,
        reference_job=jobs[0],
        dispatch_reference=9310,
        smoke_job=9513,
        depth=8,
        updates=200,
        timed_updates=180,
    )
    checks = dict(
        matched_samples=1600,
        matched_rank_heights=1600,
        matched_replay_ranks=8,
        compiled_calls_per_run=51200,
        graphs_per_rank=1,
        lr_updates=200,
    )
    for data, expected in (
        (plan, expected_plan),
        (report, expected_result),
        (report["comparison"], checks),
    ):
        require(
            panel.zip_results.matches({k: data[k] for k in expected}, expected),
            "Wrong seed-43 workload",
        )
    for role, job in zip(ROLES, jobs, strict=True):
        arm = report[role]
        coverage = dict(
            ranks=8,
            updates=200,
            rank_updates=1600,
            forward=38400,
            recompute=38400,
            original=0,
            fused=0,
            strided=0,
            contiguous=0,
        )
        coverage[role] = 76800
        require(
            panel.zip_results.matches(arm["coverage"], coverage)
            and panel.zip_results.matches(arm["job"], job)
            and panel.zip_results.matches(arm["first_clip_calls"], 1)
            and panel.zip_results.matches(arm["receiver"]["warmup"]["deliveries"], 160)
            and panel.zip_results.matches(arm["receiver"]["timed"]["deliveries"], 1440),
            "Wrong optimizer, additions or delivery coverage",
        )


def endpoint(root, index, side, job):
    from scripts.openbind.profiling import stack_seed_pair as pair

    key = KEYS[tuple(panel.ARMS).index(side)]
    attempt = compare_runs.attempt(root, "candidate", key)
    run = root / "candidate/runs" / f"compare-turbo-768-{job}"
    ckpt = run / "checkpoints/last.ckpt"
    receipt = run / "verified.json"
    entry = attempt / "tools" / pair.ENTRY
    script = attempt / "job"
    require(
        index == 1
        and (attempt / "id").read_text().strip() == str(job)
        and (attempt / "verified").is_file()
        and not (attempt / "verified").is_symlink()
        and attempt.resolve() == attempt
        and compare_runs.run_path(attempt) == run == run.resolve()
        and script.resolve() == script
        and script.read_text().count(f"exec python {TOOLS}/{pair.ENTRY}") == 1
        and entry.resolve() == entry
        and panel.digest(entry)
        == panel.graph.read(root / "plan.json")["adds_rank_sha256"]
        and receipt.resolve() == receipt
        and ckpt.is_file()
        and ckpt.resolve().parent == ckpt.parent,
        "Wrong seed-43 endpoint",
    )
    return run, dict(
        job=job,
        checkpoint=panel.graph.read(receipt)["sha256"],
        script=panel.digest(script),
    )


def sources(out, root):
    from scripts.openbind.profiling import stack_seed_pair as pair

    src = root / "baseline/src"
    require(
        tuple(pair.KEYS) == KEYS
        and Path(pair.__file__).resolve() == src / TOOLS / "stack_seed_pair.py"
        and Path(panel.quality.__file__).resolve() == src / TOOLS / "quality.py"
        and panel.digest(panel.quality.__file__) == panel.EVALUATOR
        and panel.digest(src / "docs/research/baseline.py") == panel.CONFIG
        and snapshot(root) == SNAPSHOT,
        "Expected pinned seed-43 sources and baseline evaluator",
    )
    return dict(
        driver=panel.digest(__file__),
        comparison=panel.digest(pair.__file__),
        runner=panel.digest(panel.__file__),
        reader=panel.digest(panel.zip_results.__file__),
        request=panel.digest(out / "config"),
        snapshot=SNAPSHOT,
        plan=panel.digest(root / "plan.json"),
    )


def manifest(out, name, depth):
    from scripts.openbind.profiling import stack_seed_pair as pair

    root, jobs = request(out)
    require(name == root.name and depth == 8, "Wrong campaign")
    pins = sources(out, root)
    plan = panel.graph.read(root / "plan.json")
    pair.validate_plan(plan)
    panel.graph.sources(root, plan)
    ledger = root / "submission/ids"
    require(
        not ledger.is_symlink()
        and ledger.read_text().splitlines()
        == [f"candidate {k} {j}" for k, j in zip(KEYS, jobs, strict=True)]
        and plan["manifests"]["baseline/core"] == CORE
        and plan["manifests"]["candidate/core"] == LOOP
        and plan["patch_sha256"] == panel.digest(root / "candidate.patch") == PATCH,
        "Changed optimizer comparison",
    )
    for side in panel.ARMS:
        tools = root / side / "src" / TOOLS
        require(
            panel.digest(tools / "stack_seed_pair.py") == pins["comparison"]
            and panel.digest(tools / pair.ENTRY) == plan["adds_rank_sha256"]
            and panel.digest(tools / "queue_thread.py") == plan["receiver_sha256"],
            "Changed seed-43 helper",
        )
    report = pair.extract(root, *jobs)
    check_workload(plan, report, jobs)
    endpoints = {}
    receipts = []
    for side, job in zip(panel.ARMS, jobs, strict=True):
        run, endpoints[side] = endpoint(root, 1, side, job)
        receipts.extend(
            panel.digest(run / name)
            for name in ("dispatch.json", "verified.json", "summary.json")
        )
        with (run / "checkpoints/last.ckpt").open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest()
                == endpoints[side]["checkpoint"],
                "Changed seed-43 checkpoint",
            )
    stage = root.parents[1]
    parent = stage / "runs" / f"parent-cueq-384-{plan['parent_job']}"
    dispatch = stage / "profiling/repeat-T5pUsjOY/candidate/runs/compare-turbo-768-9310"
    return dict(
        campaign=name,
        depth=depth,
        cpu_job=9635,
        analysis_job=jobs[-1],
        anchors=[
            *receipts,
            panel.digest(ledger),
            panel.digest(dispatch / "dispatch.json"),
            panel.digest(stage / "profiling/repeat-rXuW5CWZ/plan.json"),
            panel.digest(parent / "verified.json"),
            panel.digest(stage / "env/runtime-8399.sha256"),
            *(
                panel.digest(stage / f"audit-{job}/rank-{rank:05d}.jsonl")
                for job in (9634, 9635)
                for rank in range(8)
            ),
        ],
        training=report,
        pairs=[endpoints],
        **pins,
    )


def export(out):
    require(not (out / "manifest.json").is_symlink(), "Linked panel manifest")
    raw = panel.export(out)
    report = panel.graph.read(out / "manifest.json")["training"]
    (result,) = raw["pairs"]
    for old, role in zip(("bounded", "decoder"), ROLES, strict=True):
        result[role + "_job"] = result.pop(old + "_job")
        for row in (result["selection"], result["rmsd"], *result["per_seed"]):
            row[role] = row.pop(old)
    return dict(
        crop=768,
        depth=8,
        world_size=8,
        train_seed=43,
        parent_job=report["parent_job"],
        audit384_job=9634,
        audit_job=9635,
        reference_job=result["original_job"],
        dispatch_reference=9310,
        smoke_job=9513,
        receiver_loop=True,
        background_delivery=True,
        quality_job=raw["quality_job"],
        checkpoint_step=400,
        checkpoints=2,
        evaluations=len(QUEUE),
        targets=len(panel.quality.PANEL),
        rollouts=5,
        seeds=panel.SEEDS,
        pairs=[result],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare").add_argument("root", type=Path)
    one = commands.add_parser("score")
    one.add_argument("round", type=int, choices=(1,))
    one.add_argument("side", choices=tuple(panel.ARMS))
    one.add_argument("seed", type=int, choices=panel.SEEDS)
    commands.add_parser("export")
    args = parser.parse_args()
    os.umask(0o077)
    out = Path.cwd()
    root, jobs = request(out)
    with patch.multiple(
        panel, ROUNDS=(1,), QUEUE=QUEUE, manifest=manifest, endpoint=endpoint
    ):
        if args.action == "prepare":
            require(args.root == root, "Unexpected campaign")
            for slot in panel.prepare(out, root, 8):
                print(*slot)
        elif args.action == "score":
            record = panel.graph.read(out / "manifest.json")
            require(
                record["campaign"] == root.name
                and record["analysis_job"] == jobs[-1]
                and tuple(record["pairs"][0][s]["job"] for s in panel.ARMS) == jobs
                and all(record[k] == v for k, v in sources(out, root).items())
                and Path(os.environ["STAGE"]) == out.parents[1],
                "Changed panel request",
            )
            panel.score(out, args.round, args.side, args.seed)
        else:
            print(json.dumps(export(out), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("Seed-43 quality verification failed")
