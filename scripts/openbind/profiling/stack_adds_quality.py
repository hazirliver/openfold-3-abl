"""Check both 768 ordered addition endpoints on the archived baseline evaluator.

Report fused minus original for two update-400 EMA checkpoints. Both arms
used background delivery. The five seeds repeat evaluation only.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs
from scripts.openbind.profiling import stack_adds_pair as pair
from scripts.openbind.profiling import stack_receive_quality as shared
from scripts.openbind.summarize import require

panel = shared.panel
JOBS = (9518, 9519)
CAMPAIGN = "repeat-YYSOKNYM"
ROLES = ("original", "fused")
QUEUE = [slot for slot in panel.QUEUE if slot[0] == 1]
TOOLS = Path("scripts/openbind/profiling")
REFERENCE = Path("profiling/repeat-T5pUsjOY/candidate/runs/compare-turbo-768-9310")
READER = "889f763660dfd99939b861ca4dea86f0cfe53c9ab81be51924c4d29f89240b23"
ENTRY = "1ac436d3403d173eb72339ec577b314e0e21ca87dd9214a1ff712665ade2d614"
CORE = shared.CORE


def sources():
    return dict(
        adds_driver=panel.digest(__file__),
        adds_reader=panel.digest(pair.__file__),
        driver=panel.digest(shared.__file__),
        comparison=panel.digest(shared.receiver_pair.__file__),
        runner=panel.digest(panel.__file__),
        reader=panel.digest(panel.zip_results.__file__),
    )


def endpoint(root, index, side, job):
    slot = tuple(panel.ARMS).index(side)
    attempt = compare_runs.attempt(root, "candidate", pair.KEYS[slot])
    run = root / "candidate" / f"runs/compare-turbo-768-{job}"
    ckpt = run / "checkpoints/last.ckpt"
    receipt = run / "verified.json"
    script = attempt / "job"
    require(
        index == 1
        and job == JOBS[slot]
        and (attempt / "id").read_text().strip() == str(job)
        and (attempt / "verified").is_file()
        and attempt.resolve() == attempt
        and compare_runs.run_path(attempt) == run == run.resolve()
        and script.resolve() == script
        and script.read_text().count(f"exec python {TOOLS}/{pair.ENTRY}") == 1
        and panel.digest(attempt / "tools" / pair.ENTRY) == ENTRY
        and receipt.resolve() == receipt
        and ckpt.is_file()
        and ckpt.resolve().parent == ckpt.parent,
        "Wrong addition endpoint",
    )
    return run, dict(
        job=job,
        checkpoint=panel.graph.read(receipt)["sha256"],
        script=panel.digest(script),
    )


def manifest(out, first, campaign):
    # The shared panel accepts two campaigns. Use just its first round here.
    require(first == campaign == CAMPAIGN, "Expected one matched addition campaign")
    root = panel.campaign(out, campaign)
    plan = panel.graph.read(root / "plan.json")
    stage = root.parents[1]
    ref = stage / REFERENCE
    report = pair.extract(root, *JOBS)
    checks = report["comparison"]
    require(
        plan["phase_probe_reference"] == str(REFERENCE)
        and plan["turbo_runtime"] == 8399
        and plan["manifests"]["baseline/core"] == CORE
        and plan["adds_rank_sha256"] == ENTRY
        and plan["adds_smoke_job"] == report["smoke_job"] == 9513
        and (report["crop"], report["depth"], report["world_size"]) == (768, 8, 8)
        and report["reference_job"] == 9310
        and checks["matched_samples"] == checks["matched_rank_heights"] == 1600
        and checks["matched_replay_ranks"] == 8
        and checks["compiled_calls_per_run"] == 51200
        and checks["graphs_per_rank"] == 1
        and checks["lr_updates"] == 200,
        "Wrong addition comparison",
    )
    endpoints = {}
    for slot, (side, job) in enumerate(zip(panel.ARMS, JOBS, strict=True)):
        mode = ROLES[slot]
        arm = report[mode]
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
        coverage[mode] = 76800
        require(
            arm["job"] == job
            and arm["coverage"] == coverage
            and arm["receiver"]["warmup"]["deliveries"] == 160
            and arm["receiver"]["timed"]["deliveries"] == 1440,
            "Unexpected addition coverage or background delivery",
        )
        run, endpoints[side] = endpoint(root, 1, side, job)
        with (run / "checkpoints/last.ckpt").open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest()
                == endpoints[side]["checkpoint"],
                "Changed addition checkpoint",
            )
    return dict(
        first=first,
        campaign=campaign,
        analysis_job=JOBS[-1],
        plans=[panel.digest(root / "plan.json")],
        anchors=[
            panel.digest(stage / pair.SMOKE / "plan.json"),
            panel.digest(ref.parents[2] / "plan.json"),
            panel.digest(ref / "verified.json"),
            panel.digest(stage / "runs/parent-cueq-384-8051/verified.json"),
            panel.digest(stage / "env/runtime-8399.sha256"),
        ],
        pairs=[endpoints],
        training=[report],
        **sources(),
    )


def summarize(out, index, endpoints):
    result = panel.summarize(out / "round-1", index, endpoints)
    for old, role in zip(("bounded", "decoder"), ROLES, strict=True):
        result[role + "_job"] = result.pop(old + "_job")
        for row in (result["selection"], result["rmsd"], *result["per_seed"]):
            row[role] = row.pop(old)
    return result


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
    if args.action == "prepare":
        root = panel.campaign(out, args.root.name)
        require(root == args.root, "Expected a sibling campaign")
    else:
        record = panel.graph.read(out / "manifest.json")
        require(
            record["first"] == record["campaign"]
            and all(record[k] == v for k, v in sources().items()),
            "Changed addition runner",
        )
        root = panel.campaign(out, record["campaign"])
    src = root / "baseline/src"
    require(
        root.name == CAMPAIGN
        and Path(panel.quality.__file__).resolve() == src / TOOLS / "quality.py"
        and panel.digest(panel.quality.__file__) == panel.EVALUATOR
        and panel.digest(src / "docs/research/baseline.py") == panel.CONFIG
        and panel.digest(src.parent / "preflight/core") == CORE
        and Path(pair.__file__).resolve() == src / TOOLS / "stack_adds_pair.py"
        and panel.digest(pair.__file__) == READER,
        "Expected archived baseline evaluator and additions reader",
    )
    if args.action == "prepare":
        record = manifest(out, root.name, root.name)
        (out / "round-1").mkdir()
        with (out / "manifest.json").open("x") as stream:
            json.dump(record, stream, sort_keys=True, allow_nan=False)
        for slot in QUEUE:
            print(*slot)
        return
    # Reuse the single-job and per-score checks unchanged for one matched pair.
    with patch.multiple(
        shared,
        JOBS=(JOBS,),
        LAST=JOBS[-1],
        QUEUE=QUEUE,
        manifest=manifest,
        endpoint=endpoint,
        summarize=summarize,
    ):
        if args.action == "score":
            shared.score(out, args.round, args.side, args.seed)
        else:
            result = shared.export(out)
            result.update(checkpoints=2, background_delivery=True)
            print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("Addition panel verification failed")
