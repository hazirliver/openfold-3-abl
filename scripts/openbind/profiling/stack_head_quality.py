"""Check both 768 head projection endpoints on the archived baseline evaluator.

Report direct minus original for two update-400 EMA checkpoints. Both arms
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
from scripts.openbind.profiling import stack_head_pair as pair
from scripts.openbind.profiling import stack_receive_quality as shared
from scripts.openbind.summarize import require

panel = shared.panel
JOBS = (9543, 9544)
CAMPAIGN = "repeat-SW3UlWB1"
ROLES = ("original", "direct")
QUEUE = [slot for slot in panel.QUEUE if slot[0] == 1]
TOOLS = Path("scripts/openbind/profiling")
REFERENCE = Path("profiling/repeat-T5pUsjOY/candidate/runs/compare-turbo-768-9310")
READER = "dd2e1780549a1c948458f716a07608351398ac94bac219917d6a9fe078abbaac"
RECEIVER = "e40f4515e6a4070c57dc11165a8abea3d330bbff7fd983cfef0ffff3618e96e6"
ENTRY = "1deadc2e65460f785545891b80e2bd93d78875fb5475a2f902706b6889854c99"
# SHA256 of the 200 ASCII digits in hopper_flops.SCHEDULES[42].
SCHEDULE = "47ba5afe44bc9acaee8bc9d8d6a6ad6ebf161d39f67f5d9c35a5edf4ad03bb68"
CORE = shared.CORE


def sources():
    return dict(
        head_driver=panel.digest(__file__),
        head_reader=panel.digest(pair.__file__),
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
        "Wrong projection endpoint",
    )
    return run, dict(
        job=job,
        checkpoint=panel.graph.read(receipt)["sha256"],
        script=panel.digest(script),
    )


def windows(attempt, mode, arm):
    """Independently count the 20 warmup and 180 timed updates after pair.extract."""

    def expected(updates, recycles):
        draws = 8 * updates
        passes = 8 * recycles + 2 * draws
        original = 104 * passes if mode == "original" else 0
        direct = 104 * passes if mode == "direct" else 0
        return dict(
            recycles=8 * recycles,
            no_grad=8 * recycles * 104,
            forward=104 * draws,
            recompute=104 * draws,
            msa=8 * passes,
            trunk=96 * passes,
            original=original,
            direct=direct,
            confidence_fp32=16 * draws,
            swapped=3 * original,
            head_major=3 * direct,
            dense_upstream=312 * draws,
        )

    target = dict(warmup=expected(20, 33), timed=expected(180, 254))
    counts = {k: dict.fromkeys(v, 0) for k, v in target.items()}
    for rank in range(8):
        rows = panel.graph.read(attempt / f"rank-{rank}/head-counts.json")
        schedule = "".join(str(row["proof"]["recycles"]) for row in rows)
        require(
            hashlib.sha256(schedule.encode()).hexdigest() == SCHEDULE,
            "Changed seed-42 schedule",
        )
        for row in rows:
            window = counts["warmup" if row["step"] <= 220 else "timed"]
            for key in window:
                window[key] += row["proof"][key]
    full = dict(ranks=8, updates=200, rank_updates=1600, **expected(200, 287))
    require(
        mode in ROLES
        and panel.zip_results.matches(counts, target)
        and panel.zip_results.matches(arm["coverage"], full)
        and arm["receiver"]["warmup"]["deliveries"] == 160
        and arm["receiver"]["timed"]["deliveries"] == 1440,
        "Unexpected projection coverage or background delivery",
    )
    return counts


def manifest(out, first, campaign):
    # The shared panel accepts two campaigns. Use just its first round here.
    require(first == campaign == CAMPAIGN, "Expected one matched projection campaign")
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
        and plan["head_rank_sha256"] == ENTRY
        and plan["head_smoke_job"] == report["smoke_job"] == 9530
        and (report["crop"], report["depth"], report["world_size"]) == (768, 8, 8)
        and (report["updates"], report["timed_updates"]) == (200, 180)
        and report["reference_job"] == 9310
        and checks["matched_samples"] == checks["matched_rank_heights"] == 1600
        and checks["matched_replay_ranks"] == 8
        and checks["compiled_calls_per_run"] == 51200
        and checks["graphs_per_rank"] == 1
        and checks["lr_updates"] == 200,
        "Wrong projection comparison",
    )
    endpoints, coverage = {}, {}
    for slot, (side, job) in enumerate(zip(panel.ARMS, JOBS, strict=True)):
        mode = ROLES[slot]
        arm = report[mode]
        require(arm["job"] == job, "Wrong projection role")
        attempt = compare_runs.attempt(root, "candidate", pair.KEYS[slot])
        coverage[mode] = windows(attempt, mode, arm)
        run, endpoints[side] = endpoint(root, 1, side, job)
        with (run / "checkpoints/last.ckpt").open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest()
                == endpoints[side]["checkpoint"],
                "Changed projection checkpoint",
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
        coverage=coverage,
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
            "Changed projection runner",
        )
        root = panel.campaign(out, record["campaign"])
    src = root / "baseline/src"
    require(
        root.name == CAMPAIGN
        and Path(panel.quality.__file__).resolve() == src / TOOLS / "quality.py"
        and panel.digest(panel.quality.__file__) == panel.EVALUATOR
        and panel.digest(src / "docs/research/baseline.py") == panel.CONFIG
        and panel.digest(src.parent / "preflight/core") == CORE
        and Path(pair.__file__).resolve() == src / TOOLS / "stack_head_pair.py"
        and panel.digest(pair.__file__) == READER
        and Path(shared.receiver_pair.__file__).resolve()
        == src / TOOLS / "receiver_pair.py"
        and panel.digest(shared.receiver_pair.__file__) == RECEIVER,
        "Expected archived baseline evaluator and projection reader",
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
        sys.exit("Head projection panel verification failed")
