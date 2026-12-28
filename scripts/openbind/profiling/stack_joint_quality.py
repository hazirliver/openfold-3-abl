"""Check both 768 joint tile endpoints on the archived baseline evaluator.

Report tiles minus original for two update-400 EMA checkpoints. Both arms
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
from scripts.openbind.profiling import stack_joint_pair as pair
from scripts.openbind.profiling import stack_receive_quality as shared
from scripts.openbind.summarize import require

panel = shared.panel
JOBS = (9573, 9574)
CAMPAIGN = "repeat-zFI9jDEl"
ROLES = ("original", "tiles")
QUEUE = [slot for slot in panel.QUEUE if slot[0] == 1]
TOOLS = Path("scripts/openbind/profiling")
REFERENCE = Path("profiling/repeat-T5pUsjOY/candidate/runs/compare-turbo-768-9310")
READER = "ef0d9974feea825aaf0f44d40435705aaf592bb23927fa5a7cde80554b05e514"
RECEIVER = "9ea15c3ff5e6fc6a9117bf1596c2612cbdf43fb39b4a1bb418fc05c2582d17e3"
ENTRY = "81f010c091c676706c9663aabf51ffa6d0beea80f0f17e75665019621e750ae6"
PREBUILD = "40bef25e6fd9d6ba116e4fd2ba7f9a93004f7e044f4531905469877a7b9b63b9"
# 9553 defines the two source and machine profiles, 9556 the instruction bytes.
TEXT = {
    "forward": "303f7585d66b8cac37f076e978adc3dfec61c4ef3e61a7410e72063489075ff6",
    "backward": "9ddec9c1a5e04feaef85344060de03155969e632e0be06fdae561d405d25cfaa",
}
# SHA256 of the 200 ASCII digits in hopper_flops.SCHEDULES[42].
SCHEDULE = "47ba5afe44bc9acaee8bc9d8d6a6ad6ebf161d39f67f5d9c35a5edf4ad03bb68"
CORE = shared.CORE


def sources():
    return dict(
        joint_driver=panel.digest(__file__),
        joint_reader=panel.digest(pair.__file__),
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
        and panel.digest(attempt / "tools/prebuild.sh") == PREBUILD
        and receipt.resolve() == receipt
        and ckpt.is_file()
        and ckpt.resolve().parent == ckpt.parent,
        "Wrong joint tile endpoint",
    )
    return run, dict(
        job=job,
        checkpoint=panel.graph.read(receipt)["sha256"],
        script=panel.digest(script),
        build=panel.digest(attempt / "joint-build.json"),
    )


def windows(attempt, mode, arm):
    """Independently count the 20 warmup and 180 timed updates after pair.extract."""

    def expected(updates, recycles):
        draws = 8 * updates
        passes = 8 * recycles + 2 * draws
        return dict(
            recycles=8 * recycles,
            forward=104 * passes,
            backward=104 * draws,
            stock16_forward=16 * passes,
            stock16_backward=16 * draws,
            joint_forward=104 * passes if mode == "tiles" else 0,
            joint_backward=104 * draws if mode == "tiles" else 0,
        )

    target = dict(warmup=expected(20, 33), timed=expected(180, 254))
    counts = {k: dict.fromkeys(v, 0) for k, v in target.items()}
    for rank in range(8):
        rows = panel.graph.read(attempt / f"rank-{rank}/joint-counts.json")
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
        "Unexpected joint tile coverage or background delivery",
    )
    return counts


def manifest(out, first, campaign):
    # The shared panel accepts two campaigns. Use just its first round here.
    require(first == campaign == CAMPAIGN, "Expected one matched joint tile campaign")
    root = panel.campaign(out, campaign)
    plan = panel.graph.read(root / "plan.json")
    stage = root.parents[1]
    ref = stage / REFERENCE
    report = pair.extract(root, *JOBS)
    smoke = compare_runs.attempt(stage / pair.SMOKE, "candidate", "candidate-smoke")
    checks = report["comparison"]
    require(
        plan["phase_probe_reference"] == str(REFERENCE)
        and plan["turbo_runtime"] == 8399
        and plan["manifests"]["baseline/core"] == CORE
        and plan["joint_rank_sha256"] == ENTRY
        and plan["tpf_joint_text"] == TEXT
        and plan["joint_smoke_job"] == report["smoke_job"] == 9571
        and (report["crop"], report["depth"], report["world_size"]) == (768, 8, 8)
        and (report["updates"], report["timed_updates"]) == (200, 180)
        and report["reference_job"] == 9310
        and checks["matched_samples"] == checks["matched_rank_heights"] == 1600
        and checks["matched_replay_ranks"] == 8
        and checks["compiled_calls_per_run"] == 51200
        and checks["graphs_per_rank"] == 1
        and checks["lr_updates"] == 200,
        "Wrong joint tile comparison",
    )
    endpoints, coverage = {}, {}
    for slot, (side, job) in enumerate(zip(panel.ARMS, JOBS, strict=True)):
        mode = ROLES[slot]
        arm = report[mode]
        require(arm["job"] == job, "Wrong joint tile role")
        attempt = compare_runs.attempt(root, "candidate", pair.KEYS[slot])
        coverage[mode] = windows(attempt, mode, arm)
        run, endpoints[side] = endpoint(root, 1, side, job)
        with (run / "checkpoints/last.ckpt").open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest()
                == endpoints[side]["checkpoint"],
                "Changed joint tile checkpoint",
            )
    return dict(
        first=first,
        campaign=campaign,
        analysis_job=JOBS[-1],
        plans=[panel.digest(root / "plan.json")],
        anchors=[
            panel.digest(stage / pair.SMOKE / "plan.json"),
            panel.digest(smoke / "joint-build.json"),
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
            "Changed joint tile runner",
        )
        root = panel.campaign(out, record["campaign"])
    src = root / "baseline/src"
    require(
        root.name == CAMPAIGN
        and Path(panel.quality.__file__).resolve() == src / TOOLS / "quality.py"
        and panel.digest(panel.quality.__file__) == panel.EVALUATOR
        and panel.digest(src / "docs/research/baseline.py") == panel.CONFIG
        and panel.digest(src.parent / "preflight/core") == CORE
        and Path(pair.__file__).resolve() == src / TOOLS / "stack_joint_pair.py"
        and panel.digest(pair.__file__) == READER
        and Path(shared.receiver_pair.__file__).resolve()
        == src / TOOLS / "receiver_pair.py"
        and panel.digest(shared.receiver_pair.__file__) == RECEIVER,
        "Expected archived baseline evaluator and joint tile reader",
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
        sys.exit("Joint tile panel verification failed")
