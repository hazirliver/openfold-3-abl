"""Time the combined Hopper trial first, then the unmodified installed operators.

Rehearse locally with worker-N. After 9799 passes, use --check then --submit
on the same idle host. Collect with --validate ORIGINAL_JOB TILES_JOB. Report
in logical order even though the trial must have the lower Slurm job ID.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_dual_prefix as prefix
from scripts.openbind.profiling import tpf_dual_stage as scratch
from scripts.openbind.profiling import tpf_tri_route as multiplication
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.phase_followup import numeric

SMOKE, UPSTREAM = scratch.SMOKE, scratch.UPSTREAM
LIVE = "dc7e187d5091d4c833abf22e3a1f0e8659fe38eeb33223728c9e99e75e17c91d"
HELPERS = "a2a16c80f9b8114e4fb104a1c6e5192209436182cd7a9b5b260081dc0a577c5f"
PLAN = "43e78fb7b21954ff670793b1cabb219dc1b8116cbb289554a0bf596e55fa6570"
TIMING = "44a8fc86481207144f103b85a3e9e315dc6c49aaac4b9c5063e05e6771443064"


def prior():
    path = rerun.ROOT / "docs/research/profiling/hopper-20261225/tpf-dual-live-768.json"
    require(path.resolve(strict=True) == path and rerun.sha(path) == LIVE)
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    base = {
        k: v
        for k, v in data.items()
        if k not in ("steps", "world_size", "matched_draws", "crop", "totals")
    }
    require(prefix.collect(base, SMOKE) == data)


def _prepare(folder, node):
    require(re.fullmatch("worker-([0-9]|10)", node))
    command = [
        sys.executable,
        "-BS",
        "rerun.py",
        "--stack-joint-pair",
        "--pairs",
        "1",
        "--experiment",
        "stack-compile",
        "--candidate-backend",
        "turbo",
        "--shared-prefetch",
        "8",
        "--turbo-runtime",
        "8399",
        "--crop",
        "768",
        "--node",
        node,
    ]
    dry = subprocess.check_output(command, cwd=folder, text=True)
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    digest = hashlib.sha256((json.dumps(plan, indent=2) + "\n").encode()).hexdigest()
    require(
        plan["jobs"]
        == [["candidate", key, "off"] for key in reversed(scratch.pair.KEYS)]
        and plan["tpf_joint_sha256"] == prefix.BUNDLE
        and plan["joint_smoke_job"] == SMOKE
        and plan["joint_timing_sha256"] == TIMING
        and plan["tpf_joint_text"] == prefix.pins()
        and plan["launcher_sha256"] == prefix.prefix.bias_norm_prefix.LAUNCH
        and plan["manifests"]["candidate/helpers"]
        == plan["manifests"]["baseline/helpers"]
        == HELPERS
        and digest == PLAN
        and [x for x in dry.splitlines() if x.startswith("candidate candidate-")]
        == [
            "candidate candidate-joint-tiles 100",
            "candidate candidate-joint-original 101",
        ]
    )
    return command, dry, plan


def snapshot():
    with tempfile.TemporaryDirectory() as tmp:
        folder, prebuild = scratch.stage(Path(tmp) / "trial")
        _, _, plan = _prepare(folder, "worker-0")
        return dict(
            plan=PLAN, helpers=HELPERS, text=plan["tpf_joint_text"], prebuild=prebuild
        )


def counts(updates, recycles):
    """Aggregate the two validators' per-draw counter schedules across eight ranks."""
    n = 8 * updates
    passes = 8 * recycles + 2 * n
    a = dict(
        forward=104 * passes,
        backward=104 * n,
        stock16_forward=16 * passes,
        stock16_backward=16 * n,
        joint_forward=104 * passes,
        joint_backward=104 * n,
    )
    base = multiplication._counts(0, "joint")
    extra = multiplication._counts(1, "joint")
    m = {k: n * v + 8 * recycles * (extra[k] - v) for k, v in base.items()}
    return dict(
        recycles=8 * recycles,
        **{"attention_" + k: v for k, v in a.items()},
        **{"multiplication_" + k: v for k, v in m.items()},
    )


def validate(data, jobs):
    require(
        len(jobs) == 2
        and all(type(k) is int for k in jobs)
        and SMOKE < jobs[1] < jobs[0]
    )
    header = dict(
        reference_job=9310,
        smoke_job=SMOKE,
        depth=8,
        crop=768,
        world_size=8,
        updates=200,
        timed_updates=180,
    )
    require(
        type(data) is dict
        and data.keys() == header.keys() | {"original", "tiles", "comparison"}
        and all(type(data[k]) is int and data[k] == v for k, v in header.items())
        and numeric(data)
    )
    for arm, job in zip(("original", "tiles"), jobs, strict=True):
        row = data[arm]
        expected = dict(ranks=8, updates=200, rank_updates=1600)
        expected.update(
            counts(200, 287) if arm == "tiles" else dict(custom_build=0, custom_hooks=0)
        )
        require(
            type(row) is dict
            and type(row.get("job")) is int
            and row["job"] == job
            and row.get("coverage") == expected
            and all(type(v) is int for v in row["coverage"].values())
            and row["receiver"]["warmup"]["deliveries"] == 160
            and row["receiver"]["timed"]["deliveries"] == 1440
        )
    compare = data["comparison"]
    require(type(compare) is dict)
    for k, v in dict(
        matched_samples=1600,
        matched_rank_heights=1600,
        compiled_calls_per_run=51200,
        graphs_per_rank=1,
        matched_replay_ranks=8,
        lr_updates=200,
    ).items():
        require(type(compare.get(k)) is int and compare[k] == v)
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node", nargs="?")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--validate", nargs=2, type=int)
    args = cli.parse_args()
    if args.validate:
        if args.node:
            cli.error("Reading requires only job numbers")
        prior()
        row = json.load(sys.stdin, object_pairs_hook=unique)
        print(json.dumps(validate(row, args.validate), indent=2, allow_nan=False))
        return
    if not args.node:
        cli.error("Expected worker-N")
    with tempfile.TemporaryDirectory() as tmp:
        folder, _ = scratch.stage(Path(tmp) / "trial")
        command, dry, _ = _prepare(folder, args.node)
        if not (args.check or args.submit):
            print(dry, end="")
            return
        prior()
        subprocess.run(
            [*command, "--submit" if args.submit else "--check"], cwd=folder, check=True
        )


if __name__ == "__main__":
    main()
