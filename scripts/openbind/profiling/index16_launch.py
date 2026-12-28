"""Rehearse one bounded 2×8 correctness check. No submission by default."""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import index16_smoke as smoke
from scripts.openbind.profiling import rerun, tpf_slot60
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

RUNNER = "e68a662eea532628c841b3916f9f9dd9eef12e0b4e4e729c4b1469c3c25183a0"
HELPERS = "1f69b7f4c1fc502ee29316b0dcb095012b24fdc27174fee92c3bfe0769e7341f"
LAUNCHER = "28ea345f5f64013c6cd850020352de0be898a3034f892d2f48c40643b9099211"

PLACEMENT = """        setup += (
            'for h in ' + shlex.join(hosts) + '; do '
            'pending=$(squeue -ah -t PENDING -w "$h" -o %i); '
            'idle=$(sinfo -p main -Nh -t idle -n "$h" -o "%N %G"); '
            '[[ -z "$pending" && "$idle" == "$h "*h100*:8* ]] || '
            "{ echo 'Placement unavailable' >&2; exit 1; }; done; "
        )
"""


def stage(root):
    """Keep the 9367 scheduler, time limit, schedule and validation in place."""
    return stage_probe(root, smoke)


def stage_probe(root, adapter):
    name = Path(adapter.ENTRY).stem
    require(name in ("index16_smoke", "adds16_smoke"))
    folder = tpf_slot60.checkout(Path(root))
    for file in (*adapter.EXTRA, "stack16.py", "snapshot_edits.py", "hopper_checks.py"):
        src = rerun.HERE / file
        require(src.resolve(strict=True) == src and not (folder / file).exists())
        shutil.copyfile(src, folder / file)
    before = "        if args.turbo_runtime:\n            setup += "
    place = "                validate_stack16(plan)\n"
    replace(
        folder / "rerun.py",
        RUNNER,
        [
            (before, PLACEMENT + before, 1),
            (
                place,
                place
                + f"                import {name}\n"
                + f"                {name}.adapt(root, plan)\n",
                1,
            ),
        ],
    )
    return folder


def command(folder, hosts):
    require(
        len(hosts) == len(set(hosts)) == 2
        and all(re.fullmatch("worker-([0-9]|10)", h) for h in hosts)
    )
    return [
        sys.executable,
        "-BS",
        str(folder / "rerun.py"),
        "--stack-16",
        "--candidate-smoke",
        "--experiment",
        "stack-compile",
        "--candidate-backend",
        "turbo",
        "--crop",
        "768",
        "--shared-prefetch",
        "8",
        "--turbo-runtime",
        "8399",
        "--parent-job",
        "8433",
        "--audit-job",
        "8432",
        "--node",
        ",".join(hosts),
    ]


def verify(plan):
    smoke.validate_plan(plan)
    require(
        plan["manifests"]["candidate/helpers"] == HELPERS
        and plan["launcher_sha256"] == LAUNCHER
    )


def launch(folder, hosts, action="dry"):
    return launch_probe(folder, hosts, action, verify)


def launch_probe(folder, hosts, action, check_plan):
    require(action in ("dry", "check", "submit"))
    args = command(folder, hosts)
    cwd = folder.parents[2]
    dry = subprocess.check_output(args, cwd=cwd, text=True)
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    check_plan(plan)
    require("candidate candidate-smoke 100" in dry)
    if action == "dry":
        print(dry, end="")
    else:
        subprocess.run([*args, "--" + action], cwd=cwd, check=True)


def reference(job):
    root = rerun.ROOT / "docs/research/profiling/hopper-20261225"
    ref = root / "stack-compile-768-2x8-smoke.json"
    require(
        rerun.sha(ref)
        == "99476ba6829fa11373c627b2821afbf7e8862396649494ea317a1a9ba5a868ad"
        and type(job) is int
        and job > 9874
    )
    return json.loads(ref.read_bytes(), object_pairs_hook=unique)


def validate(data, job):
    """Require 9367 coverage and recompute all totals before saving an export."""
    return validate_against(data, job, reference(job), [9367, 9368])


def check_prefix(data, job, prior, references, extra):
    """Enforce the shared schedule, dispatch, precision and resource checks."""
    from scripts.openbind.profiling import verify_pair_grad

    errors = {
        "backward_l2_max": verify_pair_grad._LIMITS,
        "chunk_errors_max": dict(
            loss_l2=1e-5, grad_l2=1e-5, loss_max_abs=1e-5, grad_max_abs=1e-5
        ),
    }
    variable = {
        "peak_allocated_bytes",
        "peak_reserved_bytes",
        "first_update_seconds",
        *errors,
    }
    expected = {k: v for k, v in prior.items() if k not in variable}
    expected.update(job=job, matched_prefix_heights=80)
    require(
        type(data) is dict
        and data.keys() == expected.keys() | variable | extra | {"reference_jobs"}
        and all(type(data[k]) is int and data[k] == v for k, v in expected.items())
        and data["reference_jobs"] == references
        and all(type(j) is int for j in data["reference_jobs"])
        and type(data["peak_allocated_bytes"])
        is type(data["peak_reserved_bytes"])
        is int
        and 0 < data["peak_allocated_bytes"] <= data["peak_reserved_bytes"]
        and type(data["first_update_seconds"]) is float
        and 0 < data["first_update_seconds"] < 1200
    )
    for name, limits in errors.items():
        values = data[name]
        require(
            type(values) is dict
            and values.keys() == limits.keys()
            and all(
                type(values[k]) is float and 0 <= values[k] <= limit
                for k, limit in limits.items()
            )
        )


def validate_against(data, job, prior, references):
    """Recompute coverage for either seed using its own pinned prefix."""
    from scripts.openbind.profiling import verify_index_batch

    require(rerun.sha(Path(verify_index_batch.__file__)) == smoke.VERIFIER)
    check_prefix(data, job, prior, references, {"index", "per_rank", "first_calls"})
    require(
        type(data["per_rank"]) is list
        and len(data["per_rank"]) == 16
        and type(data["index"]) is dict
        and all(type(x) is int for x in data["index"].values())
    )
    ranks = [
        verify_index_batch.validate(rows, rank)
        for rank, rows in enumerate(data["per_rank"])
    ]
    index = {k: sum(row[k] for row in ranks) for k in ranks[0]}
    require(
        type(data["first_calls"]) is int
        and data["first_calls"] == data["per_rank"][0][0]["helpers"]
        and data["index"] == index
        and index["calls"] == 80
        and index["batch_calls"] > 0
        and index["helpers"] > index["fallbacks"]
    )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workers", nargs="*")
    group = parser.add_mutually_exclusive_group()
    for action in ("check", "submit"):
        group.add_argument(
            "--" + action, dest="action", action="store_const", const=action
        )
    group.add_argument("--validate", type=int, metavar="JOB")
    args = parser.parse_args()
    if args.validate is not None:
        require(not args.workers)
        data = validate(json.load(sys.stdin, object_pairs_hook=unique), args.validate)
        print(json.dumps(data, indent=2, allow_nan=False))
        return
    require(len(args.workers) == 2)
    with tempfile.TemporaryDirectory() as tmp:
        launch(stage(Path(tmp).resolve() / "pilot"), args.workers, args.action or "dry")


if __name__ == "__main__":
    main()
