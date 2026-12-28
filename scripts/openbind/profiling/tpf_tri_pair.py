"""Prepare a private 768-token timing comparison after the live replay.

Rehearse locally with worker-N. Check the real prefix before --check worker-N
and --submit worker-N. Use the candidate's stack_joint_pair reader from the
completed campaign, then send both job numbers and its JSON to --validate.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_joint_pair as pair
from scripts.openbind.profiling import tpf_tri_prefix as prefix
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

SMOKE = 9712
UPSTREAM = "repeat-SQSXiZBr"
LIVE = "51d73c9c008fd49e8f3ca557bb1a7c2730821e5da83f0c4619f68d0545d28b61"
HELPERS = "eb981ded252977e1a37090e614405498f68272019b2d7aeea3ca4d2e8357660c"
TIMING = "a93483660b4a8579322edd567c495a8eea8114a8732f75b66de3b6fe5d539d73"
READER = "ef0d9974feea825aaf0f44d40435705aaf592bb23927fa5a7cde80554b05e514"
EXTRA = (
    "receive_rank.py",
    "receiver_pair.py",
    "stack_index_pair.py",
    "stack_index_pair_prepare.py",
    "stack_adds_pair.py",
    "stack_adds_pair_prepare.py",
    "stack_joint_pair.py",
    pair.ENTRY,
    "tpf_tri_timing.py",
)


def prior():
    path = rerun.ROOT / "docs/research/profiling/hopper-20261225/tpf-tri-live-768.json"
    require(path.resolve(strict=True) == path and rerun.sha(path) == LIVE)
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    base = {
        k: v
        for k, v in data.items()
        if k not in ("steps", "world_size", "matched_draws", "crop", "totals")
    }
    require(prefix.collect(base, SMOKE) == data)


def stage(root):
    folder = prefix.stage(root)
    require(re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", UPSTREAM) and SMOKE > prefix.CAL)
    for name in EXTRA:
        src = rerun.HERE / name
        dst = folder / ("tpf_joint_timing.py" if name == "tpf_tri_timing.py" else name)
        require(
            src.resolve(strict=True) == src
            and not dst.exists()
            and not dst.is_symlink()
        )
        shutil.copyfile(src, dst)
    require(rerun.sha(folder / "tpf_joint_timing.py") == TIMING)
    rank = folder / pair.ENTRY
    text = rank.read_text()
    replace(
        rank,
        pair.RANK,
        [
            (
                text[text.index("FIELDS = ") : text.index("def _require(")],
                'FIELDS = ("recycles", *timing.route._counts(0, "joint"))\n\n\n',
                1,
            ),
            ("build._private(None)", 'build.builder._private(env["OF3_TPF_JOINT"])', 1),
        ],
    )
    verify = 'plan.get("tpf_joint_sha256") == rerun.TPF_JOINT_BUNDLE'
    replace(
        folder / "stack_joint_pair.py",
        READER,
        [
            (pair.RANK, rerun.sha(rank), 1),
            (pair.TIMING, TIMING, 1),
            (pair.SMOKE, "profiling/" + UPSTREAM, 1),
            ("9571", str(SMOKE), 8),
            (
                verify,
                verify
                + '\n        and plan["manifests"]["candidate/helpers"] == '
                + f'"{prefix.HELPERS}"',
                1,
            ),
            ('row["checked_backward"]', 'row["backward"]', 1),
            (
                'row["rng_checks"] for row in rows) == 19136',
                'row["rng_checks"] for row in rows) == 14976',
                1,
            ),
            ("attention", "triangle multiplication", 4),
        ],
    )
    return folder


def launch(folder, node, action):
    require(
        action in ("dry", "check", "submit") and re.fullmatch("worker-([0-9]|10)", node)
    )
    command = [
        sys.executable,
        "-BS",
        str(folder / "rerun.py"),
        "--stack-joint-pair",
        "--pairs",
        "1",
        "--experiment",
        "stack-compile",
        "--candidate-backend",
        "turbo",
        "--turbo-runtime",
        "8399",
        "--shared-prefetch",
        "8",
        "--crop",
        "768",
        "--node",
        node,
    ]
    cwd = folder.parents[2]
    dry = subprocess.check_output(command, cwd=cwd, text=True)
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    require(
        plan["jobs"] == [["candidate", key, "off"] for key in pair.KEYS]
        and plan["tpf_joint_sha256"] == prefix.BUNDLE
        and plan["joint_smoke_job"] == SMOKE
        and plan["joint_timing_sha256"] == TIMING
        and plan["tpf_joint_text"] == prefix.pins()
        and plan["launcher_sha256"] == prefix.bias_norm_prefix.LAUNCH
        and plan["manifests"]["candidate/helpers"] == HELPERS
        and plan["manifests"]["baseline/helpers"] == HELPERS
    )
    if action == "dry":
        print(dry, end="")
    else:
        prior()
        subprocess.run([*command, "--" + action], cwd=cwd, check=True)


def validate(data, jobs):
    from scripts.openbind.profiling.phase_followup import numeric

    require(
        len(jobs) == 2
        and all(type(v) is int for v in jobs)
        and SMOKE < jobs[0] < jobs[1]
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
        require(type(row) is dict and type(row.get("job")) is int and row["job"] == job)
        passes = 8 * (287 + 2 * 200)
        expected = dict(
            ranks=8,
            updates=200,
            rank_updates=1600,
            recycles=8 * 287,
            forward=104 * passes,
            outgoing=52 * passes,
            stock64_forward=16 * passes,
            stock64_outgoing=8 * passes,
            backward=104 * 1600,
            stock64_backward=16 * 1600,
            joint_forward=104 * passes if arm == "tiles" else 0,
            checked_forward=0,
            input_tensors=0,
            output_tensors=0,
            saved_tensors=0,
            rng_checks=0,
        )
        require(
            row.get("coverage") == expected
            and all(type(v) is int for v in row["coverage"].values())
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
        data = json.load(sys.stdin, object_pairs_hook=unique)
        print(json.dumps(validate(data, args.validate), allow_nan=False, indent=2))
        return
    if not args.node:
        cli.error("Expected worker-N")
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp) / "trial")
        launch(
            folder,
            args.node,
            "submit" if args.submit else "check" if args.check else "dry",
        )


if __name__ == "__main__":
    main()
