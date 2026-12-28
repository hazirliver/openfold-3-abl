"""Prepare the indexed versus control 2×8 comparison, dry unless explicitly selected."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from scripts.openbind.profiling import index16_launch as prefix
from scripts.openbind.profiling import index16_pair as pair
from scripts.openbind.profiling import index16_pair_prepare as prep
from scripts.openbind.profiling import rerun, tpf_slot60
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

HELPERS = "c5befbcbba2badbab2c6fb9c6643bbf22c31abb0acfb1da4753447c4b8727609"
PROOF = "64d81bc9f56c8868f7492d689914f84652949778b1d2bb4859f84d67b11ddb26"


def stage(root):
    """Bind one delivery pair to the same workers and the 9887 indexing patch."""
    return stage_pair(root, prep)


def stage_pair(root, adapter):
    """Only use reviewed adapters to transform a fresh delivery snapshot."""
    name = Path(adapter.__file__).stem
    require(name in ("index16_pair_prepare", "adds16_pair_prepare"))
    alias = getattr(adapter, "ALIAS", {})
    folder = tpf_slot60.checkout(Path(root))
    for source in (
        *adapter.EXTRA,
        name + ".py",
        "stack16_optimizer_prepare.py",
        "stack16.py",
        "stack16_delivery.py",
        "stack16_delivery_prepare.py",
        "stack16_delivery_rank.py",
        "receive_rank.py",
        "hopper_tails.py",
        "zip16_receive_prepare.py",
        "zip16_stage.py",
        "zip16_proof.py",
        "zip_compare.py",
        "zip_replay.py",
        "hopper_checks.py",
    ):
        file = alias.get(source, source)
        src = rerun.HERE / file
        require(src.resolve(strict=True) == src and not (folder / file).exists())
        shutil.copyfile(src, folder / file)
    before = "        if args.turbo_runtime:\n            setup += "
    adapt = (
        "                    adapt(root, plan)\n"
        "                    if args.stack_16_optimizer:"
    )
    replace(
        folder / "rerun.py",
        prefix.RUNNER,
        [
            (before, prefix.PLACEMENT + before, 1),
            (
                adapt,
                "                    adapt(root, plan)\n"
                f"                    import {name}\n"
                f"                    {name}.adapt(root, plan)\n"
                "                    if args.stack_16_optimizer:",
                1,
            ),
        ],
    )
    return folder


def command(folder, hosts):
    args = prefix.command(folder, hosts)
    pos = args.index("--candidate-smoke")
    args[pos : pos + 1] = ["--stack-16-delivery", "--scale-after", pair.delivery.SMOKE]
    return args


def verify(plan):
    pair.validate_plan(plan)
    require(
        plan["manifests"]["candidate/helpers"] == HELPERS
        and plan["launcher_sha256"] == prep.PAIR_OUT
    )


def evidence():
    src = rerun.ROOT / "docs/research/profiling/hopper-20261225"
    proof = src / "group-index-batch-768-2x8-smoke.json"
    require(proof.resolve(strict=True) == proof and rerun.sha(proof) == PROOF)
    data = prefix.validate(
        json.loads(proof.read_bytes(), object_pairs_hook=unique), 9887
    )
    require(data["first_calls"] == pair.FIRST and data["index"]["batch_calls"] == 978)


def launch(folder, hosts, action="dry"):
    require(action in ("dry", "check", "submit"))
    evidence()
    args = command(folder, hosts)
    cwd = folder.parents[2]
    dry = subprocess.check_output(args, cwd=cwd, text=True)
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    verify(plan)
    require(
        [
            s
            for s in dry.splitlines()
            if " candidate-scale-" in s and not s.startswith(" ")
        ]
        == [
            f"{side} {key} {i}"
            for i, (side, key) in enumerate(
                zip(pair.SIDES, pair.KEYS, strict=True), 100
            )
        ]
    )
    if action == "dry":
        print(dry, end="")
    else:
        subprocess.run([*args, "--" + action], cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workers", nargs=2)
    group = parser.add_mutually_exclusive_group()
    for action in ("check", "submit"):
        group.add_argument(
            "--" + action, dest="action", action="store_const", const=action
        )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        launch(stage(Path(tmp).resolve() / "pilot"), args.workers, args.action or "dry")


if __name__ == "__main__":
    main()
