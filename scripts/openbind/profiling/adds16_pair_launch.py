"""Prepare the fused-first additions 2×8 comparison, dry unless explicitly selected."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from scripts.openbind.profiling import adds16_launch as proof_reader
from scripts.openbind.profiling import adds16_pair as pair
from scripts.openbind.profiling import adds16_pair_prepare as prep
from scripts.openbind.profiling import index16_pair_launch as prefix
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.hopper_checks import require, unique

HELPERS = "743e9cfcdeec4e0d31cc294a1a99f657b263590c34e35576b17b2b058be2f72e"
PROOF = "1444ce2b29d79b0581bc7024520306d25e41b92613be5bffa460853501a58522"


def stage(root):
    return prefix.stage_pair(root, prep)


command = prefix.command


def verify(plan):
    pair.validate_plan(plan)
    require(
        plan["manifests"]["candidate/helpers"] == HELPERS
        and plan["launcher_sha256"] == prep.PAIR_OUT
    )


def evidence():
    src = rerun.ROOT / "docs/research/profiling/hopper-20261225"
    proof = src / "stack16-adds-768-smoke.json"
    require(proof.resolve(strict=True) == proof and rerun.sha(proof) == PROOF)
    data = proof_reader.validate(
        json.loads(proof.read_bytes(), object_pairs_hook=unique), 9953
    )
    require(data["additions"]["eligible"] == data["matched_prefix_heights"] == 80)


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
            "candidate candidate-scale-fused 100",
            "candidate candidate-scale-original 101",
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
