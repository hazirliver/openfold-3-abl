"""Repeat the concurrent build on seed 43, installed operators first.

Use dry, check and submit in order. Only submit can allocate GPUs.
For verified outputs, pipe the staged stack_dual_seed_pair reader's result
to --validate ORIGINAL_JOB TILES_JOB.
"""

import argparse
import json
import sys

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import paired_blocks
from scripts.openbind.profiling import tpf_overlap_quality as panel
from scripts.openbind.profiling import tpf_overlap_seed_stage as stage
from scripts.openbind.profiling.hopper_checks import require, unique

PINS = {
    "pair": "fd857455d270f52d90e8e6fe57a7e1ca69dbe21841ac2cfb85870ffbc8719d26",
    "pair-blocks": "9ed857904f5a69cfedc5b641d1d9d6f069a6223f1872d98bc776e47c27917bde",
    "clock": "b101d169dc8dbfd19790bffbcdbd7511339d7998a8a01533ed75b93291c8f7ce",
    "power": "97519607d58523b3e3534e9fbc2d64f409e37aa0d6259f5c6d6b561b131fadab",
    "clip": "6b7a12aaac86736bdb02d3b5e6848c2ff3eefcc74755af7844381f31aedce4cb",
    "quality": "9ef6533c8b38afd20dfbaef6e83edf5088c8c837f048cf6582588bd116a2c66e",
}


def validate(report, first, second):
    require(type(first) is type(second) is int and 10059 < first < second)
    return stage.dual.validate(report, first, second)


def qualified_timing(root):
    spec = card.OVERLAP
    require(spec.jobs == (10058, 10057))
    records = {}
    for key, stamp in PINS.items():
        path = root / f"{spec.panel}-{key}.json"
        require(path.resolve(strict=True) == path and stage.rerun.sha(path) == stamp)
        records[key] = card.read(path)
    data = records["pair"]
    card.timing(spec, 768, data, root=root)
    blocks = paired_blocks.verify(records["pair-blocks"], data)
    actual = card.allocations(root)
    require(card.allocation_line(spec, data, actual.copy()))
    a, b = records["clock"]
    for job, row in zip(spec.jobs, (a, b), strict=True):
        require(row["job"] == job and row["allocation_s"] == actual[job]["elapsed_s"])
    require(
        100 * (a["allocation_s"] - 1) >= 101 * (b["allocation_s"] + 1)
        and blocks["faster_blocks"] == 12
    )
    return data


def qualify(root=card.ROOT):
    report = qualified_timing(root)
    quality = root / card.OVERLAP.quality
    require("quality" in PINS)
    panel.validate(card.read(quality), report, 10059)


def run(worker, mode):
    if mode != "dry":
        qualify()
    stage.dual.repeat.run_repeat(
        worker, mode, stage.build, stage.dual.launcher, stage.SNAPSHOT
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", nargs="?", choices=("dry", "check", "submit"))
    cli.add_argument("worker", nargs="?")
    cli.add_argument("--validate", nargs=2, type=int, metavar=("ORIGINAL", "TILES"))
    args = cli.parse_args()
    if args.validate and not (args.mode or args.worker):
        data = json.load(sys.stdin, object_pairs_hook=unique)
        print(json.dumps(validate(data, *args.validate), indent=2, allow_nan=False))
    elif args.mode and args.worker and not args.validate:
        run(args.worker, args.mode)
    else:
        cli.error("Pass MODE WORKER or --validate ORIGINAL TILES")
