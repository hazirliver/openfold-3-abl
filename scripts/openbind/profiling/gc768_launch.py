"""Rehearse one 44-update 768-token phase probe with trainer GC timestamps."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from scripts.openbind.profiling import index16_launch as placement
from scripts.openbind.profiling import index_clock_probe as phase
from scripts.openbind.profiling import rerun, tpf_slot60
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

command = phase.command
LAUNCH = phase.LAUNCH
HELPERS = "16bd6218087df8e1ad6decf20e589b6767ad95a4b6859f4fa1dca6b0f6c4f5fa"
ENERGY = "f7507c948e6028c51e6dc4248fbe7e12c72037407597942e021e9d437caf702f"


def stage(root):
    """Reuse the unmodified phase clock and its existing trainer boundaries."""
    folder = tpf_slot60.checkout(root)
    require(
        rerun.sha(folder / "phase_clock.py") == phase.CLOCK
        and rerun.sha(folder / "trainer_gc.py") == rerun.TRAINER_GC_SHA256
    )
    for name, pin in (
        ("aux_queue_clock.py", rerun.AUX_QUEUE_SHA256),
        ("phase_energy.py", ENERGY),
    ):
        src, dst = rerun.HERE / name, folder / name
        require(
            src.resolve(strict=True) == src
            and not dst.exists()
            and not dst.is_symlink()
        )
        shutil.copyfile(src, dst)
        require(rerun.sha(dst) == pin)
    start = '                raise ValueError("Incorrect resume")'
    install = (
        "\n            if phases:\n"
        "                from scripts.openbind.profiling import trainer_gc\n\n"
        "                if trainer.global_rank != rank or rank not in range(8)"
        " or not aux_queue or receiver is None:\n"
        '                    raise ValueError("Unexpected GC timing placement")\n'
        "                self.gc_probe = trainer_gc.install(rank, last=244)"
    )
    end = (
        "                if step == 400:\n"
        "                    gc_payload = self.gc_probe.finish()"
    )
    replace(
        folder / "trace_rank.py",
        phase.TRACE,
        [
            (start, start + install, 1),
            (end, end.replace("400", "(244 if phases else 400)"), 1),
        ],
    )
    before = "        if args.turbo_runtime:\n            setup += "
    replace(
        folder / "rerun.py",
        placement.RUNNER,
        [(before, placement.PLACEMENT + before, 1)],
    )
    return folder


def rehearsal(folder, node):
    dry = subprocess.check_output(
        command(folder, node), cwd=folder.parents[2], text=True
    )
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    rerun.validate_phase_probe(plan)
    require(
        plan["jobs"] == [["candidate", "candidate-phases", "markers"]]
        and plan["phase_probe_reference"] == rerun.PHASE_PROBE_REFERENCE
        and plan["launcher_sha256"] == LAUNCH
        and plan["manifests"]["candidate/core"] == rerun.PHASE_CORE
        and plan["manifests"]["candidate/helpers"] == HELPERS
        and plan["manifests"]["baseline/helpers"] == HELPERS
        and plan["receiver_sha256"] == rerun.RECEIVER_SHA256
        and plan["aux_queue_sha256"] == rerun.AUX_QUEUE_SHA256
        and plan["stop"] == 244
    )
    return dry


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "trial")
        dry = rehearsal(folder, args.node)
        if args.check or args.submit:
            subprocess.run(
                [*command(folder, args.node), "--submit" if args.submit else "--check"],
                cwd=folder.parents[2],
                check=True,
            )
        else:
            print(dry, end="")


if __name__ == "__main__":
    main()
