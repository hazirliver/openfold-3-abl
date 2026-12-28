"""Rehearse or --submit the single-H100 scale census and timing replay."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

from scripts.openbind.profiling import joint_counters, rerun
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.stack_seed_stage import replace_once


def render(folder, *, pipeline=False):
    shell = joint_counters.render(folder, wave=True)
    module = "tpf_pipeline" if pipeline else "tpf_rescale"
    src = rerun.HERE / f"{module}.py"
    require(src.resolve(strict=True) == src)
    code = src.read_bytes()
    compile(code, src.name, "exec")
    (folder / src.name).write_bytes(code)
    batch = folder / "hopper.sbatch"
    batch.write_text(
        replace_once(batch.read_text(), "profiling.tpf_wave", "profiling." + module)
    )
    shell = replace_once(shell, "tpf_wave.py", src.name)
    return replace_once(shell, "of3-dq-wave", "of3-" + module[4:])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker")
    cli.add_argument("--submit", action="store_true")
    cli.add_argument("--pipeline", action="store_true", help="Test TMA scheduling")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                "bash",
                "-c",
                render(Path(tmp), pipeline=args.pipeline),
                str(rerun.HERE / "hopper_probe.sh"),
                "submit" if args.submit else "dry",
                "tpf-joint",
                "8138",
                args.worker,
            ],
            env=dict(os.environ, OF3_COUNTER_OVERLAY=tmp),
            check=True,
        )


if __name__ == "__main__":
    main()
