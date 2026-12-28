"""Rehearse one H100 counter capture for the wheel and tuned attention.

Run with worker-N then repeat with --submit after inspecting the dry receipt.
The launch snapshot is disposable, leaving every archived probe intact.
"""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.stack_seed_stage import replace_once

PINS = {
    "hopper_probe.sh": (
        "3cd0562b5b0bbbd2d26da5fb39873549a94e683b83288d6e8d07f03fcda5939c"
    ),
    "hopper.sbatch": "4b556d49d7eee9a0466bd66dd67e22b7d9da187b19be428478d9509873d0018f",
    "tpf_dkv.py": "f1c1bf6abfb685105e0d844a867593167f2791617a2856d4fcc8c2aff402cd03",
    "tpf_joint.py": "2e113292312e25b9c40eb81841dbc979b7b326dcdb257bce22407985f1d1f49e",
}
CAPTURE = """            capture = (
                os.environ.get("OF3_JOINT_COUNTERS") == "on"
                and i == 0 and arm in ("wheel", "joint")
            )
            if capture:
                torch.cuda.synchronize()
                torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
            try:
                times = once(arm, False)
            finally:
                if capture:
                    torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())"""


WIDE = dict(
    joint=-1,
    stream512=512,
    stream1024=1024,
    stream2048=2048,
    stream4096=4096,
    stream8192=8192,
    stream16384=16384,
)


def render(folder, *, wave=False, wide=False):
    for name, pin in PINS.items():
        path = rerun.HERE / name
        require(path.resolve(strict=True) == path and rerun.sha(path) == pin)
    probe = rerun.HERE / "hopper_probe.sh"
    if wave or wide:
        source_file = rerun.HERE / "tpf_wave.py"
        module = source_file.read_text()
        if wide:
            module = replace_once(
                module,
                "MODES = dict(\n    joint=-1, serial=0, stream16=16, stream64=64, "
                "stream256=256, stream1024=1024\n)",
                f"MODES = {WIDE!r}",
            )
        compile(module, "tpf_wave.py", "exec")
        (folder / "tpf_wave.py").write_text(module)
        batch = replace_once(
            (rerun.HERE / "hopper.sbatch").read_text(),
            'profiling.tpf_joint "$input"',
            'profiling.tpf_wave "$input"',
        )
        (folder / "hopper.sbatch").write_text(batch)
        source = replace_once(
            probe.read_text(),
            'cd "$tmp"\n',
            """cp "$OF3_COUNTER_OVERLAY/tpf_wave.py" "$tmp/$tools/"
cp "$OF3_COUNTER_OVERLAY/hopper.sbatch" "$tmp/$tools/"
unset OF3_COUNTER_OVERLAY
cd "$tmp"
""",
        )
        return replace_once(source, '-J "of3-$2"', '-J "of3-dq-wave"')
    shell = rerun.HERE / "joint_counters.sh"
    subprocess.run(["bash", "-n", str(shell)], check=True)
    batch = replace_once(
        (rerun.HERE / "hopper.sbatch").read_text(),
        'python -m scripts.openbind.profiling.tpf_joint "$input" | tee check.log',
        'bash "$src/scripts/openbind/profiling/joint_counters.sh" "$input"',
    )
    (folder / "hopper.sbatch").write_text(batch)
    module = replace_once(
        (rerun.HERE / "tpf_dkv.py").read_text(),
        "            times = once(arm, False)",
        CAPTURE,
    )
    module = replace_once(module, "import math\n", "import math\nimport os\n")
    compile(module, "tpf_dkv.py", "exec")
    (folder / "tpf_dkv.py").write_text(module)
    launcher = replace_once(
        probe.read_text(),
        'cd "$tmp"\n',
        """cp "$tools/joint_counters.sh" "$tmp/$tools/"
cp "$OF3_COUNTER_OVERLAY"/{tpf_dkv.py,hopper.sbatch} "$tmp/$tools/"
unset OF3_COUNTER_OVERLAY
cd "$tmp"
""",
    )
    return replace_once(launcher, '-J "of3-$2"', '-J "of3-joint-counters"')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker")
    cli.add_argument("--submit", action="store_true")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--wave", action="store_true", help="Time the dQ schedule sweep")
    mode.add_argument("--wide", action="store_true", help="Repeat with larger grids")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        source = render(Path(tmp), wave=args.wave, wide=args.wide)
        subprocess.run(
            [
                "bash",
                "-c",
                source,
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
