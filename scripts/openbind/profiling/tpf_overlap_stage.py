"""Stage the verified two-operator trial with the compiler beside rank startup."""

import hashlib
import inspect
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_concurrent_prefix as shadow
from scripts.openbind.profiling import tpf_dual_stage as dual
from scripts.openbind.profiling import tpf_overlap_rank as rank
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace
from scripts.openbind.profiling.tpf_concurrent_prefix import startup_clock

LAUNCH = "0b49bfd0cb43b9a8ac4cba183b6e2549b58643e64f7101aff41f1808b11f1208"
READER = "2c1d6360d7bb09853e346ff97c107ef3656ad7e6973ac6d3e003acbc602597f1"
WRAP = "python -B -m scripts.openbind.profiling.tpf_concurrent_gate concurrent "


def _launch(folder):
    """Use the exact coordinator from the shadow run in the trial arm only."""
    with patch.object(shadow, "LAUNCH", LAUNCH):
        shadow._launcher(folder, "concurrent")
    launcher = (folder / "launch.sh").read_text()
    body = launcher.split("<<'JOINT'\n")[1].split("\nJOINT\n")[0] + "\n"
    require(
        launcher.count(WRAP + "srun -N") == 1
        and "joint-seconds.json" not in launcher
        and 'source "$ATTEMPT/tools/prebuild.sh"' in launcher
        and body.splitlines()
        == [
            "OF3_COORDINATOR_START_NS=$(date +%s%N)",
            "export OF3_COORDINATOR_START_NS",
            'OF3_TPF_JOINT=$(mktemp -d "$TMPDIR/joint.XXXXXXXX")',
            "export OF3_TPF_JOINT",
        ]
    )
    return hashlib.sha256(body.encode()).hexdigest()


def _startup(folder, mode, prebuild, wrapper):
    from scripts.openbind.profiling import rerun
    from scripts.openbind.profiling import tpf_concurrent_gate as gate
    from scripts.openbind.profiling.hopper_checks import require

    script = folder / "tools/prebuild.sh"
    jobfile = folder / "job"
    require(jobfile.resolve(strict=True) == jobfile)
    body = jobfile.read_text()
    trial = mode == "tiles"
    source = 'source "$ATTEMPT/tools/prebuild.sh"'
    require(
        mode in ("original", "tiles")
        and body.count(source) == body.count(wrapper) == int(trial)
        and body.count("tpf_concurrent_gate") == int(trial)
        and body.count("\nsrun -N") == int(not trial)
        and not any(folder.glob("joint-seconds.json"))
    )
    clocks = sorted(folder.glob("rank-*/startup.json"))
    if not trial:
        require(
            not clocks
            and not any(folder.glob("startup.json"))
            and not any(folder.glob("concurrent-build.json"))
            and not script.exists()
            and not script.is_symlink()
        )
        return
    require(
        script.resolve(strict=True) == script
        and rerun.sha(script) == prebuild
        and source + "\n" + wrapper + 'srun -N"$nodes" -n"$SLURM_NTASKS" ' in body
        and clocks == [folder / f"rank-{i}/startup.json" for i in range(8)]
    )
    job = int((folder / "id").read_text())
    startup = gate.export(folder, job)
    receipt = gate.build._read(folder / "joint-build.json")
    startup_clock(
        startup, "concurrent", job, receipt, rerun.TPF_JOINT_TEXT, gate, training=True
    )


def _reader(folder, old, new, names):
    path = folder / "stack_joint_pair.py"
    marker = "def coverage(folder, mode):"
    injected = "\n\n".join(
        [inspect.getsource(startup_clock), inspect.getsource(_startup), marker]
    )
    files = {name: rerun.sha(folder / name) for name in names}
    header = 'ENTRY, "tpf_joint_timing.py", "tpf_attn_timing.py"'
    extra = f"{header}, *{names!r}"
    old_check = dual._COVERAGE.replace("<PREBUILD>", old)
    gate = old_check[: old_check.index("    require(\n        script.is_file()")]
    gate = gate.replace(
        '    elapsed = folder / "joint-seconds.json"\n',
        f"    _startup(folder, mode, {new!r}, {WRAP!r})\n",
    )
    check = "        and rerun.sha(tools / ENTRY) == RANK"
    replace(
        path,
        READER,
        [
            (rank.RANK, rerun.sha(folder / dual.pair.ENTRY), 1),
            (header, extra, 1),
            (
                check,
                check + "\n        and all((tools / name).resolve(strict=True)"
                " == tools / name and rerun.sha(tools / name) == pin"
                f" for name, pin in {files!r}.items())",
                1,
            ),
            (old_check, gate, 1),
            (marker, injected, 1),
        ],
    )


def stage(root):
    folder, old = dual.stage(root)
    names = rank.adapt(folder)
    require(tuple(names) == rank.FILES)
    new = _launch(folder)
    _reader(folder, old, new, names)
    return folder, new
