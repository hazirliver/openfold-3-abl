"""Run the synthetic 9782 diagnostic with an assigned-GPU observer.

Rehearse with worker-N or --submit worker-N for one 20-minute H100 job.
Run --emit through PYTHONPATH=. python3 -BS - results-JOB in the campaign,
then send its output to --validate JOB in the original checkout.
"""

import shutil
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_stack_combo_probe as combo
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-stack-trace"
PROBE = "tpf_stack_trace.py"
PRIOR = "49723422ce216653e8c2a18d4ffc3c5aefc8a76b923f62a72adf1de53852db53"
MONITOR = "f4fb9e83363908b1e1bb877eea938303ee1e33f03ef29797dd26e56cdd7083d1"
ADAPTER = "38d93947dee39fcd5d0a08aee77f5288a0ea72bd065d603f83be284df0ea7e70"
SHELL = "fdb8ff99942c0bb37aaea160c650852e1f57a53427c67179cbb11ac1576d6469"
BATCH = "5b2f5193bc26f60b7788185ec356b1cd2de445f6540e130ad1bf272ae5f6f7bb"
READER = "6fb63cc029f2aa53db6ea5f0b6c04a4827f85bc79e0de4ffd1ecc2c92497d6bf"
WRAPPERS = "f96e7aa36bdb62a00fc9d5be12d73ce417e00a87bb30943d9721c2cf6f01eb97"
IMPORTS = """from scripts.openbind.profiling import monitor, tpf_stack_trace
if (Path(monitor.__file__) != expected.with_name("monitor.py")
        or Path(tpf_stack_trace.__file__) != expected.with_name("tpf_stack_trace.py")
        or not callable(tpf_stack_trace.validate)):
    raise SystemExit("Unexpected diagnostic imports")
"""


def stage(root):
    folder = combo.stage(root)
    require(combo.manifest(folder) == PRIOR)
    src, dst = rerun.HERE / PROBE, folder / PROBE
    require(
        src.resolve(strict=True) == src
        and src.is_file()
        and not dst.exists()
        and not dst.is_symlink()
    )
    shutil.copyfile(src, dst)
    # The checkout already has monitor.py. Add it to the archive after checking it.
    monitor = folder / "monitor.py"
    require(monitor.resolve(strict=True) == monitor and rerun.sha(monitor) == MONITOR)
    files = f"{combo.PROBE} {PROBE} monitor.py"
    label = (combo.NAME, NAME, 1)
    replace(
        folder / "hopper_probe.sh",
        SHELL,
        [
            label,
            (combo.PROBE + ")", files + ")", 1),
            ("PY\nfind openfold3 scripts", IMPORTS + "PY\nfind openfold3 scripts", 1),
        ],
    )
    replace(
        folder / "hopper.sbatch",
        BATCH,
        [label, ("profiling.tpf_stack_combo", "profiling.tpf_stack_trace", 1)],
    )
    replace(
        folder / "hopper_checks.py",
        READER,
        [
            (combo.NAME, NAME, 2),
            (combo.PROBE, files, 1),
            ("int(job) > 9711", "int(job) > 9782", 1),
            ("import tpf_stack_combo\n", "import tpf_stack_trace\n", 1),
            ("tpf_stack_combo.validate(row)", "tpf_stack_trace.validate(row)", 1),
        ],
    )
    return folder


def _private_runner():
    # Retain the full source-list checks in a separate namespace so a new
    # label and wrapper digest cannot affect the original campaign.
    path = Path(combo.__file__)
    require(path.resolve(strict=True) == path and rerun.sha(path) == ADAPTER)
    spec = spec_from_file_location("_trace_combo_probe", path)
    private = module_from_spec(spec)
    spec.loader.exec_module(private)
    private.WRAPPERS = WRAPPERS
    runner = private._runner
    runner.NAME, runner.stage, runner.__doc__ = NAME, stage, __doc__
    return runner


_runner = _private_runner()
_validate = _runner.validate


def validate(folder, data, job):
    require(type(job) is int and job > 9782)
    return _validate(folder, data, job)


_runner.validate = validate
manifest, run, emit, main = _runner.manifest, _runner.run, _runner.emit, _runner.main

if __name__ == "__main__":
    main()
