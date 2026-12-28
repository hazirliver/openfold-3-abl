"""Rehearse the 9785 schedule check or use --submit worker-N for one H100.

Pipe --emit to PYTHONPATH=. python3 -BS - results-JOB in the private campaign,
then verify its result with --validate JOB locally.
"""

import shutil
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_stack_trace_probe as trace
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-stack-swap"
PROBE = "tpf_stack_swap.py"
PRIOR = "4c370d171933a0a4a13e998b36b128e38272736ac82e44c2db5f2766afcf479e"
SHELL = "fd602f34c5b4d2446d120759716b223bd9178681728a9253d25482a34bc2b012"
BATCH = "ec898978ba2106bec71a9162ad70c1a17d3787fa8fe80e524216dd352f202c55"
READER = "c3425998d38fda6ee1326263ae061c9fe2c350a02cbd507a9d3263166fead9c3"
WRAPPERS = "ff9f5760b10a1a1ab72bb23c3d70149273a9f72ab8d6138703a25174f8d8222a"
IMPORTS = """from scripts.openbind.profiling import tpf_stack_swap
if (Path(tpf_stack_swap.__file__) != expected.with_name("tpf_stack_swap.py")
        or not callable(tpf_stack_swap.validate)):
    raise SystemExit("Unexpected schedule check imports")
"""


def stage(root):
    folder = trace.stage(root)
    require(trace.manifest(folder) == PRIOR)
    src, dst = rerun.HERE / PROBE, folder / PROBE
    require(
        src.resolve(strict=True) == src
        and src.is_file()
        and not dst.exists()
        and not dst.is_symlink()
    )
    shutil.copyfile(src, dst)
    label = (trace.NAME, NAME, 1)
    files = (trace.PROBE + " monitor.py", trace.PROBE + " monitor.py " + PROBE, 1)
    replace(
        folder / "hopper_probe.sh",
        SHELL,
        [
            label,
            files,
            ("PY\nfind openfold3 scripts", IMPORTS + "PY\nfind openfold3 scripts", 1),
        ],
    )
    replace(
        folder / "hopper.sbatch",
        BATCH,
        [label, ("profiling.tpf_stack_trace", "profiling.tpf_stack_swap", 1)],
    )
    replace(
        folder / "hopper_checks.py",
        READER,
        [
            (trace.NAME, NAME, 2),
            files,
            ("int(job) > 9782", "int(job) > 9785", 1),
            ("import tpf_stack_trace\n", "import tpf_stack_swap\n", 1),
            ("tpf_stack_trace.validate(row)", "tpf_stack_swap.validate(row)", 1),
        ],
    )
    return folder


# Only the new runner receives this digest. The 9785 runner stays unchanged.
with patch.object(trace, "WRAPPERS", WRAPPERS):
    _runner = trace._private_runner()
_validate = _runner.validate


def validate(folder, data, job):
    require(type(job) is int and job > 9785)
    return _validate(folder, data, job)


_runner.NAME, _runner.stage, _runner.__doc__ = NAME, stage, __doc__
_runner.validate = validate
manifest, run, emit, main = _runner.manifest, _runner.run, _runner.emit, _runner.main

if __name__ == "__main__":
    main()
