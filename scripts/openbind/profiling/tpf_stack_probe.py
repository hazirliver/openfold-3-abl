"""Stage one synthetic 48-block, 768-token comparison on one idle H100.

Rehearse with worker-N or submit once with --submit worker-N. Run --emit
through PYTHONPATH=. python3 -BS - results-JOB in the private campaign.
Pipe the result through --validate JOB in the original checkout.
"""

import hashlib
import json
import shutil
from pathlib import Path

from scripts.openbind.profiling import pair_graph_probe as graph
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_tri_build_probe as build
from scripts.openbind.profiling import tpf_tri_prefix as prefix
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-stack"
PROBE = "tpf_stack.py"
TURBO = "baae6dc307e1ccec1e6908bd2c4b345fe45084f4ef9b928bad9abe5e40e3ac91"
POWER = "3b9ad142b61ebe7f2e958862d829bf57e4d41d102631b172d06a4e4b45f9042e"
ROUTE = "c374de73616df24821e5a228ff25f3b38475c5add58caf70229b8e53e3861b14"
EXTRA = {
    graph.GROUPS: graph.SCRIPT,
    "check_shape_power.py": POWER,
    "tpf_tri_route.py": ROUTE,
}
PRIOR = "cfa4e226dc31a5c8a71fe6dc57306ac6cf541d8ad5ab1cae8a18991bccd2a497"
SHELL = "ddaafcb713d8bfb87dbeaba12d34e48abb18debd554d359e956d86120ae53385"
BATCH = "df554f9d40c84af4c7fbdc0c43fb566d2efad4cbfb90296698f81c3a8b79651f"
READER = "e8bf8cf20a6a9f0911b8d424308a71e95a7c98102c2cfe2dc58fb52a4757c152"
WRAPPERS = "06e9c908eeeadbee9d8e035334001e51715f7fbe3b4430638ab0704906aa2875"


def prior(folder):
    """Bind the two independent receipts before modifying the private copies."""
    graph.prior()
    path = rerun.ROOT / "docs/research/profiling/hopper-20261225/tpf-tri-build-768.json"
    require(path.resolve(strict=True) == path and rerun.sha(path) == prefix.PROOF)
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(data["manifest_sha256"] == PRIOR)
    build.validate(folder, data, prefix.CAL)
    return data["text_sha256"]


IMPORTS = """python3 -BS - <<'PY'
from pathlib import Path
from scripts.openbind.profiling import tpf_stack
if (Path(tpf_stack.__file__) != Path.cwd()/"scripts/openbind/profiling/tpf_stack.py"
        or tpf_stack.PINS != <PINS> or not callable(tpf_stack.validate)):
    raise SystemExit("Unexpected stack probe or CUDA pins")
PY
"""

CHECK_BUILD = """    proof = folder / "build.log"
    require(int(job) > 9711 and proof.is_file() and not proof.is_symlink())
    from scripts.openbind.profiling import tpf_tri_build
    receipt = json.loads(proof.read_bytes(), object_pairs_hook=unique)
    tpf_tri_build.validate(receipt, expected=<PINS>)
"""


def stage(root):
    folder = build.stage(Path(root))
    pins = prior(folder)
    for name in (*EXTRA, PROBE):
        src, dst = rerun.HERE / name, folder / name
        require(
            src.resolve(strict=True) == src
            and src.is_file()
            and not dst.exists()
            and not dst.is_symlink()
        )
        shutil.copyfile(src, dst)
        if name in EXTRA:
            require(rerun.sha(dst) == EXTRA[name])
    files = (build.PROBE, " ".join((build.PROBE, *EXTRA, PROBE)), 1)
    label = (build.NAME, NAME, 1)
    imports = IMPORTS.replace("<PINS>", repr(pins))
    replace(
        folder / "hopper_probe.sh",
        SHELL,
        [
            label,
            files,
            ("^worker-[0-9]+$", "^worker-([0-9]|10)$", 1),
            ("find openfold3 scripts", imports + "find openfold3 scripts", 1),
        ],
    )
    start = "python -B -m scripts.openbind.profiling."
    expected = f"{pins['input']} {pins['output']}"
    replace(
        folder / "hopper.sbatch",
        BATCH,
        [
            label,
            (
                start + "tpf_tri_build | tee check.log",
                f"{start}tpf_tri_build --expect {expected} >build.log\n"
                f"{start}tpf_stack | tee check.log",
                1,
            ),
        ],
    )
    marker = "    return dict(**result, **payload(rows[0]))"
    replace(
        folder / "hopper_checks.py",
        READER,
        [
            (build.NAME, NAME, 2),
            files,
            ("import tpf_tri_build\n", "import tpf_stack\n", 1),
            ("tpf_tri_build.validate(row)", "tpf_stack.validate(row)", 1),
            (marker, CHECK_BUILD.replace("<PINS>", repr(pins)) + marker, 1),
            (
                "except (ValueError,",
                "except (TypeError, KeyError, ImportError, ValueError,",
                1,
            ),
        ],
    )
    return folder


_runner = build.joint._private_runner()
_dry, _validate = _runner.manifest, _runner.validate


def manifest(folder, worker="worker-0"):
    """Reject stale wrappers and changed payloads before running the shell."""
    guards = graph.GUARDS
    require(all((folder / n).resolve(strict=True) == folder / n for n in guards))
    index = "".join(f"{rerun.sha(folder / n)}  {n}\n" for n in guards)
    require(hashlib.sha256(index.encode()).hexdigest() == WRAPPERS)
    names = (*build.joint.original.FILES.split(), *build.joint.EXTRA, build.PROBE)
    files = [(rerun.HERE / n, folder / n) for n in (*names, *EXTRA, PROBE)]
    require(rerun.sha(folder.parent / "turbo.py") == TURBO)
    files.append((rerun.HERE.parent / "turbo.py", folder.parent / "turbo.py"))
    for src, dst in files:
        require(
            src.resolve(strict=True) == src
            and dst.resolve(strict=True) == dst
            and rerun.sha(src) == rerun.sha(dst)
        )
    return _dry(folder, worker)


def validate(folder, data, job):
    require(type(job) is int and job > prefix.CAL)
    return _validate(folder, data, job)


_runner.NAME = NAME
_runner.stage, _runner.manifest, _runner.validate = stage, manifest, validate
_runner.__doc__ = __doc__
run, emit, main = _runner.run, _runner.emit, _runner.main

if __name__ == "__main__":
    main()
