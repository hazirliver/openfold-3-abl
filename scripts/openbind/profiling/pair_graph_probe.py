"""Stage one synthetic 384-token PairFormer graph probe on a private copy.

Use worker-N to rehearse locally or --submit worker-N for one 15-minute H100
job. Pipe --emit into PYTHONPATH=. python3 -BS - results-JOB in the campaign
and send that JSON to --validate JOB in the original checkout.
"""

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_trimul_joint_probe as joint
from scripts.openbind.profiling import tpf_trimul_probe as original
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "pair-graph"
SOURCE = rerun.HERE
GROUPS = "check_pair_groups.py"
FILES = ("graph_dropout.py", GROUPS, "pair_graph.py")
HISTORY = rerun.ROOT / "docs/research/profiling/hopper-20261225/pair-groups-384.json"
AGGREGATE = "141b6e40312ea4683189ccbf0661482278533e66d1145fdb484bb18fb6baaae6"
SCRIPT = "2e6c834a6ce06b7868d5ed9d63756ab52eee6c067aaf3e07be1027297db8b420"
MANIFEST_9219 = "2dee0e61a28047185b8719a13e07c62da0224d7c5d6a707410359f2c52e66a67"
# Check the new wrappers again before invoking the private shell.
GUARDS = ("hopper_probe.sh", "hopper.sbatch", "hopper_checks.py")
WRAPPERS = "8851af9175135e64c2b92a84d0be3bd8fc31a3d065be070842a6506535589031"


def prior():
    """Check the archived 48-block protocol independently of the new scripts."""
    for src, pin in ((HISTORY, AGGREGATE), (rerun.HERE / GROUPS, SCRIPT)):
        require(src.is_file() and src.resolve() == src and rerun.sha(src) == pin)
    from scripts.openbind.profiling import check_pair_groups

    data = json.loads(HISTORY.read_bytes(), object_pairs_hook=unique)
    (row,) = data.pop("records")
    require(
        data
        == dict(
            job_id=9219,
            manifest_sha256=MANIFEST_9219,
            experiment="pair-groups",
            crop=384,
        )
        and Path(check_pair_groups.__file__) == rerun.HERE / GROUPS
        and check_pair_groups.validate(row) is row
    )
    return row


# Test the same import paths as the worker and the off-cluster reader in the
# actual tar tree. Locating openfold3 does not require Torch or Gemmi here.
IMPORTS = """python3 -BS - <<'PY'
from importlib.util import find_spec
from pathlib import Path
from scripts.openbind.profiling import pair_graph
base = Path.cwd()
if (not callable(pair_graph.validate)
    or Path(pair_graph.__file__) != base/"scripts/openbind/profiling/pair_graph.py"
    or Path(find_spec("openfold3").origin) != base/"openfold3/__init__.py"):
    raise SystemExit("Unexpected graph probe imports")
PY
"""


def stage(root):
    prior()
    folder = original.stage(Path(root))
    require(original.manifest(folder) == joint.MANIFEST_9707)
    for name in FILES:
        src, dst = SOURCE / name, folder / name
        require(
            src.is_file()
            and src.resolve() == src
            and not dst.exists()
            and not dst.is_symlink()
        )
        shutil.copyfile(src, dst)
    require(rerun.sha(folder / GROUPS) == SCRIPT)
    files = (original.FILES, " ".join(FILES), 1)
    label = (original.NAME, NAME, 1)
    limit = ("--time=00:20:00", "--time=00:15:00", 1)
    crop = ("768", "384", 1)
    replace(
        folder / "hopper_probe.sh",
        joint.SHELL,
        [
            label,
            files,
            limit,
            crop,
            ("^worker-[0-9]+$", "^worker-([0-9]|10)$", 1),
            ("find openfold3 scripts", IMPORTS + "find openfold3 scripts", 1),
        ],
    )
    replace(
        folder / "hopper.sbatch",
        joint.BATCH,
        [
            label,
            limit,
            crop,
            ('scratch=$(mktemp -d "$base/trimul.XXXXXXXX")\n', "", 1),
            ('profiling.tpf_trimul "$scratch"', "profiling.pair_graph", 1),
        ],
    )
    replace(
        folder / "hopper_checks.py",
        joint.READER,
        [
            (original.NAME, NAME, 2),
            files,
            ("768", "384", 2),
            ("import tpf_trimul\n", "import pair_graph\n", 1),
            (
                '"input_sha256"}.intersection',
                '"input_sha256", "records"}.intersection',
                1,
            ),
            (
                'and not (folder / "input.sha256").exists())',
                'and not (folder / "input.sha256").exists()\n'
                '            and not (folder / "input.sha256").is_symlink()\n'
                "            and int(job) > 9219)",
                1,
            ),
            (
                "    require(tpf_trimul.validate(row) is not False)\n    return row",
                "    before = json.dumps(row, sort_keys=True, allow_nan=False)\n"
                "    checked = pair_graph.validate(row)\n"
                "    require(type(checked) is dict)\n"
                "    require(json.dumps(checked, sort_keys=True, "
                "allow_nan=False) == before)\n"
                "    return checked",
                1,
            ),
            (
                "except (ValueError,",
                "except (TypeError, KeyError, ImportError, ValueError,",
                1,
            ),
        ],
    )
    return folder


def _cmd(folder, worker, mode):
    command = original._cmd(folder, worker, mode)
    command[3:5] = [NAME, "384"]
    return command


def manifest(folder, worker="worker-0"):
    prior()
    require(all((folder / n).resolve() == folder / n for n in GUARDS))
    index = "".join(f"{rerun.sha(folder / n)}  {n}\n" for n in GUARDS)
    require(hashlib.sha256(index.encode()).hexdigest() == WRAPPERS)
    for name in FILES:
        src, dst = SOURCE / name, folder / name
        require(
            src.resolve() == src
            and dst.resolve() == dst
            and rerun.sha(src) == rerun.sha(dst)
        )
    dry = subprocess.check_output(
        _cmd(folder, worker, "dry"), cwd=folder.parents[2], text=True
    )
    pin, line = dry.splitlines()
    require(
        re.fullmatch("[a-f0-9]{64}  hopper.sha256", pin)
        and line == f"dry {NAME} 384 {worker}"
    )
    return pin[:64]


def run(folder, worker, mode):
    command = _cmd(folder, worker, mode)
    pin = manifest(folder, worker)
    if mode == "dry":
        print(f"{pin}  hopper.sha256\ndry {NAME} 384 {worker}")
    else:
        subprocess.run([*command, pin], cwd=folder.parents[2], check=True)


_runner = joint._private_runner()
_validate = _runner.validate


def validate(folder, data, job):
    require(type(job) is int and job > 9219)
    return _validate(folder, data, job)


_runner.NAME = NAME
_runner.stage, _runner._cmd = stage, _cmd
_runner.run, _runner.manifest, _runner.validate = run, manifest, validate
_runner.__doc__ = __doc__
emit, main = _runner.emit, _runner.main

if __name__ == "__main__":
    main()
