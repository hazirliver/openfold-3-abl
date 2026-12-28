"""Run the mixed LayerNorm diagnostic with the same 40-draw replay as 9690.

worker-N rehearses locally. --check and --submit also require pinned evidence
from the one-H100 screen. Pipe --emit to PYTHONPATH=candidate/src python3 -BS -
JOB inside the private campaign, then pipe its output into --collect JOB.
"""

import argparse
import hashlib
import inspect
import json
import re
import shutil
import sys
import tempfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from textwrap import indent

from scripts.openbind.profiling import bias_norm_mixed as mixed
from scripts.openbind.profiling import bias_norm_prefix as base
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

PREFIX = "6d02e2d6302289e626e00e62db6bd740205d4c9cac52f91c7fc7fb6cd719291f"
ORIGINAL = "11e1a2dffe81b01ba5d1b90776b8b3475eb2c287562a6e9a4324363feba8c049"
FUNCTION = "95453385987750db481a59fefc6f0223e9dadc405ea28d26caa47b916a9c7efe"
LIVE = "ecfd911f5ad5e3fb658ab2e2695d5bbb7e7c1075352cc5510bf59f4b0d6905a3"
RUNNER = "38e3f020f8c8523087d0210d1fbd4231908179f208af31d3c07c750234d87cab"
HELPERS = "9856d80c4d093e475286611bac606d43b0b6b6c20a3909e451d21c873ff96f09"
MANIFEST = "69e5593c82e273c344d7f05c99e7cde23eb69130329e556d4837882fcf64f7b7"
SCREEN = rerun.ROOT / "docs/research/profiling/hopper-20261225/bias-norm-mixed-768.json"
SCREEN_SHA = "0a3abb49f6c333b11036c1ba22469f59a4398617f674f634f5855680e6b80186"

DETACHED = """    class Detached(torch.autograd.Function):
        forward = staticmethod(fn.forward)
        backward = staticmethod(fn.backward.__wrapped__)"""


def function():
    source = inspect.getsource(mixed.mixed_norm)
    require(hashlib.sha256(source.encode()).hexdigest() == FUNCTION)
    return source


def screen():
    """Accept only the archived 8181 comparison for the embedded implementation."""
    function()
    require(
        SCREEN_SHA is not None
        and mixed.MANIFEST == MANIFEST
        and SCREEN.resolve(strict=True) == SCREEN
        and SCREEN.is_file()
    )
    raw = SCREEN.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SCREEN_SHA)
    data = json.loads(raw, object_pairs_hook=unique)
    row = mixed.validate(data, data["job_id"])["records"][0]
    require(row["screen_passed"] is True)
    return data["job_id"]


def adapt(path):
    replace(
        path,
        base.LIVE,
        [
            (DETACHED, indent(function().rstrip(), "    "), 1),
            (
                "return Detached.apply(x, w, b, 1e-5)",
                "return mixed_norm(x, w, b, 1e-5)",
                1,
            ),
        ],
    )
    require(rerun.sha(path) == LIVE)


def stage(root):
    require(rerun.sha(Path(base.__file__)) == PREFIX)
    folder = base.stage(Path(root))
    adapt(folder / "bias_norm_live.py")
    replace(folder / "rerun.py", ORIGINAL, [(base.LIVE, LIVE, 1)])
    require(rerun.sha(folder / "rerun.py") == RUNNER)
    return folder


def _load(path, digest):
    require(path.resolve(strict=True) == path and rerun.sha(path) == digest)
    spec = spec_from_file_location("_mixed_" + path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reader(folder):
    # The existing CLI references these modules and constants by global name.
    # Give it a private namespace so 9690 remains independently reproducible.
    runner = _load(Path(base.__file__), PREFIX)
    runner.live = _load(folder / "bias_norm_live.py", LIVE)
    runner.LIVE, runner.HELPERS = LIVE, HELPERS
    return runner


def launch(folder, node, action):
    if action in ("check", "submit"):
        screen()
    require(rerun.sha(folder / "rerun.py") == RUNNER)
    _reader(folder).launch(folder, node, action)


def _offline(folder):
    path = folder / "bias_norm_live.py"
    shutil.copyfile(Path(base.live.__file__), path)
    adapt(path)
    return _reader(folder)


def emit():
    with tempfile.TemporaryDirectory() as tmp:
        return _offline(Path(tmp)).emit()


def collect(data, job):
    require(type(job) is int and job > 9690)
    with tempfile.TemporaryDirectory() as tmp:
        return _offline(Path(tmp)).collect(data, job)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node", nargs="?")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--emit", action="store_true")
    mode.add_argument("--collect", type=int)
    args = cli.parse_args()
    if args.emit or args.collect is not None:
        if args.node:
            cli.error("Evidence readers take no worker")
        if args.emit:
            print(emit())
        else:
            data = json.load(sys.stdin, object_pairs_hook=unique)
            print(json.dumps(collect(data, args.collect), allow_nan=False, indent=2))
        return
    if not args.node or not re.fullmatch("worker-([0-9]|10)", args.node):
        cli.error("Expected one worker-N")
    action = "check" if args.check else "submit" if args.submit else "dry"
    with tempfile.TemporaryDirectory() as tmp:
        launch(stage(Path(tmp) / "trial"), args.node, action)


if __name__ == "__main__":
    main()
