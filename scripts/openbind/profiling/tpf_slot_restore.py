"""Isolated 60-slot attention restore with fresh byte and gradient references.

Rehearse with worker-N. Use --check before --submit. For a completed campaign,
stream --emit to its staged interpreter and validate locally with --collect JOB.
Pass --share on every command for the separate shared-storage experiment.
"""

import argparse
import inspect
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_slot60 as parent
from scripts.openbind.profiling.hopper_checks import require, unique

VJP = "c78022117d2c0eeaa4ba2ce062c2a70287c2db9becd1b82cb33e588bdcc771cb"
STAGED = "a61b742a0f35f93563f785f94ce605a7388302792c367d63b715413221c83d1a"
ROUTE = "a62cf33cdb3562466ffe799912e58fcb43e32c25f37b2f2ac41f675afbfbd013"
BASE = "aa65f6bd68b11b165646e1ed18e815051a1f5fc08febc96331fe7758c1380151"
TRACE = "7c9e98be9e819504f3ae0a2c34021474307dcbb2bca1d7deabb14073f7634027"
SUITE = "93df09ee84044b7c7b19bcf3a42a50bbf9bf0ae757c063f42a505ad9365c27fd"
EXTRA = {"tpf_slot_vjp.py": STAGED, "tpf_vjp_checks.py": ROUTE}
FILES = (*EXTRA, "rerun.py", "suite.py", "trace_rank.py")
GUARD = """
    from scripts.openbind.profiling import tpf_slot_vjp

    for name, digest in plan["slot_vjp"].items():
        if rerun.sha(Path(tpf_slot_vjp.__file__).with_name(name)) != digest:
            raise ValueError("Unexpected restore helper")
"""


def stage(root):
    folder = parent.stage(root)
    # The joint experiment uses its module name as the signal to build CUDA
    # code. Here we use only its wheel guards and byte comparison functions.
    for source, name, digest in (
        ("tpf_slot_vjp.py", "tpf_slot_vjp.py", VJP),
        ("tpf_joint_route.py", "tpf_vjp_checks.py", ROUTE),
    ):
        src = rerun.HERE / source
        require(src.resolve(strict=True) == src and rerun.sha(src) == digest)
        require(not (folder / name).exists())
        shutil.copy(src, folder / name)
    parent.rewrite(
        folder / "tpf_slot_vjp.py",
        VJP,
        [("import tpf_joint_route as route", "import tpf_vjp_checks as route", 1)],
        STAGED,
    )
    expect = "expected.update(slot_inputs_sha256=SLOT_INPUTS)"
    record = "helpers.append(inputs)"
    parent.rewrite(
        folder / "rerun.py",
        BASE,
        [
            (
                expect,
                expect + f"\n                expected.update(slot_vjp={EXTRA!r})",
                1,
            ),
            (
                record,
                record
                + f"""
                plan.update(slot_vjp={EXTRA!r})
                helpers.extend(HERE / k for k in plan["slot_vjp"])""",
                1,
            ),
        ],
    )
    from textwrap import indent

    parent.rewrite(
        folder / "trace_rank.py",
        TRACE,
        [
            (
                "                        self.kernel_trial = tpf_slot_inputs",
                indent(GUARD + "    self.kernel_trial = tpf_slot_vjp", " " * 20),
                1,
            )
        ],
    )
    parent.rewrite(
        folder / "suite.py",
        SUITE,
        [
            (
                "        validate = tpf_slot_inputs.validate",
                indent(GUARD + "    validate = tpf_slot_vjp.validate", " " * 4),
                1,
            )
        ],
    )
    return folder


def evidence(folder):
    return {file: rerun.sha(folder / file) for file in FILES}


def emit(folder):
    return f"""
import json,sys
from pathlib import Path
from scripts.openbind.profiling import rerun
INPUTS = {parent.INPUTS!r}
OBSERVER = {parent.OBSERVER!r}
expected = {evidence(folder)!r}
{inspect.getsource(parent.require)}
{inspect.getsource(parent.proof)}
try:
    root = Path.cwd()
    here = Path(rerun.__file__).resolve().parent
    require(here == root / "candidate/src/scripts/openbind/profiling")
    require(all(rerun.sha(here / f) == d for f,d in expected.items()))
    rows = proof(root, sys.argv[1])
    print(json.dumps(rows,allow_nan=False))
except Exception as exc:
    tb = exc.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    name = tb.tb_frame.f_code.co_name
    sys.exit("Invalid restore proof in %s at %d" % (name,tb.tb_lineno))
"""


CHECK = """
import json, sys
from scripts.openbind.profiling import tpf_slot_vjp as vjp
for row in json.load(sys.stdin):
    vjp.validate(row)
print(json.dumps(vjp.EXTRA))
"""


def collect(folder, rows, job):
    require(type(job) is int and job > 9667 and type(rows) is list and len(rows) == 40)
    expected = json.loads(
        subprocess.check_output(
            [sys.executable, "-BS", "-c", CHECK],
            cwd=folder.parents[2],
            input=json.dumps(rows, allow_nan=False),
            stderr=subprocess.PIPE,
            text=True,
        )
    )
    base = [
        {
            k: v
            for k, v in row.items()
            if k not in expected and k != "min_vjp_free_bytes"
        }
        for row in rows
    ]
    result = parent.collect(folder, base, job)
    result.update(per_rank_update=rows, restore_sources=evidence(folder))
    for field, n in expected.items():
        require(all(r[field] == n for r in rows))
        result["totals"][field] = len(rows) * n
    result["memory"]["min_vjp_free_bytes"] = min(r["min_vjp_free_bytes"] for r in rows)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node", nargs="?")
    cli.add_argument("--share", action="store_true")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--collect", type=int)
    mode.add_argument("--emit", action="store_true")
    args = cli.parse_args()
    if args.share:
        from scripts.openbind.profiling import tpf_slot_alias as variant
    else:
        variant = sys.modules[__name__]
    with tempfile.TemporaryDirectory() as tmp:
        folder = variant.stage(Path(tmp) / "trial")
        if args.emit or args.collect is not None:
            if args.node:
                cli.error("No worker expected offline")
            if args.emit:
                print(variant.emit(folder))
            else:
                rows = json.load(sys.stdin, object_pairs_hook=unique)
                result = variant.collect(folder, rows, args.collect)
                print(json.dumps(result, indent=2, allow_nan=False))
            return
        if not re.fullmatch("worker-([0-9]|10)", args.node or ""):
            cli.error("Expected worker-N")
        cmd = [
            sys.executable,
            "-BS",
            str(folder / "rerun.py"),
            *parent.PROBES["inputs"],
            "--experiment",
            "stack-compile",
            "--candidate-backend",
            "turbo",
            "--shared-prefetch",
            "8",
            "--turbo-runtime",
            "8399",
            "--crop",
            "768",
            "--node",
            args.node,
        ]
        if args.submit or args.check:
            if args.share:
                from scripts.openbind.profiling.tpf_slot_pair_prepare import (
                    verified_window,
                )

                verified_window()
            cmd.append("--check" if args.check else "--submit")
        subprocess.run(cmd, cwd=folder.parents[2], check=True)


if __name__ == "__main__":
    main()
