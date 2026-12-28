"""Rehearse one 16-rank seed-43 optimizer smoke after the plain smoke passes.

Use two worker names for the local rehearsal. The five-update comparison
resumes 8529 directly and checks the independent CPU audit 9673. After the
job, pipe --emit to PYTHONPATH=candidate/src python3 -BS - JOB from its root.
The observer copies optimizer state and gives no timing evidence.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack16_seed_smoke as smoke
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_seed_stage import replace_once

ENTRY = "stack16_optimizer_smoke.py"
SOURCE = "d9e451d2b58ea079dc34636b60b7a93a5354000658a5e240fcdfa54b818fbd9f"
PREPARE = "32006d5e00dc3454d87bdf705b750fbe425f06c0fd93287dd6ad296b522c46b3"
PREFIX = "fb5a1c795f981d633b2b09542e7baa4422a2cac6089685a4703319436d13c911"
READER = "d3bfb8fc32cf7ef5adeb311c92b17460ca1fb4ee659d691974032af574ce4121"


def reader():
    """Retain the original full optimizer checks with the two new helper pins."""
    source = rerun.HERE / ENTRY
    helper = rerun.HERE / "zip16_receive_prepare.py"
    require(
        source.resolve(strict=True) == source
        and helper.resolve(strict=True) == helper
        and rerun.sha(source) == SOURCE
        and rerun.sha(helper) == PREPARE
    )
    text = replace_once(source.read_text(), smoke.reader.SOURCE, smoke.reader.READER)
    text = replace_once(
        text,
        "0d341558aca8c6a33ba51077bbe947ca10d41957f13f908bc674eb595ff02eaa",
        PREFIX,
    )
    # The original builder imports just this replacement helper from the ZIP
    # suite. Keep its count checks without importing the other campaign tools.
    change = helper.read_text()
    change = change[change.index("def change(") : change.index("def handoff(")]
    line = "    from scripts.openbind.profiling.zip16_receive_prepare import change\n\n"
    require(text.count(line) == 2)
    text = replace_once(
        text.replace(line, ""), "def _install(", change + "def _install("
    )
    compile(text, ENTRY, "exec")
    require(hashlib.sha256(text.encode()).hexdigest() == READER)
    return text


def _check(folder):
    pins = {
        ENTRY: READER,
        "stack16.py": smoke.reader.READER,
        "rerun.py": "a800276cf2c8890a9e528ce3dda10a1536a457285e6fc89e0f78a311c120e113",
        "prefix.py": "87a4a9a97ebff35b811c75df259616bcf3c45dd1c10bd1e48d222b9a5f466ac0",
        "launch.sh": "3d1e4300416727957833c103a00e0bed62ac5fea38671e83f4e83e86ce5b7da7",
        "run_pair.sh": (
            "892a096ae6e4adcce4c9ae37c9fee7f92d843b7a50a63724486deda86b78451b"
        ),
        "suite.py": "a209ef2efbd0ed1c8b7d02a239bdc8b4929df4161d18e96247ee0299b93fb414",
    }
    require(folder != rerun.HERE)
    for name, digest in pins.items():
        path = folder / name
        require(path.resolve(strict=True) == path and rerun.sha(path) == digest)


def stage(root):
    folder = smoke.stage(Path(root))
    with (folder / ENTRY).open("x") as target:
        target.write(reader())
    _check(folder)
    return folder


def launch(folder, nodes, action, receipt=smoke.PILOT):
    require(
        len(nodes) == 2
        and len(set(nodes)) == 2
        and all(re.fullmatch(r"worker-([0-9]|10)", n) for n in nodes)
        and action in ("dry", "check", "submit")
    )
    _check(folder)
    cmd = [
        sys.executable,
        "-BS",
        str(folder / "rerun.py"),
        "--stack-16",
        "--stack-16-optimizer",
        "--candidate-smoke",
        "--experiment",
        "stack-compile",
        "--candidate-backend",
        "turbo",
        "--turbo-runtime",
        "8399",
        "--shared-prefetch",
        "8",
        "--crop",
        "768",
        "--node",
        ",".join(nodes),
        "--train-seed",
        "43",
        "--parent-job",
        "8529",
        "--audit-job",
        "9673",
    ]
    if action != "dry":
        require(receipt.resolve(strict=True) == receipt and receipt.is_file())
        smoke.audit.validate(
            json.loads(receipt.read_bytes(), object_pairs_hook=unique), 9673
        )
        cmd.append("--" + action)
    subprocess.run(cmd, cwd=folder.parents[2], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("nodes", nargs="*")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--emit", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    if args.emit:
        if args.nodes:
            cli.error("Use --emit alone")
        sys.stdout.write(reader())
    else:
        if len(args.nodes) != 2:
            cli.error("Expected two workers")
        with tempfile.TemporaryDirectory() as tmp:
            launch(
                stage(Path(tmp) / "optimizer"),
                args.nodes,
                "check" if args.check else "submit" if args.submit else "dry",
            )
