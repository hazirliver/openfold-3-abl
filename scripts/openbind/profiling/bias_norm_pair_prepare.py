"""Build a two-arm probe for the 48 attention-bias normalizations.

Both arms use 200 updates with background delivery. Require the paired
single-GPU screen and the detached five-draw replay before remote checks.
Stage every change in an empty checkout and use the reader in that checkout.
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

from scripts.openbind.profiling import bias_norm_mixed_prefix as mixed
from scripts.openbind.profiling import bias_norm_prefix as prefix
from scripts.openbind.profiling import rerun, tpf_slot60
from scripts.openbind.profiling import tpf_slot_pair_prepare as base
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

READER = "bias_norm_pair.py"
ENTRY = "bias_norm_pair_rank.py"
KEYS = ("candidate-norm-original", "candidate-norm-direct")
BASE_TIMING = "b6728b121b82c7e506fae8d100865a58cb603d5e4084da2dfc84143cd1c7b693"
TIMING = "2ad081a1994ad292be6234a80826214267e9b5153c3ba3fc039e06ea5fcd45dc"
HEAD = "dd2e1780549a1c948458f716a07608351398ac94bac219917d6a9fe078abbaac"
RANK = "1deadc2e65460f785545891b80e2bd93d78875fb5475a2f902706b6889854c99"
RECEIVER = "c6361830af729aa1dfcc00a4d7d2122693f91c8ef43aa5f59cfc6f92563f1aff"
UPSTREAM = "8fac8be040c7f0b54bcc24abb9306c4779f720a729aa9daf2c74efd634f62adf"
DIAGNOSTIC = (
    9696,
    "repeat-0ty5BwWH",
    "smoke",
    "bias-norm-checks.json",
    205,
    "7d3499fd888fb0629d17696e6bfc16dee6767829feafd055cf7c4f316f774d7e",
    "18af4270f63e71ffeee8ec4e2fbac3fadf5f74505a3b9e61d7926de161f0ba2e",
)


def prior(root=base.skip.cost.ROOT):
    def load(name, pin):
        path = root / ("bias-norm-mixed-768" + name + ".json")
        require(
            path.is_file()
            and path.resolve(strict=True) == path
            and rerun.sha(path) == pin
        )
        return json.loads(path.read_bytes(), object_pairs_hook=unique)

    require(mixed.screen() == 9694)
    data = load("-live", UPSTREAM)
    sample = {
        k: data[k]
        for k in (
            "job",
            "observer_sha256",
            "helpers_sha256",
            "native_gradient_checks",
            "compiled_calls",
            "per_rank_update",
        )
    }
    require(mixed.collect(sample, DIAGNOSTIC[0]) == data and data["passed"] is True)


def _copy(folder, name, target=None):
    src = rerun.HERE / name
    out = folder / (target or name)
    require(src.resolve(strict=True) == src and not out.exists())
    shutil.copyfile(src, out)
    return out


def _rank(folder):
    """Use the existing two-arm worker with its tracker replaced before launch."""
    rank = _copy(folder, "stack_head_pair_rank.py", ENTRY)
    text = rank.read_text()
    start = text.index("MODES = ")
    end = text.index("def role(")
    replace(
        rank,
        RANK,
        [
            (
                text[:start],
                '''"""Timed bias normalization on the 48 trunk blocks."""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling.bias_norm_timing import (
    MODES, _require, install, validate,
)

''',
                1,
            ),
            (text[start:end], "", 1),
            ("stack_head_pair", "bias_norm_pair", 2),
            ("candidate-head-", "candidate-norm-", 2),
            ("head_rank_sha256", "norm_rank_sha256", 1),
            ("rerun.head_files(tools, True)", "pair.files(tools)", 1),
            ("head-counts.json", "norm-counts.json", 1),
        ],
    )
    return rerun.sha(rank)


def _reader(folder, digest):
    path = _copy(folder, "stack_head_pair.py", READER)
    text = path.read_text()
    staged = text[text.index("SMOKE = ") : text.index("def validate_plan(")]
    smoke = text[text.index("def _smoke(") : text.index("def coverage(")]
    template = rerun.HERE / "tpf_slot_pair.py"
    require(
        rerun.sha(template)
        == "5a6bdd9f14b6b9a8ff8489a8a22960df8acc10ffdd79b6df71c62920a27ef0bc"
    )
    check = inspect.getsource(base.pair.diagnostics).replace(
        "slot diagnostic", "normalization diagnostic"
    )
    headers = f"""DIAGNOSTICS = {(DIAGNOSTIC,)!r}
TIMING = {TIMING!r}
RECEIVER = {RECEIVER!r}


def fields():
    return dict(
        case="bias-norm-pair",
        jobs=[["candidate", key, "off"] for key in KEYS],
        norm_rank_sha256=RANK,
        norm_timing_sha256=TIMING,
        norm_smoke_job={DIAGNOSTIC[0]},
    )


def files(tools):
    for name, pin in (
        (ENTRY, RANK),
        ("bias_norm_timing.py", TIMING),
        ("receiver_pair.py", RECEIVER),
        ("pair_norm_grad.py", rerun.GRAD_SHA256),
        ("pair_norm_bf16.py", rerun.DIRECT_SHA256),
    ):
        path = tools / name
        require(path.resolve(strict=True)==path and rerun.sha(path)==pin,
                "Changed norm sources")
    require(not (tools / "bias_norm_live.py").exists(),"Diagnostic in timing arm")


"""
    preflight = (
        check
        + """

def preflight(root, stage_dir):
    plan = read(Path(root) / "plan.json")
    stage(root, plan)
    diagnostics(Path(stage_dir).resolve())
    return plan


"""
    )
    replace(
        path,
        HEAD,
        [
            (staged, headers, 1),
            (smoke, preflight, 1),
            (RANK, digest, 1),
            ("stack_head_pair", "bias_norm_pair", 3),
            ("candidate-head-", "candidate-norm-", 3),
            (
                "rerun.head_files(tools, True)",
                'for side in ("baseline","candidate"):\n'
                '        files(root / side / "src/scripts/openbind/profiling")',
                1,
            ),
            ("head-counts.json", "norm-counts.json", 2),
            ("rank-*/head-*.json", "rank-*/norm-*.json", 1),
            ("9530", str(DIAGNOSTIC[0]), 3),
            ("projection", "normalization", 3),
            ("Projection", "Normalization", 2),
        ],
    )


def stage(root):
    folder = tpf_slot60.checkout(Path(root))
    for name in (*base.HELPERS[:6], "bias_norm_timing.py"):
        _copy(folder, name)
    replace(
        folder / "bias_norm_timing.py",
        BASE_TIMING,
        [
            (
                "def install(model, mode):",
                mixed.function() + "\n\ndef install(model, mode):",
                1,
            ),
            (
                "pair_norm_grad.pair_norm_grad, device, 768",
                "mixed_norm, device, 768",
                1,
            ),
        ],
    )
    require(rerun.sha(folder / "bias_norm_timing.py") == TIMING)
    _reader(folder, _rank(folder))
    for filename, (pin, cases, modules, keys) in base.SCAFFOLD.items():
        rules = [
            ("stack-head-pair", "bias-norm-pair", cases),
            ("stack_head_pair", "bias_norm_pair", modules),
            ("candidate-head-original", KEYS[0], keys),
            ("candidate-head-direct", KEYS[1], keys),
        ]
        if filename == "launch.sh":
            rules.extend(
                [
                    ("candidate-head-", "candidate-norm-", 1),
                    (
                        "projection layout timing job",
                        "bias normalization timing job",
                        1,
                    ),
                ]
            )
        elif filename == "run_pair.sh":
            rules.append(
                ("Projection timing pair", "Bias normalization timing pair", 1)
            )
        elif filename == "rerun.py":
            pin = prefix.PINS[filename]
            before = "        if args.turbo_runtime:\n            setup += "
            rules.extend(
                [
                    (
                        "stock and direct Q/K/V stores",
                        "stock and direct bias normalization",
                        1,
                    ),
                    (before, prefix.PLACEMENT + before, 1),
                ]
            )
        replace(folder / filename, pin, rules)
    replace(
        folder / "stack_adds_pair_prepare.py",
        base.ADAPTER,
        [
            ("stack_head_pair", "bias_norm_pair", 3),
            ("stack-head-pair", "bias-norm-pair", 1),
            (
                "e40f4515e6a4070c57dc11165a8abea3d330bbff7fd983cfef0ffff3618e96e6",
                RECEIVER,
                1,
            ),
            (
                '"bias_norm_pair.py", head.ENTRY)',
                '"bias_norm_pair.py", head.ENTRY, "bias_norm_timing.py")',
                1,
            ),
            ("rerun.head_files(HERE, True),", "[],", 1),
        ],
    )
    return folder


def run(worker, mode):
    require(
        re.fullmatch(r"worker-([0-9]|10)", worker)
        and mode in ("dry", "check", "submit")
    )
    if mode != "dry":
        prior()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp) / "check")
        cmd = [
            sys.executable,
            "-BS",
            str(folder / "rerun.py"),
            "--bias-norm-pair",
            "--pairs",
            "1",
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
            worker,
        ]
        if mode != "dry":
            cmd.append("--" + mode)
        subprocess.run(cmd, cwd=folder.parents[2], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    run(args.node, "submit" if args.submit else "check" if args.check else "dry")
