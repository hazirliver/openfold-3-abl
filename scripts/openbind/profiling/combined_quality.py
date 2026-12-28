"""Prepare the existing four-target checkpoint panel for a verified clean pair.

Run with EMPTY_DIRECTORY CAMPAIGN REPORT. The emitted shell supports dry,
check, submit and read. Use --validate JOB REPORT on the returned JSON.
The on-cluster panel rechecks the staged source, both checkpoints, training
receipts, draw order and trial executable pins before evaluating anything.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import combined_768 as first
from scripts.openbind.profiling import combined_report
from scripts.openbind.profiling import combined_seed43 as second
from scripts.openbind.profiling import tpf_overlap_quality as panel
from scripts.openbind.profiling import tpf_overlap_seed_quality as repeat
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_seed_stage import replace_once


def _bind_core(render, *, patch_pin):
    """Keep the old parent and smoke pins, bind only the training candidate."""

    def updated(*args):
        text = replace_once(
            render(*args), first.rerun.PHASE_CORE, first.stage.smoke.CORE
        )
        if patch_pin:
            text = replace_once(
                text, first.rerun.STACK_PLACEMENT_PATCH, first.stage.smoke.PATCH
            )
        return text

    return updated


def _seed_launcher(*args):
    """Bind the extra receiver and optimizer proof only to the training plan."""
    template = _bind_core(_original_launcher, patch_pin=True)(*args)
    return replace_once(
        template,
        '    if "receiver_loop" in record or record["crop"] != 768: sys.exit(1)',
        """    if record["crop"] != 768: sys.exit(1)
if plan.get("receiver_loop") is not True or plan.get("optimizer_prefix_job") != 10110:
    sys.exit(1)
if "receiver_loop" in result: sys.exit(1)""",
    )


_original_launcher = repeat._launcher


def _stage(root):
    return first.stage.stage(root), first.overlap.PREBUILD


def _snapshot():
    with tempfile.TemporaryDirectory() as tmp:
        tools, prebuild = _stage(Path(tmp).resolve() / "trial")
        _, _, plan = first.prepare(tools, "worker-0")
        return dict(
            plan=first.PLAN,
            helpers=first.HELPERS,
            text=plan["tpf_joint_text"],
            prebuild=prebuild,
        )


def check(data):
    seed = data["seed"]
    require(type(seed) is int and seed in (42, 43) and data["instrumented"] is False)
    require(data["plan_sha256"] == (first.PLAN if seed == 42 else second.PLAN))
    pair = data["pair"]
    reader = panel if seed == 42 else repeat
    require(min(reader.qualification(pair)) > 10110)
    require(combined_report.analyze(data["arms"], pair) == data["summary"])
    return reader, pair


def stage(root, campaign, seed, pair):
    if seed == 43:
        training = SimpleNamespace(
            PLAN=second.PLAN, SNAPSHOT=second.SNAPSHOT, PARENT=second.seed.PARENT
        )
        with patch.multiple(
            repeat,
            training=training,
            _driver=_bind_core(repeat._driver, patch_pin=True),
            _launcher=_seed_launcher,
        ):
            return repeat.build(root, campaign, pair)
    require(seed == 42)
    timing = SimpleNamespace(
        previous=first.overlap.previous,
        audit=first.overlap.audit,
        PLAN=first.PLAN,
        HELPERS=first.HELPERS,
        ROLES=first.overlap.ROLES,
        stage=_stage,
        snapshot=_snapshot,
        validate=first.overlap.validate,
    )
    with patch.multiple(
        panel, pair=timing, _launcher=_bind_core(panel._launcher, patch_pin=False)
    ):
        return panel.stage(root, campaign, pair)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, nargs="?")
    cli.add_argument("campaign", nargs="?")
    cli.add_argument("report", type=Path)
    cli.add_argument("--validate", type=int, metavar="JOB")
    args = cli.parse_args()
    data = json.loads(args.report.read_bytes(), object_pairs_hook=unique)
    reader, pair = check(data)
    if args.validate is None:
        if not args.directory or not args.campaign:
            cli.error("Expected EMPTY_DIRECTORY CAMPAIGN REPORT")
        print(stage(args.directory, args.campaign, data["seed"], pair))
        print(reader.SCRIPT)
    else:
        if args.directory or args.campaign:
            cli.error("Use --validate JOB REPORT")
        result = json.load(sys.stdin, object_pairs_hook=unique)
        print(
            json.dumps(
                reader.validate(result, pair, args.validate), indent=2, allow_nan=False
            )
        )


if __name__ == "__main__":
    main()
