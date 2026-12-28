"""Use local transport stubs to exercise preflight and both single-job submissions."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.test_graph_depth import replaced
from scripts.openbind.profiling.test_stack16 import campaign_fixture, stage_fixture


class ScaleLaunch(unittest.TestCase):
    command = [
        sys.executable,
        "-B",
        str(rerun.HERE / "rerun.py"),
        "--stack-16",
        "--experiment",
        "stack-compile",
        "--candidate-backend",
        "turbo",
        "--crop",
        "768",
        "--shared-prefetch",
        "8",
        "--turbo-runtime",
        "8399",
        "--node",
        "worker-0,worker-1",
        "--parent-job",
        "8433",
        "--audit-job",
        "8432",
    ]

    def test_usage(self):
        for extra in (
            [],
            ["--candidate-smoke", "--stack-loop"],
            ["--candidate-smoke", "--audit-job", "8431"],
            ["--candidate-smoke", "--parent-job", "8051"],
            ["--candidate-smoke", "--per-node", "4"],
            ["--candidate-smoke", "--node", "worker-2,worker-2"],
            ["--matched-screen"],
            ["--candidate-smoke", "--experiment", "loss-compile"],
            ["--candidate-smoke", "--shared-prefetch", "4"],
        ):
            with self.subTest(extra=extra):
                result = subprocess.run(
                    [*self.command, *extra], capture_output=True, text=True
                )
                self.assertEqual(result.returncode, 2, result.stderr)

    def test_staged(self):
        stage = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        ref = stage_fixture(stage)
        _, folder, prior = campaign_fixture(stage, 9410)
        bin_dir = stage / "bin"
        bin_dir.mkdir()
        for name, cmd in {
            "ssh": '[[ ${@: -2:1} == simulated ]] && exec bash -c "${!#}"',
            "sinfo": "echo worker-0 h100:8; echo worker-1 h100:8",
            "sbatch": 'echo "$@" >> "$STAGE/calls"; echo 100',
        }.items():
            exe = bin_dir / name
            exe.write_text("#!/bin/bash\nset -eu\n" + cmd + "\n")
            exe.chmod(0o700)
        (stage / "pilot.env").write_text('STAGE="$PWD"\n')
        env = dict(
            os.environ,
            OF3_HOST="simulated",
            OF3_STAGE=str(stage),
            PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
        )

        def invoke(*args):
            return subprocess.run(
                [*self.command, *args, "--submit"],
                env=env,
                capture_output=True,
                text=True,
            )

        clean = ["--scale-after", str(prior.relative_to(stage))]
        for args, limit, key in (
            (["--candidate-smoke"], "00:20:00", "candidate-smoke"),
            (clean, "01:15:00", "candidate-scale"),
        ):
            result = invoke(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan, _ = json.JSONDecoder().raw_decode(result.stdout)
            rerun.validate_stack16(plan)
            self.assertEqual(plan["case"], key)
            for edits in (
                dict(stack16=1),
                dict(audit_job=8431),
                dict(per_node=4),
                dict(parent_job=8051),
                dict(train_seed=43),
                dict(stack_loop=True),
            ):
                with self.assertRaises(ValueError):
                    rerun.validate_stack16(plan | edits)
            call = (stage / "calls").read_text().splitlines()[-1]
            for marker in (
                "-N2 -n16 --ntasks-per-node=8",
                "prof-turbo-768-" + plan["jobs"][0][2],
                limit,
                "compare turbo 768 parent-native-384-8433 high",
            ):
                self.assertIn(marker, call)
            if key == "candidate-smoke":
                self.check_worker_prefix(stage, call)
        with replaced(ref / "verified.json", rerun.GRAPH_REFERENCE_SHA256, "0" * 64):
            self.assertNotEqual(invoke("--candidate-smoke").returncode, 0)
        (folder / "partial-verified").rename(folder / "unfinished")
        self.assertNotEqual(invoke(*clean).returncode, 0)
        self.assertEqual(len((stage / "calls").read_text().splitlines()), 2)

    def check_worker_prefix(self, stage, call):
        # Run the worker's own argument parsing and prefix selection under
        # nounset, without inheriting shell-local variables from launch.sh.
        job, *args = call.split()[-6:]
        script = Path(job).read_text()
        first = script.index("stage=${1:")
        parser = script[first : script.index("source_run=", first)]
        start = script.index("audit=AUDIT_$crop")
        choose = script[
            start : script.index('python "$ATTEMPT/tools/prefix.py"', start)
        ]
        snippet = (
            "set -euo pipefail\n"
            + parser
            + choose
            + '[[ $audit_dir == "$STAGE/audit-8432" '
            '&& $reference == "$STAGE/$OF3_GRAPH_REFERENCE" ]]'
        )
        for arm, ok in (("turbo", True), ("cueq", False)):
            result = subprocess.run(
                ["bash", "-c", snippet, job, *args],
                capture_output=True,
                text=True,
                env=dict(
                    PATH=os.environ["PATH"],
                    RUN_KEY="candidate-smoke",
                    STOP="205",
                    OF3_AUDIT_RANKS="16",
                    AUDIT_768="audit-8432",
                    ARM=arm,
                    STAGE=str(stage),
                    ATTEMPT=str(Path(job).parent),
                    OF3_GRAPH_REFERENCE=rerun.GRAPH_REFERENCE,
                ),
            )
            self.assertEqual(result.returncode == 0, ok, result.stderr)
