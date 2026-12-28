"""Offline seed-43 optimizer launch, prefix and readback with synthetic receipts."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun, suite, test_stack16
from scripts.openbind.profiling import stack16_seed_optimizer as optimizer
from scripts.openbind.profiling import test_stack16_seed_reader as fixture
from scripts.openbind.profiling.graph_depth import read
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack16_optimizer_smoke import receipts

CLI = [sys.executable, "-BS", "-m", optimizer.__name__]
NODES = ["worker-0", "worker-10"]
JOB = 9752


def campaign(stage, tools):
    """Install the actual overlay before the synthetic training receipts exist."""
    test_stack16.stage_fixture(stage)

    def setup(path, value):
        write(path, value)
        if path.name == "plan.json":
            fixture.install(path.parent)
            subprocess.run(
                [
                    sys.executable,
                    "-BS",
                    "-c",
                    "import sys\n"
                    "from scripts.openbind.profiling "
                    "import stack16_optimizer_smoke as s\n"
                    "root = s.Path(sys.argv[1])\n"
                    "s.adapt(root, s.read(root / 'plan.json'))",
                    path.parent,
                ],
                cwd=tools.parents[2],
                check=True,
            )

    with patch.object(test_stack16, "write", setup):
        root, folder, run = test_stack16.campaign_fixture(stage, JOB)
    _, ref = fixture.pilot(stage, folder, run)
    dispatch = run / "dispatch.json"
    write(dispatch, read(dispatch) | {rerun.CLIP_CALL: 1})
    with patch.dict(os.environ, OF3_AUDIT_RANKS="16"):
        for rank in range(16):
            path = folder / f"rank-{rank}/update-checks.json"
            checks = suite.merge_loop_checks(*receipts(rank))
            pairs = [
                dict(pair, optimizer=check)
                for pair, check in zip(read(path), checks, strict=True)
            ]
            write(path, pairs)
    return root, folder, run, ref


class Optimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.tools = optimizer.stage(base / "checkout")
        cls.stage = base / "pilot"
        cls.root, cls.folder, cls.prefix, cls.ref = campaign(cls.stage, cls.tools)
        cls.reader = subprocess.check_output([*CLI, "--emit"], text=True)

    def test_dry_plan(self):
        output = subprocess.check_output([*CLI, *NODES], text=True)
        plan, _ = json.JSONDecoder().raw_decode(output)
        self.assertEqual(plan, read(self.root / "plan.json"))
        self.assertEqual(plan["jobs"], [["candidate", "candidate-smoke", "markers"]])
        self.assertIs(plan["stack16_optimizer_smoke"], True)
        self.assertEqual(plan["stop"], 205)
        self.assertEqual(plan["expected_calls"][-1], rerun.CLIP_CALL)
        self.assertEqual(plan["patch_sha256"], rerun.STACK_LOOP_PATCH)
        self.assertIn("candidate candidate-smoke 100", output)
        self.assertIn("Local rehearsal only", output)

    def test_guards(self):
        receipt = self.stage / "invalid.json"
        with patch.object(subprocess, "run") as invoke:
            for nodes, action, body in (
                (NODES, "check", '{"audit768":9673}'),
                (NODES, "submit", '{"audit768":9673,"audit768":9673}'),
                (["worker-1", "worker-1"], "dry", "{}"),
                (["worker-11", "worker-0"], "dry", "{}"),
                (NODES, "scale", "{}"),
            ):
                receipt.write_text(body)
                with (
                    self.subTest(nodes=nodes, action=action),
                    self.assertRaises(ValueError),
                ):
                    optimizer.launch(self.tools, nodes, action, receipt)
            with (
                replaced(self.tools / optimizer.ENTRY, "391200", "391201"),
                self.assertRaises(ValueError),
            ):
                optimizer.launch(self.tools, NODES, "dry")
            invoke.assert_not_called()

    def readback(self):
        return subprocess.run(
            [sys.executable, "-BS", "-", str(JOB)],
            cwd=self.root,
            env=dict(PYTHONPATH="candidate/src"),
            input=self.reader,
            text=True,
            capture_output=True,
        )

    def test_emitted_reader(self):
        installed = self.root / "candidate/src" / fixture.TOOLS
        self.assertEqual(rerun.sha(installed / "prefix.py"), optimizer.PREFIX)
        self.assertEqual(rerun.sha(installed / optimizer.ENTRY), optimizer.READER)
        self.assertEqual(
            hashlib.sha256(self.reader.encode()).hexdigest(), optimizer.READER
        )
        result = self.readback()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        for key, value in dict(
            train_seed=43,
            parent_job=8529,
            schedule_job=9130,
            audit_job=9673,
            matched_prefix_heights=80,
            matched_samples=80,
            compiled_calls=2560,
            chunk_checks=80,
            backward_checks=12480,
            optimizer=dict(updates=80, sums=240, ema_fields=391200),
        ).items():
            self.assertEqual(report[key], value, key)
        for private in (str(self.stage), "private", "sha256", "seconds_per_update"):
            self.assertNotIn(private, result.stdout)

    def test_disposable_prefix(self):
        env = dict(
            PAIR_ROOT=str(self.root),
            STAGE=str(self.stage),
            ATTEMPT=str(self.folder),
            MODE="markers",
            RUN_KEY="candidate-smoke",
            SLURM_PROCID="15",
            OUT=".",
            STOP="205",
            FIRST="202",
            LAST="204",
            DETAIL_RANK="0",
            OF3_TRIANGLE_BACKEND="turbo",
            OF3_TRAIN_SEED="43",
            ARM="turbo",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            RUNTIME="8399",
            PARENT="parent-native-384-8529",
            OF3_PER_NODE="8",
            OF3_NODES="2",
            OF3_AUDIT_RANKS="16",
            SLURM_JOB_NUM_NODES="2",
            SLURM_NTASKS="16",
        )
        cmd = [
            sys.executable,
            "-BS",
            "-m",
            "scripts.openbind.profiling.prefix",
            self.prefix,
            self.stage / "audit-9673",
            self.ref,
        ]
        result = subprocess.run(
            cmd,
            cwd=self.root / "candidate/src",
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), read(self.folder / "prefix.json"))

    def test_reject_drift(self):
        checks = self.folder / "rank-15/update-checks.json"
        dispatch = self.prefix / "dispatch.json"
        for path, old, new in (
            (checks, '"samples": 16', '"samples": 8'),
            (checks, '"exact": 1', '"exact": 0'),
            (dispatch, f'"{rerun.CLIP_CALL}": 1', f'"{rerun.CLIP_CALL}": 2'),
            (dispatch, '"turbo_trimul": 600', '"turbo_trimul": 360'),
            (
                self.stage / "audit-9673/rank-00015.jsonl",
                '"height": 15615',
                '"height": 15616',
            ),
            (self.root / "plan.json", '"parent_job": 8529', '"parent_job": 8433'),
            (
                self.prefix / "metrics/rank-00015.jsonl.partial",
                '"recycles": 3',
                '"recycles": 1',
            ),
        ):
            with self.subTest(path=path, old=old), replaced(path, old, new):
                result = self.readback()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn(str(self.stage), result.stderr)


if __name__ == "__main__":
    unittest.main()
