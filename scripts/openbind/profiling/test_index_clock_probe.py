"""Exercise the full anonymous 768 prefix reader with eight synthetic clocks."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_clock_probe as probe
from scripts.openbind.profiling import rerun, test_phase_probe
from scripts.openbind.profiling.test_aux_queue_clock import example
from scripts.openbind.profiling.test_graph_depth import replaced, write


def spans(rank):
    r = example(rank)
    rows = []
    for s in r["spans"]:
        rows.append(s)
        if s["label"] == "post_rollout":
            rows.append(
                dict(
                    step=s["step"],
                    label="index_call",
                    host_ns=[s["host_ns"][0] + 10**7, s["host_ns"][1] - 10**7],
                    cuda_ms=[s["cuda_ms"][0] + 10.0, s["cuda_ms"][1] - 10.0],
                )
            )
    r["spans"] = rows
    return r


class IndexTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        tools = probe.stage(folder / "pilot")
        cls.tools = tools
        cls.reader = probe.emit()

        class Fixture(test_phase_probe.AuxiliaryProbeTest):
            clock = staticmethod(spans)
            command = probe.command(tools, "worker-7")

        cls.addClassCleanup(Fixture.doClassCleanups)
        with (
            patch.object(rerun, "HERE", tools),
            patch.object(rerun, "ROOT", tools.parents[2]),
        ):
            Fixture.setUpClass()
        cls.case = Fixture
        (Fixture.attempt / "run").write_text(str(Fixture.run_dir))
        write(
            Fixture.attempt / "prefix.json",
            dict(first=201, last=244, ranks=8, matched=352),
        )
        (Fixture.attempt / "partial-verified").touch()

    def read(self, job=100):
        return subprocess.run(
            [sys.executable, "-BS", "-", str(job)],
            cwd=self.case.root,
            env=self.case.env,
            input=self.reader,
            text=True,
            capture_output=True,
        )

    def test_stage(self):
        dry = probe.rehearsal(self.tools, "worker-7")
        self.assertIn(probe.HELPERS, dry)
        self.assertIn('"index_call"', (self.tools / "trace_rank.py").read_text())
        self.assertEqual(rerun.sha(rerun.HERE / "trace_rank.py"), probe.TRACE)
        self.assertEqual(rerun.sha(rerun.HERE / "phase_clock.py"), probe.CLOCK)
        with self.assertRaises(ValueError):
            probe.command(self.tools, "worker-8,worker-9")

    def test_export(self):
        result = self.read()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(str(self.case.root), result.stdout)
        self.assertNotIn('"host_ns"', result.stdout)
        data = json.loads(result.stdout)
        self.assertEqual(data["job"], 100)
        # Job 100 belongs to the offline rehearsal only.
        with self.assertRaises(ValueError):
            probe.validate(data, 100)
        data["job"] = 9999
        self.assertEqual(probe.validate(data, 9999), data)
        self.assertEqual(data["sensitivity"]["hold"], 0)
        self.assertAlmostEqual(data["index_call"]["seconds"], 0.14 * 192)
        self.assertIn("140.00", probe.report(data))
        for k, v in (
            ("job", 9998),
            ("verified_draws", 351),
            ("compiled_calls", True),
            ("rank_updates", 192.0),
            ("limit_w", 600),
            ("index_call", data["index_call"] | dict(seconds=1.0)),
            ("total", data["total"] | dict(samples=0)),
            ("other", 0),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                probe.validate(data | {k: v}, 9999)
        swapped = copy.deepcopy(data)
        swapped["sensitivity"]["steps"][0]["host"]["index_call_ns"][0] = 0
        with self.assertRaises(ValueError):
            probe.validate(swapped, 9999)

    def test_corruption(self):
        obs = self.case.obs
        for path, old, new in (
            (obs / "phase-00003.json", '"index_call"', '"loss"'),
            (obs / "gpu-00002.json", '"rank": 2', '"rank": 3'),
            (self.case.root / "plan.json", probe.HELPERS, "1" * 64),
        ):
            with self.subTest(path=path), replaced(path, old, new):
                self.assertNotEqual(self.read().returncode, 0)
        self.assertNotEqual(self.read(101).returncode, 0)
