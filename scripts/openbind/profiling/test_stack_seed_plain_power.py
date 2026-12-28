"""Check the eight-rank export and reconcile synthetic seed-43 power windows."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import stack_seed_plain_power as power
from scripts.openbind.profiling import test_stack_seed_plain


class PlainPower(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        spec = power.SPEC
        pair, blocks = test_stack_seed_plain.fixture(spec.jobs)
        self.data = dict(version=1, columns=power.boards.power.HEADER["columns"])
        for i, role in enumerate(spec.roles):
            arm = pair[role]
            t, w, g = arm["seconds_per_update"], 500 + 10 * i, 91 + i
            self.data[role] = [
                [[5, 3 + i, 1, i, t, w * t, w, g] for _ in range(180)] for _ in range(8)
            ]
            arm["telemetry"].update(gpu=g, watts=w, joules=w * t * 1440)
            arm["power"].update(
                samples=7200,
                intervals=7192,
                full_gpu=(3 + i) * 1440,
                near_limit=1440,
                full_near_limit=i * 1440,
                updates_near=0,
                mean_counter_w=w,
                max_update_w=w,
            )
        self.data["timing"] = power.boards.digest(pair)
        self.pin = power.boards.digest(self.data)
        self.blocks = self.root / (spec.timing + "-blocks.json")
        self.blocks.write_text(json.dumps(blocks))
        (self.root / (spec.timing + ".json")).write_text(json.dumps(pair))
        self.enterContext(patch.object(power.card, "ROOT", self.root))
        self.enterContext(patch.object(power, "MATRIX", ""))

    def cli(self, mode):
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["reader", mode]),
            patch.object(sys, "stdin", io.StringIO(json.dumps(self.data))),
            redirect_stdout(output),
        ):
            power.main()
        return output.getvalue()

    def test_export(self):
        code = self.cli("--emit")
        compile(code, "reader", "exec")
        self.assertIn("import stack_seed_pair as pair", code)
        self.assertIn('attempt(root, "candidate", key)', code)
        self.assertIn("JOBS=(9939, 9940)", code)
        self.assertIn(f"DRAWS={power.boards.DRAWS43!r}", code)
        self.assertIn(self.data["timing"], code)
        root = self.root / power.CAMPAIGN
        root.mkdir()
        plan = power.trial.build(root)
        self.assertEqual(plan["manifests"]["candidate/helpers"], power.HELPERS)
        reader = root / "candidate/src" / power.trial.reader.TOOL
        self.assertEqual(power.trial.rerun.sha(reader), power.READER)
        # A dry snapshot has no training logs. A changed helper must fail
        # before the reader reaches that missing observation.
        for expected in ("Invalid observation", "Invalid timing campaign"):
            if expected == "Invalid timing campaign":
                reader.write_text("")
            result = subprocess.run(
                [sys.executable, "-BS", "-"],
                cwd=root,
                env={"PYTHONPATH": "candidate/src"},
                input=code,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
            self.assertIn(expected, result.stderr)
            self.assertNotIn(str(root), result.stderr)

    def test_candidate(self):
        for mode in ("--check", "--report"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.cli(mode)
        self.assertEqual(self.cli("--candidate-digest"), self.pin + "\n")
        with patch.object(power, "MATRIX", self.pin):
            self.assertEqual(json.loads(self.cli("--check")), self.data)
            report = self.cli("--report")
            for count in (180, 49, 39, 53):
                self.assertIn(f"{count}/{count}", report)
            self.assertIn("91.00 → 92.00 | 500.0 → 510.0", report)
            self.assertIn("60.0 → 80.0 | 0.0 → 20.0", report)
            self.assertIn("+341.1 | +341.1 | +125.4 | +215.6", report)
            self.data["fused"][1][0][2] += 1
            self.data["fused"][1][1][2] -= 1
            self.data["fused"][1][1][3] -= 1
            self.data["fused"][1][0][3] += 1
            with self.assertRaises(ValueError):
                self.cli("--candidate-digest")

    def test_bad_windows(self):
        cell = self.data["original"][0][0]
        for k, v in ((0, True), (1, 2), (3, 1), (4, 10), (5, 0), (6, 450), (7, 93)):
            old, cell[k] = cell[k], v
            with self.subTest(field=k), self.assertRaises(ValueError):
                power.check(self.data, candidate=True)
            cell[k] = old
        blocks = power.card.read(self.blocks)
        blocks["rank_seconds"][1][-1][-1] += 1
        self.blocks.write_text(json.dumps(blocks))
        with self.assertRaises(ValueError):
            power.check(self.data, candidate=True)


class Published(unittest.TestCase):
    def test_receipt(self):
        if not power.MATRIX:
            self.skipTest("Power receipt pending")
        path = power.card.ROOT / (power.SPEC.panel + "-power.json")
        data = power.card.read(path)
        self.assertEqual(power.check(data), power.MATRIX)
        self.assertIn("All", power.report(data))
