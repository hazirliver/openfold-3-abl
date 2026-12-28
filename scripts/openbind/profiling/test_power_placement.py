"""Checks for the two-node power and placement audit."""

import unittest
from copy import deepcopy
from unittest.mock import patch

from scripts.openbind.profiling import power_placement as boards
from scripts.openbind.profiling.hopper_scorecard import ROOT, read


class Placement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read(ROOT / "power-placement-768.json")

    def test_archived(self):
        text = boards.report(self.data)
        self.assertIn("| 9955 | 16/16 | 0.997 |", text)
        self.assertIn("| 9552 | 0/16 | 0.182 |", text)
        self.assertIn("on the same GPUs had ρ = 0.952", text)
        self.assertIn("on different GPUs had ρ = -0.024", text)
        self.assertIn("1979.97 | 0.222", text)

    def test_validation_without_pins(self):
        with patch.object(boards, "PIN", ""):
            for key in ("joules", "full_near_limit", "sm_mhz"):
                data = deepcopy(self.data)
                data["stats"]["9552"][2][key] += 1
                with self.subTest(field=key), self.assertRaises(ValueError):
                    boards.check(data)
            data = deepcopy(self.data)
            data["stats"]["9955"].reverse()
            with self.assertRaises(ValueError):
                boards.check(data)

    def test_order_and_privacy(self):
        # Exercise the exact definitions emitted for use without local imports.
        code = boards.emit().split("print(json.dumps(export(")[0]
        scope = {}
        exec(code, scope)
        check = scope["placement"]
        ids = {}
        for job, start in zip(
            boards.JOBS, (0, 16, 32, 32, 32, 32, 48, 48), strict=True
        ):
            ids[job] = [f"private-{start + i}" for i in range(16)]
        for job in (9893, 9892):
            ids[job][8:] = ids[9627][8:]
        self.assertEqual(check(ids), self.data["same_rank"])
        for job in (9954, 9552, 9892):
            trial = deepcopy(ids)
            trial[job][0] = trial[9888][1]
            with self.subTest(job=job), self.assertRaises(ValueError):
                check(trial)
        for job in (9893, 9892):
            ids[job].reverse()
        with self.assertRaises(ValueError):
            check(ids)

    def test_overlap_pin(self):
        data = deepcopy(self.data)
        data["same_rank"][-1][-1] = 16
        with self.assertRaises(ValueError):
            boards.check(data)
