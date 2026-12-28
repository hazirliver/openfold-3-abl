"""Exercise both physical job orders on a temporary duplicate of the first pair."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_reverse_power as power


class SavedOrder(unittest.TestCase):
    def test_actual_timing(self):
        root = power.card.ROOT
        path = root / power.old.name(power.SECOND)
        data = power.card.read(path)
        self.assertEqual(power.check(data), power.MATRIX)
        report = power.report(data)
        self.assertIn("**+2.04%**", report)
        self.assertIn("**+1.54%**", report)
        self.assertIn("| All | 133/180 | 6/180 | +198.3 | +184.1 | +177.9", report)
        self.assertIn("90.94 → 92.41 | 498.7 → 505.6 | 74.5 → 77.6", report)
        self.assertEqual(report + "\n", path.with_suffix(".md").read_text())


class Order(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        card, first, second = power.card, power.FIRST, power.SECOND
        for suffix in (
            "-pair.json",
            "-pair-blocks.json",
            "-quality.json",
            "-power.json",
        ):
            name = first.panel + suffix
            data = card.read(card.ROOT / name)
            (self.root / name).write_text(json.dumps(data))
            if suffix == "-pair.json":
                for role, job in zip(second.roles, second.jobs, strict=True):
                    data[role]["job"] = job
                stamp = power.old.boards.digest(data)
            elif suffix == "-pair-blocks.json":
                data["jobs"] = list(second.jobs)
            elif suffix == "-quality.json":
                data["quality_job"] = max(second.jobs) + 1
                for role, job in zip(second.roles, second.jobs, strict=True):
                    data["pairs"][0][role + "_job"] = job
            else:
                self.data = data
                self.data["timing"] = stamp
                continue
            (self.root / (second.panel + suffix)).write_text(json.dumps(data))
        jobs = card.read(card.ROOT / card.ALLOCATIONS)
        elapsed = {
            x["job"]: x["elapsed_s"] for x in jobs["jobs"] if x["job"] in first.jobs
        }
        for a, b in zip(first.jobs, second.jobs, strict=True):
            elapsed[b] = elapsed[a]
        (self.root / card.ALLOCATIONS).write_text(
            json.dumps(
                dict(
                    version=1,
                    jobs=[
                        dict(job=j, elapsed_s=elapsed[j], ranks=8)
                        for j in sorted(elapsed)
                    ],
                )
            )
        )
        self.enterContext(patch.object(card, "ROOT", self.root))
        self.enterContext(patch.object(power, "MATRIX", ""))

    def test_collector(self):
        text = power.emit()
        compile(text, "collector", "exec")
        for snippet in (
            power.reverse.PLAN,
            "JOBS=(9874, 9873)",
            "pair.side(key)",
            "import stack_index_pair as pair",
        ):
            self.assertIn(snippet, text)

    def test_checks(self):
        with self.assertRaises(ValueError):
            power.report(self.data)
        pin = power.check(self.data, candidate=True)
        with patch.object(power, "MATRIX", pin):
            report = power.report(self.data)
            self.assertIn("**+2.34%**", report)
            self.assertIn("**+1.77%**", report)
            self.assertIn("| All | 155/180 | 25/180", report)
            self.assertIn("[9874 → 9873]", report)
            self.assertIn("[9875]", report)
            (self.root / power.SECOND.quality).unlink()
            self.assertNotIn("Δ selection", power.report(self.data))
            cells = self.data["indexed"][7]
            cells[1], cells[2] = cells[2], cells[1]
            with self.assertRaises(ValueError):
                power.check(self.data, candidate=True)
        self.data["control"][1][6][5] += 500
        with self.assertRaises(ValueError):
            power.check(self.data, candidate=True)
