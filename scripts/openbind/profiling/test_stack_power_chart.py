"""Check the offline heatmap against its six measured runs."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import stack_power_chart as chart


class PowerChartTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = chart.report()
        cls.runs = json.loads((chart.ROOT / chart.RECEIPT).read_bytes())["runs"]

    def test_portable_output_and_local_links(self):
        cli = subprocess.check_output(
            [sys.executable, "-BS", "-m", chart.__name__], text=True
        )
        self.assertEqual(cli, self.page + "\n")
        published = chart.ROOT / "power-repeat.html"
        if published.exists():
            self.assertEqual(cli, published.read_text())
        self.assertNotRegex(
            cli, r"(?i)<script|https?://|src=|@import|url\(|sha256|repeat-|worker-"
        )
        links = re.findall('href="([^"]+)"', cli)
        self.assertEqual(
            links, ["scorecard.html", "../../hopper-plan.md", chart.RECEIPT]
        )
        # The runner-only archive carries the numeric evidence and generators.
        if published.exists():
            for href in links:
                self.assertTrue((chart.ROOT / href).is_file())

    def test_accessible_choices_and_groups(self):
        self.assertEqual(self.page.count('name="metric"'), len(chart.METRICS))
        self.assertEqual(self.page.count(" checked>"), 1)
        self.assertEqual(self.page.count('scope="rowgroup"'), 2)
        self.assertEqual(self.page.count('scope="row"'), 6)
        self.assertEqual(
            re.findall(r"Job ([0-9]+)", self.page),
            ["9358", "9390", "9518", "9519", "9490", "9491"],
        )
        for i, m in enumerate(chart.METRICS):
            self.assertIn(f'<label for="v{i}">{m.name}</label>', self.page)
            self.assertIn(f'aria-describedby="note{i}"', self.page)
            self.assertIn(f"#v{i}:checked~.chart .m{i}", self.page)
            self.assertEqual(self.page.count(f'<span class="m{i} c'), 48)
            self.assertEqual(self.page.count(f'<span class="m{i}">'), 6)
        self.assertIn("focus-visible", self.page)

    def test_units_and_denominators(self):
        first = self.runs[0]
        b = first["boards"][0]
        metrics = {m.key: m for m in chart.METRICS}
        for name, expected in {
            "full_gpu": 100 * 681 / 887,
            "full_near_limit": 100 * 243 / 887,
            "near_limit": 100 * 261 / 887,
            "intervals_near": 100 * 163 / 886,
            "counter_w": 541.9643067033878,
            "power_cap_samples": 3,
            "p95_w": 680.6519,
            "temp": 68.44890285474295,
            "gpu": 91.84031771906997,
        }.items():
            self.assertAlmostEqual(chart._value(metrics[name], b), expected)
        self.assertAlmostEqual(
            chart._value(metrics["counter_w"], first, True), 506.7498218799127
        )
        self.assertAlmostEqual(
            chart._value(metrics["full_near_limit"], first, True), 100 * 791 / 7103
        )
        for marker in (
            "11.14%",
            "4.71%",
            "6.79% and 6.52%",
            "2.10% and 2.80%",
            "1, 5, 8 and 4",
            "0 of 8,640",
            "22 of 42,105",
            "454.6",
            "454.3",
        ):
            self.assertIn(marker, self.page)

    def test_reject_invalid_aggregate_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / chart.RECEIPT
            raw = (chart.ROOT / chart.RECEIPT).read_text()
            path.write_text('{"version":1,' + raw.lstrip()[1:])
            with self.assertRaises(ValueError):
                chart.report(Path(tmp))
            row = json.loads(raw)
            row["runs"][0]["boards"][0]["full_near_limit"] -= 1
            path.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                chart.report(Path(tmp))
        a, b = ([r for r in self.runs if r["group"] == i] for i in (1, 2))
        with (
            patch.dict(a[1], boards=list(reversed(a[1]["boards"]))),
            self.assertRaises(ValueError),
        ):
            chart._findings(a, b)


if __name__ == "__main__":
    unittest.main()
