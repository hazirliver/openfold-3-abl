"""CPU replay of 1,440 rank updates using the independent phase clock fixture."""

import copy
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import zip_phase_report as report
from scripts.openbind.profiling import zip_phase_summary as summary
from scripts.openbind.profiling.test_phase_energy import observer
from scripts.openbind.profiling.test_zip_phase_clock import example


def gpu(rank):
    result = observer(rank)
    template = result["samples"][0]
    if not rank:
        template.update(dict.fromkeys(report.observations.HOST, 1))
    result["bounds"] = [[i, i - 198.0] for i in range(200, 401)]
    result["samples"] = [
        dict(template, t=i / 10, mj=50000 * i) for i in range(19, 2022)
    ]
    return result


class TestReport(unittest.TestCase):
    def test_matched_energy_and_skew(self):
        with tempfile.TemporaryDirectory() as d, report.clock.window():
            folder = Path(d).resolve()
            devices = []
            for rank in range(8):
                data = gpu(rank)
                (folder / f"gpu-{rank:05d}.json").write_text(json.dumps(data))
                devices.append(data["device"])
            placement = hashlib.sha256(json.dumps(devices).encode()).hexdigest()
            records = [report.clock.validate(example(rank)) for rank in range(8)]
            samples = {
                i: [dict(valid_tokens=300 + r) for r in range(8)] for i in report.STEPS
            }
            result = report.profile(folder, 100, records, samples, placement)
        self.assertNotIn(devices[0], json.dumps(result, allow_nan=False))
        trial = copy.deepcopy(result)
        trial["job"] = 101
        data = dict(version=1, first=221, last=400, baseline=result, candidate=trial)
        self.assertIn("Jobs 100 and 101", summary.render(data))
        for key in ("samples", "full_and_90pct", "activity_pct", "joules", "watts"):
            trial["total"][key] += 1
            with self.assertRaises(ValueError):
                summary.validate(data)
            trial["total"][key] -= 1
        trial["sync"]["phases"]["wait"]["latest_minus_mean_ms"] += 1
        with self.assertRaises(ValueError):
            summary.validate(data)
        self.assertEqual(result["rank_updates"], 1440)
        total = result["total"]
        self.assertAlmostEqual(total["watts"], 500)
        self.assertAlmostEqual(total["direct_w"], 630)
        self.assertEqual(total["full_and_90pct"], 14400)
        self.assertEqual(total["ms_per_rank_update"], 1000)
        self.assertEqual(result["phases"]["backward"]["ms_per_rank_update"], 180)
        self.assertEqual(result["gc"]["calls"], 128)
        self.assertEqual(result["gc"]["double_tail_ms"], 25)
        self.assertEqual(result["sync"]["latest_max_tokens"], 180)
        self.assertAlmostEqual(result["sync"]["stream"]["mean_ms"], 40)
        self.assertEqual(result["sync"]["phases"]["backward"]["half_cost_ms"], 90)
        self.assertEqual(sum(v["samples"] for v in result["phases"].values()), 14400)

    def test_latest_rank_changes(self):
        # Reducing wait from 100 to 50 ms on the last rank saves only 10 ms.
        group = [
            (0, 100_000_000, Counter(wait=100_000_000)),
            (0, 90_000_000, Counter(backward=90_000_000)),
        ]
        result = report.arrival(group, [2, 1])
        self.assertEqual(result["phases"]["wait"]["half_cost_ms"], 10)
        self.assertEqual(result["phases"]["backward"]["half_cost_ms"], 0)
        self.assertEqual(result["phases"]["backward"]["latest_minus_mean_ms"], -45)

    def test_fail_closed(self):
        with (
            patch.object(report.zip_suffix, "extract", return_value={}),
            self.assertRaisesRegex(ValueError, "phase comparison"),
        ):
            report.extract(Path.cwd(), 100, 101)
        with tempfile.TemporaryDirectory() as d, report.clock.window():
            path = Path(d).resolve() / "gpu-00000.json"
            for key, value in (
                ("rank", 1),
                ("job", "101"),
                ("node", True),
                ("local", 2),
                ("device", "oops"),
            ):
                path.write_text(json.dumps(dict(gpu(0), **{key: value})))
                with self.assertRaisesRegex(ValueError, "identity"):
                    report.sensor(path, 0, 100, example(0))
            for limit in (600, 800):
                data = gpu(0)
                for row in data["samples"]:
                    row["limit_w"] = limit
                path.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "board limit"):
                    report.sensor(path, 0, 100, example(0))
            path.write_text(json.dumps(dict(gpu(2), rank=0, local=0)))
            with self.assertRaises(KeyError):
                report.sensor(path, 0, 100, example(0))
