"""Exercise board alignment and the stdin reader using local CPU receipts."""

import copy
import json
import subprocess
import sys
import unittest

from scripts.openbind.profiling import stack_power_adds as reader
from scripts.openbind.profiling import test_stack_receiver_variation as variation
from scripts.openbind.profiling.test_graph_depth import replaced
from scripts.openbind.profiling.test_observations import fixture


class Timing(unittest.TestCase):
    def test_sensor_edges_and_simultaneity(self):
        record = fixture()
        for row in record["samples"]:
            row.update(limit_w=700, gpu=100, watts=630)
        # End of warmup is t=42, next two updates are [42,44) and [44,46).
        record["samples"][21].update(t=42, watts=629.999)
        record["samples"][22].update(t=44, gpu=99.999)
        matrix = reader.cells(record)
        self.assertEqual(len(matrix), 180)
        self.assertEqual(matrix[0][:4], [1, 1, 0, 0])
        self.assertEqual(matrix[1][:4], [1, 0, 1, 0])
        self.assertEqual(matrix[2][:4], [1, 1, 1, 1])
        self.assertEqual(matrix[0][4:6], [2, 200])
        self.assertAlmostEqual(matrix[0][6], 629.9995)
        record["samples"][3].update(limit_w=690)
        with self.assertRaises(ValueError):
            reader.cells(record)

    def test_balancing_duration_and_missing_samples(self):
        a = [1, 1, 1, 1, 1.0, 600.0, 610.0, 100.0]
        b = [3, 3, 0, 0, 3.0, 1800.0, 510.0, 100.0]
        zero = [0, 0, 0, 0, 2.0, 1000.0, 500.0, 99.0]
        total = reader._totals([a, b])
        self.assertEqual(total["full_near_pct"], 25)
        self.assertEqual(total["counter_w"], 600)
        self.assertEqual(total["watts"], 535)
        runs = [
            dict(job=spec.job, board_updates=[[a, b] * 90 for _ in range(8)])
            for spec in reader.RUNS
        ]
        runs[-1]["board_updates"][0][0] = zero
        report = reader._report(runs)
        self.assertEqual(report["common_sampled_updates"], 179)
        profile = report["runs"][0]["balanced"]
        self.assertAlmostEqual(profile["full_near_pct"]["mean"], 100 * 89 / 179)
        self.assertEqual(profile["full_near_pct"]["board_sd"], 0)
        self.assertGreater(profile["full_near_pct"]["update_sd"], 49)
        self.assertEqual(profile["counter_w"]["mean"], 600)
        pair = report["contrasts"][1]
        self.assertEqual(pair["full_near_pct"]["mean"], 0)
        self.assertAlmostEqual(pair["counter_w"]["mean"], -100 / 1440)


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Private(variation.StageTest):
            @classmethod
            def prepare_head(cls):
                pass

            @classmethod
            def prepare_joint(cls):
                pass

        cls.addClassCleanup(Private.doClassCleanups)
        Private.setUpClass()
        cls.fixture = Private
        cls.root, cls.stage = Private.root, Private.stage
        for spec in reader.power.RUNS:
            root = cls.stage / "profiling" / ("repeat-" + spec.campaign)
            folder = reader.power.compare_runs.attempt(root, spec.side, spec.key)
            (folder / "node").write_text("worker-10" if spec.group == 1 else "worker-6")
        cls.source = subprocess.check_output(
            [sys.executable, "-BS", "-m", reader.__name__, "--emit"], text=True
        )
        result = Private.command(cls.source)
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.report = json.loads(result.stdout)

    def test_stream_and_alignment(self):
        result = reader.validate(self.report, self.root)
        self.assertIs(result, self.report)
        runs = result["runs"]
        self.assertEqual([r["job"] for r in runs], [9390, 9491, 9518, 9519, 9588, 9589])
        self.assertEqual([r["batched"] for r in runs], [1, 1, 0, 0, 1, 1])
        self.assertEqual([r["fused"] for r in runs], [0, 0, 0, 1, 0, 1])
        self.assertEqual([r["group"] for r in runs], [1, 2, 1, 1, 1, 1])
        self.assertEqual(result["common_sampled_updates"], 180)
        for run in runs:
            # The 9390 fixture rotates rank order. Anonymous slots stay fixed.
            self.assertEqual(run["boards"][0]["counter_w"], 600)
            self.assertEqual(run["boards"][7]["counter_w"], 642)
            self.assertEqual(run["boards"][3]["full_near_limit"], 0)
            self.assertEqual(run["pooled"]["counter_w"], 621)
            self.assertGreater(run["balanced"]["counter_w"]["board_sd"], 10)
            self.assertEqual(run["balanced"]["counter_w"]["update_sd"], 0)
        for pair in result["contrasts"]:
            self.assertNotIn(9491, (pair["left"], pair["right"]))
            self.assertEqual(pair["counter_w"]["board_means"], [0.0] * 8)
        self.assertNotRegex(
            json.dumps(result),
            r"private|worker-|device|repeat-|sha256|rank-|[0-9a-f]{64}",
        )

    def test_matrix_and_summary_tampering(self):
        for change in (
            lambda r: r["runs"][0]["board_updates"].reverse(),
            lambda r: r["runs"][-1]["board_updates"][0][1].__setitem__(3, 1000),
            lambda r: r["runs"][-1]["board_updates"][0][0].__setitem__(5, float("nan")),
            lambda r: r["runs"][0]["board_updates"][0].pop(),
            lambda r: r["runs"][0]["board_updates"][0][0].__setitem__(3, False),
            lambda r: r["runs"][1].update(group=1),
            lambda r: r["runs"][-1].update(job=9588),
            lambda r: r["runs"][-1]["pooled"].update(counter_w=999),
            lambda r: r["contrasts"][0].update(private=1),
        ):
            bad = copy.deepcopy(self.report)
            change(bad)
            with self.assertRaises(ValueError):
                reader.validate(bad, self.root)

    def test_sources_and_placement(self):
        for before, after in (
            ('"receiver_loop": true', '"receiver_loop": false'),
            ('"fused": 76800', '"fused": 0'),
            ('"first_clip_calls": 1', '"first_clip_calls": true'),
        ):
            with (
                replaced(self.root / "stack-loop-adds-768-pair.json", before, after),
                self.assertRaises(ValueError),
            ):
                reader.validate(self.report, self.root)
        folder = reader.power.compare_runs.attempt(
            self.fixture.adds, "candidate", "candidate-adds-fused"
        )
        with replaced(folder / "node", "worker-10", "worker-6"):
            result = self.fixture.command(self.source)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
