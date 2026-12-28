"""Confirm saved evidence is read-only and matched ratios are per round."""

import unittest

from scripts.openbind.profiling import hopper_compare as compare
from scripts.openbind.profiling.hopper_report import BASE


def screen(backend="cueq"):
    def run(seconds, peak):
        return dict(
            seconds=seconds,
            tokens=2400 / seconds,
            peak=peak,
            warmup=20 * seconds,
            total=200 * seconds,
        )

    data = {
        "native": [run(10, 24), run(12, 24)],
        backend: [run(8, 25), run(9, 25)],
        "candidate": [run(4, 26), run(12, 27)],
    }
    return dict(
        plan=dict(
            name="trial",
            candidate_backend=backend,
            arms=list(data),
            nodes=1,
            per_node=8,
            crop=384,
            pairs=2,
            shared_prefetch=4,
        ),
        timings=data,
    )


class TestHopperCompare(unittest.TestCase):
    def test_weight_split_across_eligible_targets(self):
        a, b, c, d = sorted(compare.suite.PANEL)
        quality = dict(
            weights=dict(single=2, pair=1),
            metrics=dict(single=dict(targets=[a]), pair=dict(targets=[a, b])),
        )
        ref = {a: dict(single=0, pair=0), b: dict(pair=0), c: {}, d: {}}
        cand = {a: dict(single=0.3, pair=0.6), b: dict(pair=-0.6), c: {}, d: {}}
        actual = compare.contributions(quality, ref, cand, 0.2)
        for target, expected in zip([a, b, c, d], [0.3, -0.1, 0, 0], strict=True):
            self.assertAlmostEqual(actual[target], expected)
        for bad, change in [
            (cand, 0.1),
            ({**cand, c: dict(pair=0)}, 0.2),
            ({**cand, b: dict(pair=float("nan"))}, 0.2),
            ({a: cand[a]}, 0.2),
        ]:
            with self.assertRaises(ValueError):
                compare.contributions(quality, ref, bad, change)

    @unittest.skipUnless((BASE / "1x8/comparison.json").exists(), "Archive unavailable")
    def test_archived_suite_unchanged(self):
        root = BASE / "1x8"
        chart = root / "comparison.md"
        modified = chart.stat().st_mtime_ns
        result = compare.render(compare.load(root))
        self.assertEqual(chart.stat().st_mtime_ns, modified)
        self.assertIn("| Native | 1 | 8.0115 | 342.8 | 160.1 | 1602.1 |", result)
        self.assertIn("| 368.7 | 82.9% | 1195.6 |", result)
        self.assertEqual(result.count("| Native | 1 | 1.0621× | 1.0050× |"), 1)
        self.assertIn("exploratory", result)
        self.assertIn("3,605 / 5,747 | 21.2% | 45.7%", result)
        self.assertIn("Weighted selection", result)

    def test_backend_relative_validation_and_tails(self):
        report = screen()
        report["plan"]["seeds"] = [0]
        report["quality"] = dict(
            selection=dict(native=0.9, cueq=0.8, candidate=0.81), metrics={}
        )
        report["curves"] = {
            f"{arm}-{i}": dict(
                max_rank_s=[500] * 20 + list(range(1, 181)),
                lr=[0.0003] * 200,
                valid_tokens=[2400] * 200,
                loss=[1.0] * 199 + [1.01 if arm == "candidate" else 1.0],
                grad_norm=[1.0] * 200,
            )
            for arm in ("cueq", "candidate")
            for i in (1, 2)
        }
        text = compare.render(report)
        self.assertIn("| 90.000 | 171.000 | 1.000050 | 0.000050 | 0.010000 |", text)
        self.assertIn("| 0.800000 | 0.810000 | +0.010000 |", text)
        report["curves"]["candidate-2"]["valid_tokens"][10] += 1
        with self.assertRaisesRegex(ValueError, "Unmatched tokens"):
            compare.render(report)

    def test_matched_ratios_and_shared_prefetch(self):
        for backend, label in (("cueq", "cuEq"), ("turbo", "TPF both")):
            with self.subTest(backend):
                text = compare.render(screen(backend))
                self.assertIn(f"| {label} | 1 | 2.0000× |", text)
                self.assertIn(f"| {label} | 2 | 0.7500× |", text)
                self.assertIn(
                    f"| {label} | Median | 1.3750× | 1.3750× | "
                    "+0.5000 | +100.0 | +1.500 |",
                    text,
                )
                self.assertIn("| Native | Median | 1.7500× |", text)
                self.assertIn("All arms use ordered prefetch depth 4", text)
                self.assertIn("GPU telemetry was unavailable", text)

    def test_evaluation_seeds_use_each_control(self):
        report = screen("turbo")
        report["plan"].update(also_cueq=True, seeds=[0, 1], train_seed=43)
        report["plan"]["arms"].append("cueq")
        report["timings"]["cueq"] = report["timings"]["turbo"]
        report["quality"] = dict(
            selection=dict(native=0.9, turbo=0.80, cueq=0.82, candidate=0.81),
            metrics={},
        )
        report["by_seed"] = {
            0: dict(native=0.9, turbo=0.79, cueq=0.80, candidate=0.83),
            1: dict(native=0.9, turbo=0.81, cueq=0.84, candidate=0.79),
        }
        text = compare.render(report)
        self.assertIn("Training seed 43.", text)
        self.assertIn("Change vs TPF both | Change vs cuEq", text)
        self.assertIn(
            "| Mean | 0.800000 | 0.820000 | 0.810000 | +0.010000 | -0.010000 |", text
        )
        self.assertIn(
            "| 1 | 0.810000 | 0.840000 | 0.790000 | -0.020000 | -0.050000 |", text
        )
        report["by_seed"][1]["cueq"] = 0.8
        with self.assertRaisesRegex(ValueError, "Evaluation seed scores"):
            compare.render(report)

    def test_active_time_uses_each_ranks_clock(self):
        run = dict(
            timed=dict(watts=333, gpu=75),
            gpus=[dict(gpu=100, seconds=10), dict(gpu=50, seconds=8)],
        )
        data = dict(plan=dict(observe=True), observations=dict(runs={"turbo-1": run}))
        self.assertEqual(compare.sensors(data, "turbo-1", 2), "333.0 | 75.0% | 7.0")
        with self.assertRaises(ValueError):
            compare.sensors(data, "turbo-1", 3)

    def test_candidate_only_prefetch(self):
        data = screen()
        del data["plan"]["shared_prefetch"]
        data["plan"]["experiment"] = "prefetch-8"
        self.assertIn(
            "Only the candidate uses ordered prefetch depth 8", compare.render(data)
        )

    def test_invalid_comparisons(self):
        for mutation in (
            lambda d: d["plan"].update(candidate_backend="turbo"),
            lambda d: d["timings"]["candidate"].pop(),
            lambda d: d["timings"]["cueq"][0].update(seconds=float("nan")),
            lambda d: d["timings"]["candidate"][1].update(tokens=1),
        ):
            data = screen()
            mutation(data)
            with self.assertRaises(ValueError):
                compare.render(data)


if __name__ == "__main__":
    unittest.main()
