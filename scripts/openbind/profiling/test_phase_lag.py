"""Local validation of time- and rank-held-out power diagnostics."""

import json
import random
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import phase_energy, phase_lag
from scripts.openbind.profiling.test_phase_clock import example
from scripts.openbind.profiling.test_phase_energy import observer


def fixture(folder, *, shifted_holdout=False, lag_ticks=2):
    for rank in range(8):
        gpu = observer(rank, job="9333")
        rng = random.Random(rank)
        # Tick i measures the integral up to i over a 100 ms grid. Start
        # several ticks before the monitor so edge samples have a history.
        power = {i: rng.randint(100, 700) for i in range(-230, 255)}
        energy = 2**54
        for i, sample in enumerate(gpu["samples"], -201):
            energy += power[i] * 100
            # Fit group sees a 700 ms box ending 200 ms before the tick.
            if shifted_holdout and (rank >= 4 or i >= 120):
                watts = power[i]
            else:
                end = i - lag_ticks
                watts = sum(power[j] for j in range(end - 6, end + 1)) / 7
            sample.update(mj=energy, watts=watts)
        for tag, row in (("gpu", gpu), ("phase", example())):
            (folder / f"{tag}-{rank:05d}.json").write_text(json.dumps(row))
    return dict(
        **phase_energy.summarize(folder, 9333),
        job=9333,
        reference_job=9310,
        verified_draws=352,
        compiled_calls=11264,
    )


class PhaseLagTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.receipt = fixture(cls.folder)
        cls.report = phase_lag.diagnose(cls.folder, cls.receipt)

    def test_latency_and_width(self):
        models = self.report["models"]
        best = models["fit_both"]
        self.assertEqual(
            (best["width_ms"], best["end_lag_ms"], best["midpoint_lag_ms"]),
            (700, 200, 550),
        )
        for k, n in self.report["samples"].items():
            self.assertGreater(n, 300)
            self.assertLess(best[k]["mae_w"], 1e-4)
            self.assertLess(best[k]["rmse_w"], 1e-4)
            for other in (
                "trailing_100ms",
                "trailing_1s",
                "centered_1s",
                "fit_lag_100ms",
                "fit_trailing",
            ):
                self.assertGreater(models[other][k]["mae_w"], 5)
                self.assertGreaterEqual(
                    models[other][k]["rmse_w"], models[other][k]["mae_w"]
                )
        encoded = json.dumps(self.report, allow_nan=False)
        for token in (
            "device",
            "mj",
            "start_ns",
            str(self.folder),
            observer(0)["device"],
        ):
            self.assertNotIn(token, encoded)

    def test_held_out_readings_cannot_select_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt = fixture(Path(tmp), shifted_holdout=True)
            report = phase_lag.diagnose(tmp, receipt)
        self.assertEqual(report["samples"], self.report["samples"])
        for key, model in report["models"].items():
            for field in ("width_ms", "end_lag_ms", "fit"):
                self.assertEqual(model[field], self.report["models"][key][field])
        for split in ("later", "other_ranks", "both"):
            self.assertGreater(report["models"]["fit_both"][split]["mae_w"], 50)
            self.assertLess(report["models"]["trailing_100ms"][split]["mae_w"], 1e-4)

    def test_offset_sign(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt = fixture(Path(tmp), lag_ticks=-2)
            best = phase_lag.diagnose(tmp, receipt)["models"]["fit_both"]
        self.assertEqual((best["width_ms"], best["end_lag_ms"]), (700, -200))

    def test_receipt_mismatch(self):
        for key in (
            "compiled_calls",
            "verified_draws",
            "job",
            "rank_updates",
            "limit_w",
            "seconds",
            "joules",
            "samples",
            "direct_w",
        ):
            bad = deepcopy(self.receipt)
            if key == "direct_w":
                bad["total"][key] += 1
            elif key in ("seconds", "joules", "samples"):
                bad["ranks"][1][key] += 1
            else:
                bad[key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                phase_lag.diagnose(self.folder, bad)

    def test_no_cross_split_interpolation(self):
        # Change all energy measurements after the split. Even an offset
        # looking forward may only use knots belonging to the fitted half.
        times = [i * 110_000_000 for i in range(200)]
        energy = [i * 60000 for i in range(200)]
        records = [(times, energy, [500] * 200, (0, 100, 200))]
        models = [(100, -500), (1500, 500)]
        fit = phase_lag._lag_score(records, 0, models)
        for i in range(100, 200):
            energy[i] += 1_000_000
        self.assertEqual(fit, phase_lag._lag_score(records, 0, models))
        self.assertEqual(fit[0], 76)


if __name__ == "__main__":
    unittest.main()
