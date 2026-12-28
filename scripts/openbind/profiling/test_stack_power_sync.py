"""Cross-check timing and sensor coverage for the two clock traces."""

import unittest

from scripts.openbind.profiling import stack_power_sync as sync


def trace(job=9349):
    return sync.safe_read(sync.shape.prior.ROOT / f"stack-power-768-sync-{job}.json")


class Sync(unittest.TestCase):
    def test_observed(self):
        compile(sync.emit(), "private", "exec")
        for job in sync.JOBS:
            result = sync.slopes(sync.validate(trace(job), job))
            self.assertAlmostEqual(result["backward"], 55.6, delta=0.1)
            self.assertAlmostEqual(result["arrival"], -result["sync"], delta=0.5)
            self.assertAlmostEqual(result["before"] + result["mix"], result["counter"])
        self.assertIn("119.18", sync.report())

    def test_reselect_after_savings(self):
        # The slower 3 ms rank can save 2 ms, yet the 2 ms rank saves only
        # half a millisecond. The critical path consequently saves 1.5 ms.
        windows = [[221, 0, [[2000, 3000000], [1000, 2000000]]]]
        self.assertEqual(sync.sensitivity(windows, 1, 0.5), (1.5, 1))
        self.assertEqual(sync.sensitivity(windows, 1, 0), (0, 0))
        with self.assertRaises(ValueError):
            sync.sensitivity(windows, 1, 2)

    def test_changed_clock_and_power(self):
        for idx in (0, 1, 2):
            data = trace()
            data["clocks"][7]["steps"][23][1][idx] += 100000
            with self.assertRaises(ValueError):
                sync.validate(data, 9349)
        data = trace()
        data["clocks"][0]["steps"][3][0][1] += 1000
        data["clocks"][0]["steps"][2][0][1] -= 1000
        with self.assertRaises(ValueError):
            sync.validate(data, 9349)

    def test_mixed_identity_and_missing_tail(self):
        original = trace()
        with self.assertRaises(ValueError):
            sync.validate(original, 9333)
        original["clocks"][3]["tail"] = [0, 0, 0]
        with self.assertRaises(ValueError):
            sync.validate(original, 9349)
