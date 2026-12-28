"""The offline chart should be an accounting identity on every recorded profile."""

import json
import unittest

from scripts.openbind.profiling import power_headroom as power


class HeadroomTests(unittest.TestCase):
    def read(self, suffix):
        p = power.ROOT / f"stack-compile-768-phases{suffix}.json"
        return json.loads(p.read_bytes())

    def test_accounting(self):
        for (_, suffix, _), expected in zip(power.PROBES, (553, 548, 542), strict=True):
            q = self.read(suffix)
            total, groups = power.budget(q)
            self.assertEqual(groups[0][0], "Backward")
            self.assertAlmostEqual(
                sum(x["gap"] for _, x in groups),
                (700 * q["total"]["seconds"] - q["total"]["joules"]) / 192,
            )
            busy = total["seconds"] - total["quiet"]
            self.assertEqual(round(total["joules"] / busy), expected)
            self.assertAlmostEqual(busy / total["seconds"], total["activity"] / 100)

    def test_fail_closed(self):
        q = self.read("-receiver")
        q["phases"]["unknown"] = q["phases"].pop("template")
        with self.assertRaises(ValueError):
            power.budget(q)
        q = self.read("")
        q["total"]["joules"] *= 2
        with self.assertRaises(ValueError):
            power.budget(q)

    def test_all_three_profiles(self):
        html = power.report()
        self.assertEqual(html.count('<input type="range"'), 3)
        self.assertNotIn("http", html)
        for job, _, _ in power.PROBES:
            self.assertIn(f'aria-controls="job{job}"', html)
            self.assertIn(f'id="job{job}"', html)
