"""Test the diagnostic window extraction and aggregate checks without CUDA."""

import unittest

from scripts.openbind.profiling import test_tpf_stack_combo as fixture
from scripts.openbind.profiling import tpf_stack_trace as trace


def inputs():
    payload = fixture.example()
    stamps = []
    t = 1000
    for row in payload["samples"]:
        for k in row["order"]:
            start = t * 10**6
            end = start + row[k]["wall_ms"] * 10**6
            stamps.extend([start - 2, start - 1, start, end, end + 1, end + 2])
            t += 2500
    samples = [
        dict(t=tick / 1000, limit_w=700, watts=640, gpu=100)
        for tick in range(950, t + 1, 100)
    ]
    pauses = [("start", stamps[50] + 10**7), ("stop", stamps[50] + 210 * 10**6)]
    return payload, stamps, samples, pauses


def example():
    payload, *args = inputs()
    windows = trace.windows(payload["samples"], *args)
    return dict(
        **trace.META,
        payload=payload,
        windows=windows,
        summary=trace.summarize(payload, windows),
    )


class Trace(unittest.TestCase):
    def test_summary(self):
        data = trace.validate(example())
        self.assertEqual(data["summary"]["installed"]["gc2_ms"], 200)
        self.assertEqual(data["summary"]["both"]["gc2_ms"], 0)
        for arm in data["summary"].values():
            self.assertEqual(arm["full_high_pct"], 100)
            self.assertEqual(arm["mean_activity"], 100)
        self.assertEqual(
            trace._integrate([[50, 100, 600], [150, 50, 650]], 200),
            (15000, 100, 0, 125000),
        )

    def test_coverage(self):
        for edit in (
            lambda r: r["payload"]["samples"][2]["installed"].update(wall_ms=50),
            lambda r: r["windows"][3].update(arm="installed"),
            lambda r: r["windows"][0]["samples"].__delitem__(slice(3, 8)),
            lambda r: r["windows"][4]["samples"][1].__setitem__(1, 101),
            lambda r: r["windows"][8].update(gc2=[[210, 10]]),
            lambda r: r["summary"]["both"].update(full_pct=0),
            lambda r: r["windows"].pop(),
        ):
            x = example()
            edit(x)
            with self.assertRaises(ValueError):
                trace.validate(x)

    def test_bounds(self):
        p, s, v, g = inputs()
        for args in ((s[1:], v, g), (s, v[1:], g), (s, v, g[1:]), (s, v, g[::-1])):
            with self.assertRaises(ValueError):
                trace.windows(p["samples"], *args)
        v[4].update(limit_w=600)
        with self.assertRaises(ValueError):
            trace.windows(p["samples"], s, v, g)


if __name__ == "__main__":
    unittest.main()
