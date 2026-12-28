"""Check both shape receipts and the trace comparison without GPU packages."""

import json
import unittest

from scripts.openbind.profiling import shape_report as report
from scripts.openbind.profiling.test_shape_power import example as short_run
from scripts.openbind.profiling.test_shape_sustain import example as long_run


def inputs():
    def receipt(job, name, row):
        return dict(
            job_id=job, experiment=name, manifest_sha256="1" * 64, records=[row]
        )

    counts = dict(
        scope="archived_cueq_forward_including_replay",
        attribution="inferred_from_scopes_and_symbols",
        steps=list(range(233, 238)),
        blocks=dict(msa_module=4, pairformer_stack=48),
        profiles={},
    )
    for case, n in (("S01", 384), ("S05", 768)):
        shapes = {}
        for name, factor in (
            (f"mm_{n}_128_128", 10),
            (f"mm_{n}_128_512", 2),
            (f"mm_{n}_512_128", 1),
            (f"bmm_{n}", 2),
        ):
            shapes[name] = dict(
                products_per_block=factor,
                estimated_products=936 * factor,
                estimated_us_per_product=50.0,
                observed_scoped_us=46800 * factor,
                observed_scoped_ms_per_update=9.36 * factor,
                step_mean_us_range=[49.0, 51.0],
            )
        counts["profiles"][case] = dict(
            crop=n,
            shapes=shapes,
            observed_forward_passes=[1, 4, 2, 3, 3],
            inferred_replays=5,
            unassigned=[f"add_{n}"],
        )
    return (
        receipt(9331, "shape-power", short_run()),
        receipt(9332, "shape-sustain", long_run()),
        counts,
    )


class TestShapeReport(unittest.TestCase):
    def test_orders_samples_rates_and_separate_watts(self):
        data = inputs()
        samples = data[1]["records"][0]["windows"][0]["samples"]
        samples[0].update(activity_pct=96, sm_mhz=1380)
        # Key order in JSON must never change the shape assigned to a window.
        markdown = report.render(*json.loads(json.dumps(data, sort_keys=True)))
        self.assertIn("**199/200**", markdown)
        self.assertIn("**16/200**", markdown)
        self.assertIn("| 384 · 128→128 | 50.00 | 38.15–58.83 |", markdown)
        self.assertIn("| 768 · ADD | — |", markdown)
        self.assertIn(
            "| 768 · 128→128 | A | 156.25 | 123.70 | 96–100 "
            "| 1380–1620 | 716.6 | 710.0 | 2/25 |",
            markdown,
        )
        self.assertIn("| 768 · ADD | B | 156.25 | 2.90 |", markdown)
        self.assertIn("54.22%", markdown)
        for file in ("power", "sustain", "census"):
            self.assertIn(f"](shape-{file}.json)", markdown)

    def test_reject_wrong_sources_and_corruption(self):
        for path, value in (
            ((0, "job_id"), 9332),
            ((1, "experiment"), "shape-power"),
            ((1, "manifest_sha256"), "short"),
            ((0, "records", 0, "windows", 0, "calls"), 1),
            ((1, "records", 0, "windows", 0, "trapezoid_w"), 699),
            ((2, "profiles", "S01", "shapes", "bmm_384", "observed_scoped_us"), 50000),
            ((2, "profiles", "S05", "inferred_replays"), 4),
        ):
            data = inputs()
            obj = data
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                report.render(*data)

    def test_different_limits(self):
        data = inputs()
        for window in data[1]["records"][0]["windows"]:
            for sample in window["samples"]:
                sample["limit_w"] = 680.0
        report.sustain.validate(data[1]["records"][0])
        with self.assertRaises(ValueError):
            report.render(*data)

    @unittest.skipUnless(
        (report.ROOT / "shape-sustain.json").is_file(), "Archive unavailable"
    )
    def test_archived(self):
        source = report.report()
        self.assertEqual(source.count("| 384 ·"), 5)
        self.assertEqual(source.count("| 768 ·"), 13)
        self.assertIn("10/20 short windows", source)
        self.assertIn("**126/200**", source)
        self.assertIn("**690.8–699.2 W**", source)
        self.assertIn("6/8 by energy", source)
        self.assertIn("0.31% for sustained windows", source)


if __name__ == "__main__":
    unittest.main()
