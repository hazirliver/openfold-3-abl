"""Controls must be distinct, matched and compared on the same evaluation seeds."""

import io
import unittest
from contextlib import redirect_stdout

from scripts.openbind.profiling import hopper_controls


def example(job, **kwargs):
    row = dict(
        signature=("source", "runtime"),
        name="trial",
        placement="p",
        job=job,
        seconds=5,
        p95=6,
        total=1000,
        scores=[0.5] * 5,
        loss=[1, 2],
    )
    return row | kwargs


class ControlsTest(unittest.TestCase):
    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            hopper_controls.render([example(1), example(1)])
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            hopper_controls.render(
                [example(1), example(2, signature=("other", "runtime"))]
            )

    def test_single_seed_does_not_enter_extended_panel(self):
        out = io.StringIO()
        with redirect_stdout(out):
            hopper_controls.render(
                [
                    example(1),
                    example(2, seconds=5.05, scores=[0.6, 0.4, 0.5, 0.5, 0.5]),
                    example(3, placement="q", scores=[0.3], loss=[2, 1]),
                ]
            )
        text = out.getvalue()
        self.assertIn(
            "Same placement (1 pair). Faster/slower throughput gap 1.00%", text
        )
        self.assertIn("Seed 0 (3 endpoints). Weighted selection spans 0.300000", text)
        self.assertIn(
            "extended panel (2 endpoints). Weighted selection spans 0.100000", text
        )
        self.assertIn("averaged (2 endpoints). Weighted selection spans 0.000000", text)
        self.assertIn("Largest single gap 1.000000", text)
