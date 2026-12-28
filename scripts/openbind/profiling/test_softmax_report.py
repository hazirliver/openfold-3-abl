"""Check all 40 observed AMP policies, control proofs and warp launch counts."""

import unittest

from scripts.openbind.profiling import rerun, softmax_prepare, softmax_report
from scripts.openbind.profiling.test_verify_adds_control import example


def fixture():
    files = rerun.adds_helpers(True) | softmax_prepare.PINS
    helpers = {name: sha for name, (_, sha) in files.items()}
    rows = [
        example(rank, step) | dict(version=2, softmax=softmax_prepare.COUNTS.copy())
        for rank in range(8)
        for step in range(201, 206)
    ]
    return softmax_report.report(9820, rows, helpers)


class SoftmaxProof(unittest.TestCase):
    def test_complete(self):
        data = fixture()
        self.assertEqual(softmax_report.validate(data, 9820), data)
        self.assertEqual(data["totals"]["strided"], 80)
        self.assertEqual(data["totals"]["input_grads"], 240)

    def test_incomplete(self):
        for mutation in (
            lambda d: d.update(matches=39),
            lambda d: d["proofs"].reverse(),
            lambda d: d["proofs"][1]["hooks"]["q"][0].update(dtype=3),
            lambda d: d["proofs"][2].update(eligible=0),
            lambda d: d["proofs"][9].update(version=True),
            lambda d: d["proofs"][3]["softmax"].update(strided=2.0),
            lambda d: d["proofs"][5]["comparisons"]["fused_live"]["q"].update(bits=1),
            lambda d: d["totals"].update(probabilities=78),
            lambda d: d["helpers"].update(softmax_kernel="0" * 64),
        ):
            data = fixture()
            mutation(data)
            with self.assertRaises(ValueError):
                softmax_report.validate(data, 9820)
