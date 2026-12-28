"""Test the independent public portion of the output-leaf replay check."""

import copy
import unittest

from scripts.openbind.profiling import output_leaf_prepare, rerun
from scripts.openbind.profiling import output_leaf_report as report
from scripts.openbind.profiling.test_verify_head_joint import example


class TestLeafReport(unittest.TestCase):
    def test_complete_and_contaminated(self):
        proofs = [
            dict(example(rank, step), version=2, **dict.fromkeys(report.GATE, 3))
            for rank in range(8)
            for step in range(201, 206)
        ]
        keys = {
            k: v[1] for k, v in (rerun.HEAD_HELPERS | output_leaf_prepare.PINS).items()
        }
        record = report.report(9753, proofs, keys)
        report.validate(record, 9753)
        self.assertEqual(record["counts"]["gate_calls"], 120)
        self.assertEqual(record["sites"], 104)
        self.assertEqual(record["counts"]["direct_dw"], 720)
        for field in ("version", *report.GATE, "first", "direct_dw", "stock_y"):
            bad = copy.deepcopy(record)
            bad["proofs"][-1][field] += 1
            with self.assertRaises(ValueError):
                report.validate(bad, 9753)
        with self.assertRaises(ValueError):
            report.validate(dict(record, helpers={}), 9753)
        with self.assertRaises(ValueError):
            report.validate(record, 9754)
        record["counts"]["gate_calls"] -= 1
        with self.assertRaises(ValueError):
            report.validate(record, 9753)
