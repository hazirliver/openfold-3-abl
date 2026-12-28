"""Threshold, chronology and consistency checks on anonymized clipping summaries."""

import unittest
from copy import deepcopy
from statistics import fmean
from unittest.mock import patch

from scripts.openbind.profiling import receiver_pair
from scripts.openbind.profiling import stack_clip_audit as audit


def fixture(left=(10, 15, 2, 11, 1), right=(40, 20, 12, 2, 3)):
    ref = dict(comparison={})
    draws = []
    for i, (name, values) in enumerate(zip(("original", "fused"), (left, right))):
        batches = {
            s: [dict(grad_norm=1, components=dict(loss=2)) for _ in range(8)]
            for s in audit.variation.STEPS
        }
        for j, v in enumerate(values):
            batches[201][j].update(grad_norm=v, components=dict(loss=2 + i * j))
        means = {
            s: fmean(r["components"]["loss"] for r in b) for s, b in batches.items()
        }
        data = {}, batches, means, [], dict.fromkeys(means, 0.01)
        ref[name] = dict(job=i + 1, **receiver_pair.tails(data))
        draws.append(audit.variation._draws(data))
    obj = audit.collect(ref, *draws)
    obj["schedule_sha256"] = "1" * 64
    return ref, obj


class TestClips(unittest.TestCase):
    def test_omit_largest(self):
        ref, obj = fixture()
        self.assertIs(audit.validate(obj, ref), obj)
        self.assertEqual([r[1] for r in obj["events"]], [0, 1, 2, 3])
        self.assertEqual(obj["distance"]["both_clipped"], 1)
        self.assertEqual(obj["distance"]["clip_disagreements"], 3)
        self.assertAlmostEqual(audit.unclipped(obj), 2 / 1596)
        p = audit.peak(obj)
        self.assertAlmostEqual(p["raw_fraction"], 30 / 38)
        self.assertAlmostEqual(p["mean_without"], 8 / 1599)
        self.assertAlmostEqual(p["capped_without"], 2 / 1599)

    def test_control_peak_and_nonclips(self):
        ref, obj = fixture((11, 2), (1, 3))
        self.assertEqual(audit.peak(audit.validate(obj, ref))["control"], 11)
        ref, obj = fixture((10,), (1,))
        self.assertIsNone(audit.peak(audit.validate(obj, ref)))
        self.assertAlmostEqual(audit.unclipped(obj), -9 / 1600)

    def test_bad_evidence(self):
        ref, obj = fixture()
        for change in (
            lambda x: x.update(timing_sha256="0" * 64),
            lambda x: x["events"].reverse(),
            lambda x: x["events"].pop(),
            lambda x: x["events"][0].__setitem__(0, 200),
            lambda x: x["events"][0].__setitem__(1, False),
            lambda x: x["events"][0].__setitem__(2, 11),
            lambda x: x["events"][1].__setitem__(4, float("inf")),
            lambda x: x["events"][1].__setitem__(5, 19),
            lambda x: x["distance"].update(both_clipped=True),
            lambda x: x["distance"].update(mean_abs_unclipped_norm_delta=0),
            lambda x: x["distance"].update(mean_abs_rank_capped_delta=0),
        ):
            bad = deepcopy(obj)
            change(bad)
            with self.assertRaises(ValueError):
                audit.validate(bad, ref)

    def test_schedule_binding(self):
        read = audit.load

        def mismatch(root, stem):
            obj = read(root, stem)
            if stem == "stack-softmax-768-clips":
                obj["schedule_sha256"] = "1" * 64
            return obj

        with patch.object(audit, "load", mismatch), self.assertRaises(ValueError):
            audit.report()

    def test_reports_and_readers(self):
        for j in (9588, 9625, 9669):
            compile(audit.emit(audit.ROOT, j), "<reader>", "exec")
        result = audit.report()
        self.assertIn("226 / 7", result)
        self.assertIn("with 0 positions in common", result)
        self.assertIn("0.10987", result)
