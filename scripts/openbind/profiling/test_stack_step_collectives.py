"""Guard the rank, interval boundaries and event accounting in the trace export."""

import unittest
from copy import deepcopy
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import sampler_tails as tails
from scripts.openbind.profiling import stack_step_collectives as c


class TestStepCollectives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = card.read(tails.ROOT / "stack-step-collectives.json")

    def test_reference(self):
        c.validate(self.data)
        self.assertEqual(len(self.data["events"]), 35)
        self.assertIn(
            "107–108 µs each on that GPU (0.539 ms total)", tails.trace_context()
        )

    def test_counts_and_brackets_even_if_repinned(self):
        for idx, col, value in (
            (0, 0, 234),
            (0, 1, "_sync_and_average_grads"),
            (0, 2, "adam"),
            (0, 3, "transfer"),
            (0, 4, "allreduce"),
            (1, 4, "broadcast"),
            (1, 5, False),
            (1, 5, 7),
        ):
            data = deepcopy(self.data)
            data["events"][idx][col] = value
            with (
                self.subTest(idx=idx, col=col),
                patch.object(c, "PIN", c.fingerprint(data)),
                self.assertRaises(ValueError),
            ):
                c.validate(data)

    def test_preserved_totals_and_wrong_reference(self):
        data = deepcopy(self.data)
        data["events"][1][-1] += 1
        data["events"][2][-1] -= 1
        with self.assertRaises(ValueError):
            c.validate(data)
        data = dict(self.data, reference="f" * 64)
        with patch.object(c, "PIN", c.fingerprint(data)), self.assertRaises(ValueError):
            c.validate(data)

    def test_emitted_reader_and_symbols(self):
        script = c.emit()
        self.assertIn(self.data["reference"], script)
        self.assertIn("sk.read(path, 9359)", script)
        for name in ("Broadcast", "AllReduce", "ReduceScatter"):
            self.assertEqual(
                c.collective("ncclDevKernel_" + name + "_RING_LL"), name.lower()
            )
        self.assertEqual(c.collective("ncclUnknown"), "other")
