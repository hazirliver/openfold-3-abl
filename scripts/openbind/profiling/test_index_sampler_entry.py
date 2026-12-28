"""Check sampler host and CUDA event clocks against the phase matrix."""

import unittest

from scripts.openbind.profiling import index_sampler_entry as probe
from scripts.openbind.profiling import test_index_clock_probe as sample


class SamplerEntry(unittest.TestCase):
    def test_relative_intervals(self):
        raw = [sample.spans(i) for i in range(8)]
        # The historical source adds the index label. It has no effect on
        # the sampler timing tested here.
        for record in raw:
            record["spans"] = [s for s in record["spans"] if s["label"] != "index_call"]
        rows = probe.entry(raw)
        self.assertEqual(rows, [[[1000000, 1000000, 30000000]] * 24] * 8)
        intervals = [[30000000] * 8] * 24
        probe.reconcile(rows, intervals)
        rows[-1][3][0] += 1
        with self.assertRaises(ValueError):
            probe.reconcile(rows, intervals)

    def test_later_rank_controls_advance(self):
        offsets = [[0, -2_000_000] + [-10_000_000] * 6] * 24
        records = [[[9_000_000, 1_000_000, 10_000_000]] * 24] + [
            [[0, 1_000_000, 10_000_000]] * 24
        ] * 7
        self.assertEqual(probe.advance(offsets, records, 1), 2.0)
        self.assertEqual(probe.advance(offsets, records, 0), 0.0)

    def test_registration(self):
        for job in probe.PINS:
            self.assertIn("entry=entry(records)", probe.emit(job))
            data = probe.audit.budget.card.read(
                probe.audit.ROOT / f"{probe.STEM}-{job}.json"
            )
            self.assertIs(probe.check(data, job), data)
            row = data["rank_ns"][2][3]
            row[0] += 1
            row[1] += 1
            with self.assertRaises(ValueError):
                probe.check(data, job, True)

    def test_report(self):
        text = probe.report()
        self.assertIn("871.38 | 765.38 | 106.01", text)
        self.assertIn("53.36 | 80.05 | 106.73 | 106.73 | 86.9%", text)


if __name__ == "__main__":
    unittest.main()
