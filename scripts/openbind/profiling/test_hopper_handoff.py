"""Offline timing joins, rank selection and nested IPC reporting."""

import json
import unittest
from pathlib import Path

from scripts.openbind.profiling.hopper_handoff import observations, render

STOCK = (
    Path(__file__).resolve().parents[3]
    / "docs/research/profiling/hopper-20261225/prefetch-8-markers.json"
)


def synthetic(ipc=False):
    timeline = {}
    for step in range(221, 401):
        ranks = []
        for rank in range(8):
            # Rank boundaries differ. Relative times advance by the earliest
            # boundary (1000 ms), putting the seventh future job at t=0.
            row = dict(
                rank=rank,
                end=1000 + rank * 10,
                arrival=950 - rank,
                wait=[(100, 200, 90, 250, 300, 300, 300, 300)[rank], 700],
                worker=dict(
                    create_structure_features=[-7000, -6900],
                    create_msa_features=[-6900, -6800],
                    create_template_features=[-6800, -6750],
                    collate=[-6750, -6740],
                ),
            )
            if ipc:
                row["ipc"] = dict(
                    poll_ms=1,
                    recv_ms=0.5,
                    unpickle_ms=4,
                    detach_ms=3,
                    detach_calls=6,
                )
            ranks.append(row)
        timeline[str(step)] = dict(ranks=ranks)
    return dict(
        summary=dict(depth=8, world_size=8, timed_updates=180), timeline=timeline
    )


class HandoffReportTest(unittest.TestCase):
    @unittest.skipUnless(STOCK.exists(), "Stock 9057 markers absent")
    def test_measured_baseline(self):
        text = render([("9057", json.loads(STOCK.read_bytes()))])
        for value in (
            "All | 1440 | 162.17",
            "Last arrival | 180 | 277.72",
            "35/37 (94.6%)",
            "23/24 (95.8%)",
            "35/36 (97.2%)",
            "Early · MSA | 567 | 215.71",
            "Early · Structure | 340 | 147.75",
            "Early · Unmarked | 391 | 109.53",
        ):
            self.assertIn(value, text)
        self.assertNotIn("Measured trainer IPC", text)

    def test_join_and_boundaries(self):
        report = synthetic()
        rows = {r.slot: r for r in observations(report)}
        self.assertEqual(len(rows), 1440)
        self.assertEqual(sum(r.early for r in rows.values()), 173 * 8)
        self.assertTrue(rows[393, 0].early)
        self.assertFalse(rows[394, 0].early)
        self.assertEqual(rows[394, 0].phase, "Unmarked")
        self.assertEqual(rows[221, 0].phase, "MSA")
        self.assertEqual(rows[221, 1].phase, "Template")
        self.assertEqual(rows[221, 2].phase, "Structure")
        self.assertEqual(rows[221, 3].phase, "Collate")
        self.assertEqual(rows[221, 4].phase, "Unmarked")
        report["timeline"]["400"]["ranks"][0]["worker"]["collate"] = [300, 675]
        self.assertEqual(observations(report)[179].ms, 25)

    def test_optional_receipts_and_shared_positions(self):
        data = synthetic(True)
        for entry in data["timeline"].values():
            row = entry["ranks"][0]
            row["worker"] = {
                k: [a + 2000, b + 2000] for k, (a, b) in row["worker"].items()
            }
            row["ipc"].update(unpickle_ms=12, detach_ms=9)
        text = render([("stock", synthetic()), ("probe", data)])
        first, second = text.split("## Measured trainer IPC")
        self.assertEqual(first.count("Early in all runs | 1211"), 2)
        self.assertIn("173/180 (96.1%)", first)
        self.assertNotIn("| stock |", second)
        self.assertIn("1.00 | 0.50 | 5.00 | 3.75 | 6.00 | 75.0%", second)

    def test_invalid_exports(self):
        data = synthetic(True)
        row = data["timeline"]["221"]["ranks"][0]
        row["ipc"]["detach_ms"] = 5
        with self.assertRaisesRegex(ValueError, "nested IPC"):
            observations(data)
        del row["ipc"]
        with self.assertRaisesRegex(ValueError, "Partial IPC"):
            observations(data)
        data["timeline"]["221"]["ranks"].reverse()
        with self.assertRaisesRegex(ValueError, "rank"):
            observations(data)
        del data["timeline"]["221"]
        with self.assertRaisesRegex(ValueError, "window"):
            observations(data)


if __name__ == "__main__":
    unittest.main()
