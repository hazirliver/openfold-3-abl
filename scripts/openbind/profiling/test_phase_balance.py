"""Only same-node gradient-sync envelopes share a host clock."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling.phase_energy import collective_windows, summarize
from scripts.openbind.profiling.test_phase_clock import example
from scripts.openbind.profiling.test_phase_energy import observer


class TestBalance(unittest.TestCase):
    def test_common_and_disjoint(self):
        records = [example() for _ in range(8)]
        for rank, r in enumerate(records):
            delay = rank * 1_000_000
            for k in ("start_ns", "end_ns"):
                r[k] = [v + delay for v in r[k]]
            for span in r["spans"]:
                span["host_ns"] = [v + delay for v in span["host_ns"]]
        windows = collective_windows(records)
        self.assertEqual([w["step"] for w in windows], list(range(221, 245)))
        for w in windows:
            for key in ("host", "stream"):
                self.assertEqual(w[key]["arrival_spread_ms"], 7)
                self.assertAlmostEqual(w[key]["common_ms"], 53, places=5)
                self.assertAlmostEqual(w[key]["late_to_last_exit_ms"], 60, places=5)
        last = records[-1]
        for k in ("start_ns", "end_ns"):
            last[k] = [v + 100_000_000 for v in last[k]]
        w = collective_windows(records)[0]
        self.assertEqual(w["stream"]["common_ms"], 0)
        self.assertEqual(w["host"]["common_ms"], 53)

    def test_sync_coverage(self):
        records = [example() for _ in range(8)]
        with self.assertRaises(ValueError):
            collective_windows(records[:-1])
        records[0]["spans"] = [
            s for s in records[0]["spans"] if s["label"] != "_sync_and_average_grads"
        ]
        with self.assertRaises(ValueError):
            collective_windows(records)

    def test_two_clocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(8):
                record = example()
                gpu = observer(rank)
                gpu["node"], gpu["local"] = divmod(rank, 4)
                # The starting readings on the second host differ by a day.
                delay = gpu["node"] * 86400
                for k in ("start_ns", "end_ns"):
                    record[k] = [v + delay * 10**9 for v in record[k]]
                for s in record["spans"]:
                    s["host_ns"] = [v + delay * 10**9 for v in s["host_ns"]]
                for bound in gpu["bounds"]:
                    bound[1] += delay
                for sample in gpu["samples"]:
                    sample["t"] += delay
                for name, row in (("phase", record), ("gpu", gpu)):
                    (root / f"{name}-{rank:05d}.json").write_text(json.dumps(row))
            q = summarize(root, 100, per_node=4)
            self.assertEqual((q["nodes"], q["per_node"]), (2, 4))
            self.assertEqual(len(q["sync_windows"]), 48)
            for row in q["sync_windows"]:
                self.assertEqual(row["stream"]["arrival_spread_ms"], 0)
                self.assertAlmostEqual(row["stream"]["mean_ms"], 60.0, places=5)
            with self.assertRaises(ValueError):
                summarize(root, 100)
            gpu["local"] = 1
            (root / "gpu-00007.json").write_text(json.dumps(gpu))
            with self.assertRaises(ValueError):
                summarize(root, 100, per_node=4)
