import json
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import phase_energy, phase_skew
from scripts.openbind.profiling.test_phase_clock import example


class TestArrival(unittest.TestCase):
    def test_late_handoff(self):
        rows = [
            (0, 100, {"backward": 90, "wait": 10}),
            (0, 80, {"backward": 10, "wait": 70}),
        ]
        x = phase_skew.balance(rows, [420, 300])
        self.assertEqual(x["latest_minus_mean_ms"], 10e-6)
        self.assertEqual(x["phases"]["wait"]["latest_minus_first_ms"], -60e-6)
        self.assertEqual(x["phases"]["backward"]["cap_to_median_ms"], 20e-6)
        self.assertEqual(x["phases"]["wait"]["cap_to_median_ms"], 0)
        self.assertEqual(x["phases"]["backward"]["removed_ms"], 30e-6)
        with self.assertRaises(ValueError):
            phase_skew.balance(rows, [10])

    def test_previous_exit(self):
        x = phase_skew.intervals(example(), phase_energy.segments)
        self.assertEqual(len(x), 24)
        prev, end, costs = x[222]
        self.assertAlmostEqual((end - prev) / 1e6, 940, places=5)
        self.assertAlmostEqual(costs["clip_and_accumulate"] / 1e6, 35, places=5)
        self.assertAlmostEqual(costs["pairformer_stack"] / 1e6, 225, places=5)
        self.assertNotIn(phase_skew.SYNC, costs)
        with self.assertRaises(ValueError):
            phase_skew.intervals(example(), lambda *args: [])

    def test_local_domains(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "observations/candidate-phases"
            run = root / "candidate/runs/compare-turbo-768-500"
            folder.mkdir(parents=True)
            run.mkdir(parents=True)
            x = dict(job=500, nodes=2, per_node=4, sync_windows=[])
            for n in range(2):
                records = []
                for i in range(4):
                    rank = n * 4 + i
                    r = example()
                    delay = n * 10**13 + i * 10**6
                    for k in ("start_ns", "end_ns"):
                        r[k] = [v + delay for v in r[k]]
                    for s in r["spans"]:
                        s["host_ns"] = [v + delay for v in s["host_ns"]]
                    records.append(r)
                    (folder / f"phase-{rank:05d}.json").write_text(json.dumps(r))
                    rows = [dict(step=step, height=100 + i) for step in range(201, 245)]
                    (run / f"chunk-{rank:05d}.json").write_text(json.dumps(rows))
                windows = phase_energy.collective_windows(records, per_node=4)
                x["sync_windows"].extend(dict(node=n, **w) for w in windows)
            q = phase_skew.skew(root, x, phase_energy.segments)
            self.assertEqual(q["spread_ms"], 3)
            self.assertEqual(q["phases"]["carry"]["latest_minus_mean_ms"], 1.5)
            self.assertEqual(q["latest_max_height"], 48)
            self.assertAlmostEqual(q["centered_height_correlation"], 1)
            x["sync_windows"][0]["stream"]["arrival_spread_ms"] = 6
            with self.assertRaises(ValueError):
                phase_skew.skew(root, x, phase_energy.segments)
