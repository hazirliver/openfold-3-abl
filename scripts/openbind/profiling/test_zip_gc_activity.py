"""Synthetic host clocks and staged receiver evidence. No CUDA dependency."""

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from bisect import bisect_left
from contextlib import ExitStack
from pathlib import Path

from scripts.openbind.profiling import rerun, zip_gc_rank
from scripts.openbind.profiling import zip_gc_activity as reader
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip_receive import arm

MS = reader.MS


def trace(rank, seconds, events=()):
    """Match test_zip_receive.arm clocks. Event offsets are ms from timed start."""
    start = 2 * reader.NS
    stamps = [start + i * seconds * reader.NS for i in range(201)]
    steps = [
        dict(
            step=i + 201,
            sync_in=t + (2200 if rank == 7 else 2000) * MS,
            sync_out=t + 3000 * MS,
            end=stamps[i + 1],
        )
        for i, t in enumerate(stamps[:-1])
    ]
    rows = []
    for lo, hi, gen in events:
        a = stamps[20] + lo * MS
        rows.append(
            dict(
                step=200 + bisect_left(stamps, a),
                rank=rank,
                start=a,
                end=stamps[20] + hi * MS,
                generation=gen,
                cpu=2 * (hi - lo) * MS,
                collected=2,
                uncollectable=0,
            )
        )
    return dict(
        rank=rank,
        start=start,
        enabled=True,
        changed=False,
        thresholds=[700, 10, 10],
        steps=steps,
        gc=dict(
            rank=rank,
            first=201,
            last=400,
            start=start - MS,
            end=stamps[-1],
            boundaries=stamps[1:],
            events=rows,
            count=len(rows),
            capacity=65536,
        ),
    )


class TimingTest(unittest.TestCase):
    def test_clip_warmup_and_split_all_boundaries(self):
        data = trace(
            0,
            4,
            [
                (-1200, -500, 2),
                (-200, 400, 2),
                (400, 1100, 0),
                (1100, 1800, 1),
                (1900, 4500, 2),
                (6000, 6500, 2),
            ],
        )
        windows, counts = reader.project(zip_gc_rank.validate(data, 0))
        self.assertEqual(counts["long_events"], 2)
        self.assertEqual(counts["touching_events"], 3)
        self.assertEqual(counts["touching_wall"], 3700 * MS)
        self.assertEqual(counts["touching_process_cpu"], 7400 * MS)
        self.assertEqual(counts["timed_wall"], 3500 * MS)
        self.assertEqual(counts["before_sync"], 1000 * MS)
        self.assertEqual(counts["in_sync"], 1500 * MS)
        self.assertEqual(counts["after_sync"], 1000 * MS)
        self.assertTrue(windows[221].long_post and windows[221].long_sync)
        self.assertTrue(windows[222].long_pre)
        # The event starting exactly at sync lasts 500 ms, below the strict cutoff.
        self.assertFalse(windows[222].long_sync)
        self.assertEqual(len(windows[221].pre), 2)
        self.assertEqual(len(windows[222].pre), 1)

    def test_earlier_peer_also_moves(self):
        rows = [reader.Window(0, 2000 * MS, 2500 * MS, 4000 * MS) for _ in range(8)]
        rows[1].arrival = 2100 * MS
        rows[1].pre = [(100 * MS, 180 * MS)]
        rows[7].arrival = 2200 * MS
        rows[7].pre = [(1500 * MS, 2200 * MS)]
        rows[7].inactive = 160 * MS
        rows[7].long_pre = True
        _, fields, changed = reader.update(rows, False)
        self.assertTrue(changed)
        self.assertEqual(fields["fixed_last_ms"], 700)
        self.assertEqual(fields["arrival_upper_ms"], 180)
        self.assertEqual(fields["last_inactive_ms"], 160)
        self.assertEqual(fields["peer_inactive_ms"], 0)
        self.assertEqual(fields["inactive_ms"], 20)
        rows[7].pre = [(100 * MS, 280 * MS)]
        _, fields, changed = reader.update(rows, False)
        self.assertFalse(changed)  # Original last stays tied.
        self.assertEqual(fields["peer_sync_during_last_gc_ms"], 0)


def campaign(cls, scheduled=False):
    stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
    (stage / "env").mkdir()
    (stage / "env/runtime-8399.sha256").write_text("d" * 64)
    (stage / "pilot.sha256").write_text("private")
    parent = stage / "runs/parent-cueq-384-8051"
    parent.mkdir(parents=True)
    write(
        parent / "verified.json",
        dict(global_step=200, next_epoch=1, sha256="a" * 64),
    )
    root = cls.root = stage / "profiling/private"
    root.mkdir(parents=True)
    plan = rerun.prepare(
        root,
        "S01",
        rerun.BASE,
        1,
        zip_wide_12=True,
        zip_receiver_pair=True,
        zip_gc_observe=not scheduled,
        zip_gc_schedule=scheduled,
        turbo_runtime=8399,
    )
    plan.update(nodes=1, per_node=8, train_seed=42)
    write(root / "plan.json", plan)
    (root / "submission").mkdir()
    (root / "submission/ids").write_text(
        "candidate clean-1 95001\ncandidate clean-2 95002\n"
    )
    cls.sync = arm(root, "clean-1", 95001, 5)
    cls.receive = arm(root, "clean-2", 95002, 4)


class CampaignTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        campaign(cls)
        for seconds, (attempt, _, _) in ((5, cls.sync), (4, cls.receive)):
            for rank in range(8):
                events = {
                    7: [(1450, 2150, 2)],
                    6: [(seconds * 1000 + 300, seconds * 1000 + 900, 2)],
                    5: [(3100, 3900, 2)],
                }.get(rank, [])
                write(
                    attempt / f"rank-{rank}/trainer-gc.json",
                    trace(rank, seconds, events),
                )

    def execute(self):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-", "95001", "95002"],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            input=Path(reader.__file__).read_text(),
            capture_output=True,
            text=True,
        )

    def reject(self):
        result = self.execute()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("ZIP GC activity check failed", result.stderr)
        self.assertNotIn("private", result.stderr)

    def test_anonymous_activity_report(self):
        result = self.execute()
        self.assertEqual(result.returncode, 0, result.stderr)

        def numeric(x):
            if isinstance(x, dict):
                return all(map(numeric, x.values()))
            if isinstance(x, list):
                return all(map(numeric, x))
            return type(x) in (float, int) and math.isfinite(x)

        report = json.loads(result.stdout)
        self.assertTrue(numeric(report))
        self.assertNotIn("private", result.stdout)
        self.assertNotIn("sha256", result.stdout)
        self.assertEqual(report["thresholds"], [700, 10, 10])
        for role, ms in (("sync", 5000), ("receive", 4000)):
            stats = report[role]
            self.assertEqual(stats["checked_rank_updates"], 1600)
            self.assertEqual(stats["timed_rank_updates"], 1440)
            self.assertEqual(stats["trainer_ms_per_update"], ms)
            self.assertEqual(stats["generation_2"]["timed_wall_ms"], 2100)
            self.assertEqual(stats["changed_last_updates"], 1)
            g = stats["groups"]
            self.assertEqual(g["all"]["updates"], 180)
            self.assertEqual(g["all"]["rank_ms"], ms)
            self.assertAlmostEqual(g["all"]["arrival_upper_ms"], 200 / 180, places=5)
            self.assertEqual(g["long_after_sync"]["updates"], 1)
            self.assertEqual(g["no_long_gc"]["updates"], 178)
            self.assertEqual(g["long_before_peers_only"]["arrival_upper_ms"], 0)
            last = g["long_before_on_last"]
            self.assertEqual(last["updates"], 1)
            self.assertEqual(last["fixed_last_ms"], 700)
            self.assertEqual(last["arrival_upper_ms"], 200)
            self.assertEqual(last["peer_sync_during_last_gc_ms"], 150)
            self.assertEqual(last["peer_sync_before_last_ms"], 200)
        self.assertNotIn("late", report["sync"]["groups"])
        self.assertEqual(g["late"]["updates"], 90)
        self.assertEqual(g["late_with_long_before_same_rank"]["updates"], 1)

    def test_inconsistent_evidence(self):
        path = self.receive[0] / "rank-7/trainer-gc.json"
        for file, before, after in (
            (path, '"enabled": true', '"enabled": false'),
            (path, '"changed": false', '"changed": true'),
            (path, '"generation": 2', '"generation": 3'),
            (path, '"start": 2000000000', '"start": 2000000001'),
            (self.root / "plan.json", "gc_rank_sha256", "missing"),
            (self.sync[0] / "audit.json", "audit-8047", "wrong"),
        ):
            with self.subTest(before=before), replaced(file, before, after):
                self.reject()
        # Consistent within each arm, inconsistent between the two.
        with ExitStack() as stack:
            for rank in reader.RANKS:
                path = self.receive[0] / f"rank-{rank}/trainer-gc.json"
                stack.enter_context(replaced(path, "[700, 10, 10]", "[800, 10, 10]"))
            self.reject()

    def test_warmup_metric_mismatch(self):
        attempt, run, obs = self.sync
        path = run / "metrics/rank-00000.jsonl"
        with (
            replaced(path, '"seconds": 5', '"seconds": 5.0000001'),
            self.assertRaises(ValueError),
        ):
            reader.rank_windows(attempt / "rank-0/trainer-gc.json", 0, run, obs, False)
