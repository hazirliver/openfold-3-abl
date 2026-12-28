"""Rehearse the private trainer-GC export using the unchanged auxiliary clocks."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import gc768_launch as launch
from scripts.openbind.profiling import gc768_probe as probe
from scripts.openbind.profiling import rerun, test_phase_probe, trainer_gc
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_phase_clock import BASE
from scripts.openbind.profiling.test_phase_energy import observer

MS = 10**6


def payload(rank):
    # The synthetic observation ticks precede the second by 1 ms. Calibration
    # ends exactly on the second at 244, before its final trainer boundary.
    bounds = [BASE + (s - 220) * 10**9 - MS // 2 for s in range(201, 245)]
    bounds[-1] += MS

    def event(step, generation, start_ms, end_ms):
        return dict(
            rank=rank,
            step=step,
            generation=generation,
            start=BASE + start_ms * MS,
            end=BASE + end_ms * MS,
            cpu=(end_ms - start_ms) * MS,
            collected=3,
            uncollectable=0,
        )

    events = [event(201, 0, -19500, -19499)]
    if rank == 7:
        # Starts in sync on 221, crosses its exit and the callback boundary.
        events.append(event(221, 2, 900, 1100))
    elif rank == 6:
        events.append(event(222, 2, 1300, 1310))
    row = dict(
        rank=rank,
        first=201,
        last=244,
        start=BASE - 20 * 10**9,
        end=bounds[-1],
        boundaries=bounds,
        capacity=65536,
        count=len(events),
        events=events,
    )
    trainer_gc.validate(row, rank, last=244)
    return row


class Export(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        tools = launch.stage(tmp / "pilot")
        cls.code = probe.emit()

        class Fixture(test_phase_probe.AuxiliaryProbeTest):
            command = launch.command(tools, "worker-7")

        cls.addClassCleanup(Fixture.doClassCleanups)
        with (
            patch.object(rerun, "HERE", tools),
            patch.object(rerun, "ROOT", tools.parents[2]),
        ):
            Fixture.setUpClass()
        cls.case = Fixture
        folder = Fixture.attempt
        (folder / "run").write_text(str(Fixture.run_dir))
        write(folder / "prefix.json", dict(first=201, last=244, ranks=8, matched=352))
        (folder / "partial-verified").touch()
        for rank in range(8):
            write(folder / f"rank-{rank}/gc.json", payload(rank))

    def read(self, job=100):
        result = subprocess.run(
            [sys.executable, "-BS", "-", str(job)],
            cwd=self.case.root,
            env=self.case.env,
            input=self.code,
            text=True,
            capture_output=True,
            timeout=45,
        )
        for value in (
            str(self.case.stage),
            self.case.attempt.name,
            observer(7)["device"],
            str(BASE + 900 * MS),
            str(payload(7)["end"]),
            '"host_ns"',
            '"cuda_ms"',
            '"boundaries"',
            '"events"',
            '"device"',
        ):
            self.assertNotIn(value, result.stdout + result.stderr)
        return result

    def rejected(self, job=100):
        result = self.read(job)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_export(self):
        result = self.read()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout, object_pairs_hook=probe.unique)
        self.assertEqual(data["job"], 100)
        self.assertEqual(data["verified_draws"], 352)
        self.assertEqual(data["compiled_calls"], 11264)
        self.assertEqual(data["rank_updates"], 192)
        self.assertEqual(len(data["steps"]), 24)
        self.assertEqual(data["columns"], list(probe.COLUMNS))
        # Warmup collections remain outside the timed window. The 200 ms
        # collection contributes 20 ms inside sync and 180 ms before next sync.
        self.assertEqual(data["ranks"][0]["timed_counts"], [0, 0, 0])
        self.assertEqual(data["ranks"][7]["timed_counts"], [0, 0, 1])
        self.assertEqual(data["ranks"][7]["ns"], 200 * MS)
        self.assertEqual(data["ranks"][7]["origins"], {probe.SYNC: 1})
        a, b = data["steps"][:2]
        self.assertEqual((a["step"], b["step"]), (221, 222))
        self.assertEqual(a["ranks"][7], [0, 26 * MS, 0, 0, 0, 0, 0, 20 * MS])
        self.assertEqual(b["ranks"][7], [0, 26 * MS, 180 * MS, 179 * MS, 0, 0, 0, 0])
        self.assertEqual(b["ranks"][6], [16 * MS, 0, 10 * MS, 10 * MS, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            probe.validate(data, 100)
        self.assertEqual(probe.validate(data, 100, allow_dry=True), data)
        self.assertTrue(probe.report(data, allow_dry=True).startswith("#"))
        with self.assertRaises(ValueError):
            probe.validate(data | dict(extra=0), 100, allow_dry=True)

    def test_corruption(self):
        file = self.case.attempt / "rank-7/gc.json"
        for target, old, new in (
            (file, '"rank": 7', '"rank": 6'),
            (file, '"step": 221', '"step": 222'),
            (file, '"generation": 2', '"generation": 1, "generation": 2'),
            (file, '"last": 244', '"last": 243'),
            (self.case.obs / "gpu-00002.json", '"rank": 2', '"rank": 3'),
            (self.case.obs / "gpu-00002.json", '"rank": 2', '"rank": 2, "rank": 2'),
            (self.case.obs / "phase-00005.json", '"aux_embedding"', '"loss"'),
            (self.case.root / "plan.json", launch.HELPERS, "1" * 64),
        ):
            with self.subTest(target=target, old=old), replaced(target, old, new):
                self.rejected()
        self.rejected(101)

    def test_misaligned_boundary(self):
        path = self.case.attempt / "rank-2/gc.json"
        # Each retains local order but violates another clock. At 244,
        # even a boundary after the monitor tick can precede calibration.
        for index, shift in ((20, -10 * MS), (20, 10**9 - MS // 4), (-1, -MS)):
            row = payload(2)
            row["boundaries"][index] += shift
            row["end"] = row["boundaries"][-1]
            trainer_gc.validate(row, 2, last=244)
            with (
                self.subTest(index=index, shift=shift),
                replaced(path, json.dumps(payload(2)), json.dumps(row)),
            ):
                self.rejected()

    def test_missing_or_linked_rank(self):
        path = self.case.attempt / "rank-4/gc.json"
        saved = path.rename(path.with_suffix(".saved"))
        try:
            self.rejected()
            path.symlink_to(saved)
            self.rejected()
        finally:
            path.unlink(missing_ok=True)
            saved.rename(path)
