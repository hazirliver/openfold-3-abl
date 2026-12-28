"""Rehearse the nested index and fused additions clock with CPU-only logs."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_adds_clock as probe
from scripts.openbind.profiling import rerun, test_phase_probe
from scripts.openbind.profiling import test_index_batch_clock as batch
from scripts.openbind.profiling.test_adds_fast import example
from scripts.openbind.profiling.test_graph_depth import replaced, write


class Binding(unittest.TestCase):
    def test_slow_exit_is_local_to_one_rank(self):
        data = probe.budget.card.read(
            probe.budget.card.ROOT / "index-adds-768-clock.json"
        )
        text = probe.report(data, 10007)
        self.assertIn("| 10007 | 191.33 | 96.61 |", text)
        self.assertIn(
            "| 10007 | 156.17 | 240 | 3 | 889.94 | 146.05–151.97 | 160.95 |", text
        )

    def test_reordering_changes_digest_despite_equal_totals(self):
        budget = probe.budget
        split = budget.card.read(budget.card.ROOT / f"{budget.STEM}-9723.json")
        data = budget.reference(9723) | dict(
            job=12050,
            fused_calls=16896,
            partition={k: split[k] for k in ("groups", "steps")},
        )
        with patch.object(probe, "RESULT", ""):
            self.assertIs(probe.validate(data, 12050, candidate=True), data)
            with self.assertRaises(ValueError):
                probe.validate(data, 12050)
        with patch.object(probe, "RESULT", budget.digest(data)):
            self.assertIs(probe.validate(data, 12050), data)
            data["partition"]["steps"][0]["backward_ns"].reverse()
            for candidate in (False, True):
                with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                    probe.validate(data, 12050, candidate=candidate)


class IndexedAddsClock(unittest.TestCase):
    read = batch.BatchClock.read

    @classmethod
    def setUpClass(cls):
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        tools = cls.tools = probe.stage(tmp / "pilot")
        cls.reader = probe.emit(100)
        spec = importlib.util.spec_from_file_location(
            "scripts.openbind.profiling._index_adds_clock_rerun", tools / "rerun.py"
        )
        staged = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(staged)

        class Fixture(test_phase_probe.AuxiliaryProbeTest):
            clock = staticmethod(batch.spans)
            command = probe.command(tools, "worker-7")

        cls.addClassCleanup(Fixture.doClassCleanups)
        with patch.object(test_phase_probe, "rerun", staged):
            Fixture.setUpClass()
        f = cls.case = Fixture()
        # The fixture copies candidate/core into both jobs. Restore stock 9310.
        manifest = f.ref.parents[1] / "preflight/core"
        manifest.write_text(
            manifest.read_text().replace(batch.probe.live.TARGET, rerun.INDEX_FILES[0])
        )
        if rerun.sha(manifest) != rerun.PHASE_CORE:
            raise AssertionError("Wrong reference core")
        for rank in range(8):
            folder = f.attempt / f"rank-{rank}"
            write(folder / "index-batch.json", batch.ledger(rank))
            write(
                folder / "fused-counts.json",
                [
                    dict(rank=rank, step=s, proof=example("fused"))
                    for s in range(201, 245)
                ],
            )
        (f.attempt / "run").write_text(str(f.run_dir))
        result = f.shell(f.prefix)
        if result.returncode:
            raise AssertionError(result.stderr)
        (f.attempt / "partial-verified").touch()

    def test_rehearsal(self):
        dry = probe.rehearsal(self.tools, "worker-7")
        self.assertIn(self.case.plan["manifests"]["candidate/helpers"], dry)
        self.assertEqual(self.case.plan["stop"], 244)
        self.assertEqual(
            rerun.sha(self.case.root / "candidate.patch"), batch.probe.live.PATCH
        )
        with self.assertRaises(ValueError):
            probe.command(self.tools, "worker-1,worker-7")

    def test_export(self):
        result = self.read()
        self.assertEqual(result.returncode, 0, result.stderr)
        for token in (str(self.case.root), "host_ns", "worker-7", "fused-counts"):
            self.assertNotIn(token, result.stdout)
        data = json.loads(result.stdout)
        self.assertEqual(data["coverage"]["calls"], 192)
        self.assertEqual(data["coverage"]["helpers"], 768)
        self.assertEqual(data["verified_draws"], 352)
        self.assertEqual(data["compiled_calls"], 11264)
        self.assertEqual(data["fused_calls"], 44 * 8 * 48)
        self.assertTrue(data["partition"])
        self.assertAlmostEqual(data["index_call"]["seconds"], 192 * 0.14)
        self.assertIs(probe.validate(data, 100, fixture=True), data)
        text = probe.report(data, 100, fixture=True)
        self.assertIn("16,896 fused calls", text)
        self.assertIn("| 9723 | 158.05 | 102.02 |", text)
        with self.assertRaises(ValueError):
            probe.validate(data, 100)
        for change in (
            dict(fused_calls=44 * 8 * 47),
            dict(fused_calls=16896.0),
            dict(partition={}),
            dict(verified_draws=351),
            dict(coverage=data["coverage"] | dict(batch_calls=191)),
        ):
            with self.subTest(change=tuple(change)), self.assertRaises(ValueError):
                probe.validate(data | change, 100, fixture=True)
        self.assertNotEqual(self.read(101).returncode, 0)

    def test_staged_guard(self):
        f = self.case
        folder = f.attempt / "rank-6"
        fused = folder / "fused-counts.json"
        prefix = f.attempt / "prefix.json"
        saved = prefix.read_bytes()
        for path, old, new in (
            (fused, '"rank": 6', '"rank": 5'),
            (fused, '"step": 244', '"step": 243'),
            (fused, '"recompute": 24', '"recompute": 23'),
            (fused, '"fused": 48', '"fused": 48.0'),
            (fused, '"mode": "fused"', '"mode": "original"'),
            (folder / "index-batch.json", '"batch_calls": 1', '"batch_calls": 0'),
        ):
            with self.subTest(change=new), replaced(path, old, new):
                try:
                    self.assertNotEqual(self.read().returncode, 0)
                    self.assertNotEqual(f.shell(f.prefix).returncode, 0)
                finally:
                    # The shell truncates its prefix file on a failed check.
                    prefix.write_bytes(saved)
