"""Rehearse only the private CPU fixture for the batched index clock."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import index_batch_clock as probe
from scripts.openbind.profiling import rerun, test_phase_probe
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index_clock_probe import spans


def ledger(rank, decision=True):
    module = SimpleNamespace(
        _split_ordered_groups=lambda obj: obj,
        _checked_index_batch=lambda keys, accepted, targets: accepted,
    )

    def index():
        decisions = []
        for n, accepted in ((3, decision), (2, False)):
            for _ in range(2):
                module._split_ordered_groups(None)
            decisions.append(
                module._checked_index_batch(list(range(n)), accepted, None)
            )
        return decisions

    module.get_final_atom_permutation_index = index
    rows = probe._watch(module, rank, lambda: step)
    for step in range(201, 246):
        if module.get_final_atom_permutation_index() != [decision, False]:
            raise AssertionError(f"Observer changed a decision at step {step}")
    return rows


class Coverage(unittest.TestCase):
    def test_activation_and_fallbacks(self):
        rows = [ledger(r) for r in range(8)]
        counts = probe.coverage(rows)
        self.assertEqual(counts["calls"], 192)
        self.assertEqual(counts["helpers"], 768)
        self.assertEqual(counts["batch_calls"], 192)
        self.assertEqual(counts["batch_fallbacks"], 192)
        self.assertEqual(counts["batch_groups"], 576)
        self.assertEqual(counts["batch_tables"], 960)
        for change in (
            dict(rank=1),
            dict(step=222),
            dict(helpers=2),
            dict(calls=True),
            dict(batch_calls=0),
            dict(batch_fallbacks=-1),
            dict(batch_tables=2),
            dict(batch_groups=0),
            dict(unexpected=1),
        ):
            with (
                self.subTest(change=change),
                patch.dict(rows[0][0], change),
                self.assertRaises(ValueError),
            ):
                probe.coverage(rows)
        for invalid in (
            rows[:-1],
            [rows[0][:-1], *rows[1:]],
            [ledger(r, False) for r in range(8)],
            [ledger(r, 1) for r in range(8)],
        ):
            with self.assertRaises(ValueError):
                probe.coverage(invalid)


class BatchClock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        tools = cls.tools = probe.stage(folder / "pilot")
        cls.reader = probe.emit()
        spec = importlib.util.spec_from_file_location(
            "scripts.openbind.profiling._batch_clock_rerun", tools / "rerun.py"
        )
        staged = cls.staged = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(staged)

        class Fixture(test_phase_probe.AuxiliaryProbeTest):
            clock = staticmethod(spans)
            command = probe.command(tools, "worker-7")

        cls.addClassCleanup(Fixture.doClassCleanups)
        with patch.object(test_phase_probe, "rerun", staged):
            Fixture.setUpClass()
        f = cls.case = Fixture()
        # The shared fixture normally copies candidate/core into its archived
        # control. Restore the one modified file and require the real 9310 digest.
        manifest = f.ref.parents[1] / "preflight/core"
        manifest.write_text(
            manifest.read_text().replace(probe.live.TARGET, rerun.INDEX_FILES[0])
        )
        if rerun.sha(manifest) != rerun.PHASE_CORE:
            raise ValueError("Wrong synthetic 9310 reference")
        for rank in range(8):
            write(f.attempt / f"rank-{rank}/index-batch.json", ledger(rank))
        (f.attempt / "run").write_text(str(f.run_dir))
        checked = f.shell(f.prefix)
        if checked.returncode:
            raise AssertionError(checked.stderr)
        (f.attempt / "partial-verified").touch()

    def read(self, job=100):
        return subprocess.run(
            [sys.executable, "-BS", "-", str(job)],
            cwd=self.case.root,
            env=self.case.env,
            input=self.reader,
            text=True,
            capture_output=True,
        )

    def test_disposable_scope(self):
        dry = probe.rehearsal(self.tools, "worker-7")
        self.assertIn(probe.HELPERS, dry)
        self.assertIn(probe.smoke.PLACEMENT, (self.tools / "rerun.py").read_text())
        self.assertIn("_watch(index_ops,", (self.tools / "trace_rank.py").read_text())
        self.assertEqual(
            rerun.sha(self.case.root / "candidate.patch"), probe.live.PATCH
        )
        plan = self.case.plan
        self.assertEqual(plan["expected_calls"], [rerun.PREP_CALL, rerun.CHUNK_CALL])
        self.assertEqual(plan["phase_probe_reference"], rerun.PHASE_PROBE_REFERENCE)
        self.assertEqual(plan["manifests"]["candidate/core"], probe.live.CORE)
        self.assertEqual(rerun.sha(rerun.HERE / "trace_rank.py"), probe.stock.TRACE)
        with self.assertRaises(ValueError):
            probe.command(self.tools, "worker-0,worker-1")
        with self.assertRaises(ValueError):
            rerun.validate_phase_probe(plan)
        for change in (
            dict(stop=205),
            dict(manifests=plan["manifests"] | {"candidate/core": rerun.PHASE_CORE}),
            dict(manifests=plan["manifests"] | {"baseline/core": rerun.PHASE_CORE}),
            dict(patch_sha256=rerun.STACK_PLACEMENT_PATCH),
            dict(expected_calls=plan["expected_calls"] + [rerun.INDEX_CALL]),
            dict(receiver_sha256=rerun.PREFIX_RECEIVER_SHA256),
            dict(aux_queue_sha256="0" * 64),
            dict(changes={}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.staged.validate_phase_probe(plan | change)

    def test_readback(self):
        result = self.read()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(str(self.case.root), result.stdout)
        self.assertNotIn("host_ns", result.stdout)
        data = json.loads(result.stdout)
        self.assertEqual(data["coverage"]["calls"], 192)
        self.assertEqual(data["verified_draws"], 352)
        self.assertEqual(data["compiled_calls"], 11264)
        self.assertEqual(data["sensitivity"]["hold"], 0)
        self.assertAlmostEqual(data["index_call"]["seconds"], 192 * 0.14)
        with self.assertRaises(ValueError):
            probe.validate(data, 100)
        data["job"] = 9999
        self.assertIs(probe.validate(data, 9999), data)
        checked = subprocess.check_output(
            [sys.executable, "-BS", "-m", probe.__name__, "--validate", "9999"],
            text=True,
            input=json.dumps(data),
        )
        self.assertEqual(json.loads(checked), data)
        for key, value in (
            ("batch_groups", 577),
            ("batch_calls", 192.0),
            ("helpers", True),
        ):
            bad = deepcopy(data)
            bad["coverage"][key] = value
            with self.assertRaises(ValueError):
                probe.validate(bad, 9999)
        for key, value in (
            ("reference_job", 9575),
            ("compiled_calls", 11263),
            ("coverage", {}),
        ):
            with self.assertRaises(ValueError):
                probe.validate(data | {key: value}, 9999)
        self.assertNotEqual(self.read(101).returncode, 0)

    def test_staged_rejections(self):
        f = self.case
        row = f.attempt / "rank-6/index-batch.json"
        prefix = f.attempt / "prefix.json"
        valid = prefix.read_bytes()
        for path, old, new in (
            (
                f.ref.parents[1] / "preflight/core",
                rerun.INDEX_FILES[0],
                probe.live.TARGET,
            ),
            (
                f.root / "candidate/preflight/core",
                probe.live.TARGET,
                rerun.INDEX_FILES[0],
            ),
            (f.root / "candidate.patch", "diff --git", "wrong"),
            (
                f.run_dir / "dispatch.json",
                '"turbo_attention": 360',
                '"turbo_attention": 361',
            ),
            (row, '"batch_calls": 1', '"batch_calls": 0'),
            (row, '"rank": 6', '"rank": 6, "rank": 6'),
            (f.attempt / "rank-2/receiver.json", '"ordinal": 44', '"ordinal": 43'),
        ):
            with self.subTest(path=path), replaced(path, old, new):
                self.assertNotEqual(self.read().returncode, 0)
                self.assertNotEqual(f.shell(f.prefix).returncode, 0)
            # A failing shell prefix truncates the fixture export.
            prefix.write_bytes(valid)
        with replaced(f.obs / "phase-00002.json", '"index_call"', '"loss"'):
            self.assertNotEqual(self.read().returncode, 0)
        extra = f.attempt / "rank-6/index-checks.json"
        extra.symlink_to(row)
        try:
            self.assertNotEqual(self.read().returncode, 0)
        finally:
            extra.unlink()
