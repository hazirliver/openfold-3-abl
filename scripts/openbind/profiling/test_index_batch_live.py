"""Rehearse the actual five-update reader in a local synthetic job."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_batch_live as live
from scripts.openbind.profiling import test_stack_index as base


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        folder = live.stage(parent / "trial")
        spec = importlib.util.spec_from_file_location(
            "scripts.openbind.profiling._verify_batch", folder / "rerun.py"
        )
        rerun = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rerun)
        rows = base.rows

        def batched(rank):
            return [
                r
                | dict(batch_tables=6, batch_groups=5, batch_calls=1, batch_fallbacks=1)
                for r in rows(rank)
            ]

        class Fixture(base.StackIndexTest):
            pass

        cls.addClassCleanup(Fixture.doClassCleanups)
        with patch.object(base, "rerun", rerun), patch.object(base, "rows", batched):
            Fixture.setUpClass()
        cls.case = case = Fixture
        live.verify_plan(case.plan)
        run = subprocess.run(
            [
                sys.executable,
                "-BS",
                case.attempt / "tools/prefix.py",
                case.run_dir,
                case.root / "audit-8050",
                case.ref,
            ],
            cwd=case.root,
            env=case.env,
            capture_output=True,
            text=True,
        )
        if run.returncode:
            raise ValueError(run.stderr)
        (case.attempt / "prefix.json").write_text(run.stdout)
        (case.attempt / "partial-verified").touch()
        (case.attempt / "run").write_text(str(case.run_dir))

    def reader(self, job=100):
        return subprocess.run(
            [sys.executable, "-BS", "-", str(job)],
            cwd=self.case.root,
            env=self.case.env,
            text=True,
            capture_output=True,
            input=live.emit(),
        )

    def test_prior(self):
        live.prior()
        for name in (
            "launcher_sha256",
            "patch_sha256",
            "index_patch_sha256",
            "index_verifier_sha256",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                live.verify_plan(self.case.plan | {name: "0" * 64})

    def test_round_trip(self):
        r = self.reader()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn(str(self.case.root), r.stdout)
        data = json.loads(r.stdout)
        self.assertEqual(data["job"], 100)
        self.assertEqual(data["index"]["batch_groups"], 200)
        self.assertEqual(data["index"]["batch_fallbacks"], 40)
        with self.assertRaises(ValueError):
            live.validate(data, 100)
        # Let the synthetic receipt exercise the historical job number check.
        data["job"] = 9999
        self.assertEqual(live.validate(data, 9999), data)
        for field in (
            "first_calls",
            "compiled_calls",
            "native_gradient_checks",
            "matches",
        ):
            with self.assertRaises(ValueError):
                live.validate(data | {field: 0}, 9999)
        data["per_rank"][0][1]["batch_groups"] -= 1
        with self.assertRaises(ValueError):
            live.validate(data, 9999)

    def test_corrupt(self):
        self.assertNotEqual(self.reader(101).returncode, 0)
        p = self.case.attempt / "rank-7" / "index-checks.json"
        raw = p.read_bytes()
        try:
            data = json.loads(raw)
            data[-1]["batch_groups"] -= 1
            p.write_text(json.dumps(data))
            self.assertNotEqual(self.reader().returncode, 0)
        finally:
            p.write_bytes(raw)
