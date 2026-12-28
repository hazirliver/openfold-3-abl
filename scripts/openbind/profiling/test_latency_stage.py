"""Regression coverage for the standalone live replay and its evidence."""

import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import latency_stage as stage
from scripts.openbind.profiling import latency_trial, warm_extensions


class Trial(unittest.TestCase):
    def test_stage_one_isolated_tuned_job(self):
        with tempfile.TemporaryDirectory() as name:
            folder = stage.stage(Path(name) / "trial")
            cmd, dry = stage.prepare(folder, "worker-0")
            self.assertNotIn("--submit", cmd)
            self.assertIn("candidate candidate-joint-tiles 100", dry)
            self.assertNotIn("candidate candidate-joint-original 101", dry)
            trial = (folder / "latency_trial.py").read_text()
            self.assertIn("def replay(self", trial)
            self.assertNotIn("if self.check:", trial)
            self.assertIn("pool.sync()", trial)

    def test_check_every_update_and_comparison(self):
        row = dict(
            rank=0,
            graphs=3980,
            checked_calls=100,
            parameters=4147,
            elements=368293788,
            updates=[
                dict(step=i, compared=i <= 220, active=3904) for i in range(201, 401)
            ],
        )
        latency_trial.validate(row, 0)
        for changed in (
            dict(graphs=3999),
            dict(checked_calls=99),
            dict(updates=row["updates"][:-1]),
        ):
            with self.assertRaises(ValueError):
                latency_trial.validate(dict(row, **changed), 0)
        row["updates"][19]["compared"] = False
        with self.assertRaises(ValueError):
            latency_trial.validate(row, 0)

    def test_full_artifact_binding(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            for part in ("a", "b"):
                folder = root / part
                folder.mkdir()
                for child in ("manifest", "first", "second"):
                    path = folder / child
                    path.write_text("original")
                    path.chmod(0o400)
            original = warm_extensions.stamp(root)
            path.chmod(0o600)
            with self.assertRaises(ValueError):
                warm_extensions.stamp(root)
            path.write_text("modified")
            path.chmod(0o400)
            self.assertNotEqual(warm_extensions.stamp(root), original)
            path.unlink()
            path.symlink_to(folder / "first")
            with self.assertRaises(ValueError):
                warm_extensions.stamp(root)
