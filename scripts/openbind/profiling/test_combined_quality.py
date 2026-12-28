"""Rehearse panel generation with archived report shapes only, without Slurm."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import combined_quality as quality


class Panels(unittest.TestCase):
    def test_exclude_instrumented_or_misbound_timing(self):
        for profile, stamp in (
            (True, quality.first.PLAN),
            (False, quality.second.PLAN),
        ):
            with self.assertRaises(ValueError):
                quality.check(dict(seed=42, instrumented=profile, plan_sha256=stamp))

    def test_rehearse_both_readers(self):
        root = quality.first.rerun.ROOT / "docs/research/profiling/hopper-20261225"
        for seed, module, suffix in (
            (43, quality.repeat, "-seed43"),
            (42, quality.panel, ""),
        ):
            with self.subTest(seed=seed), tempfile.TemporaryDirectory() as name:
                folder = Path(name)
                path = root / f"tpf-overlap{suffix}-768-pair.json"
                report = json.loads(path.read_bytes())
                receipt = quality.stage(folder, "repeat-fixture1", seed, report)
                self.assertIn("10 evaluations", receipt)
                launcher = folder / module.SCRIPT
                reader = launcher.with_suffix(".py")
                compile(reader.read_text(), str(reader), "exec")
                self.assertIn(quality.first.stage.smoke.CORE, launcher.read_text())
                self.assertNotIn(quality.first.rerun.PHASE_CORE, launcher.read_text())
                if seed == 43:
                    for path in (launcher, reader):
                        self.assertIn(quality.first.stage.smoke.PATCH, path.read_text())
                    self.assertIn(quality.second.SNAPSHOT, reader.read_text())
                    self.assertIn(
                        'plan.get("receiver_loop") is not True', launcher.read_text()
                    )
                    self.assertIn('if "receiver_loop" in result', launcher.read_text())
                    self.assertIn("snapshot=$(sed", launcher.read_text())
                    self.assertIn('== "$snapshot"', launcher.read_text())
                else:
                    self.assertIn(quality.first.HELPERS, launcher.read_text())
