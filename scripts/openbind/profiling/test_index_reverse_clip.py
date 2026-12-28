"""Offline checks for the trial-first seed-42 indexing clip collector."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_reverse_clip as probe

card, reverse = probe.card, probe.reverse


class ReverseClip(unittest.TestCase):
    def setUp(self):
        # Use the known seed-42 distances as a fixture, changing only the jobs.
        original = card.INDEX_BATCH
        spec = probe.SPEC
        self.assertEqual(spec.jobs, (9874, 9873))
        self.assertEqual(spec.timing, "group-index-batch-768-reverse-pair")
        pair = self.pair = probe.clips.timing(original)
        for role, job in zip(spec.roles, spec.jobs, strict=True):
            pair[role]["job"] = job
        blocks = card.read(card.ROOT / f"{original.timing}-blocks.json")
        blocks["jobs"] = list(spec.jobs)
        self.blocks = blocks
        self.row = card.read(card.ROOT / f"{original.panel}-clip.json") | dict(
            left=9874, right=9873
        )
        prior = card.read
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

        def read(path):
            if path.name == f"{spec.timing}.json":
                return self.pair
            if path.name == f"{spec.timing}-blocks.json":
                return self.blocks
            return prior(path)

        self.enterContext(patch.object(card, "read", read))

    def test_roles(self):
        self.assertIs(probe.check(self.row), self.row)
        report = probe.report(self.row)
        for text in (
            "indexed trial first",
            "Job 9873 ran before control 9874",
            "[9874 → 9873](group-index-batch-768-reverse-pair.json)",
            "group-index-batch-768-clip.md",
            "Only 9874 is matched to 9873",
            "0.137759–0.177420 | 0.155272",
        ):
            self.assertIn(text, report)
        self.assertNotIn(probe.CAMPAIGN, report)
        # The observation about common peaks belongs only to the first run.
        self.assertNotIn("two largest norms", report)
        self.blocks["jobs"].reverse()
        with self.assertRaises(ValueError):
            probe.report(self.row)

    def test_reject_mismatches(self):
        for record, key, value in (
            (self.row, "left", 9873),
            (self.row, "right", 9726),
            (self.row, "clip_disagreements", 7),
            (self.row, "both_clipped", True),
            (self.row, "mean_abs_rank_capped_delta", 0.5),
            (self.pair, "train_seed", 43),
            (self.pair, "reference_job", 9874),
            (self.pair, "smoke_job", 9452),
            (self.pair["control"], "first_index_calls", 8),
            (self.pair["indexed"], "first_batch_checks", 12),
            (self.pair["indexed"]["preclip"], "threshold", 9),
            (self.pair["comparison"], "matched_replay_ranks", 7),
        ):
            with (
                self.subTest(key),
                patch.dict(record, {key: value}),
                self.assertRaises(ValueError),
            ):
                probe.check(self.row)

    def test_bound_export(self):
        with (
            patch.object(reverse, "stage") as stage,
            patch.object(reverse, "launch") as launch,
            patch.object(reverse.original, "snapshot"),
        ):
            script = probe.emit()
        launch.assert_called_once_with(stage.return_value, "worker-6")
        for pin in (reverse.original.PLAN, reverse.trial.HELPERS, reverse.trial.REPORT):
            self.assertNotIn(pin, script)
        for text in (
            f"verified('plan.json', '{reverse.PLAN}')",
            f"verified('candidate/preflight/helpers', '{reverse.HELPERS}')",
            f"verified('baseline/preflight/helpers', '{reverse.HELPERS}')",
            f"stack_index_pair.py', '{reverse.REPORT}')",
            "pair.extract(root, *(9874, 9873))",
            "zip(('baseline', 'candidate'), pair.KEYS, arms",
            probe.clips.digest(self.pair),
        ):
            self.assertIn(text, script)

        def reject(cwd, why):
            result = subprocess.run(
                [sys.executable, "-BS", "-"],
                input=script,
                cwd=cwd,
                env={},
                text=True,
                capture_output=True,
                timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(why, result.stderr)
            self.assertEqual(result.stdout, "")

        reject(self.root, "Wrong campaign")
        root = self.root / probe.CAMPAIGN
        root.mkdir()
        (root / "plan.json").write_text(json.dumps({"train_seed": 43}))
        reject(root, "Source changed")
