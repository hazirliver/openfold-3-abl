"""Offline checks for the four indexed single-node jobs."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from itertools import combinations
from unittest.mock import patch

from scripts.openbind.profiling import index_adds_variation as variation


def cli(flag, rows=None):
    with (
        patch.object(sys, "argv", [variation.__name__, flag]),
        patch.object(sys, "stdin", io.StringIO(json.dumps(rows))),
        redirect_stdout(io.StringIO()) as output,
    ):
        variation.main()
    return output.getvalue()


class Archive(unittest.TestCase):
    def test_scope(self):
        readers, _ = variation._inputs()
        self.assertEqual(
            [(name, jobs) for name, jobs, *_ in readers],
            [
                ("repeat-3hMdWFoA", (9725, 9726)),
                ("repeat-gPt0JyV5", (9874, 9873)),
                ("repeat-dawdRAhw", (9980, 9981)),
            ],
        )
        self.assertEqual(
            [(job, key) for _, _, runs, _, _ in readers for job, key, _ in runs],
            [
                (9726, "candidate-index"),
                (9873, "candidate-index"),
                (9980, "candidate-adds-original"),
                (9981, "candidate-adds-fused"),
            ],
        )
        emitted = cli("--emit")
        for reader, pins in zip(readers, variation.CAMPAIGNS, strict=True):
            name, _, _, script, stamp = reader
            compile(script, name, "exec")
            for token in (name, *pins[2:], stamp):
                self.assertIn(token, emitted)

    def test_wrong_campaign(self):
        first, second, third = variation.CAMPAIGNS
        switched = (first[0], second[1], *first[2:])
        with (
            patch.object(variation, "CAMPAIGNS", (switched, second, third)),
            self.assertRaises(ValueError),
        ):
            variation.emit()

    def test_missing_archive_discloses_no_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [sys.executable, "-BS", "-"],
                cwd=tmp,
                input=cli("--emit"),
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertIn("Variation check failed", result.stderr)
            self.assertNotIn(tmp, result.stderr)
            self.assertNotIn("repeat-", result.stderr)


class Aggregates(unittest.TestCase):
    def setUp(self):
        # Construct three identical controls without assuming any particular
        # cross-campaign distance. Keep the actual paired clipping receipt.
        _, arms = variation._inputs()
        control, fused = arms[-2:]
        synthetic = [dict(control, job=job) for job in variation.JOBS[:-1]] + [fused]
        self.enterContext(
            patch.object(variation, "_inputs", return_value=([], synthetic))
        )
        clip = variation.clip
        receipt = clip.check(
            variation.card.read(variation.card.ROOT / f"{clip.STEM}-clip.json")
        )
        pair = dict(receipt)
        del pair["timing_sha256"]
        matched = dict.fromkeys((*clip.variation.DISTS, *clip.variation.SIGNED), 0.0)
        both = control["preclip"]["above_threshold"]
        matched.update(
            both_clipped=both, clip_disagreements=0, shared_unclipped=1600 - both
        )
        self.rows = [
            dict(pair if j == fused["job"] else matched, left=i, right=j)
            for i, j in combinations(variation.JOBS, 2)
        ]
        self.pin = variation.digest(self.rows)
        self.enterContext(patch.object(variation, "PIN", self.pin))

    def test_offline_modes(self):
        with patch.object(variation, "PIN", ""):
            self.assertEqual(cli("--candidate-digest", self.rows).strip(), self.pin)
            for mode in ("--check", "--report"):
                with self.assertRaises(ValueError):
                    cli(mode, self.rows)
        self.assertEqual(json.loads(cli("--check", self.rows)), self.rows)
        report = cli("--report", self.rows)
        self.assertIn("0–0 | 8 | 8 | 8", report)
        self.assertIn("9980 → 9981", report)
        self.assertNotIn("repeat-", report)

    def test_validation_before_binding(self):
        with patch.object(variation, "PIN", ""):
            for invalid in (self.rows[:-1], self.rows[::-1], self.rows * 2):
                with self.assertRaises(ValueError):
                    variation.validate(invalid, candidate=True)
            for index, change in (
                (0, dict(left=9725)),
                (0, dict(extra="private")),
                (0, dict(clip_disagreements=True)),
                (1, dict(mean_abs_rank_loss_delta=float("nan"))),
                (1, dict(max_abs_rank_loss_delta=0.1)),
                (2, dict(max_abs_rank_preclip_delta=0.2)),
                (2, dict(mean_abs_rank_capped_delta=0.001)),
                (-1, dict(mean_abs_unclipped_loss_delta=0.001)),
            ):
                with (
                    self.subTest(change=change),
                    patch.dict(self.rows[index], change),
                    self.assertRaises(ValueError),
                ):
                    variation.validate(self.rows, candidate=True)

    def test_candidate_cannot_bypass_pin(self):
        with patch.dict(self.rows[2], mean_abs_unclipped_loss_delta=0.001):
            with patch.object(variation, "PIN", ""):
                variation.validate(self.rows, candidate=True)
            with self.assertRaises(ValueError):
                variation.validate(self.rows, candidate=True)


if __name__ == "__main__":
    unittest.main()
