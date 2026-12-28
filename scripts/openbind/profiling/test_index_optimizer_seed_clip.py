"""Reject stale, incomplete or changed scalar clipping exports for seed 43."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_optimizer_seed_clip as clip
from scripts.openbind.profiling import index_optimizer_seed_power as power
from scripts.openbind.profiling import receiver_pair
from scripts.openbind.profiling import test_index_optimizer_seed_check as fixture
from scripts.openbind.profiling.test_graph_depth import write
from scripts.openbind.profiling.test_index_optimizer_power import cli
from scripts.openbind.profiling.test_stack_seed_plain_clip import draws


class Clip(unittest.TestCase):
    def setUp(self):
        with patch.object(fixture, "JOBS", power.JOBS):
            self.pair, _ = fixture.fixture()
        arms = [self.pair[k] for k in power.ROLES]
        runs = [draws(0), draws(1)]
        for arm, data in zip(arms, runs, strict=True):
            arm.update(receiver_pair.tails(data))
        self.pair["comparison"].update(
            mean_abs_mean_loss_delta=1 / 1600,
            max_abs_mean_loss_delta=1 / 8,
            mean_abs_rank_preclip_delta=51 / 1600,
            max_abs_rank_preclip_delta=29,
            mean_capped_norm_delta=0.0,
            worst_step=400,
            worst_mean_loss_delta=1 / 8,
            worst_step_largest_rank_delta=1.0,
        )
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = tmp / f"{power.STEM}-pair.json"
        write(self.path, self.pair)
        self.enterContext(patch.object(card, "ROOT", tmp))
        self.enterContext(patch.object(clip, "PIN", ""))
        self.row = clip.first.summarize(arms, runs, clip.first.digest(self.pair))

    def test_reader(self):
        code = cli(clip, "--emit")
        for token in (
            power.CAMPAIGN,
            str(power.JOBS),
            power.launch.PLAN,
            power.READER,
            power.HELPERS,
            power.LAUNCHER,
            "pair.side(key)",
            self.row["timing_sha256"],
        ):
            self.assertIn(token, code)
        self.pair["batched"]["first_clip_calls"] = 0
        write(self.path, self.pair)
        with self.assertRaises(ValueError):
            clip.emit()

    def test_threshold_and_last_rank(self):
        left, right = self.row["clip_masks"]
        self.assertEqual((left[0], right[0], left[-1], right[-1]), (6, 4, 0, 128))
        self.assertEqual(self.row["first_norm"], 201)
        self.assertEqual(self.row["first_loss"], 400)
        self.assertEqual(self.row["both_clipped"], 1)
        self.assertEqual(self.row["clip_disagreements"], 2)
        stamp = cli(clip, "--candidate-digest", self.row).strip()
        self.assertEqual(stamp, clip.first.digest(self.row))
        for flag in ("--check", "--report"):
            with self.assertRaises(ValueError):
                cli(clip, flag, self.row)
        with patch.object(clip, "PIN", stamp):
            self.assertEqual(json.loads(cli(clip, "--check", self.row)), self.row)
            report = cli(clip, "--report", self.row)
            for token in (
                "Compiled 10042 → batched 10041",
                "seed 43",
                "Batched ran first",
                "1,600 rank draws",
                "2 draws across 2 updates",
                "Loss | 1 | 400",
                "index-optimizer-768-smoke.json",
                f"{self.row['mean_loss_delta']:+.6f} in mean loss",
            ):
                self.assertIn(token, report)
            self.assertNotIn(f"{power.STEM}-smoke.json", report)
            right[-1] = 64
            with self.assertRaises(ValueError):
                clip.check(self.row, candidate=True)

    def test_reject_inconsistent_counts(self):
        a, b = self.row["clip_masks"]
        for changes in (
            dict(clip_masks=[a[:-1], b]),
            dict(clip_masks=[[True, *a[1:]], b]),
            dict(clip_masks=[a, [*b[:-1], 256]]),
            dict(first_norm=202),
            dict(first_loss=True),
            dict(norm_changes=1),
            dict(loss_changes=9),
            dict(timing_sha256="0" * 64),
            dict(clip_disagreements=1),
            dict(mean_loss_delta=-self.row["mean_loss_delta"]),
            dict(left=10041, right=10042),
            dict(extra="private"),
        ):
            with self.subTest(field=list(changes)), self.assertRaises(ValueError):
                clip.check(self.row | changes, candidate=True)


if __name__ == "__main__":
    unittest.main()
