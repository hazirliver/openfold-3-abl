"""Check timing clip bitmasks separately from the exact smoke comparisons."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_optimizer_clip as clip
from scripts.openbind.profiling import index_optimizer_power as power
from scripts.openbind.profiling import receiver_pair
from scripts.openbind.profiling.test_graph_depth import write
from scripts.openbind.profiling.test_index_optimizer_check import fixture
from scripts.openbind.profiling.test_index_optimizer_power import cli
from scripts.openbind.profiling.test_stack_seed_plain_clip import draws


class Aggregate(unittest.TestCase):
    def setUp(self):
        self.pair, _ = fixture()
        arms = [self.pair[k] for k in power.ROLES]
        runs = [draws(0), draws(1)]
        for arm, data in zip(arms, runs, strict=True):
            arm.update(receiver_pair.tails(data))
        comparison = self.pair["comparison"]
        comparison.update(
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
        self.enterContext(patch.object(power.card, "ROOT", tmp))
        self.enterContext(patch.object(clip, "PIN", ""))
        self.row = clip.summarize(arms, runs, clip.digest(self.pair))

    def test_reader(self):
        code = cli(clip, "--emit")
        for token in (
            power.CAMPAIGN,
            str(power.JOBS),
            power.trial.PLAN,
            power.trial.REPORT,
            power.trial.HELPERS,
            power.trial.index.live.LAUNCH,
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
        self.assertEqual(stamp, clip.digest(self.row))
        with self.assertRaises(ValueError):
            cli(clip, "--check", self.row)
        with patch.object(clip, "PIN", stamp):
            self.assertEqual(json.loads(cli(clip, "--check", self.row)), self.row)
            report = cli(clip, "--report", self.row)
            for token in (
                "Compiled 10012 → batched 10013",
                "2 draws across 2 updates",
                "Loss | 1 | 400",
                "6,240",
                "195,600",
                "[0, 4, 8, 36, 148]",
            ):
                self.assertIn(token, report)
            self.assertNotIn(power.CAMPAIGN, report)
            with self.assertRaises(ValueError):
                clip.check(
                    self.row | dict(clip_masks=[left[::-1], right[::-1]]),
                    candidate=True,
                )
            # A shift to another rank can preserve totals but break the pin.
            right[-1] = 64
            with self.assertRaises(ValueError):
                clip.check(self.row, candidate=True)

    def test_refuse_inconsistent_counts(self):
        a, b = self.row["clip_masks"]
        for changes in (
            dict(clip_masks=[a[:-1], b]),
            dict(clip_masks=[a, b, [0] * 200]),
            dict(clip_masks=[[True, *a[1:]], b]),
            dict(clip_masks=[a, [*b[:-1], 256]]),
            dict(clip_masks=[[9, *a[1:]], b]),
            dict(first_norm=202),
            dict(first_loss=True),
            dict(norm_changes=1),
            dict(loss_changes=9),
            dict(loss_changes=None),
            dict(first_norm=None),
            dict(timing_sha256="0" * 64),
            dict(mean_abs_rank_loss_delta=1),
            dict(clip_disagreements=1),
            dict(extra="private"),
        ):
            with self.subTest(field=list(changes)), self.assertRaises(ValueError):
                clip.check(self.row | changes, candidate=True)


if __name__ == "__main__":
    unittest.main()
