"""Check seed-43 clipping at the threshold and at the last draw on rank seven."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from statistics import fmean
from unittest.mock import patch

from scripts.openbind.profiling import receiver_pair
from scripts.openbind.profiling import stack_seed_plain_clip as probe
from scripts.openbind.profiling import test_stack_seed_plain_replay as replay
from scripts.openbind.profiling.test_stack_seed_plain import fixture

SPEC = probe.SPEC


def draws(i):
    batch = {
        s: [dict(grad_norm=2.0, components=dict(loss=1.0)) for _ in range(8)]
        for s in range(201, 401)
    }
    batch[201][0]["grad_norm"] = (10.0, 9.0)[i]
    batch[201][1]["grad_norm"] = (18.0, 7.0)[i]
    batch[201][2]["grad_norm"] = (22.0, 12.0)[i]
    batch[400][7]["grad_norm"] = (6.0, 35.0)[i]
    batch[400][7]["components"]["loss"] += i
    means = {
        s: fmean(v["components"]["loss"] for v in rows) for s, rows in batch.items()
    }
    return {}, batch, means, list(range(221, 401)), dict.fromkeys(batch, 0.0003)


def timing(record):
    original = probe.card.read

    def read(path):
        if path.name == f"{SPEC.timing}.json":
            return record
        return original(path)

    return patch.object(probe.card, "read", read)


class Clip(unittest.TestCase):
    def setUp(self):
        pair, _ = fixture(SPEC.jobs)
        self.pair = pair
        self.runs = [draws(0), draws(1)]
        arms = [pair[k] for k in SPEC.roles]
        for arm, data in zip(arms, self.runs, strict=True):
            arm.update(receiver_pair.tails(data))
        v = probe.clips.variation
        self.row = v._pair(*arms, *map(v._draws, self.runs))
        pair["comparison"].update(
            mean_abs_mean_loss_delta=1 / 1600,
            max_abs_mean_loss_delta=1 / 8,
            mean_abs_rank_preclip_delta=51 / 1600,
            max_abs_rank_preclip_delta=29,
            mean_capped_norm_delta=0.0,
            worst_step=400,
            worst_mean_loss_delta=1 / 8,
            worst_step_largest_rank_delta=1.0,
        )
        self.enterContext(timing(pair))

    def cli(self, flag):
        output = io.StringIO()
        with (
            patch.object(sys, "argv", [probe.__name__, flag]),
            patch.object(sys, "stdin", io.StringIO(json.dumps(self.row))),
            redirect_stdout(output),
        ):
            probe.main()
        return output.getvalue()

    def test_export_and_report(self):
        row = json.loads(self.cli("--check"))
        self.assertEqual((row["left"], row["right"]), (9939, 9940))
        self.assertEqual(row["clip_disagreements"], 2)
        self.assertEqual(row["both_clipped"], 1)
        self.assertEqual(row["shared_unclipped"], 1597)
        self.assertEqual(row["mean_abs_rank_loss_delta"], 1 / 1600)
        self.assertEqual(row["mean_abs_rank_capped_delta"], 8 / 1600)
        report = self.cli("--report")
        for item in (
            "Original 9939 → fused 9940",
            "1,600",
            "standard optimizer",
            "Norm capped at 10",
        ):
            self.assertIn(item, report)
        self.assertNotIn(probe.CAMPAIGN, report)

    def test_reject_corruption(self):
        for target, edits in (
            (self.row, dict(left=9940, right=9939)),
            (self.row, dict(clip_disagreements=3)),
            (self.row, dict(both_clipped=True)),
            (self.row, dict(shared_unclipped=1598)),
            (self.row, dict(mean_abs_rank_capped_delta=0.2)),
            (self.row, dict(max_abs_rank_loss_delta=float("nan"))),
            (self.row, dict(max_abs_rank_loss_delta=0.1)),
            (self.row, dict(identifier="unexpected")),
            (self.pair, dict(receiver_loop=True)),
            (self.pair, dict(parent_job=8051)),
            (self.pair["fused"], dict(first_clip_calls=1)),
            (self.pair["original"]["preclip"], dict(threshold=11)),
            (self.pair["fused"]["preclip"], dict(above_threshold=3)),
            (self.pair["comparison"], dict(mean_abs_rank_preclip_delta=0.1)),
            (self.pair["comparison"], dict(max_abs_mean_loss_delta=0.1)),
            (self.pair["comparison"], dict(worst_mean_loss_delta=-0.2)),
        ):
            with (
                self.subTest(keys=list(edits)),
                patch.dict(target, edits),
                self.assertRaises(ValueError),
            ):
                probe.check(self.row)
        self.runs[1][1][400].pop()
        with self.assertRaises(ValueError):
            probe.clips.variation._draws(self.runs[1])

    def test_emit(self):
        script = self.cli("--emit")
        compile(script, "clip", "exec")
        for token in (
            probe.CAMPAIGN,
            probe.training.PLAN,
            probe.READER,
            "pair.extract(root, *(9939, 9940))",
            probe.clips.digest(self.pair),
        ):
            self.assertIn(token, script)


class Campaign(unittest.TestCase):
    def test_staged_reader(self):
        class Fixture(replay.PlainReplay):
            pass

        self.addCleanup(Fixture.doClassCleanups)
        with patch.object(replay.replay, "JOBS", SPEC.jobs):
            Fixture.setUpClass()
        trial = Fixture()
        record = json.loads(trial.extract(jobs=SPEC.jobs))
        pins = tuple(
            probe.training.rerun.sha(trial.root / name)
            for name in ("plan.json", "candidate/preflight/helpers", probe.READER)
        )
        with (
            timing(record),
            patch.object(probe, "CAMPAIGN", trial.root.name),
            patch.object(probe, "_pins", return_value=pins),
        ):
            output = trial.private(probe.emit())
            self.assertNotIn(str(trial.stage), output)
            self.assertNotIn("private", output)
            row = probe.check(json.loads(output))
            self.assertEqual(row["shared_unclipped"], 1600)
            self.assertEqual(row["clip_disagreements"], 0)
            self.assertEqual(row["mean_abs_rank_preclip_delta"], 0)
