"""Check the indexed clipping collector on synthetic and staged CPU receipts."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_adds_clip as clip
from scripts.openbind.profiling import receiver_pair
from scripts.openbind.profiling import test_index_adds_pair as staged
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index16_pair_power import collect
from scripts.openbind.profiling.test_index_adds_check import fixture
from scripts.openbind.profiling.test_stack_seed_plain_clip import draws

JOBS = (12003, 12005)
CAMPAIGN = "repeat-testAB12"


class Clip(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = root / f"{clip.STEM}-pair.json"
        self.record, _ = fixture(JOBS)
        self.runs = [draws(i) for i in range(2)]
        arms = [self.record[k] for k in clip.ROLES]
        for arm, run in zip(arms, self.runs, strict=True):
            arm.update(receiver_pair.tails(run))
        self.record["comparison"].update(
            mean_abs_mean_loss_delta=1 / 1600,
            max_abs_mean_loss_delta=1 / 8,
            mean_abs_rank_preclip_delta=51 / 1600,
            max_abs_rank_preclip_delta=29,
            mean_capped_norm_delta=0.0,
            worst_step=400,
            worst_mean_loss_delta=1 / 8,
            worst_step_largest_rank_delta=1.0,
        )
        write(self.path, self.record)
        self.archive = clip.card.ROOT
        self.enterContext(patch.object(clip.card, "ROOT", root))
        self.code = clip.emit(CAMPAIGN)
        scope = {}
        exec(self.code.partition("def collect():")[0], scope)
        scope["power"].stack = clip.variation.power.stack
        self.samples = scope["_draws"]
        self.row = scope["_pair"](*arms, *map(self.samples, self.runs))
        self.row["timing_sha256"] = clip.clips.digest(self.record)

    def cli(self, *args, text=None):
        with (
            patch.object(sys, "argv", [clip.__name__, *args]),
            patch.object(sys, "stdin", io.StringIO(text or json.dumps(self.row))),
            redirect_stdout(io.StringIO()) as out,
        ):
            clip.main()
        return out.getvalue()

    def test_emit(self):
        self.assertEqual(self.cli("--emit", CAMPAIGN), self.code + "\n")
        for token in (
            CAMPAIGN,
            clip.training.PLAN,
            clip.training.HELPERS,
            clip.training.REPORT,
            clip.training.index.live.LAUNCH,
            str(JOBS),
            self.row["timing_sha256"],
        ):
            self.assertIn(token, self.code)
        for bad in ("", "../" + CAMPAIGN, CAMPAIGN + "/", "repeat-test!B12"):
            with self.assertRaises(ValueError):
                clip.emit(bad)

    def test_clips(self):
        row = json.loads(self.cli("--check"))
        self.assertEqual((row["left"], row["right"]), JOBS)
        self.assertEqual(row["both_clipped"], 1)
        self.assertEqual(row["clip_disagreements"], 2)
        self.assertEqual(row["shared_unclipped"], 1597)
        self.assertEqual(row["mean_abs_rank_capped_delta"], 8 / 1600)
        self.assertEqual(row["mean_abs_rank_loss_delta"], 1 / 1600)
        with patch.object(clip.card, "ROOT", self.archive):
            history = clip.clips.history()
        with patch.object(clip.clips, "history", return_value=history):
            text = self.cli("--report")
        for token in ("Original 12003 → fused 12005", "1,600", "Norm capped at 10"):
            self.assertIn(token, text)
        self.assertNotIn(CAMPAIGN, text)

    def test_corruption(self):
        for bad in (
            dict(left=JOBS[1]),
            dict(both_clipped=True),
            dict(clip_disagreements=0),
            dict(shared_unclipped=1596),
            dict(mean_abs_rank_preclip_delta=0.04),
            dict(mean_abs_rank_capped_delta=0.01),
            dict(max_abs_rank_capped_delta=9),
            dict(max_abs_rank_loss_delta=0.5),
            dict(mean_abs_rank_loss_delta=float("nan")),
            dict(timing_sha256="0" * 64),
            dict(identifier="private"),
        ):
            with self.subTest(change=bad), self.assertRaises(ValueError):
                clip.check(self.row | bad)
        with self.assertRaises(ValueError):
            self.cli("--check", text='{"left": 0, ' + json.dumps(self.row)[1:])
        self.runs[1][1][400].pop()
        with self.assertRaises(ValueError):
            self.samples(self.runs[1])
        self.record["fused"]["first_batch_checks"] = 0
        write(self.path, self.record)
        with self.assertRaises(ValueError):
            clip.emit(CAMPAIGN)


class Campaign(unittest.TestCase):
    def test_private_export(self):
        stage = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        root, plan, _ = staged.fixture(stage)
        clip.training.verify(plan)
        result = collect(
            root,
            "from pathlib import Path\nimport json\n"
            "from scripts.openbind.profiling import stack_adds_pair as pair\n"
            f"print(json.dumps(pair.extract(Path.cwd(), *{staged.JOBS!r})))",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        # Synthetic tokens and learning rates differ from the public timing schema.
        record = json.loads(result.stdout)
        with patch.object(clip, "timing", return_value=record):
            code = clip.emit(root.name)
            result = collect(root, code)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                clip.check(json.loads(result.stdout))["shared_unclipped"], 1600
            )
        for token in ("private", str(stage), "device", "rank-", root.name):
            self.assertNotIn(token, result.stdout)
        for path, token in (
            (root / "baseline/preflight/helpers", "  "),
            (
                root
                / "candidate/src/scripts/openbind/profiling"
                / clip.training.READER,
                "def extract(",
            ),
        ):
            with self.subTest(path=path), replaced(path, token, token + "!"):
                result = collect(root, code)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
                self.assertNotIn(str(stage), result.stderr)
