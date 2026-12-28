"""Offline checks for the paired 16-rank ordered-addition clipping audit."""

import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import adds16_pair_clip as clip
from scripts.openbind.profiling import hopper_tails, rerun
from scripts.openbind.profiling import test_adds16_pair as staged
from scripts.openbind.profiling.test_adds16_pair_check import fixture
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index16_pair_clip import synthetic
from scripts.openbind.profiling.test_index16_pair_power import collect

CAMPAIGN = "repeat-AB12cd34"
JOBS = (9982, 9981)


def example():
    """Exercise all four outcomes, including rank 15 on the final update."""
    record, _ = fixture(JOBS)
    data, runs = synthetic()
    for role, old in zip(clip.ROLES, clip.base.ROLES, strict=True):
        for k in ("preclip", "mean_preclip_grad_norm", "max_preclip_grad_norm"):
            record[role][k] = data[old][k]
    for k in (
        "mean_abs_mean_loss_delta",
        "max_loss_delta",
        "largest_changes",
        "mean_capped_norm_delta",
    ):
        record["comparison"][k] = data["comparison"][k]
    record["comparison"]["worst_update"] = hopper_tails.compare_samples(
        runs[0][1], runs[1][1], 16
    )["worst_update"]
    return record, runs


class Clip(unittest.TestCase):
    def setUp(self):
        self.record, self.runs = example()
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        schema = "stack16-optimizer-768.json"
        shutil.copyfile(clip.card.ROOT / schema, root / schema)
        self.enterContext(patch.object(clip.card, "ROOT", root))
        self.path = root / "stack16-adds-768-pair.json"
        write(self.path, self.record)
        self.code = clip.emit(CAMPAIGN)
        scope = {}
        # Exercise the exact methods sent to the private campaign.
        exec(self.code.partition("def collect():")[0], scope)
        self.summarize = scope["_summarize"]
        self.row = self.summarize(self.record, self.runs)

    def cli(self, *flags):
        with (
            patch.object(sys, "argv", [clip.__name__, *flags]),
            patch.object(sys, "stdin", io.StringIO(json.dumps(self.row))),
            redirect_stdout(io.StringIO()) as out,
        ):
            clip.main()
        return out.getvalue()

    def test_emit(self):
        self.assertEqual(self.cli("--emit", CAMPAIGN), self.code + "\n")
        for text in (
            CAMPAIGN,
            str(JOBS),
            "332c83eec97525a2825c0bcd4388a9e615eb3de59b750d3aa9f171696552cb39",
            "443928a2f3b2d459ebce4b3e45aa1859f1db8646c6f0a909e89318c8ec2a9393",
            clip.source.HELPERS,
            clip.source.LAUNCHER,
            clip.base.digest(self.record),
            'attempt(root, "candidate", key)',
        ):
            self.assertIn(text, self.code)
        self.assertNotIn("index16_pair", self.code)
        for name in ("", "../" + CAMPAIGN, CAMPAIGN + "0", "repeat-abcd!efg"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                clip.emit(name)
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):
            clip.emit(CAMPAIGN)

    def test_check_and_report(self):
        row = json.loads(self.cli("--check"))
        self.assertEqual((row["left"], row["right"]), JOBS)
        self.assertEqual(row["both_clipped"], 1)
        self.assertEqual(row["shared_unclipped"], 3197)
        self.assertEqual(row["clip_disagreements"], 2)
        self.assertEqual(row["groups"]["original_only"]["original"], 18)
        self.assertEqual(row["groups"]["fused_only"]["maximum"], 29)
        self.assertEqual(row["mean_abs_rank_preclip_delta"], 51 / 3200)
        self.assertEqual(row["mean_abs_rank_capped_delta"], 8 / 3200)
        self.assertEqual(row["mean_abs_rank_loss_delta"], 1 / 3200)
        report = self.cli("--report")
        for text in (
            "stack16-adds-768-pair.json",
            "fused job 9981 first",
            "| Original | 9982 | 2 |",
            "| Fused only | 1 |",
            "**0.002500**",
        ):
            self.assertIn(text, report)
        for text in (CAMPAIGN, "9888", "indexed", "sha256"):
            self.assertNotIn(text, report)
        self.assertEqual(clip.base.JOBS, (9888, 9889))

    def test_activity_independence(self):
        # A different valid activity reading changes the receipt digest only.
        arm = self.record["original"]
        for section in [arm["telemetry"], *arm["node_telemetry"]]:
            section["gpu"] = 85.0
        write(self.path, self.record)
        row = self.summarize(self.record, self.runs)
        self.assertNotEqual(self.row["timing_sha256"], row["timing_sha256"])
        self.assertEqual(
            clip.check(row), self.row | dict(timing_sha256=row["timing_sha256"])
        )
        with self.assertRaises(ValueError):
            clip.check(self.row)

    def test_invalid_groups(self):
        row = self.row
        groups = row["groups"]
        for target, change in (
            (row, dict(left=JOBS[1], right=JOBS[0])),
            (row, dict(threshold=9.0)),
            (row, dict(timing_sha256="0" * 64)),
            (row, dict(clip_disagreements=1)),
            (row, dict(mean_abs_rank_loss_delta=0.0)),
            (groups, dict(control_only=groups["original_only"])),
            (groups["fused_only"], dict(count=True)),
            (groups["original_only"], dict(capped=4.0)),
            (groups["both"], dict(loss=float("nan"))),
            (groups["neither"], dict(control=0.0)),
        ):
            with (
                self.subTest(fields=list(change)),
                patch.dict(target, change),
                self.assertRaises(ValueError),
            ):
                clip.check(row)
        with patch.dict(row, extra="test"), self.assertRaises(ValueError):
            clip.report(row)

    def test_timing_and_window(self):
        for obj, change in (
            (self.record, dict(trial_first=False)),
            (self.record, dict(additions_smoke_job=9513)),
            (self.record["original"], dict(job=JOBS[1])),
            (self.record["fused"]["coverage"], dict(fused=153599)),
            (self.record["comparison"], dict(matched_replay_ranks=15)),
        ):
            with (
                self.subTest(fields=list(change)),
                patch.dict(obj, change),
                self.assertRaises(ValueError),
            ):
                write(self.path, self.record)
                clip.emit(CAMPAIGN)
        batch = self.runs[1][1]
        with patch.dict(batch, {400: batch[400][:-1]}), self.assertRaises(ValueError):
            self.summarize(self.record, self.runs)
        with (
            patch.object(hopper_tails, "THRESHOLD", 11.0),
            self.assertRaises(ValueError),
        ):
            self.summarize(self.record, self.runs)


class Campaign(unittest.TestCase):
    def test_private_reader(self):
        stage = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        root, plan, _ = staged.paired(stage, CAMPAIGN, JOBS)
        result = collect(
            root,
            "import json\nfrom pathlib import Path\n"
            "from scripts.openbind.profiling import adds16_pair as pair\n"
            f"print(json.dumps(pair.extract(Path.cwd(), *{JOBS!r})))",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        # This archive uses synthetic token counts and learning rates.
        with (
            patch.object(clip, "timing", return_value=json.loads(result.stdout)),
            patch.multiple(
                clip.source,
                PLAN=rerun.sha(root / "plan.json"),
                HELPERS=plan["manifests"]["candidate/helpers"],
            ),
        ):
            code = clip.emit(CAMPAIGN)
            data = collect(root, code)
            self.assertEqual(data.returncode, 0, data.stderr)
            row = clip.check(json.loads(data.stdout))
            self.assertEqual(row["matched_samples"], 3200)
            self.assertEqual(row["clip_disagreements"], 0)
            self.assertEqual(row["mean_abs_rank_preclip_delta"], 0)
        for path, before in (
            (root / "plan.json", '"crop": 768'),
            (root / "run_pair.sh", "#!/bin/bash"),
            (root / "baseline/preflight/helpers", "  "),
            (
                root / "candidate/src" / staged.pair.TOOLS / "adds16_pair.py",
                "def extract",
            ),
        ):
            with self.subTest(path=path), replaced(path, before, before + "x"):
                result = collect(root, code)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn(str(root), result.stderr)
