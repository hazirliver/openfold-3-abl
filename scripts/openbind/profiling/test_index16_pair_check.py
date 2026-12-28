"""Guard the published timing comparison against wrong roles and schedules."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_pair as pair
from scripts.openbind.profiling import index16_pair_check as checks
from scripts.openbind.profiling import paired_blocks, test_hopper_scorecard


class Receipts(unittest.TestCase):
    def setUp(self):
        self.timing, self.quality = test_hopper_scorecard.index16_receipts()
        self.blocks = test_hopper_scorecard.block_receipt(card.INDEX16, self.timing)

    def test_roles_and_routes(self):
        self.assertIs(checks.validate(self.timing), self.timing)
        for row, change in (
            (self.timing, dict(same_reference_placement=1)),
            (self.timing, dict(index_smoke_job=9367)),
            (self.timing, dict(optimizer_smoke_job=9622)),
            (self.timing["indexed"], dict(first_index_calls=8)),
            (self.timing["indexed"], dict(first_clip_calls=1)),
            (self.timing["control"], dict(first_index_calls=False)),
            (self.timing["control"]["receiver"]["timed"], dict(deliveries=1440)),
            (self.timing["comparison"], dict(matched_replay_ranks=15)),
        ):
            with (
                self.subTest(change=change),
                patch.dict(row, change),
                self.assertRaises(ValueError),
            ):
                checks.validate(self.timing)
        reader, roles, routes = paired_blocks._reader(pair.fields() | dict(crop=768))
        self.assertIs(reader, pair.extract)
        self.assertEqual(roles, checks.ROLES)
        self.assertEqual(routes, list(zip(pair.SIDES, pair.KEYS, strict=True)))

    def test_reconcile(self):
        arm = self.timing["indexed"]
        diff = self.timing["comparison"]
        for row, change in (
            (arm, dict(mean_loss=float("inf"))),
            (arm, dict(lr=0.1)),
            (arm, dict(seconds_per_update=1)),
            (arm, dict(timed_valid_tokens=810930)),
            (arm, dict(peak_allocated_bytes=100 << 30)),
            (arm["preclip"], dict(maximum=0.1)),
            (arm["power"], dict(updates=1440)),
            (arm["power"], dict(full_near_limit=10**6)),
            (arm["telemetry"], dict(joules=10.0)),
            (arm["node_telemetry"][0], dict(gpu=0)),
            (diff, dict(throughput_pct=10)),
            (diff["largest_changes"][0], dict(rank=16)),
            (diff["largest_changes"][1], dict(mean_contribution=13)),
            (diff["worst_update"], dict(step=401)),
        ):
            with (
                self.subTest(change=change),
                patch.dict(row, change),
                self.assertRaises(ValueError),
            ):
                checks.validate(self.timing)

    def test_blocks(self):
        self.assertIs(paired_blocks.verify(self.blocks, self.timing), self.blocks)
        for row, change in (
            (self.timing, dict(parent_job=8051)),
            (self.timing, dict(index_smoke_job=9721)),
            (self.timing["control"], dict(first_clip_calls=0)),
            (self.timing["indexed"], dict(first_index_calls=8)),
            (self.blocks, dict(jobs=[9889, 9888])),
        ):
            with (
                self.subTest(change=change),
                patch.dict(row, change),
                self.assertRaises(ValueError),
            ):
                paired_blocks.verify(self.blocks, self.timing)
        self.blocks["rank_seconds"][1][0][15] += 50
        with self.assertRaises(ValueError):
            paired_blocks.verify(self.blocks, self.timing)

    def test_export(self):
        args = [sys.executable, "-BS", "-m", checks.__name__]
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory())) / "timing.json"
        for opts, data in (([], self.timing), (["--blocks", str(tmp)], self.blocks)):
            result = subprocess.run(
                [*args, *opts], input=json.dumps(data), text=True, capture_output=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), data)
            if not opts:
                tmp.write_text(result.stdout)
        result = subprocess.run(
            args,
            input='{"crop":768,' + json.dumps(self.timing)[1:],
            text=True,
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
