"""Verify trial-first power exports locally, including the staged pair reader."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import test_tpf_overlap_pair as stage
from scripts.openbind.profiling import tpf_overlap_power as power
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index_optimizer_power import cli


class Staged(unittest.TestCase):
    def test_private_reader(self):
        fixture = stage.OverlapPair()
        self.addCleanup(fixture.doClassCleanups)
        fixture.setUpClass()
        result = fixture.staged()
        self.assertEqual(result.returncode, 0, result.stderr)
        pair = json.loads(result.stdout)
        # Synthetic jobs use small token counts and fixed rank durations.
        ranks = [[[15 * t] * 8 for _ in range(12)] for t in (5, 4)]
        blocks = dict(
            crop=768,
            jobs=list(stage.JOBS),
            rank_seconds=ranks,
            **power.dual.paired_blocks.summarize(ranks, [5, 4]),
        )
        with (
            patch.object(power.prior, "_receipts", return_value=(pair, blocks)),
            patch.object(power, "MATRIX", ""),
        ):
            code = cli(power, "--emit")
            for value in (
                power.pair.PLAN,
                power.pair.HELPERS,
                power.pair.PREBUILD,
                str(stage.JOBS),
                str(power.dual.DRAWS),
                power.dual.digest(blocks),
            ):
                self.assertIn(value, code)
            exported = fixture.staged(code)
            self.assertEqual(exported.returncode, 0, exported.stderr)
            for private in (str(fixture.root), "private", "rank-", "device"):
                self.assertNotIn(private, exported.stdout)
            data = json.loads(exported.stdout)
            self.assertEqual(power.check(data, candidate=True), power.dual.digest(data))
            with replaced(fixture.root / "candidate/preflight/helpers", "  ", "   "):
                bad = fixture.staged(code)
                self.assertNotEqual(bad.returncode, 0)
                self.assertFalse(bad.stdout)
                self.assertNotIn(str(fixture.root), bad.stderr)


class Power(unittest.TestCase):
    def setUp(self):
        # Reuse archived board samples with synthetic trial-first IDs.
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        name = "tpf-dual-768-pair.json"
        shutil.copyfile(card.ROOT / name, root / name)
        self.pair = card.read(root / name)
        for role, job in zip(power.ROLES, stage.JOBS, strict=True):
            self.pair[role]["job"] = job
        self.blocks = card.read(card.ROOT / "tpf-dual-768-pair-blocks.json")
        self.blocks["jobs"] = list(stage.JOBS)
        old = card.read(card.ROOT / "tpf-dual-768-power.json")
        self.data = power.prior.base._header(self.pair, self.blocks) | {
            k: old[k] for k in power.ROLES
        }
        self.path = root / f"{power.STEM}-pair.json"
        self.chunks = root / f"{power.STEM}-pair-blocks.json"
        write(self.path, self.pair)
        write(self.chunks, self.blocks)
        self.enterContext(patch.object(card, "ROOT", root))
        self.enterContext(patch.object(power, "MATRIX", ""))

    def test_digest_and_report(self):
        stamp = cli(power, "--candidate-digest", self.data).strip()
        self.assertEqual(stamp, power.dual.digest(self.data))
        for flag in ("--check", "--report"):
            with self.assertRaises(ValueError):
                cli(power, flag, self.data)
        with patch.object(power, "MATRIX", stamp):
            self.assertEqual(json.loads(cli(power, "--check", self.data)), self.data)
            report = cli(power, "--report", self.data)
            for token in (
                "Original 10052 → tiles 10051",
                "Tiles ran first",
                "seed 42",
                "221–400",
                "155/180",
                "40/49",
                "39/48",
                "38/43",
                "38/40",
                "+340.0",
                "91.51 → 91.07 | 499.6 → 494.8 | 76.0 → 75.1 | 6.97 → 6.38",
                "71.4% → 70.7% of the 700 W limit",
                "100% active and ≥630 W",
                "tpf-overlap-768-power.json",
            ):
                self.assertIn(token, report)
            self.assertNotIn("tpf-dual-768", report)
            rank = self.data["tiles"][1]
            rank[0], rank[1] = rank[1], rank[0]
            with self.assertRaises(ValueError):
                power.check(self.data, candidate=True)

    def test_wrong_schedule_or_readings(self):
        for change in (
            dict(timing="bad"),
            dict(blocks="bad"),
            dict(draws=power.dual.digest(power.dual.DRAWS43)),
            dict(tiles=self.data["original"]),
            dict(tiles=self.data["tiles"][:7]),
        ):
            with self.subTest(field=list(change)), self.assertRaises(ValueError):
                power.check(self.data | change, candidate=True)
        cell = self.data["original"][0][0]
        for i, value in ((0, True), (3, 99), (4, cell[4] + 0.02), (5, 0), (7, 0)):
            old, cell[i] = cell[i], value
            with self.subTest(index=i), self.assertRaises(ValueError):
                power.check(self.data, candidate=True)
            cell[i] = old

    def test_stale_receipts(self):
        write(self.chunks, self.blocks | dict(jobs=list(stage.JOBS[::-1])))
        with self.assertRaises(ValueError):
            power.emit()
        write(self.chunks, self.blocks)
        self.pair["original"]["job"] = stage.JOBS[1]
        write(self.path, self.pair)
        with self.assertRaises(ValueError):
            power.check(self.data, candidate=True)


if __name__ == "__main__":
    unittest.main()
