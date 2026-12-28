"""Offline controls, synthetic additions and isolated campaign checks."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import adds16_variation as variation
from scripts.openbind.profiling import hopper_tails as tails
from scripts.openbind.profiling import test_graph_depth as fixtures
from scripts.openbind.profiling.test_adds16_pair_check import fixture


def cli(*flags, rows=None):
    with (
        patch.object(sys, "argv", [variation.__name__, *flags]),
        patch.object(sys, "stdin", io.StringIO(json.dumps(rows))),
        redirect_stdout(io.StringIO()) as output,
    ):
        variation.main()
    return output.getvalue()


class History(unittest.TestCase):
    def test_offline(self):
        with patch.object(variation.clip, "timing", side_effect=AssertionError):
            rows = json.loads(cli("--history"))
            self.assertEqual([r["clip_disagreements"] for r in rows], [17, 14, 19])
            self.assertEqual(json.loads(cli("--check", "--history", rows=rows)), rows)
            code = cli("--emit", "--history")
            self.assertIn("stack16_delivery", code)
            self.assertIn("stack16_optimizer", code)
            self.assertIn("index16_pair", code)
            self.assertNotIn("adds16_pair", code)
            rows[1]["norm_mae"] += 0.001
            with self.assertRaises(ValueError):
                variation.validate(rows, history=True)


class Report(unittest.TestCase):
    def setUp(self):
        # Reuse the indexing controls and distances. In this synthetic fixture
        # 9955 repeats 9888 exactly and 9954 repeats 9889.
        card, clip = variation.card, variation.clip
        self.record, _ = fixture((9955, 9954))
        self.enterContext(patch.object(clip, "timing", return_value=self.record))
        stem = variation.base.power.STEM
        data = card.read(card.ROOT / (stem + "-variation.json"))
        original = card.read(card.ROOT / (stem + "-clip.json"))
        groups = {}
        for name, alias in zip(clip.GROUPS, clip.base.GROUPS, strict=True):
            g = groups[name] = dict(original["groups"][alias])
            g["original"] = g.pop("control")
            g["fused"] = g.pop("indexed")
        self.receipt = dict(
            original,
            left=9955,
            right=9954,
            groups=groups,
            timing_sha256=variation.digest(self.record),
        )
        read = card.read

        def synthetic(path):
            if path == card.ROOT / "stack16-adds-768-clip.json":
                return self.receipt
            return read(path)

        self.enterContext(patch.object(card, "read", synthetic))
        aliases = {9955: 9888, 9954: 9889}
        pairs = {(r["left"], r["right"]): r for r in data}
        pairs[9888, 9888] = dict.fromkeys(variation.base.FIELDS, 0) | dict(
            first_loss=None, first_norm=None
        )
        self.rows = [
            dict(pairs[aliases.get(i, i), aliases.get(j, j)], left=i, right=j)
            for i, j in combinations(variation.JOBS, 2)
        ]

    def test_jobs_and_reader_scope(self):
        readers, _ = variation._inputs(False)
        self.assertEqual(len(readers), 4)
        self.assertEqual(
            [(job, side) for _, _, runs, _, _ in readers for job, side, _ in runs],
            [
                (9552, "candidate"),
                (9627, "baseline"),
                (9888, "baseline"),
                (9955, "candidate"),
                (9954, "candidate"),
            ],
        )
        for name, _, _, source, _ in readers:
            compile(source, name, "exec")
        code = cli("--emit")
        for text in (
            "repeat-tXQccV6O",
            "adds16_pair",
            variation.clip.source.PLAN,
            variation.clip.source.READER,
            variation.digest(self.record),
        ):
            self.assertIn(text, code)
        with patch.dict(self.record, trial_first=False), self.assertRaises(ValueError):
            variation.emit()

    def test_ten_summaries(self):
        result = json.loads(cli("--check", rows=self.rows))
        self.assertEqual(result, self.rows)
        self.assertEqual(len(result), 10)
        report = cli("--report", rows=result)
        self.assertIn("9955 → 9954 | 201 | 201 | 16", report)
        self.assertIn("9888 → 9955 | None | None | 0", report)
        self.assertIn("six control pairs", report)
        self.assertNotIn("9889", report)
        self.assertNotIn(variation.quality.CAMPAIGN, report)

    def test_tampering(self):
        for rows in (self.rows[1:], self.rows[::-1], [*self.rows, self.rows[0]]):
            with self.assertRaises(ValueError):
                variation.validate(rows)
        for index, change in (
            (-1, dict(left=9954, right=9955)),
            (-1, dict(extra="private")),
            (-1, dict(first_norm=True)),
            (-1, dict(clip_disagreements=15)),
            (-1, dict(capped_mae=float("inf"))),
            (0, dict(loss_mae=self.rows[0]["loss_mae"] + 0.001)),
            (2, dict(norm_mae=1.5)),
            (2, dict(first_loss=202)),
        ):
            with (
                self.subTest(change=change),
                patch.dict(self.rows[index], change),
                self.assertRaises(ValueError),
            ):
                variation.validate(self.rows)
        bad = self.rows[-1] | dict(norm_mae=self.rows[-1]["norm_mae"] + 0.001)
        # Preserve triangle consistency by also changing the identical control.
        with (
            patch.dict(self.rows[-2], norm_mae=bad["norm_mae"]),
            self.assertRaises(ValueError),
        ):
            variation.validate([*self.rows[:-1], bad])
        with (
            patch.dict(self.receipt, timing_sha256="0" * 64),
            self.assertRaises(ValueError),
        ):
            variation.report(self.rows)


class Collector(unittest.TestCase):
    """Exercise the emitted collector with real loaders and small reader stubs."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.readers = []
        groups = ((9552,), (9627,), (9888,), (9955, 9954))
        stamp = variation.digest(tails.stats(dict.fromkeys(range(3200), 1.0)))
        for index, jobs in enumerate(groups):
            folder = f"repeat-{index:08d}"
            side = "baseline" if index in (1, 2) else "candidate"
            base = cls.root / folder / side
            base.mkdir(parents=True)
            runs = []
            for job in jobs:
                _, run = fixtures.fixture(base, str(job), str(job), 8, world=16)
                cls.last = run.rename(run.with_name(f"compare-turbo-768-{job}"))
                replay = cls.last / "replay/epoch-00002"
                replay.mkdir(parents=True)
                for rank in range(16):
                    (replay / f"rank-{rank:05d}.pt").write_text(f"state {rank}")
                runs.append((job, side, stamp))
            cls.readers.append(
                (folder, jobs, runs, f"print({index})", variation.digest(index))
            )
        with patch.object(variation, "_inputs", return_value=(cls.readers, [])):
            cls.code = variation.emit()

    def collect(self, *, reject=False):
        result = subprocess.run(
            [sys.executable, "-BS", "-"],
            cwd=self.root,
            env={"PYTHONPATH": str(variation.rerun.ROOT)},
            text=True,
            input=self.code,
            capture_output=True,
        )
        if reject:
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertNotIn(str(self.root), result.stderr)
            return None
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_complete(self):
        rows = self.collect()
        self.assertEqual(len(rows), 10)
        self.assertEqual((rows[-1]["left"], rows[-1]["right"]), (9955, 9954))
        self.assertTrue(all(r["norm_mae"] == r["loss_mae"] == 0 for r in rows))
        self.assertNotIn("example", json.dumps(rows))
        with patch.object(self, "code", self.code.replace("print(3)", "print(4)")):
            self.collect(reject=True)

    def test_rank_15(self):
        path = self.last / "metrics/rank-00015.jsonl"
        replay = self.last / "replay/epoch-00002/rank-00015.pt"
        for file, before, after in (
            (path, '"valid_tokens": 301', '"valid_tokens": 300'),
            (path, '"pdb_id": ["example"]', '"pdb_id": ["different"]'),
            (path, '"recycles": 1', '"recycles": 2'),
            (path, '"lr": 0.01', '"lr": 0.02'),
            (path, '"grad_norm": 1.0, "batch_idx"', '"grad_norm": 2.0, "batch_idx"'),
            (replay, "state 15", "state 7"),
        ):
            with self.subTest(field=before), fixtures.replaced(file, before, after):
                self.collect(reject=True)
