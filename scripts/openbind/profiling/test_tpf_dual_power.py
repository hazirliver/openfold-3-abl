"""Check the archived per-rank timing and energy matrices without a cluster."""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_dual_seed as seed
from scripts.openbind.profiling import tpf_dual_power as dual


class DualPower(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = dual.card.read(dual.card.ROOT / "tpf-dual-768-power.json")

    def test_replay(self):
        compile(dual.emit(), "reader", "exec")
        out = dual.report(self.data)
        archived = dual.card.ROOT / "tpf-dual-768-power.md"
        self.assertEqual(out + "\n", archived.read_text())
        self.assertIn("38/40", out)
        self.assertIn("40/49", out)
        self.assertIn("+340.0", out)
        rows = [dual.summarize(self.data, i) for i in range(4)]
        self.assertEqual([r["n"] for r in rows], [49, 48, 43, 40])
        self.assertEqual(sum(r["wins"] for r in rows), 155)
        for role in dual.ROLES:
            seconds = fmean(c[4] for rank in self.data[role] for c in rank)
            mean = sum(r[role]["seconds"] * r["n"] for r in rows) / 180
            self.assertAlmostEqual(seconds, mean, places=11)
        for row in rows:
            self.assertEqual(len(row["omissions"]), 11)
            self.assertGreater(min(row["omissions"]), 0)
        for bad in (False, 4, -1):
            with self.assertRaises(ValueError):
                dual.summarize(self.data, bad)

    def test_malformed(self):
        for key, value in [
            ("timing", "a" * 64),
            ("version", True),
            ("columns", []),
            ("original", self.data["tiles"]),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                dual.validate(self.data | {key: value})

    def test_reconcile_before_digest(self):
        for k, delta in [(0, 1), (2, 1), (4, 0.02), (5, 500), (6, 20), (7, -30)]:
            row = copy.deepcopy(self.data)
            row["tiles"][1][2][k] += delta
            with (
                self.subTest(k=k),
                patch.object(dual, "MATRIX", dual.digest(row)),
                self.assertRaises(ValueError),
            ):
                dual.validate(row)
        row = copy.deepcopy(self.data)
        r = row["original"][0]
        r[0], r[45] = r[45], r[0]
        with (
            patch.object(dual, "MATRIX", dual.digest(row)),
            self.assertRaises(ValueError),
        ):
            dual.validate(row)

    def test_intrablock_swap(self):
        row = copy.deepcopy(self.data)
        r = row["original"][1]
        r[0], r[1] = r[1], r[0]
        with self.assertRaises(ValueError):
            dual.validate(row)


class Repeat(unittest.TestCase):
    """Exercise seed-43 routing with synthetic IDs and recycled seed-42 cells."""

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        spec = dual.card.SEED_DUAL._replace(jobs=seed.JOBS)
        pair = seed.fixture()
        blocks = dual.card.read(dual.card.ROOT / (dual.STEM + "-blocks.json"))
        blocks.update(jobs=list(seed.JOBS), train_seed=43, parent_job=9662)
        (root / (spec.timing + ".json")).write_text(json.dumps(pair))
        (root / (spec.timing + "-blocks.json")).write_text(json.dumps(blocks))
        self.data = dual.card.read(dual.card.ROOT / "tpf-dual-768-power.json")
        self.data["timing"] = dual.digest(pair)
        self.pin = dual.digest(self.data)
        self.enterContext(
            patch.multiple(
                dual.card,
                ROOT=root,
                SEED_DUAL=spec,
                BLOCK_PAIRS=(*dual.card.BLOCK_PAIRS, spec),
            )
        )
        self.enterContext(patch.object(dual, "MATRIX43", ""))

    def cli(self, mode):
        out = io.StringIO()
        with (
            patch.object(dual.sys, "argv", ["reader", "--seed43", mode]),
            patch.object(dual.sys, "stdin", io.StringIO(json.dumps(self.data))),
            redirect_stdout(out),
        ):
            dual.main()
        return out.getvalue()

    def test_emit(self):
        script = self.cli("--emit")
        compile(script, "reader", "exec")
        self.assertIn("import stack_dual_seed_pair as pair", script)
        self.assertNotIn("import stack_joint_pair as pair", script)
        self.assertIn(f"JOBS={seed.JOBS!r}", script)
        self.assertIn(f"DRAWS={dual.DRAWS43!r}", script)
        self.assertIn(f"STAMP={self.data['timing']!r}", script)
        self.assertIn(seed.trial.PLAN, script)

    def test_digest_before_report(self):
        for mode in ("--check", "--report"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.cli(mode)
        self.assertEqual(self.cli("--candidate-digest"), self.pin + "\n")
        with patch.object(dual, "MATRIX43", self.pin):
            self.assertEqual(json.loads(self.cli("--check")), self.data)
            report = self.cli("--report")
            self.assertIn("seed 43", report)
            self.assertIn("installed control ran first", report)
            self.assertNotIn("Each group stayed faster", report)
            self.assertNotIn("tpf-dual-768-", report)
            for name in ("power", "pair", "pair-blocks"):
                self.assertIn(f"(tpf-dual-seed43-768-{name}.json)", report)
            rows = [dual.summarize(self.data, i, seed43=True) for i in range(4)]
            self.assertEqual([r["n"] for r in rows], [49, 39, 39, 53])
            self.assertEqual(sum(len(r["omissions"]) for r in rows), 44)
            rank = self.data["tiles"][0]
            rank[0], rank[1] = rank[1], rank[0]
            for mode in ("--candidate-digest", "--check", "--report"):
                with self.subTest(mode=mode), self.assertRaises(ValueError):
                    self.cli(mode)

    def test_reconcile_before_candidate_digest(self):
        rank = self.data["original"][0]
        rank[0], rank[45] = rank[45], rank[0]
        with self.assertRaises(ValueError):
            self.cli("--candidate-digest")
        rank[0], rank[45] = rank[45], rank[0]
        joules = rank[0][5]
        rank[0][5] += 500
        with self.assertRaises(ValueError):
            self.cli("--candidate-digest")
        rank[0][5] = joules
        self.data["timing"] = "a" * 64
        with self.assertRaises(ValueError):
            self.cli("--candidate-digest")
