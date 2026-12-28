"""Exercise the streamed 2x8 matched interval reader without a GPU or cluster."""

import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import paired_blocks
from scripts.openbind.profiling import stack16_seed_blocks as blocks
from scripts.openbind.profiling import test_stack16_seed_pair_reader as training
from scripts.openbind.profiling.graph_depth import read
from scripts.openbind.profiling.test_graph_depth import replaced


class Intervals(unittest.TestCase):
    @classmethod
    def run_reader(cls, text, *args, source="candidate"):
        return subprocess.run(
            [sys.executable, "-BS", "-", *map(str, args)],
            input=text,
            text=True,
            capture_output=True,
            cwd=cls.root,
            env={"PYTHONPATH": f"{source}/src"},
        )

    @classmethod
    def setUpClass(cls):
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, cls.arms = training.paired(tmp)
        cls.stage = cls.root.parents[1]
        cls.audit = training.receipt(cls.stage)
        cls.enterClassContext(
            patch.dict(
                blocks.builder.audit.seed.REFERENCES,
                {8502: cls.audit["audit384_sha256"]},
            )
        )
        plan = read(cls.root / "plan.json")
        cls.plain = plan["stack16_smoke_reference"]
        cls.optimizer = plan["optimizer_smoke_reference"]
        cls.tools = cls.root / "candidate/src/scripts/openbind/profiling"
        cls.script = blocks.reader(
            training.JOBS, cls.plain, cls.optimizer, audit=cls.audit
        )
        result = cls.run_reader(cls.script)
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.receipt = json.loads(result.stdout)
        prior = cls.run_reader(
            (cls.tools / "stack16_optimizer.py").read_text(), *training.JOBS
        )
        if prior.returncode:
            raise AssertionError(prior.stderr)
        cls.pair = json.loads(prior.stdout)

    def test_stream(self):
        row = self.receipt
        self.assertIs(blocks.verify(row, self.pair, audit=self.audit), row)
        self.assertEqual(row["jobs"], list(training.JOBS))
        self.assertEqual(
            row["training_sha256"], training.smoke.seed._hash(self.pair, canonical=True)
        )
        self.assertEqual(row["audit_sha256"], self.audit["receipt_sha256"])
        self.assertEqual(
            row["rank_seconds"], [[[30.0] * 16 for _ in range(12)] for _ in range(2)]
        )
        self.assertEqual([x["first"] for x in row["blocks"]], list(range(221, 401, 15)))
        self.assertEqual(row["control_s"], 2)
        self.assertEqual(row["trial_s"], 2)
        self.assertEqual(row["saved_ms"], 0)
        self.assertEqual(row["faster_blocks"], 0)
        self.assertEqual([q["windows"] for q in row["omissions"]], [12, 11])
        for text in ("private", str(self.root), "example", "one,two", "reference_job"):
            self.assertNotIn(text, json.dumps(row))

    def test_slowest_rank_is_reselected(self):
        # Alternate rank 0 and rank 15 as the slowest compiled rank.
        # The block maxima then exceed the full-schedule wall-time average.
        data = deepcopy(self.pair)
        data["compiled"]["seconds_per_update"] = 2.1
        data["comparison"]["baseline"] = 2.1
        rows = deepcopy(self.receipt["rank_seconds"])
        for i, row in enumerate(rows[0]):
            row[15 if i % 2 else 0] += 3
        expected = paired_blocks.summarize(rows, [2.1, 2.0], world=16)
        receipt = (
            self.receipt
            | expected
            | dict(rank_seconds=rows, training_sha256=blocks._hash(data))
        )
        self.assertIs(blocks.verify(receipt, data, audit=self.audit), receipt)
        self.assertAlmostEqual(receipt["saved_ms"], 100)
        self.assertAlmostEqual(receipt["blocks"][0]["saved_ms"], 200)
        self.assertAlmostEqual(receipt["omissions"][0]["min_saved_ms"], 18000 / 165)
        self.assertAlmostEqual(receipt["omissions"][1]["max_saved_ms"], 100)
        self.assertEqual(receipt["faster_blocks"], 12)

    def test_prior_coverage(self):
        for fields in (
            dict(train_seed=42),
            dict(parent_job=8433),
            dict(audit384_job=8431),
            dict(audit_job=8432),
            dict(schedule_job=9007),
            dict(reference_job=9368),
            dict(smoke_job=9367),
            dict(optimizer_smoke_job=training.JOBS[0]),
            dict(same_pair_placement=1),
            dict(background_delivery=False),
            dict(matched_prefix_heights=79),
            dict(matched_chunk_heights=3199),
            dict(compiled_calls_per_arm=102399),
            dict(graphs_per_rank=True),
            dict(updates=180),
            dict(world_size=8),
            dict(comparison=self.pair["comparison"] | dict(matched_replay_ranks=15)),
            dict(comparison=self.pair["comparison"] | dict(lr_updates=199)),
        ):
            with self.subTest(keys=fields.keys()), self.assertRaises(ValueError):
                blocks._coverage(self.pair | fields, self.audit)
        for name in ("compiled", "batched"):
            for key, value in (
                ("first_clip_calls", name == "batched"),
                ("timed_valid_tokens", 1),
                ("timed_updates", 179),
                ("checkpoint_step", 399),
                ("preclip", dict(count=3199)),
            ):
                data = deepcopy(self.pair)
                data[name][key] = value
                with self.assertRaises(ValueError):
                    blocks._coverage(data, self.audit)
            for phase in ("warmup", "timed"):
                data = deepcopy(self.pair)
                data[name]["receiver"][phase]["deliveries"] -= 1
                with self.assertRaises(ValueError):
                    blocks._coverage(data, self.audit)

    def test_report_drift(self):
        for fields in (
            dict(jobs=list(training.JOBS[::-1])),
            dict(train_seed=42),
            dict(audit_sha256="a" * 64),
            dict(training_sha256="b" * 64),
            dict(faster_blocks=False),
            dict(saved_ms=1),
            dict(extra=0),
        ):
            with self.assertRaises(ValueError):
                blocks.verify(self.receipt | fields, self.pair, audit=self.audit)
        for section, field in (("blocks", "first"), ("omissions", "min_saved_ms")):
            row = deepcopy(self.receipt)
            row[section][-1][field] += 1
            with self.assertRaises(ValueError):
                blocks.verify(row, self.pair, audit=self.audit)
        row = deepcopy(self.receipt)
        row["rank_seconds"][1][-1].pop()
        with self.assertRaises(ValueError):
            blocks.verify(row, self.pair, audit=self.audit)
        altered = deepcopy(self.pair)
        altered["batched"]["mean_loss"] += 1
        with self.assertRaises(ValueError):
            blocks.verify(self.receipt, altered, audit=self.audit)

    def test_reject_unrelated_evidence(self):
        for args in (
            (training.JOBS[::-1], self.plain, self.optimizer),
            ((True, False), self.plain, self.optimizer),
            (training.JOBS, self.optimizer, self.plain),
            (training.JOBS, "../" + self.plain, self.optimizer),
        ):
            with self.assertRaises(ValueError):
                blocks.reader(*args, audit=self.audit)
        with self.assertRaises(ValueError):
            blocks.reader(
                training.JOBS,
                self.plain,
                self.optimizer,
                audit=self.audit | dict(receipt_sha256="0" * 64),
            )
        self.assertNotEqual(
            self.run_reader(self.script, source="baseline").returncode, 0
        )
        self.assertNotEqual(self.run_reader(self.script, *training.JOBS).returncode, 0)
        for path, old, new in (
            (
                self.tools / "stack16_optimizer.py",
                "import json",
                "# changed\nimport json",
            ),
            (self.root / "plan.json", self.audit["receipt_sha256"], "a" * 64),
            (
                self.stage / "audit-9673/rank-00015.jsonl",
                '"height": 16200',
                '"height": 16199',
            ),
            (
                self.arms[1][1] / "metrics/rank-00015.jsonl",
                '"timed_updates": 180',
                '"timed_updates": 179',
            ),
            (
                self.arms[0][0] / "rank-15/receiver.json",
                '"ordinal": 200',
                '"ordinal": 199',
            ),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                result = self.run_reader(self.script)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn(str(self.stage), result.stderr)
