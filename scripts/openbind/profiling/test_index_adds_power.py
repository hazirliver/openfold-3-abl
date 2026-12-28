"""Rehearse the indexed additions export and replay the 9518/9519 board matrices."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_adds_power as power
from scripts.openbind.profiling import test_index_adds_check as timing
from scripts.openbind.profiling import test_index_adds_pair as fixture
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index16_pair_power import collect
from scripts.openbind.summarize import load_run


class Receipts(unittest.TestCase):
    def setUp(self):
        self.pair, self.blocks = timing.fixture()
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = root / f"{power.STEM}-pair.json"
        self.block_path = root / f"{power.STEM}-pair-blocks.json"
        write(self.path, self.pair)
        write(self.block_path, self.blocks)
        archive = power.base.card.read(
            power.base.card.ROOT / "stack-power-768-adds.json"
        )
        self.data = power.base._header(self.pair, self.blocks)
        for run in archive["runs"]:
            if run["job"] in (9518, 9519):
                self.data[power.ROLES[run["job"] - 9518]] = run["board_updates"]
        self.enterContext(patch.object(power.base.card, "ROOT", root))
        self.enterContext(patch.object(power, "MATRIX", ""))

    def cli(self, *args):
        with (
            patch.object(sys, "argv", ["reader", *args]),
            patch.object(sys, "stdin", io.StringIO(json.dumps(self.data))),
            redirect_stdout(io.StringIO()) as out,
        ):
            power.main()
        return out.getvalue()

    def test_binding(self):
        code = self.cli("--emit", "repeat-TEST1234")
        compile(code, "reader", "exec")
        for item in (
            power.trial.PLAN,
            power.trial.REPORT,
            power.trial.HELPERS,
            power.trial.index.live.LAUNCH,
            str(timing.JOBS),
            str(power.boards.DRAWS),
            self.data["timing"],
            self.data["blocks"],
        ):
            self.assertIn(item, code)
        for name in ("", "../repeat-TEST1234", "repeat-TEST1234/"):
            with self.assertRaises(ValueError):
                power.emit(name)
        for mode in ("--check", "--report"):
            with self.assertRaises(ValueError):
                self.cli(mode)
        stamp = self.cli("--candidate-digest").strip()
        self.assertEqual(stamp, power.boards.digest(self.data))
        with patch.object(power, "MATRIX", stamp):
            self.assertEqual(json.loads(self.cli("--check")), self.data)
            report = self.cli("--report")
            self.assertIn("161/180 | +339.6", report)
            self.assertIn("9.905 → 9.670 | 11.737 → 11.468", report)
            self.assertIn("91.37 → 91.30 | 505.8 → 504.0 | 40.15 → 38.64", report)
            self.assertIn("75.1 → 75.4 | 11.5 → 12.0", report)
            for i, n in enumerate((49, 48, 43, 40)):
                self.assertEqual(power.by_draw(self.data, i)["n"], n)
        with patch.object(power, "MATRIX", "0" * 64), self.assertRaises(ValueError):
            self.cli("--candidate-digest")

    def test_stale_receipts(self):
        arm = self.pair["original"]
        comparison = self.pair["comparison"]
        times = sorted(
            max(c[4] for c in step) for step in zip(*self.data["original"], strict=True)
        )
        for target, fields in (
            (arm, dict(p50_max_rank_seconds=times[89])),
            (arm["telemetry"], dict(gpu_spread=0)),
            (arm["telemetry"], dict(tokens_j=0.5)),
            (arm, dict(first_batch_checks=0)),
            (arm["power"], dict(updates=1439)),
            (arm["power"], dict(near_limit=860)),
            (self.blocks, dict(jobs=list(reversed(timing.JOBS)))),
            (self.blocks, dict(faster_blocks=11)),
            (self.blocks, dict(faster_blocks=12.0)),
        ):
            with self.subTest(fields=fields), patch.dict(target, fields):
                write(self.path, self.pair)
                write(self.block_path, self.blocks)
                data = self.data | power.base._header(self.pair, self.blocks)
                with self.assertRaises(ValueError):
                    power.check(data, candidate=True)
        arm["p95_max_rank_seconds"] = times[171]
        comparison["p95_saved_s"] = (
            times[171] - self.pair["fused"]["p95_max_rank_seconds"]
        )
        timing.reader.validate(self.pair, timing.JOBS)
        write(self.path, self.pair)
        write(self.block_path, self.blocks)
        with self.assertRaises(ValueError):
            power.check(
                self.data | power.base._header(self.pair, self.blocks), candidate=True
            )

    def test_board_integrity(self):
        for field in (
            dict(version=True),
            dict(extra=0),
            dict(timing="x"),
            dict(blocks="x"),
            dict(draws=power.boards.digest(power.boards.DRAWS43)),
            dict(original=self.data["original"][::-1]),
            dict(fused=self.data["fused"][:-1]),
        ):
            with self.subTest(keys=list(field)), self.assertRaises(ValueError):
                power.check(self.data | field, candidate=True)
        cell = self.data["fused"][0][0]
        for i, bad in ((0, True), (3, cell[3] + 1), (4, 9), (5, 0), (6, 0), (7, 0)):
            old, cell[i] = cell[i], bad
            with self.subTest(index=i), self.assertRaises(ValueError):
                power.check(self.data, candidate=True)
            cell[i] = old


class Staged(unittest.TestCase):
    def test_export(self):
        stage = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        campaign = fixture.campaign

        def with_draws(*args):
            folder, run, observations = campaign(*args)
            for path in (run / "metrics").glob("rank-*.jsonl"):
                rows = [json.loads(s) for s in path.read_text().splitlines()]
                for row, r in zip(rows[1:-2], power.boards.DRAWS, strict=True):
                    row["microbatches"][0]["recycles"] = r
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            write(run / "summary.json", load_run(run)[0])
            return folder, run, observations

        with patch.object(fixture, "campaign", with_draws):
            root, plan, _ = fixture.fixture(stage)
        power.trial.verify(plan)
        result = collect(
            root,
            "from pathlib import Path\nimport json\n"
            "from scripts.openbind.profiling import stack_adds_pair as pair\n"
            f"print(json.dumps(pair.extract(Path.cwd(), *{fixture.JOBS!r})))",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        pair = json.loads(result.stdout)
        ranks = [[[15 * t] * 8 for _ in range(12)] for t in (5, 4)]
        blocks = dict(
            crop=768,
            jobs=list(fixture.JOBS),
            rank_seconds=ranks,
            **power.base.paired_blocks.summarize(ranks, [5, 4]),
        )
        # Fixture token counts and learning rates differ from the real receipts.
        self.enterContext(patch.object(power, "_receipts", return_value=(pair, blocks)))
        self.enterContext(patch.object(power, "MATRIX", ""))
        code = power.emit(root.name)
        result = collect(root, code)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        power.check(data, candidate=True)
        self.assertEqual(power.by_draw(data)["saved_ms"], 1000)
        for marker in ("private", str(stage), "device", "rank-"):
            self.assertNotIn(marker, result.stdout)
        for changed in (
            code.replace(root.name, "repeat-00000002"),
            code.replace(str(power.boards.DRAWS), str(power.boards.DRAWS43)),
            code.replace(str(fixture.JOBS), str(fixture.JOBS[::-1])),
        ):
            result = collect(root, changed)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
            self.assertNotIn(str(stage), result.stderr)
        for path, old in (
            (root / "plan.json", '"crop": 768'),
            (root / "run_pair.sh", "#!/bin/bash"),
            (root / "baseline/preflight/helpers", "  "),
            (
                root / "candidate/src/scripts/openbind/profiling" / power.trial.READER,
                "def extract(",
            ),
        ):
            with self.subTest(file=path.name), replaced(path, old, old + "!"):
                result = collect(root, code)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
                self.assertNotIn(str(stage), result.stderr)
