"""Exercise reversed optimizer exports and seed-specific board checks locally."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_optimizer_seed_clip as clip
from scripts.openbind.profiling import index_optimizer_seed_power as power
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import test_index_optimizer_seed_check as fixture
from scripts.openbind.profiling import test_index_optimizer_seed_stage as staged
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index16_pair_power import collect
from scripts.openbind.profiling.test_index_optimizer_power import cli


class Power(unittest.TestCase):
    def setUp(self):
        with patch.object(fixture, "JOBS", power.JOBS):
            self.pair, blocks = fixture.fixture()
        # Only numerical board values are taken from the older indexing pair.
        matrix = card.read(card.ROOT / "group-index-batch-768-seed43-power.json")
        with power.adapter():
            header = power.first.prior.base._header(self.pair, blocks)
        self.data = header | dict(compiled=matrix["control"], batched=matrix["indexed"])
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = tmp / f"{power.STEM}-pair.json"
        write(self.path, self.pair)
        write(tmp / f"{power.STEM}-pair-blocks.json", blocks)
        self.enterContext(patch.object(card, "ROOT", tmp))
        self.enterContext(patch.object(power, "MATRIX", ""))

    def test_reconciliation(self):
        old = power.boards.DRAWS
        code = cli(power, "--emit")
        for value in (
            power.CAMPAIGN,
            str(power.JOBS),
            power.launch.PLAN,
            power.LAUNCHER,
            power.READER,
            power.HELPERS,
            "pair.side(key)",
            self.data["timing"],
            self.data["blocks"],
            str(power.boards.DRAWS43),
        ):
            self.assertIn(value, code)
        stamp = cli(power, "--candidate-digest", self.data).strip()
        self.assertEqual(stamp, power.boards.digest(self.data))
        for flag in ("--check", "--report"):
            with self.assertRaises(ValueError):
                cli(power, flag, self.data)
        with patch.object(power, "MATRIX", stamp):
            self.assertEqual(json.loads(cli(power, "--check", self.data)), self.data)
            report = cli(power, "--report", self.data)
            for token in (
                "Compiled 10042 → batched 10041",
                "seed 43",
                "Batched ran first",
                "1,600",
            ):
                self.assertIn(token, report)
            self.assertNotIn("seed 42", report)
            self.assertNotIn(power.CAMPAIGN, report)
            self.assertEqual(
                [power.by_draw(self.data, i)["n"] for i in range(4)], [49, 39, 39, 53]
            )
        self.assertIs(power.boards.DRAWS, old)
        with patch.object(power, "MATRIX", "x"), self.assertRaises(ValueError):
            power.check(self.data, candidate=True)

    def test_stale_or_swapped(self):
        for changes in (
            dict(draws=power.boards.digest(power.boards.DRAWS)),
            dict(timing="bad"),
            dict(blocks="bad"),
            dict(batched=self.data["compiled"]),
            dict(compiled=self.data["compiled"][::-1]),
            dict(batched=self.data["batched"][:7]),
        ):
            with self.subTest(fields=list(changes)), self.assertRaises(ValueError):
                power.check(self.data | changes, candidate=True)
        cell = self.data["compiled"][0][0]
        for i, value in ((0, True), (4, cell[4] + 0.01), (5, 0), (7, 0)):
            before, cell[i] = cell[i], value
            with self.subTest(index=i), self.assertRaises(ValueError):
                power.check(self.data, candidate=True)
            cell[i] = before
        for jobs in (power.JOBS[::-1], (10043, 10041)):
            with self.assertRaises(ValueError):
                power.validate(self.pair, jobs)
        write(self.path, self.pair | dict(train_seed=42))
        with self.assertRaises(ValueError):
            power.emit()


class Staged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def build(root):
            plan = power.launch.build(root)
            assert plan["launcher_sha256"] == power.LAUNCHER
            for side in ("baseline", "candidate"):
                assert plan["manifests"][side + "/helpers"] == power.HELPERS
                assert (
                    rerun.sha(
                        root
                        / side
                        / "src"
                        / power.launch.seed.TOOLS
                        / power.first.trial.READER
                    )
                    == power.READER
                )
            return plan

        stage = SimpleNamespace(
            build=build,
            verify=power.launch.verify,
            dry=staged.stage.dry,
            READER=staged.stage.READER,
        )
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        with (
            patch.object(staged, "JOBS", power.JOBS),
            patch.object(staged, "stage", stage),
        ):
            root = cls.root = staged.campaign(tmp)
        result = collect(
            root,
            "from pathlib import Path\nimport json\n"
            "from scripts.openbind.profiling import stack_optimizer_pair as pair\n"
            f"print(json.dumps(pair.extract(Path.cwd(), *{power.JOBS})))",
        )
        if result.returncode:
            raise AssertionError(result.stderr)
        pair = json.loads(result.stdout)
        ranks = [[[15 * t] * 8 for _ in range(12)] for t in (5, 4)]
        blocks = dict(
            crop=768,
            jobs=list(power.JOBS),
            rank_seconds=ranks,
            train_seed=43,
            parent_job=9662,
            audit_job=9635,
            **power.first.prior.base.paired_blocks.summarize(ranks, [5, 4]),
        )
        # The staged campaign replaces parent, receipt and helper hashes.
        cls.enterClassContext(
            patch.multiple(
                power,
                CAMPAIGN=root.name,
                MATRIX="",
                HELPERS=rerun.sha(root / "candidate/preflight/helpers"),
                READER=rerun.sha(
                    root
                    / "candidate/src"
                    / power.launch.seed.TOOLS
                    / power.first.trial.READER
                ),
            )
        )
        cls.enterClassContext(
            patch.object(power.launch, "PLAN", rerun.sha(root / "plan.json"))
        )
        cls.enterClassContext(patch.object(clip, "PIN", ""))
        cls.enterClassContext(
            patch.object(power.first.prior, "_receipts", return_value=(pair, blocks))
        )
        cls.enterClassContext(
            patch.object(clip.first.prior, "timing", return_value=pair)
        )

    def test_private_exports(self):
        for module in (power, clip):
            with self.subTest(module=module.__name__):
                code = module.emit()
                result = collect(self.root, code)
                self.assertEqual(result.returncode, 0, result.stderr)
                for token in ("private", str(self.root), "device", "rank-"):
                    self.assertNotIn(token, result.stdout)
                data = json.loads(result.stdout)
                module.check(data, candidate=True)
                if module is power:
                    self.assertEqual(power.by_draw(data)["saved_ms"], 1000)
                else:
                    self.assertEqual(data["clip_masks"][1][29], 2)
                    self.assertEqual(data["first_norm"], 230)
                path = self.root / "baseline/preflight/helpers"
                with replaced(path, "  ", "   "):
                    bad = collect(self.root, code)
                    self.assertNotEqual(bad.returncode, 0)
                    self.assertFalse(bad.stdout)
                    self.assertNotIn(str(self.root), bad.stderr)


if __name__ == "__main__":
    unittest.main()
