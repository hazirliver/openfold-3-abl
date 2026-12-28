"""Exercise both optimizer readers on staged data and previously observed boards."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_optimizer_clip as clip
from scripts.openbind.profiling import index_optimizer_power as power
from scripts.openbind.profiling import test_index_optimizer_pair as staged
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index16_pair_power import collect
from scripts.openbind.profiling.test_index_optimizer_check import fixture
from scripts.openbind.summarize import load_run


def cli(module, flag, data=None):
    with (
        patch.object(sys, "argv", [module.__name__, flag]),
        patch.object(sys, "stdin", io.StringIO(json.dumps(data))),
        redirect_stdout(io.StringIO()) as out,
    ):
        module.main()
    return out.getvalue()


class Power(unittest.TestCase):
    def setUp(self):
        # Reuse complete, matched 9980/9981 boards only as numerical test data.
        pair, _ = fixture()
        read = power.card.read
        root = power.card.ROOT
        source = read(root / "index-adds-768-pair.json")
        matrix = read(root / "index-adds-768-power.json")
        blocks = read(root / "index-adds-768-pair-blocks.json")
        blocks["jobs"] = list(power.JOBS)
        pair["comparison"] = source["comparison"]
        boards = {}
        for old, new in zip(power.prior.ROLES, power.ROLES, strict=True):
            pair[new] = source[old] | {
                k: pair[new][k] for k in ("job", "coverage", "first_clip_calls")
            }
            boards[new] = matrix[old]
        self.data = power.prior.base._header(pair, blocks) | boards
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        write(tmp / f"{power.STEM}-pair.json", pair)
        write(tmp / f"{power.STEM}-pair-blocks.json", blocks)
        self.enterContext(patch.object(power.card, "ROOT", tmp))
        self.enterContext(patch.object(power, "MATRIX", ""))

    def test_reconciliation(self):
        code = cli(power, "--emit")
        for value in (
            power.CAMPAIGN,
            str(power.JOBS),
            power.trial.PLAN,
            power.trial.REPORT,
            power.trial.HELPERS,
            power.trial.index.live.LAUNCH,
            "pair.side(key)",
            self.data["timing"],
            self.data["blocks"],
        ):
            self.assertIn(value, code)
        stamp = cli(power, "--candidate-digest", self.data).strip()
        self.assertEqual(stamp, power.prior.boards.digest(self.data))
        for flag in ("--check", "--report"):
            with self.assertRaises(ValueError):
                cli(power, flag, self.data)
        with patch.object(power, "MATRIX", stamp):
            self.assertEqual(json.loads(cli(power, "--check", self.data)), self.data)
            report = cli(power, "--report", self.data)
            for value in (
                "Compiled 10012 → batched 10013",
                "164/180 | +326.1",
                "91.66 → 91.58",
                "513.2 → 510.7",
                "10.8 → 11.6",
                "808.3 → 788.9 ms idle",
                "73.3% → 73.0%",
            ):
                self.assertIn(value, report)
            self.assertNotIn(power.CAMPAIGN, report)
        with patch.object(power, "MATRIX", "x"), self.assertRaises(ValueError):
            power.check(self.data, candidate=True)

    def test_stale_or_swapped(self):
        for changes in (
            dict(draws="bad"),
            dict(version=True),
            dict(timing="bad"),
            dict(blocks="bad"),
            dict(batched=self.data["compiled"]),
            dict(compiled=self.data["compiled"][::-1]),
            dict(batched=self.data["batched"][:7]),
        ):
            with self.subTest(field=list(changes)), self.assertRaises(ValueError):
                power.check(self.data | changes, candidate=True)
        cell = self.data["batched"][0][0]
        for i, value in ((0, True), (4, cell[4] + 0.01), (5, 0), (7, 0)):
            before, cell[i] = cell[i], value
            with self.subTest(index=i), self.assertRaises(ValueError):
                power.check(self.data, candidate=True)
            cell[i] = before


class Staged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        campaign = staged.campaign

        def with_schedule(*args):
            attempt, run, obs = campaign(*args)
            for path in (run / "metrics").glob("rank-*.jsonl"):
                lines = [json.loads(s) for s in path.read_text().splitlines()]
                for row, r in zip(lines[1:-2], power.prior.boards.DRAWS, strict=True):
                    row["microbatches"][0]["recycles"] = r
                path.write_text("".join(json.dumps(r) + "\n" for r in lines))
            write(run / "summary.json", load_run(run)[0])
            return attempt, run, obs

        with (
            patch.object(staged, "campaign", with_schedule),
            patch.object(staged, "JOBS", power.JOBS),
        ):
            staged.Comparison.setUpClass.__func__(cls)
        result = collect(
            cls.root,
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
            **power.prior.base.paired_blocks.summarize(ranks, [5, 4]),
        )
        # Synthetic logs use artificial token counts and learning rates.
        cls.enterClassContext(
            patch.object(power.prior, "_receipts", return_value=(pair, blocks))
        )
        cls.enterClassContext(patch.object(clip.prior, "timing", return_value=pair))
        cls.enterClassContext(patch.object(power, "MATRIX", ""))
        cls.enterClassContext(patch.object(clip, "PIN", ""))

    def test_private_export(self):
        for module in (power, clip):
            code = module.emit().replace(power.CAMPAIGN, self.root.name)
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
