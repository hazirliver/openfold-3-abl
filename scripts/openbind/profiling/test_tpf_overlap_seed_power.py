"""Offline checks with the staged reader and archived seed-43 board samples."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs
from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import tpf_dual_power as dual
from scripts.openbind.profiling import tpf_overlap_seed_power as power
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index_optimizer_power import cli

JOBS = (10123, 10124)


class Power(unittest.TestCase):
    def setUp(self):
        self.archive = card.ROOT
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        stem = "tpf-dual-seed43-768"
        self.pair = card.read(card.ROOT / f"{stem}-pair.json")
        self.blocks = card.read(card.ROOT / f"{stem}-pair-blocks.json")
        old = card.read(card.ROOT / f"{stem}-power.json")
        self.pair["reference_job"] = JOBS[0]
        for role, job in zip(power.ROLES, JOBS, strict=True):
            self.pair[role]["job"] = job
        self.blocks["jobs"] = list(JOBS)
        self.data = old | dict(
            timing=dual.digest(self.pair),
            blocks=dual.digest(self.blocks),
            draws=dual.digest(dual.DRAWS43),
        )
        self.path = root / f"{power.STEM}-pair.json"
        self.chunks = root / f"{power.STEM}-pair-blocks.json"
        write(self.path, self.pair)
        write(self.chunks, self.blocks)
        self.enterContext(patch.object(card, "ROOT", root))
        self.enterContext(patch.object(power, "MATRIX", ""))

    def test_report(self):
        stamp = cli(power, "--candidate-digest", self.data).strip()
        self.assertEqual(stamp, dual.digest(self.data))
        for flag in ("--check", "--report"):
            with self.assertRaises(ValueError):
                cli(power, flag, self.data)
        with patch.object(power, "MATRIX", stamp):
            self.assertEqual(json.loads(cli(power, "--check", self.data)), self.data)
            text = cli(power, "--report", self.data)
            for token in (
                "Original 10123 → tiles 10124",
                "installed control ran first with training seed 43",
                "157/180",
                "42/49",
                "35/39",
                "36/39",
                "44/53",
                "+336.9",
                "91.32 → 91.24 | 500.5 → 497.4 | 75.5 → 74.4 | 8.19 → 6.36",
                "tpf-overlap-seed43-768-power.json",
            ):
                self.assertIn(token, text)
            self.assertNotIn("seed 42", text)
            rank = self.data["tiles"][2]
            rank[0], rank[1] = rank[1], rank[0]
            with self.assertRaises(ValueError):
                power.check(self.data, candidate=True)

    def test_bad_inputs(self):
        for change in (
            dict(draws=dual.digest(dual.DRAWS)),
            dict(timing="stale"),
            dict(blocks="stale"),
            dict(tiles=self.data["original"]),
            dict(original=self.data["original"][:7]),
        ):
            with self.subTest(field=list(change)), self.assertRaises(ValueError):
                power.check(self.data | change, candidate=True)
        write(self.chunks, self.blocks | dict(jobs=list(JOBS[::-1])))
        with self.assertRaises(ValueError):
            power.emit()
        write(self.chunks, self.blocks)
        for change in (dict(train_seed=42), dict(parent_job=8051)):
            write(self.path, self.pair | change)
            with self.assertRaises(ValueError):
                power.emit()
        for jobs in (JOBS[::-1], (10059, JOBS[1])):
            self.pair["reference_job"] = jobs[0]
            for role, job in zip(power.ROLES, jobs, strict=True):
                self.pair[role]["job"] = job
            write(self.path, self.pair)
            write(self.chunks, self.blocks | dict(jobs=list(jobs)))
            with self.assertRaises(ValueError):
                power.emit()

    def test_staged_sources(self):
        code = cli(power, "--emit")
        for token in (
            f"JOBS={JOBS!r}",
            f"DRAWS={dual.DRAWS43!r}",
            self.data["timing"],
            self.data["blocks"],
            self.data["draws"],
            "import stack_dual_seed_pair as pair",
        ):
            self.assertIn(token, code)
        self.assertNotIn("import stack_joint_pair as pair", code)
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        with patch.object(card, "ROOT", self.archive):
            power.stage.rehearse(root)
        # Stop before reading private rank logs, absent in a dry campaign.
        prefix, _, tail = code.partition("    result=export(")
        self.assertTrue(tail)
        probe = (
            prefix
            + """
    from scripts.openbind.profiling import stack_dual_seed_pair as pair
    pair.stage(Path.cwd(), json.loads(Path("plan.json").read_bytes()))
except Exception:
    sys.exit("rejected")
"""
        )

        def run():
            return subprocess.run(
                [sys.executable, "-BS", "-"],
                cwd=root,
                env={"PYTHONPATH": "candidate/src"},
                input=probe,
                text=True,
                capture_output=True,
                timeout=20,
            )

        result = run()
        self.assertEqual(result.returncode, 0, result.stderr)
        trial = compare_runs.attempt(root, "candidate", power.stage.KEYS[1])
        for path in (
            root / "run_pair.sh",
            root / "candidate/preflight/helpers",
            root / "candidate/src" / power.stage.seed.TOOLS / power.stage.READER,
            trial / "tools/prebuild.sh",
            trial / "job",
        ):
            with (
                self.subTest(file=path.name),
                replaced(
                    path, "tpf_concurrent_gate" if path.name == "job" else "\n", " "
                ),
            ):
                result = run()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
                self.assertEqual(result.stderr.strip(), "rejected")


if __name__ == "__main__":
    unittest.main()
