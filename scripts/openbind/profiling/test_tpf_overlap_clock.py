"""Replay a full trial-first overlap clock against local synthetic accounting."""

import json
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import test_tpf_concurrent_prefix as startup
from scripts.openbind.profiling import test_tpf_dual_clock as dual
from scripts.openbind.profiling import tpf_overlap_clock as clock
from scripts.openbind.profiling import tpf_overlap_pair as pair
from scripts.openbind.profiling.test_graph_depth import replaced

CAMPAIGN = dual.CAMPAIGN
IDS = (10244, 10243)
write = dual.mock.write


class OverlapClock(dual.ClockFixture):
    @classmethod
    def setUpClass(cls):
        # Calibrate once. Each case gets its own copy of the frozen helpers.
        prior = clock.overlap.prefix.prior
        cls.enterClassContext(patch.object(prior, "pins", return_value=prior.pins()))
        src = Path(cls.enterClassContext(TemporaryDirectory())).resolve() / "trial"
        cls.tools, _ = pair.stage(src)

    def setUp(self):
        self.enterContext(patch.object(dual, "IDS", IDS))
        super().setUp()
        self.timing = self.timing.rename(self.base / (clock.STEM + "-pair.json"))
        # Keep the complete timing schema and its internally consistent metrics.
        card = pair.metrics.card
        record = card.read(card.ROOT / "tpf-dual-768-pair.json")
        for role, job in zip(pair.ROLES, IDS, strict=True):
            record[role]["job"] = job
            path = self.root / f"candidate/runs/compare-turbo-768-{job}/summary.json"
            summary = json.loads(path.read_bytes())
            for key in (
                "warmup_seconds",
                "all_updates_seconds",
                "timed_seconds",
                "first_update_seconds",
                "seconds_per_update",
            ):
                summary[key] = record[role][key]
            write(path, summary)
        write(self.timing, record)
        src = self.root / "candidate/src"
        shutil.copytree(self.tools.parents[1], src / "scripts")
        tools = src / "scripts/openbind/profiling"
        rerun.manifest(
            self.helpers,
            {str(p.relative_to(src)): rerun.sha(p) for p in tools.glob("*.py")},
        )
        self.gate = tools / "tpf_concurrent_gate.py"
        plan = json.loads(self.plan.read_bytes())
        plan["manifests"]["candidate/helpers"] = dual.sha(self.helpers)
        write(self.plan, plan)
        self.binding.update(plan=dual.sha(self.plan), helpers=dual.sha(self.helpers))
        self.enterContext(patch.object(pair, "snapshot", return_value=self.binding))

        self.timer.unlink()
        self.launch = self.trial / "job"
        wrapper = (
            "python -B -m scripts.openbind.profiling.tpf_concurrent_gate concurrent "
        )
        pilot = (rerun.HERE.parent / "pilot.sbatch").read_text()
        scratch = "".join(
            s for s in pilot.splitlines(keepends=True) if "srun -N1 -n1" in s
        )
        for folder in (self.original, self.trial):
            path = folder / "job"
            line = wrapper if folder == self.trial else ""
            line += 'srun -N"$nodes" -n"$SLURM_NTASKS" --ntasks-per-node="$n"'
            path.write_text(scratch + path.read_text().replace("srun -N1", line))
        for i in range(8):
            (self.trial / f"rank-{i}").mkdir()
        with patch.object(startup, "JOB", IDS[1]):
            startup.fixture(self.trial, "concurrent")
        # Move step start 89 s earlier into the build. Keep the same UTC
        # boundaries and a 0.50 s rounding difference on the coordinator.
        self.account.write_text(
            self.account.read_text()
            .replace("2026-12-26T00:00:31", "2026-12-25T23:59:02")
            .replace("|2141|8|", "|2230|8|")
        )
        self.master = self.trial / "startup.json"
        row = json.loads(self.master.read_bytes())
        row["exit"] = row["launch"] + 2_231_250_000_000
        write(self.master, row)
        self.reader = clock.emit(CAMPAIGN, self.ids)

    def collect(self, fail=False):
        proc = subprocess.run(
            [sys.executable, "-BS", "-"],
            input=self.reader,
            text=True,
            capture_output=True,
            cwd=self.root,
            env=dict(PATH=str(self.base), PYTHONPATH="candidate/src"),
            timeout=20,
        )
        self.assertNotIn(str(self.base), proc.stdout + proc.stderr)
        if fail:
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(proc.stdout, "")
            self.assertIn("Clock check failed", proc.stderr)
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for private in (CAMPAIGN, '"mask"', '"selected"', '"threads"'):
            self.assertNotIn(private, proc.stdout)
        return json.loads(proc.stdout)

    def test_report(self):
        rows = self.collect()
        self.assertIs(clock.validate(rows, CAMPAIGN, IDS, self.base), rows)
        control, trial = rows
        self.assertEqual((control["job"], trial["job"]), IDS)
        self.assertEqual((control["build_s"], trial["build_s"]), (0.0, 106.0))
        self.assertNotIn("startup", control)
        self.assertEqual(trial["startup"]["master"]["launch"], 0)
        self.assertEqual(
            [r["shared_threads"] for r in trial["startup"]["ranks"]], [2] * 8
        )
        report = clock.report(rows, CAMPAIGN, IDS, self.base)
        for text in (
            "| 10244 | 2300 | 61 | 0 | 2159 | 80 |",
            "| 10243 | 2372 | 61 | 1 | 2230 | 80 |",
            "15.30 s",
            "111.25 s",
            "106.00 s",
            "-3.04%",
            "+2.26%",
            "misses the 1% target throughout",
            "-72 s saved overall",
            "113.25 s from wrapper entry",
        ):
            self.assertIn(text, report)
        self.assertNotIn(CAMPAIGN, report)

    def test_margin(self):
        # The lower bound exactly meets the target. Integer arithmetic
        # avoids a false rejection on this boundary.
        self.assertIn("meets", clock.allocation_margin(2021, 1999))
        self.assertIn("can cross", clock.allocation_margin(2020, 2000))
        self.assertIn("can cross", clock.allocation_margin(2019, 2001))
        self.assertIn("misses", clock.allocation_margin(2018, 2001))
        self.assertIn("+0.900% to +1.101%", clock.allocation_margin(2020, 2000))
        for value in (True, 1, 0, 2000.0):
            with self.assertRaises(ValueError):
                clock.allocation_margin(value, 2000)

    def test_order(self):
        for ids in (IDS[::-1], (10243, 10243), (10244, 10038), (10244, 10243.0)):
            with self.assertRaises(ValueError):
                clock.emit(CAMPAIGN, ids)
        ledger = self.root / "submission/ids"
        content = ledger.read_text()
        ledger.write_text("".join(reversed(content.splitlines(keepends=True))))
        self.collect(fail=True)
        ledger.write_text(content)
        rows = self.collect()
        for campaign, jobs, data in (
            ("repeat-abcdefgh", IDS, rows),
            (CAMPAIGN, IDS[::-1], rows),
            (CAMPAIGN, IDS, rows[::-1]),
        ):
            with self.assertRaises(ValueError):
                clock.validate(data, campaign, jobs, self.base)

    def test_sources(self):
        for path, before, after in (
            (self.launch, "concurrent srun", "serial srun"),
            (self.launch, "concurrent srun", "concurrent srun -N1\nsrun"),
            (self.launch, "--kill-on-bad-exit=1", "--other"),
            (self.launch, "--ntasks-per-node=", "extra\nsrun -N1 --ntasks-per-node="),
            (self.launch, "prebuild.sh", "other.sh"),
            (
                self.original / "job",
                'srun -N"$nodes"',
                'source "$ATTEMPT/tools/prebuild.sh"\nsrun -N"$nodes"',
            ),
            (self.script, "synthetic", "other"),
            (self.gate, "import os", "# changed\nimport os"),
            (self.plan, "stack-joint-pair", "other"),
            (self.account, "|8|1", "|7|1"),
            (self.account, "|COMPLETED", "|FAILED"),
            (self.build, '"pinned": 1', '"pinned": 0'),
        ):
            with self.subTest(path=path.name), replaced(path, before, after):
                self.collect(fail=True)
        for path in (self.timer, self.original / "startup.json"):
            path.symlink_to(self.master)
            self.collect(fail=True)
            path.unlink()
        extra = self.trial / "rank-8/startup.json"
        extra.parent.mkdir()
        extra.touch()
        self.collect(fail=True)

    def test_clocks(self):
        a, b = self.collect()
        for changed in (
            dict(build_s=107.0),
            dict(allocation_s=2371),
            dict(timed_s=1799.5),
            dict(before_step_s=0, after_step_s=1),
            dict(step_s=2210, validation_s=80),
        ):
            with self.subTest(change=changed), self.assertRaises(ValueError):
                clock.validate([a, self.update(b, **changed)], CAMPAIGN, IDS, self.base)
        for field, value in (
            ("exit", 2230 * startup.NS - 1),
            ("exit", 2232 * startup.NS),
            ("mode", "serial"),
            ("job", IDS[0]),
        ):
            amended = deepcopy(b["startup"])
            amended["master"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                clock.validate(
                    [a, self.update(b, startup=amended)], CAMPAIGN, IDS, self.base
                )
        # Keep the sum at 16 but shift one CPU from rank 0 to rank 1.
        raw = json.loads(self.master.read_bytes())
        raw["selected"][0] = 9
        write(self.master, raw)
        self.collect(fail=True)
        timing = json.loads(self.timing.read_bytes())
        timing["original"]["coverage"]["custom_build"] = 1
        write(self.timing, timing)
        with self.assertRaises(ValueError):
            clock.validate([a, b], CAMPAIGN, IDS, self.base)


if __name__ == "__main__":
    import unittest

    unittest.main()
