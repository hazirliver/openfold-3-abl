"""Replay the control-first 768 collector using staged scripts and local sacct."""

import io
import json
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_concurrent_prefix as startup
from scripts.openbind.profiling import test_tpf_dual_clock as dual
from scripts.openbind.profiling import test_tpf_overlap_clock as prior
from scripts.openbind.profiling import tpf_overlap_seed_clock as clock
from scripts.openbind.profiling.test_graph_depth import replaced

CAMPAIGN = dual.CAMPAIGN
IDS = (10243, 10244)
stage, write = clock.stage, dual.mock.write


class SeedClock(dual.ClockFixture):
    seed43 = True
    collect = prior.OverlapClock.collect

    @classmethod
    def setUpClass(cls):
        cls.archive = Path(cls.enterClassContext(TemporaryDirectory())).resolve()
        stage.rehearse(cls.archive)
        cls.config = stage.audit._load(cls.archive / "plan.json")
        with patch.object(stage, "build", return_value=cls.config):
            cls.pins = clock.snapshot()
        cls.enterClassContext(patch.object(clock, "snapshot", return_value=cls.pins))
        prefix = clock.prior.overlap.prefix.prior
        cls.enterClassContext(
            patch.object(prefix, "pins", return_value=cls.pins["text"])
        )

    def setUp(self):
        with patch.object(dual.seeded, "JOBS", IDS):
            super().setUp()
        self.binding = self.pins
        self.timing = self.timing.rename(self.base / (clock.STEM + "-pair.json"))
        source = self.archive / "candidate"
        shutil.copytree(source / "src", self.root / "candidate/src")
        shutil.copyfile(source / "preflight/helpers", self.helpers)
        shutil.copyfile(self.archive / "plan.json", self.plan)
        for key, folder in zip(stage.KEYS, (self.original, self.trial), strict=True):
            attempt = Path((source / "plan" / key).read_text().strip())
            shutil.copyfile(attempt / "job", folder / "job")
            shutil.copyfile(attempt / "config", folder / "config")
            if folder == self.trial:
                shutil.copyfile(attempt / "tools/prebuild.sh", self.script)
        self.timer.unlink()
        for rank in range(8):
            (self.trial / f"rank-{rank}").mkdir()
        with patch.object(startup, "JOB", IDS[1]):
            startup.fixture(self.trial, "concurrent")
        # The second allocation starts one hour later in the seed-43 fixture.
        # Start its step during compilation, preserving the UTC end marker.
        self.account.write_text(
            self.account.read_text()
            .replace("2026-12-26T01:00:31", "2026-12-26T00:59:02")
            .replace("|2141|8|", "|2230|8|")
        )
        master = self.trial / "startup.json"
        row = json.loads(master.read_bytes())
        row["exit"] = row["launch"] + 2_231_250_000_000
        write(master, row)
        self.reader = self.cli("--emit")

    def cli(self, action, data=None):
        out = io.StringIO()
        with (
            patch.object(sys, "argv", ["reader", action, CAMPAIGN, *map(str, IDS)]),
            patch.object(sys, "stdin", io.StringIO(json.dumps(data))),
            patch.object(clock, "ROOT", self.base),
            redirect_stdout(out),
        ):
            clock.main()
        return out.getvalue()

    def test_report(self):
        rows = self.collect()
        self.assertEqual(json.loads(self.cli("--check", rows)), rows)
        self.assertEqual(tuple(r["job"] for r in rows), IDS)
        self.assertEqual([r["build_s"] for r in rows], [0.0, 106.0])
        self.assertNotIn("startup", rows[0])
        report = self.cli("--report", rows)
        for text in (
            "control ran first",
            "seed 43",
            "parent 9662",
            "106.00 s",
            "tpf-overlap-seed43-768-pair.json",
            "tpf-overlap-seed43-768-clock.json",
            "| 10243 | 2300 | 61 | 0 | 2159 | 80 |",
            "| 10244 | 2372 | 61 | 1 | 2230 | 80 |",
        ):
            self.assertIn(text, report)
        self.assertNotIn(CAMPAIGN, report)

    def test_order_and_archive(self):
        for ids in (IDS[::-1], (10059, IDS[1]), (10243, 10243), (10243.0, 10244)):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                clock.emit(CAMPAIGN, ids)
        gate = self.root / "candidate/src" / stage.seed.TOOLS / "tpf_concurrent_gate.py"
        for path, old, bad in (
            (self.root / "submission/ids", "original", "tiles"),
            (self.account, "|COMPLETED|", "|FAILED|"),
            (self.plan, '"train_seed": 43', '"train_seed": 42'),
            (self.plan, stage.DIGEST, "0" * 64),
            (gate, '== "43"', '== "42"'),
            (self.script, "mktemp", "other"),
            (self.trial / "job", "concurrent srun", "serial srun"),
        ):
            with self.subTest(path=path.name), replaced(path, old, bad):
                self.collect(fail=True)

    def test_recheck(self):
        a, b = self.collect()
        for change in (dict(build_s=107.0), dict(allocation_s=2371), dict(step_s=2210)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                clock.validate([a, self.update(b, **change)], CAMPAIGN, IDS, self.base)
        for key, value in (
            ("train_seed", 42),
            ("parent_job", 8051),
            ("audit_job", 9634),
            ("reference_job", 9310),
            ("dispatch_reference", IDS[0]),
        ):
            original = self.timing.read_bytes()
            try:
                write(self.timing, json.loads(original) | {key: value})
                with self.subTest(key=key), self.assertRaises(ValueError):
                    clock.validate([a, b], CAMPAIGN, IDS, self.base)
            finally:
                self.timing.write_bytes(original)
