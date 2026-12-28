"""Check rank-step boundaries independently of archived trial speed."""

import json
import subprocess
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.openbind.profiling import stack_build_clock as clock
from scripts.openbind.profiling import test_job_overhead as mock

FILENAME = "stack-build-clock.json"


class Clocks(unittest.TestCase):
    def test_report(self):
        p = clock.ROOT / FILENAME
        raw = p.read_text()
        cli = [sys.executable, "-BS", "-m", clock.__name__]

        def run(action):
            return subprocess.check_output([*cli, action], input=raw, text=True)

        self.assertEqual(run("--check"), raw)
        report = run("--report")
        self.assertIn("317 and 325 s", report)
        self.assertIn("3,080 updates", report)
        self.assertIn("leaves 20 s", report)
        self.assertEqual(run("--emit"), clock.emit() + "\n")
        self.assertNotIn("repeat-", report)
        data = json.loads(raw)
        for updates in (
            dict(before_step_s=True),
            dict(before_step_s=-1),
            dict(before_step_s=318, step_s=2189),
            dict(extra=1),
            dict(timed_s=1.0),
            dict(job=9574),
        ):
            with self.assertRaises(ValueError):
                clock.validate(data[:-2] + [data[-2] | updates, data[-1]])

    def test_steps(self):
        row = "9574.0|COMPLETED|0:0|2026-12-25T15:00:00|2026-12-25T15:00:12|12|8|1\n"
        with patch.object(
            subprocess, "check_output", return_value=row + row.replace(".0|", ".batch|")
        ):
            a, b = clock.steps([9574])[9574]
            self.assertEqual((b - a).total_seconds(), 12)
        for bad in (
            "",
            row * 2,
            row.replace("|8|", "|7|"),
            row.replace("|12|", "|9|"),
            row.replace(".0|", ".1|"),
            row.replace("COMPLETED", "FAILED"),
        ):
            with (
                patch.object(subprocess, "check_output", return_value=bad),
                self.assertRaises(ValueError),
            ):
                clock.steps([9574])

    def test_markers(self):
        home = Path(self.enterContext(TemporaryDirectory())).resolve()
        name = "test0000"
        root = home / ("repeat-" + name)
        root.mkdir()
        job = 9573
        side, key = "candidate", "candidate-joint-original"
        case = "stack-joint-pair"
        paths, _, _ = mock.fixture(root, [(side, key, job)], case)
        folder = paths[0]
        stamp = "date -u +%FT%TZ\n"
        launch = stamp * 2 + "srun -N1\n" + stamp * 2
        (folder / "job").write_text(launch)
        t = datetime(2026, 12, 25, 23, 58)
        start, finish = t + timedelta(seconds=61), t + timedelta(seconds=2220)

        def read(build=False, offset=0):
            return clock.measure_one(
                home,
                (job, name, side, key, case, build),
                (t, t + timedelta(seconds=2300)),
                (start + timedelta(seconds=offset), finish),
            )

        self.assertEqual(read()["before_step_s"], 0)
        with self.assertRaises(ValueError):
            read(True)
        with self.assertRaises(ValueError):
            read(offset=-1)
        (folder / "tools").mkdir()
        prebuild = folder / "tools/prebuild.sh"
        prebuild.write_text("example\n")
        (folder / "job").write_text(
            launch.replace("srun", 'source "$ATTEMPT/tools/prebuild.sh"\nsrun')
        )
        with self.assertRaises(ValueError):
            read(True)
        mock.write(
            folder / "joint-build.json",
            dict(pinned=1, text_sha256={"t": "a"}, replica_sha256={"t": "a"}),
        )
        pin = clock.hashlib.sha256(prebuild.read_bytes()).hexdigest()
        with patch.object(clock, "PREBUILD", pin):
            r = read(True, 10)
            self.assertEqual(r["before_step_s"], 10)
            self.assertEqual(r["step_s"], 2149)
            with self.assertRaises(ValueError):
                read()
            (folder / "job").write_text("echo other\n" + launch)
            with self.assertRaises(ValueError):
                read(True)
