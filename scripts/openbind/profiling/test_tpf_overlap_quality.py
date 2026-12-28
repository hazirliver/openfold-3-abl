"""Local synthetic overlap jobs and a disconnected ten-score checkpoint panel."""

import json
import subprocess
import sys
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, zip_quality
from scripts.openbind.profiling import test_tpf_concurrent_prefix as startup
from scripts.openbind.profiling import test_tpf_dual_quality as prior
from scripts.openbind.profiling import tpf_overlap_quality as panel
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index_optimizer_quality import _reference

JOB, JOBS, NAME = prior.JOB, prior.JOBS, prior.NAME
pair = panel.pair


class Trial(prior.Trial):
    snapshot = staticmethod(pair.snapshot)
    validate = staticmethod(pair.validate)


def campaign(stage, trial):
    # Keep synthetic selection scores in range for five-digit job IDs.
    stub = stage / "stub.py"
    stub.write_text(
        panel.replace_once(
            stub.read_text(),
            "(100 + job + seed) / 1000",
            "(800 + job % 100 + seed) / 1000",
        )
    )

    # Use the archived 9310 workload size and learning rate in both arms.
    def save(path, data):
        if path.name == "joint-seconds.json":
            startup.fixture(path.parent, "concurrent")
            path = path.with_name("startup.json")
            data = json.loads(path.read_bytes())
            data["exit"] = data["launch"] + 2100 * startup.NS
        write(path, data)

    with (
        patch.object(prior.fixture.stock, "campaign", lambda *_: _reference(stage)),
        patch.object(prior.timing, "scratch", SimpleNamespace(stage=pair.stage)),
        patch.object(prior, "write", save),
        patch.object(startup, "JOB", JOBS[1]),
    ):
        return prior.campaign(stage, trial)


class Quality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.multiple(
            prior.rehearsal,
            panel=panel,
            campaign=campaign,
            Trial=Trial,
            prefix=pair.previous.prefix,
        ):
            prior.rehearsal.Quality.setUpClass.__func__(cls)
        cls.arms = [
            compare_runs.attempt(cls.root, "candidate", k)
            for k in prior.fixture.stock.pair.KEYS
        ]

    local = classmethod(prior.rehearsal.Quality.local.__func__)

    def test_read(self):
        script = (self.snapshot / panel.SCRIPT).read_text()
        self.assertNotIn("ssh ", script)
        self.assertNotIn("joint-seconds.json", script)
        for pin in (pair.PLAN, pair.HELPERS, pair.PREBUILD, self.digest):
            self.assertIn(pin, script)
        data = json.loads((self.out / "manifest.json").read_bytes())
        self.assertEqual(data["training"], [self.trial.report])
        self.assertEqual(data["analysis_job"], max(JOBS))
        (endpoints,) = data["pairs"]
        self.assertIsNone(endpoints["baseline"]["startup"])
        self.assertEqual(len(endpoints["candidate"]["startup"]), 10)
        self.assertEqual(self.local("check").returncode, 0)
        result = self.local("read")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertIs(panel.validate(report, self.trial.report, int(JOB)), report)
        for private in (str(self.stage), "sha256", NAME, *zip_quality.quality.PANEL):
            self.assertNotIn(private, result.stdout.decode())
        command = [
            sys.executable,
            "-BS",
            "-m",
            panel.__name__,
            "--validate",
            JOB,
            self.snapshot / "timing.json",
        ]
        self.assertEqual(
            json.loads(subprocess.check_output(command, input=result.stdout)), report
        )

    def test_signed_scores(self):
        record = json.loads((self.out / "result.json").read_bytes())
        for mutation in (
            lambda row: row.update(original_job=JOBS[1], tiles_job=JOBS[0]),
            lambda row: row["selection"].update(delta=-row["selection"]["delta"]),
            lambda row: row["rmsd"].update(delta=row["rmsd"]["delta"] + 1),
            lambda row: row["per_seed"][3].update(seed=4),
            lambda row: row["per_seed"][2].update(delta=3.0),
        ):
            data = deepcopy(record)
            mutation(data["pairs"][0])
            with self.assertRaises(ValueError):
                panel.validate(data, self.trial.report, int(JOB))
        for change in (
            dict(smoke_job=9571),
            dict(train_seed=43),
            dict(quality_job=JOBS[0]),
        ):
            with self.assertRaises(ValueError):
                panel.validate(record | change, self.trial.report, int(JOB))
        with self.assertRaises(ValueError):
            panel.validate(record, self.trial.report, int(JOB) + 1)
        timing = deepcopy(self.trial.report)
        timing["tiles"]["timed_valid_tokens"] -= 1
        with self.assertRaises(ValueError):
            panel.validate(record, timing, int(JOB))

    def test_checkpoint_integrity(self):
        for folder, job in zip(self.arms, JOBS, strict=True):
            path = compare_runs.run_path(folder) / "checkpoints/epoch.ckpt"
            with self.subTest(job=job), replaced(path, str(job), "12345"):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")

    def test_tamper(self):
        tiles = self.arms[1]
        scores = zip_quality.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (self.root / "submission/ids", str(JOBS[0]), str(JOBS[1])),
            (self.out / "timing.json", '"smoke_job": 9799', '"smoke_job": 9712'),
            (tiles / "startup.json", "concurrent", "serial"),
            (tiles / "concurrent-build.json", str(JOBS[1]), str(JOBS[0])),
            (tiles / "rank-3/startup.json", '"rank": 3', '"rank": 6'),
            (scores / "scores.json", '"seed": 4', '"seed": 3'),
        ):
            with self.subTest(file=path), replaced(path, old, new):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
        self.assertNotEqual(self.local("check", PENDING="worker-2").returncode, 0)
        self.assertNotEqual(self.local("read", GPUS="2").returncode, 0)


if __name__ == "__main__":
    unittest.main()
