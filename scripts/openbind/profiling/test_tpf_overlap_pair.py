"""Rehearse the two Slurm scripts with synthetic data, entirely offline."""

import json
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_concurrent_prefix as shadow
from scripts.openbind.profiling import test_tpf_dual_pair as prior
from scripts.openbind.profiling import tpf_overlap_clock as clock
from scripts.openbind.profiling import tpf_overlap_pair as trial
from scripts.openbind.profiling import tpf_overlap_stage as scratch

JOBS = (10052, 10051)


class OverlapPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Fixture(prior.DualPair):
            pass

        cls.addClassCleanup(Fixture.doClassCleanups)
        with (
            patch.object(prior, "JOBS", JOBS),
            patch.object(prior.trial, "scratch", SimpleNamespace(stage=trial.stage)),
            patch.object(shadow, "JOB", JOBS[1]),
        ):
            Fixture.setUpClass()
            instance = Fixture()
            cls.tools, cls.root, cls.stage = (
                instance.tools,
                instance.root,
                instance.stage,
            )
            cls.arms, cls.prebuild = instance.arms, instance.prebuild
            folder = cls.arms[1][0]
            (folder / "joint-seconds.json").unlink()
            shadow.fixture(folder, "concurrent")
            path = folder / "startup.json"
            receipt = json.loads(path.read_text())
            receipt["exit"] = receipt["launch"] + 2100 * shadow.NS
            shadow.smoke.write(path, receipt)

    def staged(self, code=None, args=JOBS, **env):
        return prior.DualPair.staged(self, code, args, **env)

    postcheck = prior.DualPair.postcheck

    def test_scripts(self):
        self.assertEqual(trial.PREBUILD, self.prebuild)
        with patch.multiple(prior.trial, HELPERS=trial.HELPERS, PLAN=trial.PLAN):
            prior.DualPair.test_dry_and_postcheck(self)
        for i, (folder, _) in enumerate(self.arms):
            self.assertEqual((folder / "job").read_text().count(scratch.WRAP), i)

    def test_clock_on_rendered_jobs(self):
        # The complete pilot retains two indented commands for two-node
        # setup and teardown, even when running a single node.
        for i, (folder, _) in enumerate(self.arms):
            with self.subTest(trial=bool(i)):
                job = (folder / "job").read_text()
                self.assertEqual(job.count("srun -N1 -n1"), 2)
                clock.check_launcher(folder, bool(i))

    def test_extract(self):
        raw = self.staged()
        if raw.returncode:
            result = self.staged("""
from scripts.openbind.profiling import stack_joint_pair as p
p.extract(p.Path.cwd(), *map(int, p.sys.argv[1:]))
""")
            self.fail(result.stderr)
        row = json.loads(raw.stdout)
        # The synthetic input fixture has much smaller sample sizes.
        trial.previous.validate(row, JOBS)
        self.assertEqual(row["comparison"]["matched_samples"], 1600)
        self.assertEqual(row["tiles"]["coverage"]["attention_joint_forward"], 571584)
        self.assertEqual(row["original"]["coverage"]["custom_hooks"], 0)
        self.assertNotEqual(self.staged(args=JOBS[::-1]).returncode, 0)

    def test_reject_tampering(self):
        control, tiles = (f for f, _ in self.arms)
        for path, mutate in [
            (tiles / "startup.json", lambda c: c.update(mode="serial")),
            (tiles / "startup.json", lambda c: c.update(job=JOBS[0])),
            (tiles / "startup.json", lambda c: c.update(selected=list(range(16)))),
            (tiles / "concurrent-build.json", lambda c: c.update(job_id=JOBS[0])),
            (tiles / "rank-2/startup.json", lambda c: c.update(rank=3)),
        ]:
            with self.subTest(path=path), prior.change(path, mutate):
                self.assertNotEqual(
                    self.postcheck(1, prior.stock.pair.KEYS[1]).returncode, 0
                )
        for i, p in enumerate([control / "startup.json", tiles / "joint-seconds.json"]):
            try:
                p.write_text("{}")
                self.assertNotEqual(
                    self.postcheck(i, prior.stock.pair.KEYS[i]).returncode, 0
                )
            finally:
                p.unlink()


class Timing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.card = trial.metrics.card
        cls.pair = cls.card.read(cls.card.ROOT / "tpf-dual-768-pair.json")
        for role, job in zip(trial.ROLES, JOBS, strict=True):
            cls.pair[role]["job"] = job

    def test_enforce_workload(self):
        trial.validate(self.pair, JOBS)
        for field in ("timed_valid_tokens", "seconds_per_update", "timed_seconds"):
            row = deepcopy(self.pair)
            row["tiles"][field] += 1
            with self.assertRaises(ValueError):
                trial.validate(row, JOBS)
        with self.assertRaises(ValueError):
            trial.validate(self.pair, JOBS[::-1])

    def test_concurrent_limits(self):
        report = self.card.read(self.card.ROOT / "tpf-concurrent-768-concurrent.json")
        data, job, build = (report[k] for k in ("startup", "job", "build"))
        data["master"]["exit"] = 2100 * shadow.NS
        with patch.object(
            shadow.prefix.prior, "pins", return_value=shadow.prefix.prior.pins()
        ):
            with self.assertRaises(ValueError):
                shadow.prefix.timing(data, "concurrent", job, build)
            self.assertEqual(trial.audit.timing(data, job, build)["step_exit_s"], 2100)
            data["master"]["exit"] = 3600 * shadow.NS
            with self.assertRaises(ValueError):
                trial.audit.timing(data, job, build)
