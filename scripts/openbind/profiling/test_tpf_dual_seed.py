"""Exercise the aggregate and placement checks locally with synthetic job IDs."""

import json
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import test_tpf_tri_seed_launcher as original
from scripts.openbind.profiling import tpf_dual_seed as trial
from scripts.openbind.profiling.test_graph_depth import replaced

JOBS = (9900, 9901)


def fixture():
    record = card.read(card.ROOT / "tpf-dual-768-pair.json")
    record.update(
        train_seed=43,
        parent_job=9662,
        audit_job=9635,
        audit384_job=9634,
        dispatch_reference=9310,
        reference_job=JOBS[0],
    )
    for role, job in zip(("original", "tiles"), JOBS, strict=True):
        arm = record[role]
        arm.update(
            job=job,
            timed_valid_tokens=820614,
            valid_tokens_per_second=820614 / arm["timed_seconds"],
        )
        arm["coverage"].update(trial.dispatch_counts(200, 317, role))
    return record


class Aggregate(unittest.TestCase):
    def test_validation(self):
        row = fixture()
        self.assertIs(trial.validate(row, *JOBS), row)
        for jobs in (JOBS[::-1], (9835, JOBS[1]), (9900.0, 9901)):
            with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                trial.validate(row, *jobs)
        for path, field, value in (
            ((), "train_seed", 42),
            ((), "parent_job", 8051),
            ((), "reference_job", 9310),
            ((), "smoke_job", 9712),
            (("original",), "first_clip_calls", 1),
            (("original", "coverage"), "custom_hooks", False),
            (("original", "coverage"), "custom_build", 1),
            (("tiles", "coverage"), "attention_joint_forward", 571584),
            (("tiles", "coverage"), "multiplication_backward", 166399),
            (("tiles", "coverage"), "recycles", 2536.0),
            (("tiles",), "timed_valid_tokens", 810930),
            (("comparison",), "matched_replay_ranks", 7),
            (("comparison",), "speedup", 1.13),
        ):
            data = fixture()
            target = data
            for k in path:
                target = target[k]
            target[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                trial.validate(data, *JOBS)


class Launcher(original.Launcher):
    @classmethod
    def setUpClass(cls):
        with patch.object(original, "trial", trial):
            super().setUpClass()

    def test_changed_inputs(self):
        tools = self.source / "candidate/src" / original.replay.TOOLS
        plan = self.source / "plan.json"
        for path, old, new in (
            (plan, '"train_seed": 43', '"train_seed": 42'),
            (plan, '"joint_smoke_job": 9799', '"joint_smoke_job": 9712'),
            (tools / trial.READER, "import json", "# changed\nimport json"),
        ):
            with self.subTest(field=old), replaced(path, old, new):
                self.assertNotEqual(self.launch("submit").returncode, 0)
                self.assertFalse(self.mock.submissions.exists())

    def test_submit(self):
        result = self.launch("submit")
        self.assertEqual(result.returncode, 0, result.stderr)
        folder, *jobs = result.stdout.splitlines()
        self.assertRegex(folder, r"^repeat-[A-Za-z0-9]{8}$")
        root = self.mock.profiling / folder
        self.assertEqual(
            jobs, [f"candidate {k} {i}" for i, k in enumerate(original.KEYS, 9800)]
        )
        self.assertEqual((root / "submission/ids").read_text().splitlines(), jobs)
        self.assertFalse((root / "submission/profiles").exists())
        self.assertEqual(trial.quality.snapshot(root), self.snapshot)
        plan = json.loads((root / "plan.json").read_bytes())
        self.assertEqual(plan["train_seed"], 43)
        self.assertEqual(plan["joint_smoke_job"], 9799)
        self.assertEqual(plan["expected_calls"], [rerun.PREP_CALL, rerun.CHUNK_CALL])
        control, candidate = self.mock.submissions.read_text().splitlines()
        self.assertNotIn("--dependency=", control)
        self.assertIn("--dependency=afterok:9800 --kill-on-invalid-dep=yes", candidate)
        for i, (key, args) in enumerate(
            zip(original.KEYS, (control, candidate), strict=True)
        ):
            self.assertTrue(args.startswith(f"{key} --parsable "))
            self.assertIn("-N1 -n8 --ntasks-per-node=8", args)
            self.assertIn(
                "--gres=gpu:nvidia_h100_80gb_hbm3:8 -t 01:00:00 -w "
                + original.scheduler.WORKER,
                args,
            )
            attempt = compare_runs.attempt(root, "candidate", key)
            job = (attempt / "job").read_text()
            self.assertEqual(job.count('source "$ATTEMPT/tools/prebuild.sh"'), i)
            self.assertEqual((attempt / "tools/prebuild.sh").exists(), bool(i))
            self.assertIn("stack_dual_seed_pair.postcheck(", job)
