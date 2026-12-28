"""Exercise the second-seed triangle launcher using only local scheduler stubs."""

import json
import shutil
import subprocess
import unittest

from scripts.openbind.profiling import compare_runs, rerun, stack_seed_quality
from scripts.openbind.profiling import test_stack_seed_pair_prepare as scheduler
from scripts.openbind.profiling import test_stack_seed_replay as replay
from scripts.openbind.profiling import tpf_tri_seed as trial
from scripts.openbind.profiling.test_graph_depth import replaced

KEYS = ("candidate-joint-original", "candidate-joint-tiles")


class Launcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The fixture's PATH contains a local transport and fake Slurm clients.
        # It never inherits the caller's environment or uses the network.
        class Fixture(scheduler.Prepare):
            pass

        cls.addClassCleanup(Fixture.doClassCleanups)
        Fixture.setUpClass()
        mock = cls.mock = Fixture.mock
        stub = Fixture.bin / "sbatch"
        text = stub.read_text()
        for old, new in zip(replay.KEYS, KEYS, strict=True):
            text = text.replace(old, new)
        stub.write_text(
            text.replace(
                'case "$RUN_KEY" in',
                '[[ -z ${FAIL_SUBMIT:-} ]]\ncase "$RUN_KEY" in',
            )
        )
        # The complete 9712 evidence is checked by the replay fixture. Mock
        # only that prior, keeping all parent, audit and manifest checks live.
        with (mock.stage / "header").open("a") as header:
            header.write(
                "from scripts.openbind.profiling import stack_joint_pair as pair\n"
                "pair._smoke = lambda stage: None\n"
            )
        digest = replay.audit._hash(replay.audit._load(Fixture.receipt), canonical=True)
        source = cls.source = mock.root / "timing"
        source.mkdir()
        trial._stage(source, replay.PARENT, digest)
        cls.snapshot = stack_seed_quality.snapshot(source)
        cls.script = trial.launcher(replay.PARENT, digest, cls.snapshot)

    def setUp(self):
        self.mock.submissions.unlink(missing_ok=True)

    def launch(self, action, worker=scheduler.WORKER, *, root=None, **env):
        return subprocess.run(
            [
                "bash",
                "-c",
                self.script,
                scheduler.SCRIPT,
                action,
                worker,
                root or self.source,
            ],
            cwd=self.mock.root,
            env=self.mock.env | env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=40,
        )

    def test_arguments_and_dry(self):
        for action, worker in (
            ("resume", scheduler.WORKER),
            ("submit", "worker-11"),
            ("check", "worker-1,worker-2"),
        ):
            with self.subTest(action=action, worker=worker):
                self.assertEqual(self.launch(action, worker).returncode, 2)
        dry = shutil.copytree(self.source, self.mock.root / "dry")
        result = self.launch("dry", root=dry, OF3_HOST="")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines()[:2],
            [f"candidate {key} {i}" for i, key in enumerate(KEYS, 100)],
        )
        self.assertFalse(self.mock.submissions.exists())

    def test_placement(self):
        before = set(self.mock.profiling.iterdir())
        ready = self.launch("check", PENDING="worker-1")
        self.assertEqual(ready.returncode, 0, ready.stderr)
        self.assertIn(f"Verified seed-43 parent {replay.PARENT}", ready.stdout)
        for options in (
            dict(PENDING=scheduler.WORKER),
            dict(PENDING="worker-[9-10]"),
            dict(INFO=self.mock.env["INFO"].replace("idle", "mix")),
            dict(INFO=self.mock.env["INFO"].replace(":8(", ":4(")),
        ):
            with self.subTest(options=options):
                failed = self.launch("submit", **options)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn("during placement", failed.stderr)
        self.assertEqual(set(self.mock.profiling.iterdir()), before)
        self.assertFalse(self.mock.submissions.exists())

    def test_late_reservation(self):
        late = self.launch("submit", LATE_PENDING="worker-[9-10]")
        self.assertNotEqual(late.returncode, 0)
        self.assertIn("during placement", late.stderr)
        root = self.mock.profiling / late.stdout.strip()
        self.assertTrue((root / "plan.json").is_file())
        self.assertFalse((root / "submission").exists())
        self.assertFalse(self.mock.submissions.exists())

    def test_changed_parent(self):
        before = set(self.mock.profiling.iterdir())
        export = self.mock.stage / "approved"
        checkpoint = replay.audit._load(export)["checkpoint_sha256"]
        with replaced(export, checkpoint, "0" * 64):
            failed = self.launch("submit")
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("Parent differs from the approved pilot", failed.stderr)
        self.assertEqual(set(self.mock.profiling.iterdir()), before)
        self.assertFalse(self.mock.submissions.exists())

    def test_changed_inputs(self):
        plan = self.source / "plan.json"
        tools = self.source / "candidate/src" / replay.TOOLS
        for path, old, new in (
            (plan, '"train_seed": 43', '"train_seed": 42'),
            (plan, '"joint_smoke_job": 9712', '"joint_smoke_job": 9571'),
            (
                tools / "stack_joint_pair_rank.py",
                "import json",
                "# changed\nimport json",
            ),
        ):
            with self.subTest(field=old), replaced(path, old, new):
                self.assertNotEqual(self.launch("submit").returncode, 0)
                self.assertFalse(self.mock.submissions.exists())

    def test_failed_first_submission(self):
        failed = self.launch("submit", FAIL_SUBMIT="1")
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("during submission", failed.stderr)
        (attempt,) = self.mock.submissions.read_text().splitlines()
        self.assertTrue(attempt.startswith(f"{KEYS[0]} --parsable "))
        self.assertNotIn("--dependency=", attempt)

    def test_submit(self):
        result = self.launch("submit")
        self.assertEqual(result.returncode, 0, result.stderr)
        folder, *jobs = result.stdout.splitlines()
        self.assertRegex(folder, r"^repeat-[A-Za-z0-9]{8}$")
        root = self.mock.profiling / folder
        self.assertEqual(jobs, [f"candidate {k} {i}" for i, k in enumerate(KEYS, 9800)])
        self.assertEqual((root / "submission/ids").read_text().splitlines(), jobs)
        self.assertFalse((root / "submission/profiles").exists())
        self.assertEqual(stack_seed_quality.snapshot(root), self.snapshot)
        plan = json.loads((root / "plan.json").read_bytes())
        self.assertEqual(plan["case"], "stack-joint-pair")
        self.assertEqual(plan["parent_job"], replay.PARENT)
        self.assertEqual(plan["train_seed"], 43)
        self.assertEqual(plan["joint_smoke_job"], 9712)
        self.assertEqual(plan["expected_calls"], [rerun.PREP_CALL, rerun.CHUNK_CALL])
        self.assertNotIn("receiver_loop", plan)
        calls = self.mock.submissions.read_text().splitlines()
        self.assertNotIn("--dependency=", calls[0])
        self.assertIn("--dependency=afterok:9800 --kill-on-invalid-dep=yes", calls[1])
        for key, args in zip(KEYS, calls, strict=True):
            self.assertTrue(args.startswith(f"{key} --parsable "))
            self.assertIn("-N1 -n8 --ntasks-per-node=8", args)
            self.assertIn(
                f"--gres=gpu:nvidia_h100_80gb_hbm3:8 -t 01:00:00 -w {scheduler.WORKER}",
                args,
            )
            self.assertTrue(
                args.endswith(
                    f" compare turbo 768 parent-cueq-384-{replay.PARENT} high"
                )
            )
            attempt = compare_runs.attempt(root, "candidate", key)
            job = (attempt / "job").read_text()
            self.assertLess(
                job.index('source "$ATTEMPT/tools/prebuild.sh"'), job.index("\nsrun -N")
            )
            self.assertEqual(job.count("profiling/stack_joint_pair_rank.py"), 1)
            self.assertIn("postcheck(plan, Path(sys.argv[1]), reference)", job)
