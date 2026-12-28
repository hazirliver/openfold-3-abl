"""Exercise the seed-43 indexing launcher with local transport and Slurm stubs."""

import json
import shutil

from scripts.openbind.profiling import (
    compare_runs,
    index_batch_seed,
    stack_seed_quality,
)
from scripts.openbind.profiling import test_stack_seed_pair_prepare as scheduler
from scripts.openbind.profiling import test_stack_seed_replay as replay
from scripts.openbind.profiling import test_tpf_tri_seed_launcher as triangle
from scripts.openbind.profiling.test_graph_depth import replaced

ARMS = (("baseline", "candidate-control"), ("candidate", "candidate-index"))


def ledger(start):
    return [f"{side} {key} {n}" for n, (side, key) in enumerate(ARMS, start)]


class Launcher(triangle.Launcher):
    """Reuse placement, late reservation and parent checks from the other pair."""

    @classmethod
    def setUpClass(cls):
        class Fixture(scheduler.Prepare):
            pass

        cls.addClassCleanup(Fixture.doClassCleanups)
        Fixture.setUpClass()
        mock = cls.mock = Fixture.mock
        # The fixture provides the only executables on PATH, including a
        # local transport. Record each attempted submission before failing it.
        stub = Fixture.bin / "sbatch"
        text = stub.read_text()
        for old, (_, key) in zip(replay.KEYS, ARMS, strict=True):
            text = text.replace(old, key)
        stub.write_text(
            text.replace(
                'case "$RUN_KEY" in',
                '[[ ${FAIL_SUBMIT:-} != "$RUN_KEY" ]]\ncase "$RUN_KEY" in',
            )
        )
        # Substitute only the earlier 9310 and 9721 archive checks. The
        # seed-43 parent, audits and staged manifests still have to match.
        with (mock.stage / "header").open("a") as header:
            header.write(
                "from scripts.openbind.profiling import stack_index_seed_pair as pair\n"
                "pair.original.references = lambda stage: "
                "(None, (None, None, pair.evidence._ARCHIVE, None))\n"
            )
        digest = replay.audit._hash(replay.audit._load(Fixture.receipt), canonical=True)
        source = cls.source = mock.root / "timing"
        source.mkdir()
        index_batch_seed._stage(source, replay.PARENT, digest)
        cls.snapshot = stack_seed_quality.snapshot(source)
        cls.script = index_batch_seed.launcher(replay.PARENT, digest, cls.snapshot)

    def test_arguments_and_dry(self):
        self.assertEqual(self.launch("submit", "worker-11").returncode, 2)
        dry = shutil.copytree(self.source, self.mock.root / "dry")
        result = self.launch("dry", root=dry, OF3_HOST="")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[:2], ledger(100))
        self.assertFalse(self.mock.submissions.exists())

    def test_changed_inputs(self):
        rank = replay.TOOLS / "stack_index_pair_rank.py"
        for path, old, new in (
            (self.source / "plan.json", '"train_seed": 43', '"train_seed": 42'),
            (self.source / "candidate.patch", "diff --git", "# changed"),
            *(
                (
                    self.source / side / "src" / rank,
                    'OF3_TRAIN_SEED="43"',
                    'OF3_TRAIN_SEED="42"',
                )
                for side, _ in ARMS
            ),
        ):
            with self.subTest(file=path), replaced(path, old, new):
                self.assertNotEqual(self.launch("submit").returncode, 0)
                self.assertFalse(self.mock.submissions.exists())

    def test_failed_first_submission(self):
        failed = self.launch("submit", FAIL_SUBMIT="candidate-control")
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("during submission", failed.stderr)
        (attempt,) = self.mock.submissions.read_text().splitlines()
        self.assertTrue(attempt.startswith("candidate-control --parsable "))
        self.assertNotIn("--dependency=", attempt)
        root = self.mock.profiling / failed.stdout.strip()
        self.assertFalse((root / "submission/ids").exists())
        self.assertFalse((root / "candidate/plan/candidate-index").exists())

    def test_partial_submission(self):
        failed = self.launch("submit", FAIL_SUBMIT="candidate-index")
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("during submission", failed.stderr)
        folder, *jobs = failed.stdout.splitlines()
        root = self.mock.profiling / folder
        self.assertEqual(jobs, ledger(9800)[:1])
        self.assertEqual((root / "submission/ids").read_text().splitlines(), jobs)
        self.assertEqual(len(self.mock.submissions.read_text().splitlines()), 2)

    def test_submit(self):
        result = self.launch("submit")
        self.assertEqual(result.returncode, 0, result.stderr)
        folder, *jobs = result.stdout.splitlines()
        self.assertRegex(folder, r"^repeat-[A-Za-z0-9]{8}$")
        root = self.mock.profiling / folder
        self.assertEqual(jobs, ledger(9800))
        self.assertEqual((root / "submission/ids").read_text().splitlines(), jobs)
        self.assertFalse((root / "submission/profiles").exists())
        self.assertEqual(stack_seed_quality.snapshot(root), self.snapshot)
        plan = json.loads((root / "plan.json").read_bytes())
        self.assertEqual(plan["case"], "stack-index-pair")
        self.assertEqual(plan["parent_job"], replay.PARENT)
        self.assertEqual(plan["train_seed"], 43)
        self.assertNotIn("receiver_loop", plan)
        calls = self.mock.submissions.read_text().splitlines()
        self.assertNotIn("--dependency=", calls[0])
        self.assertIn("--dependency=afterok:9800 --kill-on-invalid-dep=yes", calls[1])
        for (side, key), args in zip(ARMS, calls, strict=True):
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
            attempt = compare_runs.attempt(root, side, key)
            job = (attempt / "job").read_text()
            self.assertEqual(job.count("profiling/stack_index_pair_rank.py"), 1)
            self.assertLess(
                job.index(
                    "python -m scripts.openbind.profiling.stack_index_seed_pair "
                ),
                job.index('touch "$ATTEMPT/verified"'),
            )
