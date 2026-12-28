"""Private seed-43 softmax rehearsals using synthetic CPU and Slurm evidence."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import stack_seed_softmax as trial
from scripts.openbind.profiling import test_stack_seed_pair_prepare as scheduler
from scripts.openbind.profiling import test_stack_seed_replay as replay
from scripts.openbind.profiling import test_stack_softmax_prepare as soft
from scripts.openbind.profiling.test_graph_depth import replaced, write


class Launch(unittest.TestCase):
    def test_dry(self):
        p = subprocess.run(
            [sys.executable, "-BS", "-m", trial.__name__, "worker-10"],
            cwd=trial.rerun.ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            p.stdout.splitlines()[:2],
            [f"candidate {k} {i}" for i, k in enumerate(replay.KEYS, 100)],
        )

    def test_reject_unapproved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(trial, "DIGEST", "a" * 64), self.assertRaises(ValueError):
                trial.build(root)
            self.assertFalse(any(root.iterdir()))
        for worker, mode in (("worker-11", "check"), ("worker-0", "retry")):
            with self.assertRaises(ValueError):
                trial.run(worker, mode)

    def test_local_transport(self):
        # The mock PATH has no SSH or Slurm clients. It only accepts a local
        # synthetic stage and the original launcher's encoded shell commands.
        class Fixture(scheduler.Prepare):
            pass

        self.addCleanup(Fixture.doClassCleanups)
        Fixture.setUpClass()
        mock = Fixture.mock
        soft.smoke(mock.stage)
        digest = trial.reader.audit._hash(
            trial.reader.audit._load(Fixture.receipt), canonical=True
        )
        source = mock.root / "timing"
        source.mkdir()
        trial._stage(source, replay.PARENT, digest)
        with patch.multiple(
            trial,
            PARENT=replay.PARENT,
            DIGEST=digest,
            SNAPSHOT=trial.quality.snapshot(source),
        ):
            script = trial.launcher()

        def submit(action, **env):
            return subprocess.run(
                [
                    "bash",
                    "-c",
                    script,
                    str(scheduler.SCRIPT),
                    action,
                    scheduler.WORKER,
                    str(source),
                ],
                cwd=mock.root,
                env=mock.env | env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=40,
            )

        ready = submit("check")
        self.assertEqual(ready.returncode, 0, ready.stderr)
        self.assertIn("Verified seed-43 parent", ready.stdout)
        late = submit("submit", LATE_PENDING="worker-[9-10]")
        self.assertNotEqual(late.returncode, 0)
        self.assertIn("during placement", late.stderr)
        self.assertFalse(mock.submissions.exists())
        ok = submit("submit")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(
            ok.stdout.splitlines()[1:],
            [f"candidate {k} {i}" for i, k in enumerate(replay.KEYS, 9800)],
        )
        attempts = mock.submissions.read_text().splitlines()
        self.assertEqual(len(attempts), 2)
        self.assertNotIn("--dependency=", attempts[0])
        self.assertIn(
            "--dependency=afterok:9800 --kill-on-invalid-dep=yes", attempts[1]
        )
        for args in attempts:
            self.assertIn("-N1 -n8 --ntasks-per-node=8", args)
            self.assertIn(
                "--gres=gpu:nvidia_h100_80gb_hbm3:8 -t 01:00:00 -w worker-10", args
            )


class Export(unittest.TestCase):
    private = replay.SeedReplay.private
    extract = replay.SeedReplay.extract

    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        cls.pins, cls.parent, digest = replay.seed_inputs(stage)
        ref = stage / trial.rerun.PHASE_PROBE_REFERENCE
        reference = replay.campaign(ref.parents[2], 9310, 5)
        write(ref / "dispatch.json", replay.calls(reference=True))
        (ref / "runtime-8399.sha256").write_bytes(
            (stage / "env/runtime-8399.sha256").read_bytes()
        )
        write(ref / "summary.json", replay.audit.load_run(ref)[0])
        cls.smoke = soft.smoke(stage)
        root = cls.root = stage / "profiling/repeat-00000001"
        root.mkdir()
        trial._stage(root, replay.PARENT, digest)
        (root / "candidate/plan").mkdir()
        (root / "submission").mkdir()
        (root / "submission/ids").write_text(
            "".join(
                f"candidate {k} {j}\n"
                for k, j in zip(replay.KEYS, replay.JOBS, strict=True)
            )
        )
        with patch.object(replay, "arm", soft.arm):
            cls.arms = [
                replay.continuation(root, reference, cls.parent, key, job, seconds)
                for key, job, seconds in zip(
                    replay.KEYS, replay.JOBS, (5, 4), strict=True
                )
            ]

    def test_report(self):
        report = json.loads(self.extract())
        self.assertEqual(report, json.loads(self.extract(side="baseline")))
        self.assertEqual(report["comparison"]["speedup"], 1.25)
        with patch.object(trial, "PARENT", replay.PARENT):
            trial.validate(report, *replay.JOBS)
            for row, k, bad in (
                (report, "train_seed", 42),
                (report, "smoke_job", 9513),
                (report, "original_mode", "original"),
                (report["comparison"], "compiled_calls_per_run", 51199),
                (report["original"]["coverage"], "ordered", 76799),
                (report["fused"]["coverage"], "backwards", 38399),
            ):
                with (
                    self.subTest(k=k),
                    patch.dict(row, {k: bad}),
                    self.assertRaises(ValueError),
                ):
                    trial.validate(report, *replay.JOBS)

    def test_changed_source_or_replay(self):
        folder, run = self.arms[1]
        tools = self.root / "candidate/src" / replay.TOOLS
        self.extract(jobs=replay.JOBS[::-1], ok=False)
        for path, old, new in (
            (self.root / "plan.json", '"train_seed": 43', '"train_seed": 42'),
            (tools / "bias_softmax.py", "import ", "# drift\nimport "),
            (self.smoke / "prefix.json", '"matched": 40', '"matched": 39'),
            (
                self.smoke / "rank-2/adds-checks.json",
                '"probabilities": 2',
                '"probabilities": 1',
            ),
            (folder / "rank-6/adds-counts.json", '"backwards": 24', '"backwards": 23'),
            (run / "chunk-00007.json", '"height": 8779', '"height": 8778'),
            (run / "dispatch.json", '"turbo_attention": 600', '"turbo_attention": 360'),
            (run / "replay/epoch-00002/rank-00007.pt", "state-7", "changed"),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                self.extract(ok=False)
