"""Read two full synthetic timing arms using both staged worker trees."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_optimizer_pair as probe
from scripts.openbind.profiling import test_stack_optimizer_pair as stock
from scripts.openbind.profiling.test_adds_fast import example
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index_adds_pair import _private
from scripts.openbind.profiling.test_stack_placement_reader import campaign

JOBS = (12011, 12012)


class Comparison(unittest.TestCase):
    command = stock.OptimizerPairTest.command

    @classmethod
    def setUpClass(cls):
        archive = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        stage = archive / "stage"
        (stage / "env").mkdir(parents=True)
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("private")
        parent = stage / "runs/parent-cueq-384-8051"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        reference = campaign(
            (stage / probe.rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5
        )
        cls.root = root = stage / "profiling/private"
        root.mkdir()
        cls.folder = probe.stage(archive / "trial")
        _private(
            cls.folder,
            """
from scripts.openbind.profiling import stack_optimizer_pair_prepare as prep
root=Path(sys.argv[1])
assert Path(prep.__file__).resolve().parent==rerun.HERE
plan=rerun.prepare(root, "suite", rerun.BASE, 1, crop=768, candidate="turbo",
              candidate_name="stack-compile", experiment="stack-compile",
              shared_prefetch=8, turbo_runtime=8399,
              receiver_pair=True, receiver_loop=True)
plan.update(nodes=1,per_node=8,train_seed=42)
prep.adapt(root,plan)
""",
            root,
        )
        cls.plan = probe.original.read(root / "plan.json")
        cls.reader = cls.folder / probe.READER
        (root / "submission").mkdir()
        cls.arms = []
        ledger = []
        for side in probe.original.SIDES:
            (root / side / "plan").mkdir()
        for i, key in enumerate(probe.original.KEYS):
            side = probe.original.side(key)
            with patch.object(stock, "JOBS", JOBS):
                attempt, run = stock.fixture(root, reference, i)
            path = run / "dispatch.json"
            write(
                path,
                probe.original.read(path)
                | {probe.rerun.INDEX_CALL: 8, probe.rank.BATCH_CALL: 4},
            )
            for rank in range(8):
                write(
                    attempt / f"rank-{rank}/adds-counts.json",
                    [
                        dict(step=step, rank=rank, proof=example("fused"))
                        for step in range(201, 401)
                    ],
                )
            cls.arms.append((attempt, run))
            ledger.append(f"{side} {key} {JOBS[i]}\n")
        (root / "submission/ids").write_text("".join(ledger))

    def stream(self):
        return self.command("-", *JOBS, stdin=self.reader.read_text())

    def test_reader(self):
        probe.verify(self.plan)
        with self.assertRaises(ValueError):
            probe.verify(self.plan | {"optimizer_smoke_job": 9968})
        result = self.stream()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(str(self.root), result.stdout)
        data = json.loads(result.stdout)
        self.assertEqual(data["optimizer_smoke_job"], probe.JOB)
        self.assertEqual(data["comparison"]["matched_samples"], 1600)
        self.assertEqual(data["comparison"]["matched_replay_ranks"], 8)
        for i, key in enumerate(("compiled", "batched")):
            arm = data[key]
            self.assertEqual(arm["job"], JOBS[i])
            self.assertEqual(arm["first_clip_calls"], i)
            self.assertEqual(arm["first_index_calls"], 8)
            self.assertEqual(arm["first_batch_checks"], 4)
            self.assertEqual(arm["coverage"]["fused"], 76800)
            self.assertEqual(arm["receiver"]["timed"]["deliveries"], 1440)

    def test_workers(self):
        for key, (folder, run) in zip(probe.original.KEYS, self.arms, strict=True):
            marker = folder / "verified"
            marker.unlink()
            try:
                result = self.command(
                    "-m",
                    probe.original.__name__,
                    run,
                    folder,
                    key,
                    source=probe.original.side(key),
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotEqual(self.stream().returncode, 0)
            finally:
                marker.touch()

    def test_replay_and_placement(self):
        folder, run = self.arms[1]
        for path, before, after in (
            (folder / "node", "private", "other"),
            (run / "chunk-00007.json", '"height": 4007', '"height": 4006'),
            (run / "replay/epoch-00002/rank-00007.pt", "state-7", "state-0"),
            (self.root / "candidate.patch", "diff --git", "changed"),
        ):
            with self.subTest(path=path.name), replaced(path, before, after):
                self.assertNotEqual(self.stream().returncode, 0)

    def test_refuse_mismatch(self):
        for folder, run in self.arms:
            for path, before, after in (
                (
                    run / "dispatch.json",
                    '"_checked_index_batch": 4',
                    '"_checked_index_batch": 3',
                ),
                (folder / "rank-7/adds-counts.json", '"fused": 48', '"fused": 47'),
            ):
                with self.subTest(path=path.name), replaced(path, before, after):
                    self.assertNotEqual(self.stream().returncode, 0)
