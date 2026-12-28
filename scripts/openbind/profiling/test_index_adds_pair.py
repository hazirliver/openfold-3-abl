"""Rehearse the indexed ordered-additions timing reader entirely on CPU."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_batch_pair, rerun
from scripts.openbind.profiling import stack_adds_pair as adds
from scripts.openbind.profiling import test_index_batch_pair as indexing
from scripts.openbind.profiling import test_stack_adds_pair as original
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_placement_reader import campaign

JOBS = (12001, 12002)
BATCH = "_checked_index_batch"


def _private(folder, code, *args):
    """Resolve the disposable runner and readers before the local test helpers."""
    result = subprocess.run(
        [sys.executable, "-BS", "-", str(rerun.HERE), *map(str, args)],
        input="""
import sys
from pathlib import Path
import scripts.openbind.profiling as package
package.__path__.append(sys.argv.pop(1))
from scripts.openbind.profiling import rerun
assert rerun.HERE == Path.cwd() / "scripts/openbind/profiling"
"""
        + code,
        cwd=folder.parents[2],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ValueError(result.stderr)


def history(stage):
    (stage / "env").mkdir(parents=True)
    (stage / "env/runtime-8399.sha256").write_text("d" * 64)
    (stage / "pilot.sha256").write_text("private")
    parent = stage / "runs/parent-cueq-384-8051"
    parent.mkdir(parents=True)
    write(
        parent / "verified.json", dict(global_step=200, next_epoch=1, sha256="a" * 64)
    )
    reference = campaign((stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5)
    original.smoke(stage)
    with tempfile.TemporaryDirectory() as tmp:
        folder = index_batch_pair.stage(Path(tmp).resolve() / "archive")
        indexing.fixture(folder)
        _private(
            folder,
            """
from scripts.openbind.profiling import test_stack_index_pair as archive
archive.smoke(Path(sys.argv[1]), tuple(map(Path, sys.argv[2:])))
""",
            stage,
            *reference,
        )
    return reference


def fixture(stage, jobs=JOBS):
    from scripts.openbind.profiling import index_adds_pair as trial

    stage = Path(stage).resolve()
    reference = history(stage)
    root = stage / "profiling/repeat-00000001"
    with tempfile.TemporaryDirectory() as tmp:
        folder = trial.stage(Path(tmp).resolve() / "trial")
        _private(
            folder,
            """
from scripts.openbind.profiling import stack_adds_pair_prepare as prep
from scripts.openbind.profiling import test_stack_adds_pair as old
assert Path(prep.__file__).resolve().parent == rerun.HERE
root = Path(sys.argv[1])
plan = old.prepare(root, receiver_pair=True)
plan.update(nodes=1, per_node=8, train_seed=42)
prep.adapt(root, plan)
""",
            root,
        )
    plan = adds.read(root / "plan.json")
    (root / "candidate/plan").mkdir()
    (root / "submission").mkdir()
    arms = []
    ledger = []
    for key, job, seconds in zip(adds.KEYS, jobs, (5, 4), strict=True):
        attempt, run = original.arm(root, reference, key, job, seconds)
        path = run / "dispatch.json"
        write(path, adds.read(path) | {rerun.INDEX_CALL: 8, BATCH: 4})
        arms.append((attempt, run))
        ledger.append(f"candidate {key} {job}\n")
    (root / "submission/ids").write_text("".join(ledger))
    return root, plan, arms


class IndexedAdds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, cls.plan, cls.arms = fixture(cls.stage)
        cls.reader = (
            cls.root / "candidate/src/scripts/openbind/profiling/stack_adds_pair.py"
        )

    def read(self, jobs=JOBS):
        return subprocess.run(
            [sys.executable, "-BS", "-", *map(str, jobs)],
            input=self.reader.read_text(),
            env={"PYTHONPATH": "candidate/src"},
            cwd=self.root,
            capture_output=True,
            text=True,
        )

    def test_staged_pair(self):
        from scripts.openbind.profiling import index_adds_pair as trial

        self.assertEqual(
            self.plan["jobs"], [["candidate", k, "off"] for k in adds.KEYS]
        )
        self.assertNotIn("receiver_loop", self.plan)
        self.assertEqual(
            self.plan["manifests"]["candidate/core"], index_batch_pair.live.CORE
        )
        self.assertEqual(rerun.sha(self.reader), trial.REPORT)
        result = self.read()
        self.assertEqual(result.returncode, 0, result.stderr)
        for marker in ("private", str(self.stage), "sha256", "a" * 64):
            self.assertNotIn(marker, result.stdout)
        data = json.loads(result.stdout)
        self.assertEqual(data["reference_job"], 9310)
        self.assertEqual(data["smoke_job"], 9513)
        self.assertEqual(data["index_smoke_job"], 9721)
        self.assertEqual(data["combined_smoke_job"], trial.SMOKE_JOB)
        self.assertNotIn("receiver_loop", data)
        self.assertEqual(data["comparison"]["matched_replay_ranks"], 8)
        self.assertEqual(data["comparison"]["compiled_calls_per_run"], 51200)
        self.assertEqual(data["comparison"]["speedup"], 1.25)
        for mode, job in zip(("original", "fused"), JOBS, strict=True):
            row = data[mode]
            self.assertEqual(row["job"], job)
            self.assertEqual(row["first_index_calls"], 8)
            self.assertEqual(row["first_batch_checks"], 4)
            self.assertNotIn("first_clip_calls", row)
            self.assertEqual(row["receiver"]["timed"]["deliveries"], 1440)
            self.assertEqual(row["coverage"]["rank_updates"], 1600)
            self.assertEqual(row["coverage"][mode], 76800)

    def test_prerequisites(self):
        from scripts.openbind.profiling import index_adds_pair as trial

        self.assertEqual(trial.evidence()["job"], 9968)
        trial.verify(self.plan)
        for change in (
            dict(combined_smoke_job=9721),
            dict(index_smoke_job=9968),
            dict(receiver_loop=True),
            dict(jobs=self.plan["jobs"][::-1]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                trial.verify(self.plan | change)
        with patch.object(trial, "PROOF", "0" * 64), self.assertRaises(ValueError):
            trial.evidence()

    def evidence(self, run, reference=False):
        # Use the actual staged per-run validator for each mutation. The full
        # paired reader additionally checks placement and matching histories.
        return subprocess.run(
            [sys.executable, "-BS", "-", str(run), str(int(reference))],
            input="""
import sys
from pathlib import Path
from scripts.openbind.profiling import stack_adds_pair as pair, suite
plan = pair.read(Path("plan.json"))
suite.receiver_evidence(plan, Path(sys.argv[1]), reference=sys.argv[2] == "1")
""",
            cwd=self.root,
            env={"PYTHONPATH": "candidate/src"},
            text=True,
            capture_output=True,
        )

    def test_both_arms_require_indexed_dispatch(self):
        for _, run in self.arms:
            path = run / "dispatch.json"
            valid = self.evidence(run)
            self.assertEqual(valid.returncode, 0, valid.stderr)
            for name, count in (
                (rerun.INDEX_CALL, 0),
                (rerun.INDEX_CALL, 8.0),
                (BATCH, None),
                (BATCH, 3),
                (BATCH, 4.0),
                (rerun.CLIP_CALL, 1),
                (rerun.CLIP_CALL, 0),
            ):
                calls = adds.read(path)
                if count is None:
                    del calls[name]
                else:
                    calls[name] = count
                with (
                    self.subTest(run=run.name, name=name, count=count),
                    replaced(path, path.read_text(), json.dumps(calls)),
                ):
                    rejected = self.evidence(run)
                    self.assertNotEqual(rejected.returncode, 0)
                    self.assertIn("ValueError", rejected.stderr)

    def test_unindexed_reference(self):
        archive = self.stage / rerun.PHASE_PROBE_REFERENCE
        path = archive / "dispatch.json"
        valid = self.evidence(archive, reference=True)
        self.assertEqual(valid.returncode, 0, valid.stderr)
        calls = adds.read(path) | {rerun.INDEX_CALL: 8, BATCH: 4}
        with replaced(path, path.read_text(), json.dumps(calls)):
            rejected = self.evidence(archive, reference=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("ValueError", rejected.stderr)

    def test_required_smokes(self):
        indexed = self.stage / "profiling" / index_batch_pair.UPSTREAM
        for root, proof, before, after in (
            (
                self.stage / adds.SMOKE,
                "adds-checks.json",
                '"eligible": 1',
                '"eligible": 0',
            ),
            (indexed, "index-checks.json", '"rng_equal": 1', '"rng_equal": 0'),
        ):
            path = Path((root / "candidate/plan/candidate-smoke").read_text())
            with (
                self.subTest(proof=proof),
                replaced(path / "rank-7" / proof, before, after),
            ):
                self.assertNotEqual(self.read().returncode, 0)

    def test_order_branch_and_replay(self):
        self.assertNotEqual(self.read(JOBS[::-1]).returncode, 0)
        control, trial = self.arms
        for path, before, after in (
            (
                control[0] / "rank-7/adds-counts.json",
                '"original": 48',
                '"original": 47',
            ),
            (trial[0] / "rank-7/adds-counts.json", '"fused": 48', '"fused": 47'),
            (trial[1] / "replay/epoch-00002/rank-00007.pt", "state-7", "state-6"),
            (trial[0] / "rank-1/receiver.json", '"ordinal": 200', '"ordinal": 199'),
        ):
            with self.subTest(path=path), replaced(path, before, after):
                self.assertNotEqual(self.read().returncode, 0)


if __name__ == "__main__":
    unittest.main()
