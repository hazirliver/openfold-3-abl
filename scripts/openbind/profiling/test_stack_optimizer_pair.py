"""Synthetic two-tree optimizer comparison with the original 9310 fixture."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun, stack_index_pair
from scripts.openbind.profiling import stack_optimizer_pair as pair
from scripts.openbind.profiling.stack_optimizer_pair_prepare import adapt
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_index_pair import arm
from scripts.openbind.profiling.test_stack_placement_reader import campaign

JOBS = (9500, 9501)


def fixture(root, reference, i):
    # The indexing fixture already has two trees, delivery on both and
    # per-rank endpoint replay. Replace only its role names and dispatch.
    old = stack_index_pair.KEYS[i]
    key = pair.KEYS[i]
    folder, run, sensors = arm(root, reference, old, JOBS[i], 5 - i)
    plan = root / pair.side(key) / "plan"
    (plan / old).rename(plan / key)
    sensors.rename(sensors.with_name(key))
    if i:
        path = run / "dispatch.json"
        calls = pair.read(path)
        del calls[rerun.INDEX_CALL]
        write(path, calls | {rerun.CLIP_CALL: 1})
    (folder / "tools").mkdir()
    shutil.copyfile(
        root / pair.side(key) / "src/scripts/openbind/profiling" / pair.ENTRY,
        folder / "tools" / pair.ENTRY,
    )
    (folder / "job").write_text(
        f"exec python scripts/openbind/profiling/{pair.ENTRY}\n"
    )
    return folder, run


class OptimizerPairTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("private")
        parent = stage / "runs/parent-cueq-384-8051"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        cls.ref = campaign((stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5)
        root = cls.root = stage / "profiling/private"
        root.mkdir()
        plan = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            crop=768,
            candidate="turbo",
            candidate_name="stack-compile",
            experiment="stack-compile",
            shared_prefetch=8,
            turbo_runtime=8399,
            receiver_pair=True,
            receiver_loop=True,
        )
        plan.update(nodes=1, per_node=8, train_seed=42)
        adapt(root, plan)
        cls.plan = pair.read(root / "plan.json")
        for name in pair.SIDES:
            (root / name / "plan").mkdir()
        (root / "submission").mkdir()
        (root / "submission/ids").write_text(
            "baseline candidate-compiled 9500\ncandidate candidate-batched 9501\n"
        )
        cls.arms = [fixture(root, cls.ref, i) for i in range(2)]

    def command(self, *args, source="candidate", stdin=None):
        return subprocess.run(
            [sys.executable, "-BS", *map(str, args)],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH=f"{source}/src"),
            input=stdin,
            capture_output=True,
            text=True,
        )

    def test_stream(self):
        result = self.command("-", *JOBS, stdin=Path(pair.__file__).read_text())
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["reference_job"], 9310)
        for i, role in enumerate(("compiled", "batched")):
            row = report[role]
            self.assertEqual(row["job"], JOBS[i])
            self.assertEqual(row["first_clip_calls"], i)
            self.assertEqual(row["receiver"]["warmup"]["deliveries"], 160)
            self.assertEqual(row["receiver"]["timed"]["deliveries"], 1440)
            self.assertEqual(row["power"]["updates"], 1440)
        comparison = report["comparison"]
        self.assertEqual(comparison["matched_samples"], 1600)
        self.assertEqual(comparison["compiled_calls_per_run"], 51200)
        self.assertEqual(comparison["matched_rank_heights"], 1600)
        self.assertEqual(comparison["matched_replay_ranks"], 8)
        self.assertEqual(comparison["lr_updates"], 200)
        self.assertEqual(comparison["speedup"], 1.25)
        self.assertEqual(comparison["seconds_saved_per_update"], 1)
        self.assertEqual(comparison["max_abs_mean_loss_delta"], 0.125)
        self.assertEqual(comparison["max_abs_rank_preclip_delta"], 19)
        for text in ("private", "rank-", "device_assignment", "sha256", str(self.root)):
            self.assertNotIn(text, result.stdout)

    def test_worker(self):
        for key, (folder, run) in zip(pair.KEYS, self.arms, strict=True):
            marker = folder / "verified"
            marker.unlink()
            try:
                result = self.command(
                    "-m", pair.__name__, run, folder, key, source=pair.side(key)
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, "")
                with self.assertRaises(ValueError):
                    pair.extract(self.root, *JOBS)
            finally:
                marker.touch()
        with self.assertRaises(ValueError):
            pair.postcheck(*reversed(self.arms[0]), pair.KEYS[1])

    def test_order_and_sources(self):
        self.assertEqual(self.plan["changes"], rerun.STACK_LOOP_CHANGES)
        self.assertNotIn("receiver_loop", self.plan)
        for change in (
            dict(receiver_loop=False),
            dict(receiver_loop=True),
            dict(expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL, rerun.CLIP_CALL]),
            dict(jobs=list(reversed(self.plan["jobs"]))),
            dict(phase_probe_reference=stack_index_pair.SMOKE),
            dict(changes={}),
            dict(receiver_sha256="a" * 64),
            dict(stack_optimizer_rank_sha256="b" * 64),
            dict(patch_sha256=rerun.STACK_LOOP_PATCH),
            dict(
                manifests=self.plan["manifests"]
                | {"baseline/core": rerun.STACK_CONTROL_CORE}
            ),
            dict(
                manifests=self.plan["manifests"] | {"candidate/core": rerun.PHASE_CORE}
            ),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                pair.validate_plan(self.plan | change)
        with self.assertRaises(ValueError):
            pair.extract(self.root, *reversed(JOBS))
        for path, text in (
            (self.root / "candidate.patch", "diff --git"),
            (self.root / "baseline/src" / pair.LOSS, "def "),
            (
                self.root / "candidate/src" / next(iter(rerun.STACK_LOOP_CHANGES)),
                "def ",
            ),
        ):
            with replaced(path, text, "changed"), self.assertRaises(ValueError):
                pair.stage(self.root, self.plan)

    def test_dispatch(self):
        for i, values in enumerate(((0, 1), (None, 0, 2, 1.0, True))):
            run = self.arms[i][1]
            path = run / "dispatch.json"
            original = pair.read(path)
            calls = {k: v for k, v in original.items() if k != rerun.CLIP_CALL}
            try:
                for value in values:
                    write(
                        path,
                        calls if value is None else calls | {rerun.CLIP_CALL: value},
                    )
                    with self.subTest(i=i, value=value), self.assertRaises(ValueError):
                        pair.extract(self.root, *JOBS)
            finally:
                write(path, original)

    def test_unmatched_evidence(self):
        (first, a), (second, b) = self.arms
        for bad in (
            (self.root / "submission/ids", "candidate-compiled", "candidate-sync"),
            (first / "rank-4/receiver.json", '"rank": 4', '"rank": 5'),
            (second / "rank-0/resource-check.json", '"fds": 100', '"fds": 110'),
            (first / "job", pair.ENTRY, "pilot_rank.py"),
            (second / "node", "private", "other"),
            (a / "verified.json", '"adam_slots": 4147', '"adam_slots": 4146'),
            (b / "chunk-00007.json", '"height": 4007', '"height": 4006'),
            (b / "replay/epoch-00002/rank-00007.pt", "state-7", "state-0"),
            (self.ref[1] / "chunk-00000.json", '"height": 2010', '"height": 2000'),
        ):
            with (
                self.subTest(path=bad[0]),
                replaced(*bad),
                self.assertRaises(ValueError),
            ):
                pair.extract(self.root, *JOBS)

    def test_redaction(self):
        result = self.command("-", 9501, 9500, stdin=Path(pair.__file__).read_text())
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
        self.assertNotIn("private", result.stderr)
        self.assertNotIn(str(self.root), result.stderr)


if __name__ == "__main__":
    unittest.main()
