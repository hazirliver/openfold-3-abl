"""Synthetic timing attempts and the pinned public 9530 parity receipts."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_head_pair as pair
from scripts.openbind.profiling.hopper_flops import SCHEDULES
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import example as deliveries
from scripts.openbind.profiling.test_receiver_pair_reader import make_arm
from scripts.openbind.profiling.test_residual_pair import stamp
from scripts.openbind.profiling.test_stack_head_pair_rank import example
from scripts.openbind.profiling.test_stack_placement_reader import campaign

JOBS = (9600, 9601)


def prepare(root, **options):
    root.mkdir(parents=True)
    return rerun.prepare(
        root,
        "suite",
        rerun.BASE,
        1,
        candidate="turbo",
        crop=768,
        candidate_name="stack-compile",
        experiment="stack-compile",
        turbo_runtime=8399,
        shared_prefetch=8,
        **options,
    )


def smoke(stage):
    root = stage / pair.SMOKE
    prepare(root, head_check=True, head_joint=True)
    (root / "submission").mkdir()
    (root / "submission/ids").write_text("candidate candidate-smoke 9530\n")
    base = root / "candidate"
    run = base / "runs/compare-turbo-768-9530"
    run.mkdir()
    folder = base / "turbo-768-markers.job9530"
    folder.mkdir()
    (base / "plan").mkdir()
    (base / "plan/candidate-smoke").write_text(str(folder))
    (folder / "id").write_text("9530")
    (folder / "run").write_text(str(run))
    (folder / "partial-verified").touch()
    (folder / "config").write_text("turbo 768 markers 202 204 205 0")
    write(folder / "prefix.json", dict(first=201, last=205, ranks=8, matched=40))
    archive = pair.read(
        rerun.ROOT
        / "docs/research/profiling/hopper-20261225/head-projection-768-joint.json"
    )
    for rank in range(8):
        out = folder / f"rank-{rank}"
        out.mkdir()
        write(
            out / "head-checks.json",
            [
                dict(step=p["step"], rank=rank, proof=p)
                for p in archive["proofs"][rank * 5 : rank * 5 + 5]
            ],
        )
    return folder


def arm(root, ref, key, job, seconds):
    folder, run, _ = make_arm(root, ref, key, job, seconds)
    (folder / "job").write_text(
        f"exec python scripts/openbind/profiling/{pair.ENTRY}\n"
    )
    (folder / "tools").mkdir()
    shutil.copyfile(rerun.HERE / pair.ENTRY, folder / "tools" / pair.ENTRY)
    replay = run / "replay/epoch-00002"
    replay.mkdir(parents=True)
    for rank in range(8):
        out = folder / f"rank-{rank}"
        write(
            out / "receiver.json",
            dict(
                rank=rank,
                resources=pair.read(out / "resource-check.json"),
                deliveries=deliveries(200),
            ),
        )
        write(
            out / "head-counts.json",
            example(
                rank, key.removeprefix("candidate-head-"), list(map(int, SCHEDULES[42]))
            ),
        )
        (replay / f"rank-{rank:05d}.pt").write_text(f"state-{rank}")
    return folder, run


class PairTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.openbind.profiling.stack_adds_pair_prepare import adapt_head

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
        ref = campaign((stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5)
        stamp(ref[1])
        cls.smoke = smoke(stage)
        root = cls.root = stage / "profiling/private"
        plan = prepare(root, receiver_pair=True)
        plan.update(nodes=1, per_node=8, train_seed=42)
        adapt_head(root, plan)
        cls.plan = pair.read(root / "plan.json")
        (root / "candidate/plan").mkdir()
        (root / "submission").mkdir()
        (root / "submission/ids").write_text(
            "".join(
                f"candidate {key} {job}\n"
                for key, job in zip(pair.KEYS, JOBS, strict=True)
            )
        )
        cls.arms = [
            arm(root, ref, key, job, seconds)
            for key, job, seconds in zip(pair.KEYS, JOBS, (5, 4), strict=True)
        ]

    def stdin(self):
        return subprocess.run(
            [sys.executable, "-BS", "-", *map(str, JOBS)],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            input=Path(pair.__file__).read_text(),
            text=True,
            capture_output=True,
        )

    def staged(self):
        # Use the same paired delivery reader as the staged rank and endpoint jobs.
        return subprocess.run(
            [
                sys.executable,
                "-BS",
                "-c",
                "from scripts.openbind.profiling import stack_head_pair as p; "
                "import sys; args = map(int, sys.argv[1:]); "
                "print(p.json.dumps(p.extract(p.Path.cwd(), *args)))",
                *map(str, JOBS),
            ],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            text=True,
            capture_output=True,
        )

    def test_staged_reader(self):
        result = self.stdin()
        self.assertEqual(result.returncode, 0, result.stderr)
        for marker in ("private", "sha256", str(self.root), "example", "a" * 64):
            self.assertNotIn(marker, result.stdout)
        row = json.loads(result.stdout)
        self.assertEqual(row, json.loads(self.staged().stdout))
        self.assertEqual(row["reference_job"], 9310)
        self.assertEqual(row["smoke_job"], 9530)
        self.assertEqual(row["comparison"]["matched_replay_ranks"], 8)
        self.assertEqual(row["comparison"]["compiled_calls_per_run"], 51200)
        self.assertEqual(row["comparison"]["speedup"], 1.25)
        for mode in ("original", "direct"):
            self.assertEqual(row[mode]["receiver"]["timed"]["deliveries"], 1440)
            coverage = row[mode]["coverage"]
            self.assertEqual(coverage["rank_updates"], 1600)
            self.assertEqual(coverage["recycles"], 8 * 287)
            self.assertEqual(coverage["dense_upstream"], 1600 * 312)
            self.assertEqual(coverage[mode], 8 * 104 * (287 + 400))
            self.assertEqual(coverage["confidence_fp32"], 25600)

    def test_plan_and_stage(self):
        self.assertEqual(
            pair.KEYS, ("candidate-head-original", "candidate-head-direct")
        )
        for key in pair.fields():
            with self.assertRaises(ValueError):
                pair.validate_plan({k: v for k, v in self.plan.items() if k != key})
        for change in (
            dict(receiver_loop=True),
            dict(head_smoke_job=9530.0),
            dict(head_joint_sha256="a" * 64),
            dict(jobs=self.plan["jobs"][::-1]),
            dict(receiver_sha256="f" * 64),
            dict(shared_prefetch=12),
        ):
            with self.assertRaises(ValueError):
                pair.validate_plan(self.plan | change)
        for path in (
            "candidate.patch",
            "candidate/src/scripts/openbind/profiling/verify_head_joint.py",
        ):
            file = self.root / path
            with (
                replaced(file, file.read_text(), "changed"),
                self.assertRaises(ValueError),
            ):
                pair.stage(self.root, self.plan)
        with self.assertRaises(ValueError):
            pair.extract(self.root, *JOBS[::-1])

    def test_smoke_required_and_pinned(self):
        for path, before, after in (
            ("id", "9530", "9510"),
            ("prefix.json", '"matched": 40', '"matched": 39'),
            ("rank-0/head-checks.json", '"direct": 312', '"direct": 311'),
        ):
            with (
                replaced(self.smoke / path, before, after),
                self.assertRaises(ValueError),
            ):
                pair.preflight(self.root, self.stage)
        file = self.smoke / "rank-7/head-checks.json"
        # A structurally valid altered proof must still fail the archive digest.
        peak = pair.read(file)[0]["proof"]["peak_allocated_bytes"]
        with replaced(file, str(peak), str(peak - 1)), self.assertRaises(ValueError):
            pair.preflight(self.root, self.stage)

    def test_reject_receiver_and_branch_substitution(self):
        for (folder, _), mode in zip(self.arms, ("original", "direct"), strict=True):
            with self.assertRaises(ValueError):
                pair.coverage(folder, "direct" if mode == "original" else "original")
            path = folder / "rank-7/head-counts.json"
            with (
                replaced(path, '"recompute": 104', '"recompute": 103'),
                self.assertRaises(ValueError),
            ):
                pair.coverage(folder, mode)
            path = folder / "rank-1/receiver.json"
            with replaced(path, '"ordinal": 200', '"ordinal": 199'):
                self.assertNotEqual(self.stdin().returncode, 0)

    def test_reject_permuted_recycles(self):
        folder = self.arms[1][0]
        path = folder / "rank-0/head-counts.json"
        before = path.read_bytes()
        rows = pair.read(path)
        rows[0]["proof"], rows[1]["proof"] = rows[1]["proof"], rows[0]["proof"]
        try:
            write(path, rows)
            pair.coverage(folder, "direct")
            self.assertIn("Projection counts do not match", self.staged().stderr)
        finally:
            path.write_bytes(before)

    def test_unmatched_replay(self):
        path = self.arms[1][1] / "replay/epoch-00002/rank-00003.pt"
        with replaced(path, "state-3", "state-4"):
            result = self.staged()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(
                "ValueError: Mismatched rank placement or endpoint replay",
                result.stderr,
            )
            result = self.stdin()
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertNotIn(str(self.root), result.stderr)
