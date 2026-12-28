"""Synthetic timing attempts and the pinned public 9513 parity receipts."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_adds_pair as pair
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import example as deliveries
from scripts.openbind.profiling.test_receiver_pair_reader import make_arm
from scripts.openbind.profiling.test_stack_adds_pair_rank import example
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
    prepare(root, adds_check=True, adds_control=True)
    (root / "submission").mkdir()
    (root / "submission/ids").write_text("candidate candidate-smoke 9513\n")
    base = root / "candidate"
    run = base / "runs/compare-turbo-768-9513"
    run.mkdir()
    folder = base / "turbo-768-markers.job9513"
    folder.mkdir()
    (base / "plan").mkdir()
    (base / "plan/candidate-smoke").write_text(str(folder))
    (folder / "id").write_text("9513")
    (folder / "run").write_text(str(run))
    (folder / "partial-verified").touch()
    (folder / "config").write_text("turbo 768 markers 202 204 205 0")
    write(folder / "prefix.json", dict(first=201, last=205, ranks=8, matched=40))
    archive = pair.read(
        rerun.ROOT
        / "docs/research/profiling/hopper-20261225/bias-adds-768-control.json"
    )
    for rank in range(8):
        out = folder / f"rank-{rank}"
        out.mkdir()
        write(
            out / "adds-checks.json",
            [
                dict(step=p["step"], rank=rank, proof=p)
                for p in archive["proofs"][rank * 5 : rank * 5 + 5]
            ],
        )
    return folder


def arm(root, ref, key, job, seconds, *, loop=False):
    folder, run, _ = make_arm(root, ref, key, job, seconds, loop=loop)
    (folder / "job").write_text(
        f"exec python scripts/openbind/profiling/{pair.ENTRY}\n"
    )
    (folder / "tools").mkdir()
    shutil.copyfile(
        root / "candidate/src/scripts/openbind/profiling" / pair.ENTRY,
        folder / "tools" / pair.ENTRY,
    )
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
            out / "adds-counts.json", example(rank, key.removeprefix("candidate-adds-"))
        )
        (replay / f"rank-{rank:05d}.pt").write_text(f"state-{rank}")
    return folder, run


class PairTest(unittest.TestCase):
    loop = False

    @classmethod
    def setUpClass(cls):
        from scripts.openbind.profiling.stack_adds_pair_prepare import adapt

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
        cls.smoke = smoke(stage)
        root = cls.root = stage / "profiling/private"
        plan = prepare(root, receiver_pair=True, receiver_loop=cls.loop)
        plan.update(nodes=1, per_node=8, train_seed=42)
        adapt(root, plan)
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
            arm(root, ref, key, job, seconds, loop=cls.loop)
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
                "from scripts.openbind.profiling import stack_adds_pair as p; "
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
        self.assertEqual(row["smoke_job"], 9513)
        self.assertEqual("receiver_loop" in row, self.loop)
        if self.loop:
            self.assertIs(row["receiver_loop"], True)
        self.assertEqual(row["comparison"]["matched_replay_ranks"], 8)
        self.assertEqual(row["comparison"]["compiled_calls_per_run"], 51200)
        self.assertEqual(row["comparison"]["speedup"], 1.25)
        for mode in ("original", "fused"):
            if self.loop:
                self.assertEqual(row[mode]["first_clip_calls"], 1)
            else:
                self.assertNotIn("first_clip_calls", row[mode])
            self.assertEqual(row[mode]["receiver"]["timed"]["deliveries"], 1440)
            expected = dict(
                ranks=8,
                updates=200,
                rank_updates=1600,
                forward=38400,
                recompute=38400,
                original=0,
                strided=0,
                contiguous=0,
                fused=0,
            )
            expected[mode] = 76800
            self.assertEqual(row[mode]["coverage"], expected)

    def test_plan_and_stage(self):
        self.assertEqual(pair.KEYS, ("candidate-adds-original", "candidate-adds-fused"))
        for key in pair.fields(loop=self.loop):
            with self.assertRaises(ValueError):
                pair.validate_plan({k: v for k, v in self.plan.items() if k != key})
        for change in (
            dict(receiver_loop=not self.loop),
            dict(receiver_loop=1),
            dict(adds_rank_sha256=pair.RANK if self.loop else pair.LOOP_RANK),
            dict(adds_smoke_job=9513.0),
            dict(adds_fast_sha256="a" * 64),
            dict(jobs=self.plan["jobs"][::-1]),
            dict(receiver_sha256="f" * 64),
            dict(shared_prefetch=12),
        ):
            with self.assertRaises(ValueError):
                pair.validate_plan(self.plan | change)
        for path in (
            "candidate.patch",
            "candidate/src/scripts/openbind/profiling/" + pair.ENTRY,
            "candidate/src/scripts/openbind/profiling/adds_fast.py",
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
            ("id", "9513", "9510"),
            ("prefix.json", '"matched": 40', '"matched": 39'),
            ("rank-0/adds-checks.json", '"eligible": 1', '"eligible": 0'),
        ):
            with (
                replaced(self.smoke / path, before, after),
                self.assertRaises(ValueError),
            ):
                pair.preflight(self.root, self.stage)
        file = self.smoke / "rank-7/adds-checks.json"
        # A structurally valid altered proof must still fail the archive digest.
        peak = pair.read(file)[0]["proof"]["peak_allocated_bytes"]
        with replaced(file, str(peak), str(peak - 1)), self.assertRaises(ValueError):
            pair.preflight(self.root, self.stage)

    def test_reject_receiver_and_branch_substitution(self):
        for (folder, _), mode in zip(self.arms, ("original", "fused"), strict=True):
            with self.assertRaises(ValueError):
                pair.coverage(folder, "fused" if mode == "original" else "original")
            path = folder / "rank-7/adds-counts.json"
            with (
                replaced(path, '"recompute": 24', '"recompute": 23'),
                self.assertRaises(ValueError),
            ):
                pair.coverage(folder, mode)
            path = folder / "rank-1/receiver.json"
            with replaced(path, '"ordinal": 200', '"ordinal": 199'):
                self.assertNotEqual(self.stdin().returncode, 0)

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


class BatchedPairTest(PairTest):
    loop = True

    def test_generated_rank_roles(self):
        for key, job, (folder, run) in zip(pair.KEYS, JOBS, self.arms, strict=True):
            env = dict(
                PYTHONPATH="candidate/src",
                PAIR_ROOT=str(self.root),
                ATTEMPT=str(folder),
                C=str(folder.parent),
                OF3_OBSERVE=str(self.root / "observations" / key),
                RUN_KEY=key,
                MODE="off",
                STOP="400",
                ARM="turbo",
                OF3_TRIANGLE_BACKEND="turbo",
                OF3_NODES="1",
                OF3_PER_NODE="8",
                OF3_TRAIN_SEED="42",
                OF3_AUDIT_RANKS="8",
                SLURM_NTASKS="8",
                SLURM_JOB_NUM_NODES="1",
                SLURM_PROCID="5",
                SLURM_LOCALID="5",
                SLURM_JOB_ID=str(job),
                RUNTIME="8399",
                PARENT="parent-cueq-384-8051",
                TORCHINDUCTOR_COMPILE_THREADS="2",
            )
            result = subprocess.run(
                [sys.executable, "-BS", "-", str(run / "runner.yaml")],
                input=(
                    "from scripts.openbind.profiling import stack_adds_pair_rank as w\n"
                    "folder, rank, mode = w.role(w.Path(w.sys.argv[1]))\n"
                    "print(rank, mode)\n"
                ),
                cwd=self.root,
                env=env,
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                result.stdout.strip(), "5 " + key.removeprefix("candidate-adds-")
            )

    def test_batched_dispatch_required_on_both_arms(self):
        from scripts.openbind.profiling import suite

        self.assertEqual(
            self.plan["expected_calls"],
            [rerun.PREP_CALL, rerun.CHUNK_CALL, rerun.CLIP_CALL],
        )
        for _, run in self.arms:
            path = run / "dispatch.json"
            before = path.read_text()
            dispatch = pair.read(path)
            for value in (0, True, 2, None):
                changed = dispatch | {rerun.CLIP_CALL: value}
                if value is None:
                    del changed[rerun.CLIP_CALL]
                with (
                    self.subTest(value=value),
                    replaced(path, before, json.dumps(changed)),
                    self.assertRaises(ValueError),
                ):
                    suite.receiver_evidence(self.plan, run)
        for change in (
            {"expected_calls": self.plan["expected_calls"][:2]},
            {"patch_sha256": rerun.STACK_PLACEMENT_PATCH},
            {
                "manifests": self.plan["manifests"]
                | {"candidate/core": rerun.PHASE_CORE}
            },
            {"changes": {}},
        ):
            with self.assertRaises(ValueError):
                pair.validate_plan(self.plan | change)
        with self.assertRaises(ValueError):
            pair.validate_plan(
                {k: v for k, v in self.plan.items() if k != "receiver_loop"}
            )
