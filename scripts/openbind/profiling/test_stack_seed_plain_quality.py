"""Rehearse both ordered addition checkpoints with local scheduler and score stubs."""

import json
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun, zip_quality
from scripts.openbind.profiling import stack_seed_plain_quality as panel
from scripts.openbind.profiling import test_stack_seed_quality as fixture
from scripts.openbind.profiling import test_stack_seed_softmax_quality as rehearsal
from scripts.openbind.profiling.test_graph_depth import replaced, write

JOBS = (9970, 9971)
JOB = "9972"
ROOT = rerun.ROOT / "docs/research/profiling/hopper-20261225"


def timing():
    row = json.loads((ROOT / "stack-seed43-adds-768-pair.json").read_bytes())
    del row["receiver_loop"]
    row["reference_job"] = JOBS[0]
    for role, job in zip(panel.quality.ROLES, JOBS, strict=True):
        row[role].update(job=job, first_clip_calls=0)
    return row


def setup(cls):
    # The synthetic campaign uses a timing reader stub. Recompute the plan and
    # six-file snapshot accordingly; the real timing sources are checked below.
    stage = cls.stage = Path(
        cls.enterClassContext(tempfile.TemporaryDirectory())
    ).resolve()
    with patch.object(rehearsal.slots.panel, "NEW", panel.SCRIPT.stem):
        rehearsal.slots.scheduler(stage)
    prepare = fixture.prepare
    with patch.multiple(
        fixture,
        prepare=lambda path, **kwargs: prepare(path, receiver_pair=True),
        PARENT=panel.training.PARENT,
        JOBS=JOBS,
        READER=fixture.READER.replace(str(fixture.JOBS), str(JOBS)),
        example=timing,
    ):
        root = cls.root = fixture.campaign(stage)
    plan = json.loads((root / "plan.json").read_bytes())
    write(root / "plan.json", plan | dict(seed_receipt_sha256=panel.training.DIGEST))
    for key in panel.quality.KEYS:
        attempt = compare_runs.attempt(root, "candidate", key)
        for rank in range(8):
            proof = attempt / f"rank-{rank}/adds-counts.json"
            proof.parent.mkdir()
            write(proof, dict(rank=rank))
    cls.report = timing()
    cls.snapshot = panel.quality.snapshot(root)
    package = cls.package = stage / "package"
    package.mkdir()
    with (
        patch.object(panel.training, "SNAPSHOT", cls.snapshot),
        patch.object(panel.training, "PLAN", rerun.sha(root / "plan.json")),
    ):
        cls.digest = panel.build(package, root.name, cls.report).split()[-1]
    cls.script = (
        (package / panel.SCRIPT)
        .read_text()
        .split("<<'REMOTE'\n")[1]
        .split("\nREMOTE\n")[0]
    )
    cls.archive = subprocess.check_output(
        ["tar", "cf", "-", panel.TOOLS, "timing.json"], cwd=package
    )


class Quality(rehearsal.Quality):
    @classmethod
    def setUpClass(cls):
        with patch.multiple(rehearsal, setup=setup, panel=panel, JOB=JOB):
            super().setUpClass()

    @classmethod
    def local(cls, action, job=JOB, **env):
        return super().local(action, job, **env)

    def test_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            plan = panel.training.build(root)
            self.assertNotIn("receiver_loop", plan)
            self.assertEqual(panel.quality.snapshot(root), panel.training.SNAPSHOT)
            self.assertEqual(rerun.sha(root / "plan.json"), panel.training.PLAN)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()
            dry = panel.build(path, self.root.name, self.report)
            self.assertRegex(
                dry, r"^9970/9971, 1 H100, 10 evaluations, runner [a-f0-9]{64}$"
            )
            shell = path / panel.SCRIPT
            source = shell.read_text()
            for digest in (
                panel.training.PLAN,
                panel.training.SNAPSHOT,
                rerun.PHASE_CORE,
                rerun.STACK_PLACEMENT_PATCH,
            ):
                self.assertIn(digest, source)
            self.assertNotIn(rerun.STACK_LOOP_CORE, source)
            self.assertNotIn("9310 9608", source)
            batch = shell.with_suffix(".sbatch").read_text()
            self.assertIn("#SBATCH --time=00:39:00", batch)
            self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", batch)
            with replaced(
                path / "timing.json", '"smoke_job": 9513', '"smoke_job": 9608'
            ):
                result = subprocess.run(
                    ["bash", shell, "dry", self.root.name, "worker-2"],
                    capture_output=True,
                )
                self.assertNotEqual(result.returncode, 0)

    def test_read(self):
        self.assertEqual(self.local("check").returncode, 0)
        result = self.local("read")
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(result.stdout)
        self.assertEqual(row, json.loads((self.out / "result.json").read_bytes()))
        expected = json.loads(
            (ROOT / "stack-seed43-adds-768-quality.json").read_bytes()
        )
        del expected["receiver_loop"]
        expected.update(reference_job=JOBS[0], quality_job=int(JOB))
        (pair,) = row.pop("pairs")
        expected.pop("pairs")
        self.assertEqual(row, expected)
        self.assertEqual((pair["original_job"], pair["fused_job"]), JOBS)
        for metrics in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertEqual(metrics["delta"], metrics["fused"] - metrics["original"])
            self.assertAlmostEqual(metrics["delta"], 0.001)
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"1 {side} {seed}" for seed in range(5) for side in zip_quality.ARMS],
        )
        for private in (str(self.stage), "sha256", *zip_quality.quality.PANEL):
            self.assertNotIn(private, result.stdout.decode())

    def test_refuse(self):
        row = self.report
        for target, edits in (
            (row, dict(train_seed=42)),
            (row, dict(smoke_job=9608)),
            (row, dict(receiver_loop=False)),
            (row, dict(parent_job=9636)),
            (row["original"], dict(first_clip_calls=1)),
            (row["fused"], dict(first_clip_calls=False)),
            (row["fused"]["coverage"], dict(fused=76799)),
            (row["comparison"], dict(matched_replay_ranks=7)),
        ):
            with (
                self.subTest(edits=edits),
                patch.dict(target, edits),
                self.assertRaises(ValueError),
            ):
                panel.qualification(row)
        before = set(self.root.parent.iterdir())
        for env in (dict(FAILED="9513"), dict(FAILED="9971"), dict(PENDING="worker-2")):
            self.assertNotEqual(self.local("submit", **env).returncode, 0)
        self.assertEqual(before, set(self.root.parent.iterdir()))
        self.assertNotEqual(self.local("read", GPUS="2").returncode, 0)
        self.assertNotEqual(self.local("read", job="9971").returncode, 0)

    def test_tamper(self):
        attempt = compare_runs.attempt(self.root, "candidate", panel.quality.KEYS[1])
        run = compare_runs.run_path(attempt)
        score = zip_quality.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (self.root / "plan.json", '"train_seed": 43', '"train_seed": 42'),
            (self.root / "submission/ids", "9970", "9971"),
            (attempt / "rank-7/adds-counts.json", '"rank": 7', '"rank": 6'),
            (run / "checkpoints/epoch.ckpt", "9971", "9970"),
            (
                self.out / "timing.json",
                '"first_clip_calls": 0',
                '"first_clip_calls": 1',
            ),
            (self.out / "result.json", JOB, "9980"),
            (score / "scores.json", '"seed": 4', '"seed": 3'),
        ):
            with self.subTest(path=path), replaced(path, old, new):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
