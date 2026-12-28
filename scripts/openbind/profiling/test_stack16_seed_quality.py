"""Run the seed-43 paired gate locally with synthetic checkpoints and scores."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack16_seed_quality as gate
from scripts.openbind.profiling import test_stack16_optimizer_quality as prior
from scripts.openbind.profiling import test_stack16_seed_pair_reader as training
from scripts.openbind.profiling.graph_depth import read
from scripts.openbind.profiling.test_graph_depth import replaced, write

ARGS = tuple(map(str, training.JOBS))
JOB = 9755


def fixture(base):
    stage = base / "private"
    stage.mkdir()
    prior.setup(stage)
    for name in ("srun", "sbatch", "stub.py"):
        path = stage / name
        path.write_text(
            path.read_text().replace(
                "stack_receive_quality", "stack16_optimizer_quality"
            )
        )
    tar = stage / "env/runtime-8399.tar"
    archive, signature = tar.read_bytes(), tar.with_suffix(".sha256").read_bytes()
    root, arms = training.paired(base)
    tar.write_bytes(archive)
    (stage / "pilot.verified").write_text(
        f"{rerun.sha(stage / 'pilot.sha256')}  pilot.sha256\n"
    )
    for entry in stage.rglob("runtime-8399.sha256"):
        entry.write_bytes(signature)
        run = entry.parent
        if (run / "summary.json").is_file() and (run / "metrics").is_dir():
            write(run / "summary.json", compare_runs.load_run(run)[0])
    for _, run in arms:
        ckpt = run / "checkpoints/epoch.ckpt"
        ckpt.parent.mkdir()
        ckpt.write_text(run.name)
        ckpt.with_name("last.ckpt").symlink_to(ckpt.name)
        path = run / "verified.json"
        write(path, read(path) | dict(sha256=rerun.sha(ckpt)))
    script = root / "candidate/src" / prior.TOOLS / "stack16_optimizer.py"
    report = json.loads(
        subprocess.check_output(
            [sys.executable, "-BS", "-", *ARGS],
            cwd=root,
            env={"PYTHONPATH": "candidate/src"},
            text=True,
            input=script.read_text(),
        )
    )
    return root, arms, report


class SeedPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, cls.arms, cls.report = fixture(base)
        stage = cls.stage = cls.root.parents[1]
        plan = read(cls.root / "plan.json")
        cls.plain = plan["stack16_smoke_reference"]
        cls.optimizer = plan["optimizer_smoke_reference"]
        cls.campaign = str(cls.root.relative_to(stage))
        cls.receipt = training.receipt(stage)
        cls.enterClassContext(
            patch.dict(
                gate.pair.audit.seed.REFERENCES, {8502: cls.receipt["audit384_sha256"]}
            )
        )
        tools = cls.tools = gate.stage(
            base / "checkout",
            cls.plain,
            cls.optimizer,
            cls.campaign,
            cls.receipt,
            cls.report,
        )
        cls.env = dict(
            PATH=str(stage) + os.pathsep + os.environ["PATH"],
            TEST_PYTHON=sys.executable,
            TEST_JOB=str(JOB),
            SBATCH_GPUS="8",
        )
        script = tools / gate.SCRIPT
        cls.digest = subprocess.check_output(
            ["bash", script, "dry", cls.root.name, "worker-2", *ARGS], text=True
        ).split()[-1]
        cls.script = script.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        cls.tar = subprocess.check_output(
            ["tar", "cf", "-", *prior.FILES], cwd=tools.parents[2]
        )
        result = cls.local("submit")
        if result.returncode:
            raise AssertionError(result.stderr)
        folder, job = result.stdout.decode().splitlines()
        cls.out = cls.root.parent / folder
        env = cls.env | dict(
            STAGE=str(stage),
            SLURM_SUBMIT_DIR=str(cls.out),
            SLURM_JOB_ID=job,
            SLURM_NTASKS="1",
            SLURM_JOB_NUM_NODES="1",
            SLURM_GPUS_ON_NODE="1",
            SLURM_CPUS_PER_TASK="8",
            RUNTIME="8399",
        )
        result = subprocess.run(
            ["bash", prior.BATCH, (cls.out / "argument").read_text().strip()],
            cwd=cls.out,
            env=env,
            capture_output=True,
        )
        if result.returncode:
            raise AssertionError([p.read_text() for p in cls.out.glob("failure-*")])
        cls.scores = read(cls.out / "result.json")

    @classmethod
    def local(cls, action, script=None, **env):
        return subprocess.run(
            [
                "bash",
                "-c",
                script or cls.script,
                "bash",
                cls.stage,
                cls.root.name,
                "worker-2",
                action,
                cls.digest,
                *ARGS,
            ],
            env=cls.env | env,
            capture_output=True,
            input=cls.tar if action == "submit" else b"",
        )

    def test_paired_panel(self):
        self.assertTrue((self.out / "verified").is_file())
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"1 {side} {i}" for i in range(5) for side in ("baseline", "candidate")],
        )
        self.assertEqual(gate.validate(self.scores, self.report, JOB), self.scores)
        self.assertEqual(
            json.loads(prior.OptimizerPanel.export(self).stdout), self.scores
        )
        for row in self.scores["pairs"][0]["per_seed"]:
            self.assertAlmostEqual(row["delta"], 0.001)
        for private in ("sha256", str(self.stage), *prior.driver.panel.quality.PANEL):
            self.assertNotIn(private, json.dumps(self.scores))
        manifest = read(self.out / "manifest.json")
        self.assertEqual(manifest["training"], self.report)
        self.assertEqual(
            manifest["training_sha256"],
            gate.pair.audit.seed._hash(self.report, canonical=True),
        )
        self.assertEqual(
            manifest["comparison"], rerun.sha(self.tools / "stack16_optimizer.py")
        )
        batch = (self.tools / gate.BATCH).read_text()
        for option in (
            "--time=00:39:00",
            "--gres=gpu:nvidia_h100_80gb_hbm3:1",
            "--no-requeue",
            "--cpus-per-task=8",
            "--mem=96G",
        ):
            self.assertIn("#SBATCH " + option, batch)
        self.assertIn("PYTHONHASHSEED=42", batch)
        self.assertIn("OF3_TRIANGLE_BACKEND=native", batch)

    def test_preflight(self):
        before = set(self.root.parent.iterdir())
        self.assertEqual(self.local("check").returncode, 0)
        for j in (
            self.report["smoke_job"],
            self.report["optimizer_smoke_job"],
            *training.JOBS,
        ):
            self.assertNotEqual(self.local("submit", FAILED=str(j)).returncode, 0)
        digest = gate.pair.audit.seed._hash(self.report, canonical=True)
        changed = self.script.replace(digest, "a" * 64)
        self.assertNotEqual(self.local("submit", changed).returncode, 0)
        for side, name in (
            ("baseline", "stack16_delivery.py"),
            ("candidate", "stack16_optimizer.py"),
            ("baseline", "suite.py"),
        ):
            with replaced(
                self.root / side / "src" / prior.TOOLS / name,
                "import ",
                "# drift\nimport ",
            ):
                self.assertNotEqual(self.local("check").returncode, 0)
        self.assertEqual(set(self.root.parent.iterdir()), before)

    def test_arguments(self):
        for name, worker, jobs in (
            ("repeat-UNSEEN99", "worker-2", ARGS),
            (self.root.name, "worker-11", ARGS),
            (self.root.name, "worker-2", ("9752", "9754")),
        ):
            result = subprocess.run(
                ["bash", self.tools / gate.SCRIPT, "dry", name, worker, *jobs],
                capture_output=True,
            )
            self.assertEqual(result.returncode, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "training.json"
            path.write_text('{"train_seed":43,"train_seed":43}')
            with self.assertRaises(ValueError):
                gate._load(path)
            path.write_text(json.dumps(self.report, sort_keys=True))
            linked = path.with_name("alias")
            linked.symlink_to(path)
            with self.assertRaises(ValueError):
                gate._load(linked)
            self.assertEqual(gate._load(path), self.report)

    def test_endpoint_and_evidence(self):
        scored = prior.driver.panel.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (self.arms[0][1] / "checkpoints/epoch.ckpt", ARGS[0], ARGS[1]),
            (self.arms[1][1] / "checkpoints/epoch.ckpt", ARGS[1], ARGS[0]),
            (self.stage / self.plain / "dispatch.json", rerun.CHUNK_CALL, "changed"),
            (self.stage / self.optimizer / "dispatch.json", rerun.CLIP_CALL, "changed"),
            (
                self.stage / "audit-9673/rank-00015.jsonl",
                '"height": 16200',
                '"height": 16199',
            ),
            (
                self.arms[1][1] / "replay/epoch-00002/rank-00015.pt",
                "replay 15",
                "changed",
            ),
            (scored / "scores.json", '"seed": 4', '"seed": 3'),
            (scored / "checked.json", str(JOB), str(JOB + 1)),
        ):
            with self.subTest(file=path), replaced(path, old, new):
                result = prior.OptimizerPanel.export(self)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")

    def test_malformed_prior(self):
        for patch_ in (
            dict(train_seed=42),
            dict(reference_job=9368),
            dict(smoke_job=9367),
            dict(same_pair_placement=1),
            dict(compiled=self.report["compiled"] | dict(first_clip_calls=False)),
            dict(batched=self.report["batched"] | dict(job=9753)),
            dict(compiled=self.report["compiled"] | dict(timed_valid_tokens=9)),
            dict(batched=self.report["batched"] | dict(mean_loss=float("nan"))),
        ):
            with self.assertRaises(ValueError):
                gate._prior(
                    self.plain,
                    self.optimizer,
                    self.campaign,
                    self.receipt,
                    self.report | patch_,
                )
        for path in (
            "../" + self.campaign,
            str(self.root),
            str(Path(self.plain).parents[2]),
        ):
            with self.assertRaises(ValueError):
                gate._prior(self.plain, self.optimizer, path, self.receipt, self.report)
        with self.assertRaises(ValueError):
            gate._prior(
                self.plain,
                self.optimizer,
                self.campaign,
                self.receipt | dict(receipt_sha256="0" * 64),
                self.report,
            )

    def test_malformed_export(self):
        for key, value in (
            ("quality_job", True),
            ("train_seed", 42),
            ("targets", 3),
            ("seeds", [False, 1, 2, 3, 4]),
            ("private", 0),
        ):
            with self.assertRaises(ValueError):
                gate.validate(self.scores | {key: value}, self.report, JOB)
        for field, bad in (("compiled_job", 9754), ("per_seed", []), ("round", True)):
            result = deepcopy(self.scores)
            result["pairs"][0][field] = bad
            with self.assertRaises(ValueError):
                gate.validate(result, self.report, JOB)
        for key, value in (("compiled", float("nan")), ("seed", 2), ("delta", -0.001)):
            result = deepcopy(self.scores)
            result["pairs"][0]["per_seed"][4][key] = value
            with self.assertRaises(ValueError):
                gate.validate(result, self.report, JOB)
