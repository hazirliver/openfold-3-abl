"""Exercise the optimizer panel on synthetic receipts with a local scheduler stub."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack_optimizer_quality as driver
from scripts.openbind.profiling import test_stack_optimizer_pair as training
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_receive_quality import (
    TOOLS,
    reference,
    setup,
)

HERE = Path(__file__).parent
SCRIPT = HERE / "stack_optimizer_quality.sh"
BATCH = TOOLS / "stack_optimizer_quality.sbatch"
FILES = [
    TOOLS / f"{n}.py"
    for n in (
        "stack_optimizer_quality",
        "stack_receive_quality",
        "zip_quality",
        "zip_results",
        "zip_compare",
        "zip_replay",
    )
] + [BATCH]


def campaign(stage):
    ref = reference((stage / driver.REFERENCE).parents[2], 9310, 5)
    (ref[1] / "runtime-8399.sha256").write_bytes(
        (stage / "env/runtime-8399.sha256").read_bytes()
    )
    write(ref[1] / "summary.json", compare_runs.load_run(ref[1])[0])
    root = stage / "profiling" / driver.CAMPAIGN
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
    training.adapt(root, plan)
    subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
    )
    (root / "submission/ids").write_text(
        "baseline candidate-compiled 9490\ncandidate candidate-batched 9491\n"
    )
    with patch.object(training, "JOBS", driver.JOBS):
        for i, key in enumerate(driver.pair.KEYS):
            dry = compare_runs.attempt(root, driver.pair.side(key), key)
            folder, run = training.fixture(root, ref, i)
            shutil.copyfile(dry / "job", folder / "job")
            shutil.copytree(dry / "tools", folder / "tools", dirs_exist_ok=True)
            ckpt = run / "checkpoints/epoch.ckpt"
            ckpt.parent.mkdir()
            ckpt.write_text(run.name)
            ckpt.with_name("last.ckpt").symlink_to(ckpt.name)
            path = run / "verified.json"
            write(path, driver.panel.graph.read(path) | dict(sha256=rerun.sha(ckpt)))
    return root


class OptimizerPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        setup(stage)
        for name in ("srun", "sbatch", "stub.py"):
            path = stage / name
            path.write_text(
                path.read_text().replace(
                    "stack_receive_quality", "stack_optimizer_quality"
                )
            )
        cls.root = campaign(stage)
        cls.env = dict(
            PATH=str(stage) + os.pathsep + os.environ["PATH"],
            TEST_PYTHON=sys.executable,
            SBATCH_GPUS="8",
        )
        cls.digest = subprocess.check_output(
            ["bash", SCRIPT, "dry", cls.root.name, "worker-2"], text=True
        ).split()[-1]
        cls.script = SCRIPT.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        cls.tar = subprocess.check_output(
            ["tar", "cf", "-", *FILES], cwd=HERE.parents[2]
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
            ["bash", BATCH, (cls.out / "argument").read_text().strip()],
            cwd=cls.out,
            env=env,
            capture_output=True,
        )
        if result.returncode:
            raise AssertionError([p.read_text() for p in cls.out.glob("failure-*")])

    @classmethod
    def local(cls, action, worker="worker-2", **env):
        return subprocess.run(
            [
                "bash",
                "-c",
                cls.script,
                "bash",
                cls.stage,
                cls.root.name,
                worker,
                action,
                cls.digest,
            ],
            env=cls.env | env,
            capture_output=True,
            input=cls.tar if action == "submit" else b"",
        )

    def export(self, source="baseline"):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-m", driver.__name__, "export"],
            cwd=self.out,
            env=dict(PYTHONPATH=str(self.root / source / "src")),
            capture_output=True,
            text=True,
        )

    def test_order_and_report(self):
        self.assertTrue((self.out / "verified").is_file())
        self.assertFalse((self.root / "quality").exists())
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"1 {s} {i}" for i in range(5) for s in ("baseline", "candidate")],
        )
        raw = (self.out / "result.json").read_text()
        for private in (
            "native",
            "bounded",
            "decoder",
            "sha256",
            str(self.stage),
            *driver.panel.quality.PANEL,
        ):
            self.assertNotIn(private, raw)
        report = json.loads(raw)
        self.assertEqual(json.loads(self.export().stdout), report)
        self.assertEqual(
            (report["checkpoints"], report["evaluations"], report["targets"]),
            (2, 10, 4),
        )
        self.assertIs(report["background_delivery"], True)
        self.assertEqual(report["reference_job"], 9310)
        (pair,) = report["pairs"]
        self.assertEqual((pair["compiled_job"], pair["batched_job"]), (9490, 9491))
        self.assertEqual([r["seed"] for r in pair["per_seed"]], list(range(5)))
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertAlmostEqual(row["delta"], 0.001)
            self.assertEqual(row["delta"], row["batched"] - row["compiled"])

    def test_source_pins(self):
        self.assertNotEqual(self.export("candidate").returncode, 0)
        hashes = self.out / "runner.sha256"
        self.assertEqual(rerun.sha(hashes), (self.out / "argument").read_text().strip())
        lines = hashes.read_text().splitlines()
        self.assertEqual(len(lines), len(FILES) + 12)
        for row in lines:
            value, path = row.split("  ", 1)
            self.assertEqual(rerun.sha(self.out / path), value)
        self.assertEqual(sum(row.endswith("/job") for row in lines), 2)
        record = driver.panel.graph.read(self.out / "manifest.json")
        self.assertEqual(record["optimizer_reader"], driver.READER)
        self.assertEqual(record["optimizer_driver"], rerun.sha(Path(driver.__file__)))
        self.assertEqual(record["training"][0]["comparison"]["matched_samples"], 1600)

    def test_preflight(self):
        before = set(self.root.parent.iterdir())
        self.assertEqual(self.local("check").returncode, 0)
        for j in (9490, 9491):
            self.assertNotEqual(self.local("submit", FAILED=str(j)).returncode, 0)
        self.assertNotEqual(self.local("submit", worker="worker-4").returncode, 0)
        with replaced(self.root / "submission/ids", "9491", "9490"):
            self.assertNotEqual(self.local("check").returncode, 0)
        self.assertEqual(set(self.root.parent.iterdir()), before)
        text = (HERE.parents[2] / BATCH).read_text()
        self.assertIn("#SBATCH --time=00:39:00", text)
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", text)

    def test_reject_changes(self):
        candidate = compare_runs.attempt(self.root, "candidate", "candidate-batched")
        baseline = compare_runs.attempt(self.root, "baseline", "candidate-compiled")
        control = compare_runs.run_path(baseline)
        scored = driver.panel.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (control / "checkpoints/epoch.ckpt", "9490", "9491"),
            (baseline / "job", "exec python", "exec false"),
            (candidate / "tools" / driver.pair.ENTRY, "import sys", "import sys #x"),
            (candidate / "rank-0/receiver.json", '"rank": 0', '"rank": 1'),
            (
                compare_runs.run_path(candidate) / "dispatch.json",
                rerun.CLIP_CALL,
                "other",
            ),
            (control / "replay/epoch-00002/rank-00002.pt", "state-2", "state-3"),
            (scored / "scores.json", '"seed": 4', '"seed": 3'),
            (scored / "checked.json", '"quality_job": 9500', '"quality_job": 9501'),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                result = self.export()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr.strip(), "Optimizer panel verification failed"
                )
