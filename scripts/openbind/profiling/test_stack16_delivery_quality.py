"""Rehearse the two-host receiver panel with synthetic receipts and a stub scheduler."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack16_delivery_quality as driver
from scripts.openbind.profiling import test_stack16_delivery as training
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_receive_quality import (
    TOOLS,
    setup,
)

HERE = Path(__file__).parent
SCRIPT = HERE / "stack16_delivery_quality.sh"
BATCH = TOOLS / "stack16_delivery_quality.sbatch"
FILES = [
    TOOLS / f"{n}.py"
    for n in (
        "stack16_delivery_quality",
        "zip_quality",
        "zip_results",
        "zip_compare",
        "zip_replay",
    )
] + [BATCH]


def campaign(stage):
    # Preserve the stub runtime when generating the two-host pilot evidence.
    tar = stage / "env/runtime-8399.tar"
    runtime = tar.with_suffix(".sha256")
    archive, signature = tar.read_bytes(), runtime.read_bytes()
    schedule = training.stage_fixture(stage)
    tar.write_bytes(archive)
    runtime.write_bytes(signature)
    (stage / "pilot.verified").write_text(
        f"{rerun.sha(stage / 'pilot.sha256')}  pilot.sha256\n"
    )
    for run in (schedule, stage / driver.delivery.stack16.PARENT):
        (run / runtime.name).write_bytes(signature)
        write(run / "summary.json", compare_runs.load_run(run)[0])
    _, _, smoke = training.campaign_fixture(stage, training.ArchiveJob(9367))
    _, _, control = training.campaign_fixture(stage, training.ArchiveJob(9368), smoke)
    root = stage / "profiling" / driver.CAMPAIGN
    root.mkdir()
    plan = rerun.prepare(
        root,
        "suite",
        rerun.BASE,
        1,
        candidate="turbo",
        candidate_name="stack-compile",
        crop=768,
        turbo_runtime=8399,
        experiment="stack-compile",
        shared_prefetch=8,
        stack16=True,
    )
    for k in ("pairs", "seeds", "arms"):
        del plan[k]
    plan.update(
        case="candidate-scale",
        jobs=[["candidate", "candidate-scale", "off"]],
        backend="turbo",
        nodes=2,
        per_node=8,
        train_seed=42,
        parent_job=8433,
        audit_job=8432,
        stop=400,
        observe=1,
        stack16_smoke_reference=driver.delivery.SMOKE,
    )
    training.adapt(root, plan)
    write(root / "plan.json", plan)
    subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
    )
    (root / "submission/ids").write_text(
        "candidate candidate-scale-sync 9551\ncandidate candidate-scale-receive 9552\n"
    )
    for key, job in zip(driver.delivery.KEYS, driver.JOBS, strict=True):
        _, run = training._arm(root, control, key, job)
        ckpt = run / "checkpoints/epoch.ckpt"
        ckpt.parent.mkdir()
        ckpt.write_text(run.name)
        ckpt.with_name("last.ckpt").symlink_to(ckpt.name)
        path = run / "verified.json"
        write(path, driver.panel.graph.read(path) | dict(sha256=rerun.sha(ckpt)))
    return root


class DeliveryPanel(unittest.TestCase):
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
                    "stack_receive_quality", "stack16_delivery_quality"
                )
            )
        cls.root = campaign(stage)
        cls.env = dict(
            PATH=str(stage) + os.pathsep + os.environ["PATH"],
            TEST_PYTHON=sys.executable,
            TEST_JOB="9600",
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
        self.assertEqual(
            (report["world_size"], report["nodes"], report["per_node"]), (16, 2, 8)
        )
        self.assertEqual(report["reference_job"], 9368)
        (pair,) = report["pairs"]
        self.assertEqual((pair["sync_job"], pair["receive_job"]), (9551, 9552))
        self.assertEqual([r["seed"] for r in pair["per_seed"]], list(range(5)))
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertAlmostEqual(row["delta"], 0.001)
            self.assertEqual(row["delta"], row["receive"] - row["sync"])

    def test_source_pins(self):
        self.assertNotEqual(self.export("candidate").returncode, 0)
        hashes = self.out / "runner.sha256"
        self.assertEqual(rerun.sha(hashes), (self.out / "argument").read_text().strip())
        lines = hashes.read_text().splitlines()
        self.assertEqual(len(lines), len(FILES) + 20)
        for row in lines:
            value, path = row.split("  ", 1)
            self.assertEqual(rerun.sha(self.out / path), value)
        self.assertEqual(sum(row.endswith("/job") for row in lines), 2)
        record = driver.panel.graph.read(self.out / "manifest.json")
        self.assertEqual(record["comparison"], driver.READER)
        self.assertEqual(record["control"], driver.CONTROL)
        self.assertEqual(record["driver"], rerun.sha(Path(driver.__file__)))
        report = record["training"]
        self.assertEqual(report["matched_samples"], 3200)
        self.assertEqual(report["compiled_calls_per_arm"], 102400)
        self.assertEqual(report["smoke_job"], 9367)
        self.assertNotIn("receiver", report["sync"])
        self.assertEqual(report["receive"]["receiver"]["warmup"]["deliveries"], 320)
        self.assertEqual(report["receive"]["receiver"]["timed"]["deliveries"], 2880)

    def test_preflight(self):
        before = set(self.root.parent.iterdir())
        self.assertEqual(self.local("check").returncode, 0)
        for j in (9551, 9552):
            self.assertNotEqual(self.local("submit", FAILED=str(j)).returncode, 0)
        self.assertNotEqual(self.local("submit", worker="worker-4").returncode, 0)
        with replaced(self.root / "submission/ids", "9552", "9551"):
            self.assertNotEqual(self.local("check").returncode, 0)
        for side, name in (
            ("baseline", "stack16"),
            ("candidate", "stack16_delivery"),
        ):
            reader = self.root / side / "src" / TOOLS / f"{name}.py"
            with replaced(reader, "import ", "# changed\nimport "):
                self.assertNotEqual(self.local("check").returncode, 0)
        self.assertEqual(set(self.root.parent.iterdir()), before)
        text = (HERE.parents[2] / BATCH).read_text()
        self.assertIn("#SBATCH --time=00:39:00", text)
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", text)

    def test_reject_changes(self):
        candidate = compare_runs.attempt(
            self.root, "candidate", "candidate-scale-receive"
        )
        baseline = compare_runs.attempt(self.root, "candidate", "candidate-scale-sync")
        control = compare_runs.run_path(baseline)
        scored = driver.panel.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (control / "checkpoints/epoch.ckpt", "9551", "9552"),
            (
                compare_runs.run_path(candidate) / "checkpoints/epoch.ckpt",
                "9552",
                "9551",
            ),
            (baseline / "job", "exec python", "exec false"),
            (
                candidate / "tools" / driver.delivery.ENTRY,
                "import sys",
                "import sys #x",
            ),
            (candidate / "rank-15/receiver.json", '"rank": 15', '"rank": 7'),
            (baseline / "rank-15/resource-check.json", '"fds": 115', '"fds": 125'),
            (
                (self.stage / driver.delivery.SMOKE).parents[2] / "submission/ids",
                "9367",
                "9366",
            ),
            (
                self.stage / driver.delivery.CONTROL / "dispatch.json",
                rerun.CHUNK_CALL,
                "other",
            ),
            (scored / "scores.json", '"seed": 4', '"seed": 3'),
            (scored / "checked.json", '"quality_job": 9600', '"quality_job": 9601'),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                result = self.export()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr.strip(), "Two-host delivery panel verification failed"
                )
