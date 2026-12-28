"""Rehearse the joint tile panel with synthetic receipts and a stub scheduler."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack_joint_quality as driver
from scripts.openbind.profiling import test_stack_joint_pair as training
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_receive_quality import (
    TOOLS,
    reference,
    setup,
)

HERE = Path(__file__).parent
SCRIPT = HERE / "stack_joint_quality.sh"
BATCH = TOOLS / "stack_joint_quality.sbatch"
FILES = [
    TOOLS / f"{n}.py"
    for n in (
        "stack_joint_quality",
        "stack_receive_quality",
        "zip_quality",
        "zip_results",
        "zip_compare",
        "zip_replay",
    )
] + [BATCH]


def campaign(stage):
    ref = reference((stage / driver.REFERENCE).parents[2], 9310, 5)
    training.stamp(ref[1])
    (ref[1] / "runtime-8399.sha256").write_bytes(
        (stage / "env/runtime-8399.sha256").read_bytes()
    )
    write(ref[1] / "summary.json", compare_runs.load_run(ref[1])[0])
    training.upstream(stage)
    root = stage / "profiling" / driver.CAMPAIGN
    plan = training.prepare(root, receiver_pair=True)
    plan.update(nodes=1, per_node=8, train_seed=42)
    driver.pair.adapt(root, plan)
    subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
    )
    (root / "submission/ids").write_text(
        "candidate candidate-joint-original 9573\n"
        "candidate candidate-joint-tiles 9574\n"
    )
    for key, job in zip(driver.pair.KEYS, driver.JOBS, strict=True):
        _, run = training.arm(root, ref, key, job, 4)
        ckpt = run / "checkpoints/epoch.ckpt"
        ckpt.parent.mkdir()
        ckpt.write_text(run.name)
        ckpt.with_name("last.ckpt").symlink_to(ckpt.name)
        path = run / "verified.json"
        write(path, driver.panel.graph.read(path) | dict(sha256=rerun.sha(ckpt)))
    return root


class JointPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        setup(stage)
        for name in ("srun", "sbatch", "stub.py"):
            path = stage / name
            path.write_text(
                path.read_text().replace("stack_receive_quality", "stack_joint_quality")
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
        self.assertIs(report["background_delivery"], True)
        self.assertEqual(report["reference_job"], 9310)
        (pair,) = report["pairs"]
        self.assertEqual((pair["original_job"], pair["tiles_job"]), (9573, 9574))
        self.assertEqual([r["seed"] for r in pair["per_seed"]], list(range(5)))
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertAlmostEqual(row["delta"], 0.001)
            self.assertEqual(row["delta"], row["tiles"] - row["original"])

    def test_source_pins(self):
        self.assertNotEqual(self.export("candidate").returncode, 0)
        hashes = self.out / "runner.sha256"
        self.assertEqual(rerun.sha(hashes), (self.out / "argument").read_text().strip())
        lines = hashes.read_text().splitlines()
        self.assertEqual(len(lines), len(FILES) + 66)
        for row in lines:
            value, path = row.split("  ", 1)
            self.assertEqual(rerun.sha(self.out / path), value)
        self.assertEqual(sum(row.endswith("/job") for row in lines), 2)
        self.assertEqual(sum(row.endswith("/joint-build.json") for row in lines), 3)
        self.assertEqual(sum(row.endswith("/joint-counts.json") for row in lines), 16)
        self.assertEqual(sum(row.endswith("/receiver.json") for row in lines), 16)
        self.assertEqual(sum(row.endswith("/joint-checks.json") for row in lines), 8)
        record = driver.panel.graph.read(self.out / "manifest.json")
        self.assertEqual(record["joint_reader"], driver.READER)
        self.assertEqual(record["comparison"], driver.RECEIVER)
        self.assertEqual(record["joint_driver"], rerun.sha(Path(driver.__file__)))
        (report,) = record["training"]
        self.assertEqual(report["comparison"]["matched_samples"], 1600)
        self.assertEqual(report["smoke_job"], 9571)
        for joint, mode in enumerate(("original", "tiles")):
            arm = report[mode]
            coverage = arm["coverage"]
            self.assertEqual(coverage["forward"], 571584)
            self.assertEqual(coverage["backward"], 166400)
            self.assertEqual(coverage["joint_forward"], joint * 571584)
            self.assertEqual(coverage["joint_backward"], joint * 166400)
            self.assertEqual(coverage["stock16_forward"], 87936)
            self.assertEqual(coverage["stock16_backward"], 25600)
            windows = record["coverage"][mode]
            self.assertEqual(windows["warmup"]["forward"], 60736)
            self.assertEqual(windows["timed"]["forward"], 510848)
            self.assertEqual(windows["warmup"]["backward"], 16640)
            self.assertEqual(windows["timed"]["backward"], 149760)
            self.assertEqual(arm["receiver"]["warmup"]["deliveries"], 160)
            self.assertEqual(report[mode]["receiver"]["timed"]["deliveries"], 1440)

    def test_preflight(self):
        before = set(self.root.parent.iterdir())
        self.assertEqual(self.local("check").returncode, 0)
        for j in (9573, 9574):
            self.assertNotEqual(self.local("submit", FAILED=str(j)).returncode, 0)
        self.assertNotEqual(self.local("submit", worker="worker-4").returncode, 0)
        with replaced(self.root / "submission/ids", "9574", "9573"):
            self.assertNotEqual(self.local("check").returncode, 0)
        for side, name in (
            ("baseline", "receiver_pair"),
            ("candidate", "stack_joint_pair"),
        ):
            reader = self.root / side / "src" / TOOLS / f"{name}.py"
            with replaced(reader, "import ", "# changed\nimport "):
                self.assertNotEqual(self.local("check").returncode, 0)
        self.assertEqual(set(self.root.parent.iterdir()), before)
        text = (HERE.parents[2] / BATCH).read_text()
        self.assertIn("#SBATCH --time=00:39:00", text)
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", text)

    def test_warmup_counts_and_order(self):
        record = driver.panel.graph.read(self.out / "manifest.json")
        arm = record["training"][0]["tiles"]
        folder = compare_runs.attempt(self.root, "candidate", "candidate-joint-tiles")
        for path, before, after in (
            ("forward", 571584, 510848),
            ("stock16_backward", 25600, 0),
            ("joint_forward", 571584, 0),
            ("joint_backward", 166400, 166399),
        ):
            self.assertEqual(arm["coverage"][path], before)
            changed = arm | {"coverage": arm["coverage"] | {path: after}}
            with self.subTest(field=path), self.assertRaises(ValueError):
                driver.windows(folder, "tiles", changed)
        arm["receiver"]["warmup"]["deliveries"] -= 1
        with self.assertRaises(ValueError):
            driver.windows(folder, "tiles", arm)
        arm["receiver"]["warmup"]["deliveries"] += 1
        # Preserve all split totals but reorder two recycles within warmup.
        path = folder / "rank-0/joint-counts.json"
        rows = driver.panel.graph.read(path)
        rows[0]["proof"], rows[1]["proof"] = rows[1]["proof"], rows[0]["proof"]
        with (
            replaced(path, path.read_text(), json.dumps(rows)),
            self.assertRaisesRegex(ValueError, "seed-42 schedule"),
        ):
            driver.windows(folder, "tiles", arm)

    def test_reject_changes(self):
        candidate = compare_runs.attempt(
            self.root, "candidate", "candidate-joint-tiles"
        )
        baseline = compare_runs.attempt(
            self.root, "candidate", "candidate-joint-original"
        )
        control = compare_runs.run_path(baseline)
        scored = driver.panel.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (control / "checkpoints/epoch.ckpt", "9573", "9574"),
            (
                compare_runs.run_path(candidate) / "checkpoints/epoch.ckpt",
                "9574",
                "9573",
            ),
            (baseline / "job", "exec python", "exec false"),
            (candidate / "tools" / driver.pair.ENTRY, "import sys", "import sys #x"),
            (candidate / "tools/prebuild.sh", "tpf_joint_build", "other_build"),
            (baseline / "joint-build.json", '"job": 9553', '"job": 9554'),
            (candidate / "joint-build.json", driver.TEXT["forward"], "b" * 64),
            (candidate / "rank-7/joint-counts.json", '"joint": 1', '"joint": 0'),
            (
                baseline / "rank-0/joint-counts.json",
                '"joint_forward": 0',
                '"joint_forward": 312',
            ),
            (self.stage / driver.pair.SMOKE / "submission/ids", "9571", "9512"),
            (baseline / "rank-7/receiver.json", '"rank": 7', '"rank": 6'),
            (candidate / "rank-0/receiver.json", '"rank": 0', '"rank": 1'),
            (
                compare_runs.run_path(candidate) / "dispatch.json",
                rerun.CHUNK_CALL,
                "other",
            ),
            (control / "replay/epoch-00002/rank-00002.pt", "state-2", "state-3"),
            (scored / "scores.json", '"seed": 4', '"seed": 3'),
            (scored / "checked.json", '"quality_job": 9600', '"quality_job": 9601'),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                result = self.export()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr.strip(), "Joint tile panel verification failed"
                )
