"""Exercise the two-host optimizer panel with a stub scheduler."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack16_optimizer_quality as driver
from scripts.openbind.profiling import test_stack16_delivery as training
from scripts.openbind.profiling import test_stack16_optimizer as timing
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack16_optimizer_prepare import fresh
from scripts.openbind.profiling.test_stack16_optimizer_smoke import fixture
from scripts.openbind.profiling.test_stack_receive_quality import (
    TOOLS,
    setup,
)

HERE = Path(__file__).parent
SCRIPT = HERE / "stack16_optimizer_quality.sh"
BATCH = TOOLS / "stack16_optimizer_quality.sbatch"
FILES = [
    TOOLS / f"{n}.py"
    for n in (
        "stack16_optimizer_quality",
        "zip_quality",
        "zip_results",
        "zip_compare",
        "zip_replay",
    )
] + [BATCH]


class SmokeJob(int):
    """Stage the synthetic optimizer prefix at the exact archived campaign."""

    def __format__(self, spec):
        return "vHLscIJ6" if spec == "08d" else super().__format__(spec)


JOBS = timing.JOBS
ARGS = tuple(map(str, JOBS))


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
    for run in (schedule, stage / driver.pair.stack16.PARENT):
        (run / runtime.name).write_bytes(signature)
        write(run / "summary.json", compare_runs.load_run(run)[0])
    _, _, smoke = training.campaign_fixture(stage, training.ArchiveJob(9367))
    _, _, control = training.campaign_fixture(stage, training.ArchiveJob(9368), smoke)
    fixture(stage, SmokeJob(9622))
    root = stage / "profiling/repeat-ABCDEFGH"
    root.mkdir()
    timing.prepare.adapt(root, fresh(root), driver.SMOKE)
    subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
    )
    (root / "submission/ids").write_text(
        "baseline candidate-scale-compiled 9700\n"
        "candidate candidate-scale-batched 9701\n"
    )
    for key, job in zip(driver.pair.KEYS, JOBS, strict=True):
        _, run = timing.arm(root, control, key, job)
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
                    "stack_receive_quality", "stack16_optimizer_quality"
                )
            )
        cls.root = campaign(stage)
        cls.env = dict(
            PATH=str(stage) + os.pathsep + os.environ["PATH"],
            TEST_PYTHON=sys.executable,
            TEST_JOB="9750",
            SBATCH_GPUS="8",
        )
        cls.digest = subprocess.check_output(
            ["bash", SCRIPT, "dry", cls.root.name, "worker-2", *ARGS], text=True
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
                *ARGS,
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
        self.assertIs(report["background_delivery"], True)
        self.assertEqual(report["optimizer_smoke_job"], 9622)
        self.assertEqual((pair["compiled_job"], pair["batched_job"]), JOBS)
        self.assertEqual([r["seed"] for r in pair["per_seed"]], list(range(5)))
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertAlmostEqual(row["delta"], 0.001)
            self.assertEqual(row["delta"], row["batched"] - row["compiled"])

    def test_source_pins(self):
        self.assertNotEqual(self.export("candidate").returncode, 0)
        hashes = self.out / "runner.sha256"
        self.assertEqual(rerun.sha(hashes), (self.out / "argument").read_text().strip())
        lines = hashes.read_text().splitlines()
        self.assertEqual(len(lines), len(FILES) + 24)
        for row in lines:
            value, path = row.split("  ", 1)
            self.assertEqual(rerun.sha(self.out / path), value)
        self.assertEqual(sum(row.endswith("/job") for row in lines), 2)
        record = driver.panel.graph.read(self.out / "manifest.json")
        self.assertEqual(record["comparison"], driver.READER)
        self.assertEqual(record["control"], driver.pair.PINS["stack16.py"])
        self.assertEqual(record["driver"], rerun.sha(Path(driver.__file__)))
        report = record["training"]
        self.assertEqual(report["matched_samples"], 3200)
        self.assertEqual(report["compiled_calls_per_arm"], 102400)
        self.assertEqual(report["smoke_job"], 9367)
        self.assertEqual(report["optimizer_smoke_job"], 9622)
        self.assertEqual(report["comparison"]["matched_replay_ranks"], 16)
        for i, role in enumerate(driver.ROLES):
            self.assertEqual(report[role]["first_clip_calls"], i)
            self.assertEqual(report[role]["receiver"]["warmup"]["deliveries"], 320)
            self.assertEqual(report[role]["receiver"]["timed"]["deliveries"], 2880)

    def test_arguments(self):
        for args in (
            ("repeat-ABCDEFGH", "worker-2", "9701", "9700"),
            ("repeat-ABCDEFGH", "worker-2", "9622", "9701"),
            ("repeat-ABCDEFGH", "worker-2", "09700", "9701"),
            ("repeat-ABCDEFGH", "worker-2", "9700", "9700"),
            ("repeat-ABCDEFGH", "worker-2", "9700"),
            ("repeat-ABCDEFGH", "worker-2,worker-3", *ARGS),
            ("../repeat-ABCDEFGH", "worker-2", *ARGS),
        ):
            result = subprocess.run(["bash", SCRIPT, "dry", *args], capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b"")

    def test_preflight(self):
        before = set(self.root.parent.iterdir())
        self.assertEqual(self.local("check").returncode, 0)
        for j in (9622, *JOBS):
            self.assertNotEqual(self.local("submit", FAILED=str(j)).returncode, 0)
        self.assertNotEqual(self.local("submit", worker="worker-4").returncode, 0)
        with replaced(self.root / "submission/ids", "9701", "9700"):
            self.assertNotEqual(self.local("check").returncode, 0)
        for side, name in (
            ("baseline", "stack16"),
            ("candidate", "stack16_delivery"),
            ("baseline", "stack16_optimizer"),
            ("candidate", "stack16_optimizer_smoke"),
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
            self.root, "candidate", "candidate-scale-batched"
        )
        baseline = compare_runs.attempt(
            self.root, "baseline", "candidate-scale-compiled"
        )
        control = compare_runs.run_path(baseline)
        scored = driver.panel.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (control / "checkpoints/epoch.ckpt", "9700", "9701"),
            (
                compare_runs.run_path(candidate) / "checkpoints/epoch.ckpt",
                "9701",
                "9700",
            ),
            (self.out / "config", "9701", "9702"),
            (self.root / "plan.json", "vHLscIJ6", "00009622"),
            (self.stage / driver.SMOKE / "dispatch.json", rerun.CLIP_CALL, "changed"),
            (
                compare_runs.run_path(candidate) / "dispatch.json",
                rerun.CLIP_CALL,
                "changed",
            ),
            (control / "replay/epoch-00002/rank-00015.pt", "15", "16"),
            (baseline / "rank-15/receiver.json", '"rank": 15', '"rank": 7'),
            (baseline / "job", "exec python", "exec false"),
            (
                candidate / "tools" / driver.pair.ENTRY,
                "import sys",
                "import sys #x",
            ),
            (candidate / "rank-15/receiver.json", '"rank": 15', '"rank": 7'),
            (baseline / "rank-15/resource-check.json", '"fds": 115', '"fds": 125'),
            (
                (self.stage / driver.pair.delivery.SMOKE).parents[2] / "submission/ids",
                "9367",
                "9366",
            ),
            (
                self.stage / driver.pair.delivery.CONTROL / "dispatch.json",
                rerun.CHUNK_CALL,
                "other",
            ),
            (scored / "scores.json", '"seed": 4', '"seed": 3'),
            (scored / "checked.json", '"quality_job": 9750', '"quality_job": 9751'),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                result = self.export()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr.strip(),
                    "Two-host optimizer panel verification failed",
                )
