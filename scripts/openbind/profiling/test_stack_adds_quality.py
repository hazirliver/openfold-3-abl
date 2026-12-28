"""Rehearse the ordered addition panel with synthetic receipts and a stub scheduler."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack_adds_quality as driver
from scripts.openbind.profiling import test_stack_adds_pair as training
from scripts.openbind.profiling.stack_adds_pair_prepare import adapt
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_receive_quality import (
    TOOLS,
    reference,
    setup,
)

HERE = Path(__file__).parent
SCRIPT = HERE / "stack_adds_quality.sh"
BATCH = TOOLS / "stack_adds_quality.sbatch"
LOOP = "repeat-AoONs8T5"
LOOP_JOBS = (9588, 9589)
LOOP_RUNNER = "715f05e6e1bbbc9c431c7fd120f56fd5abc4f8a635e60a25b74a407e42f0eedd"
LOOP_DRIVER = "77ca8aac1a3bc0040be497eb658879786d8eb6992a29b93af97b1507d3d3d7d3"
LEGACY = "3f2b9f7a31632cbf6d298f40247387f04be64da3073ef1a5fbb8233141bc80f9"
DRIVER = "3b986143129e0401185aec8f6a8259e848cdb9e37eb6b89ea74b7c871eaf2d44"
FILES = [
    TOOLS / f"{n}.py"
    for n in (
        "stack_adds_quality",
        "stack_receive_quality",
        "zip_quality",
        "zip_results",
        "zip_compare",
        "zip_replay",
    )
] + [BATCH]


def campaign(stage, name, jobs, loop):
    ref = reference((stage / driver.REFERENCE).parents[2], 9310, 5)
    (ref[1] / "runtime-8399.sha256").write_bytes(
        (stage / "env/runtime-8399.sha256").read_bytes()
    )
    write(ref[1] / "summary.json", compare_runs.load_run(ref[1])[0])
    training.smoke(stage)
    root = stage / "profiling" / name
    plan = training.prepare(root, receiver_pair=True, receiver_loop=loop)
    plan.update(nodes=1, per_node=8, train_seed=42)
    adapt(root, plan)
    subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
    )
    (root / "submission/ids").write_text(
        f"candidate candidate-adds-original {jobs[0]}\n"
        f"candidate candidate-adds-fused {jobs[1]}\n"
    )
    for key, job in zip(driver.pair.KEYS, jobs, strict=True):
        dry = compare_runs.attempt(root, "candidate", key)
        folder, run = training.arm(root, ref, key, job, 4, loop=loop)
        shutil.copyfile(dry / "job", folder / "job")
        shutil.copytree(dry / "tools", folder / "tools", dirs_exist_ok=True)
        ckpt = run / "checkpoints/epoch.ckpt"
        ckpt.parent.mkdir()
        ckpt.write_text(run.name)
        ckpt.with_name("last.ckpt").symlink_to(ckpt.name)
        path = run / "verified.json"
        write(path, driver.panel.graph.read(path) | dict(sha256=rerun.sha(ckpt)))
    return root


class OrderedAdditionsPanel(unittest.TestCase):
    name = driver.CAMPAIGN
    jobs = driver.JOBS
    options = ()

    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        setup(stage)
        for name in ("srun", "sbatch", "stub.py"):
            path = stage / name
            path.write_text(
                path.read_text().replace("stack_receive_quality", "stack_adds_quality")
            )
        cls.root = campaign(stage, cls.name, cls.jobs, bool(cls.options))
        cls.env = dict(
            PATH=str(stage) + os.pathsep + os.environ["PATH"],
            TEST_PYTHON=sys.executable,
            TEST_JOB="9600",
            SBATCH_GPUS="8",
        )
        args = ["dry", cls.root.name, "worker-2", *cls.options]
        summary = subprocess.check_output(["bash", SCRIPT, *args], text=True)
        cls.digest = summary.split()[-1]
        # Exercise the actual temporary staging branch without any SSH command.
        stage_code = SCRIPT.read_text().split("remote=$(cat")[0]
        cls.script = SCRIPT.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        cls.tar = subprocess.check_output(
            ["bash", "-c", stage_code + 'tar cf - "${files[@]}"', SCRIPT, *args]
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
    def local(cls, action, worker="worker-2", *, options=None, **env):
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
                *(cls.options if options is None else options),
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
        if self.options:
            self.assertIs(report["receiver_loop"], True)
        else:
            self.assertNotIn("receiver_loop", report)
        self.assertEqual(report["reference_job"], 9310)
        (pair,) = report["pairs"]
        self.assertEqual((pair["original_job"], pair["fused_job"]), self.jobs)
        self.assertNotIn("receiver_loop", pair)
        self.assertEqual([r["seed"] for r in pair["per_seed"]], list(range(5)))
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertAlmostEqual(row["delta"], (self.jobs[1] - self.jobs[0]) / 1000)
            self.assertEqual(row["delta"], row["fused"] - row["original"])

    def test_source_pins(self):
        self.assertNotEqual(self.export("candidate").returncode, 0)
        hashes = self.out / "runner.sha256"
        self.assertEqual(rerun.sha(hashes), (self.out / "argument").read_text().strip())
        lines = hashes.read_text().splitlines()
        self.assertEqual(len(lines), len(FILES) + (21 if self.options else 13))
        self.assertEqual(
            sum(row.endswith("/dispatch.json") for row in lines),
            2 if self.options else 0,
        )
        for row in lines:
            value, path = row.split("  ", 1)
            self.assertEqual(rerun.sha(self.out / path), value)
        self.assertEqual(sum(row.endswith("/job") for row in lines), 2)
        record = driver.panel.graph.read(self.out / "manifest.json")
        self.assertEqual(rerun.sha(Path(driver.__file__)), DRIVER)
        self.assertEqual(record["adds_driver"], rerun.sha(self.out / FILES[0]))
        if self.options:
            self.assertEqual(self.digest, LOOP_RUNNER)
            self.assertEqual(record["adds_driver"], LOOP_DRIVER)
            self.assertEqual(
                record["adds_reader"], rerun.sha(Path(driver.pair.__file__))
            )
        else:
            self.assertEqual(self.digest, LEGACY)
            self.assertEqual(record["adds_driver"], DRIVER)
            self.assertEqual(record["adds_reader"], driver.READER)
        (report,) = record["training"]
        self.assertEqual(report["comparison"]["matched_samples"], 1600)
        self.assertEqual(report["smoke_job"], 9513)
        for mode in ("original", "fused"):
            self.assertEqual(report[mode]["coverage"][mode], 76800)
            self.assertEqual(report[mode]["receiver"]["timed"]["deliveries"], 1440)
            if self.options:
                self.assertEqual(report[mode]["first_clip_calls"], 1)
            else:
                self.assertNotIn("first_clip_calls", report[mode])

    def test_preflight(self):
        before = set(self.root.parent.iterdir())
        self.assertEqual(self.local("check").returncode, 0)
        for j in self.jobs:
            self.assertNotEqual(self.local("submit", FAILED=str(j)).returncode, 0)
        self.assertNotEqual(self.local("submit", worker="worker-4").returncode, 0)
        wrong = () if self.options else ("--receiver-loop",)
        for options in (wrong, ("--unknown",), ("--receiver-loop", "--receiver-loop")):
            result = subprocess.run(
                ["bash", SCRIPT, "dry", self.name, "worker-10", *options],
                capture_output=True,
            )
            self.assertEqual(result.returncode, 2)
        self.assertNotEqual(self.local("check", options=wrong).returncode, 0)
        with replaced(self.root / "submission/ids", *map(str, reversed(self.jobs))):
            self.assertNotEqual(self.local("check").returncode, 0)
        self.assertEqual(set(self.root.parent.iterdir()), before)
        text = (self.out / BATCH).read_text()
        self.assertIn("#SBATCH --time=00:39:00", text)
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", text)

    def test_reject_changes(self):
        candidate = compare_runs.attempt(self.root, "candidate", "candidate-adds-fused")
        baseline = compare_runs.attempt(
            self.root, "candidate", "candidate-adds-original"
        )
        control = compare_runs.run_path(baseline)
        scored = driver.panel.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (control / "checkpoints/epoch.ckpt", *map(str, self.jobs)),
            (baseline / "job", "exec python", "exec false"),
            (candidate / "tools" / driver.pair.ENTRY, "import sys", "import sys #x"),
            (candidate / "rank-7/adds-counts.json", '"fused": 48', '"fused": 47'),
            (baseline / "rank-0/adds-counts.json", '"original": 48', '"original": 47'),
            (self.stage / driver.pair.SMOKE / "submission/ids", "9513", "9512"),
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
                    result.stderr.strip(), "Addition panel verification failed"
                )

    def test_reject_template_drift(self):
        copy = self.stage / "templates"
        for source in (*FILES, TOOLS / SCRIPT.name):
            path = copy / source
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(HERE.parents[2] / source, path)
        args = [
            "bash",
            copy / TOOLS / SCRIPT.name,
            "dry",
            self.name,
            "worker-10",
            *self.options,
        ]
        self.assertIn(self.digest, subprocess.check_output(args, text=True))
        for source in (FILES[0], BATCH, FILES[1]):
            path = copy / source
            with self.subTest(file=source), replaced(path, "\n", "\n# edit\n"):
                result = subprocess.run(args, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")


class BatchedAdditionsPanel(OrderedAdditionsPanel):
    name = LOOP
    jobs = LOOP_JOBS
    options = ("--receiver-loop",)

    def test_reject_changed_overlay(self):
        path = self.stage / "overlay"
        for source in (*FILES, TOOLS / SCRIPT.name):
            target = path / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(HERE.parents[2] / source, target)
        script = path / TOOLS / SCRIPT.name
        with replaced(script, "receiver_loop=True", "receiver_loop=False"):
            result = subprocess.run(
                ["bash", script, "dry", LOOP, "worker-10", *self.options],
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, b"")

    def test_require_batched_optimizer(self):
        for key in driver.pair.KEYS:
            attempt = compare_runs.attempt(self.root, "candidate", key)
            path = compare_runs.run_path(attempt) / "dispatch.json"
            calls = driver.panel.graph.read(path)
            self.assertEqual(calls[rerun.CLIP_CALL], 1)
            del calls[rerun.CLIP_CALL]
            with (
                self.subTest(key=key),
                replaced(path, path.read_text(), json.dumps(calls)),
            ):
                self.assertNotEqual(self.local("check").returncode, 0)
                self.assertNotEqual(self.export().returncode, 0)
