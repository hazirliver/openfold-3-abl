"""Offline execution of both kernel panels on synthetic scheduler receipts."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack_kernel_quality as driver
from scripts.openbind.profiling.test_bmm_rank import rows
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_residual_fast import example
from scripts.openbind.profiling.test_residual_pair import SCHEDULES, stamp
from scripts.openbind.profiling.test_stack_receive_quality import (
    TOOLS,
    make_arm,
    reference,
    setup,
)

HERE = Path(__file__).parent
SCRIPT = HERE / "stack_kernel_quality.sh"
BATCH = TOOLS / "stack_kernel_quality.sbatch"
MODULE = "scripts.openbind.profiling.stack_kernel_quality"
FILES = [
    TOOLS / f"{n}.py"
    for n in (
        "stack_kernel_quality",
        "stack_receive_quality",
        "receiver_pair",
        "residual_pair",
        "zip_quality",
        "zip_results",
        "zip_compare",
        "zip_replay",
    )
] + [BATCH]


def campaign(stage, ref, i):
    root = stage / f"profiling/repeat-{i:08d}"
    root.mkdir()
    plan = rerun.prepare(
        root,
        "suite",
        rerun.BASE,
        1,
        crop=768,
        candidate="turbo",
        candidate_name="stack-compile",
        turbo_runtime=8399,
        shared_prefetch=8,
        experiment="stack-compile",
        bmm_pair=i == 0,
        residual_pair=i == 1,
    )
    (rerun.bmm_pair_plan, rerun.residual_pair_plan)[i](plan)
    write(root / "plan.json", plan)
    subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
    )
    entries = []
    for slot, (key, job) in enumerate(zip(driver.KEYS[i], driver.JOBS[i], strict=True)):
        dry = compare_runs.attempt(root, "candidate", key)
        folder, run, _ = make_arm(root, ref, key, job, 4)
        shutil.copy(dry / "job", folder / "job")
        shutil.copytree(dry / "tools", folder / "tools")
        entries.append(f"candidate {key} {job}\n")
        target = run / "checkpoints/epoch.ckpt"
        target.parent.mkdir()
        target.write_text(run.name)
        target.with_name("last.ckpt").symlink_to(target.name)
        path = run / "verified.json"
        write(path, driver.panel.graph.read(path) | dict(sha256=rerun.sha(target)))
        if slot:
            for rank in range(8):
                dest = folder / f"rank-{rank}"
                if i:
                    write(
                        dest / "residual-coverage.json",
                        [
                            dict(step=step, rank=rank, proof=example(recycles=int(r)))
                            for step, r in enumerate(SCHEDULES[42], 201)
                        ],
                    )
                else:
                    write(dest / "bmm-coverage.json", rows(rank))
    (root / "submission/ids").write_text("".join(entries))
    return root


class KernelPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        setup(stage)
        for n in ("srun", "sbatch", "stub.py"):
            p = stage / n
            p.write_text(
                p.read_text().replace("stack_receive_quality", "stack_kernel_quality")
            )
        ref = reference((stage / driver.REFERENCE).parents[2], 9310, 5)
        (ref[1] / "runtime-8399.sha256").write_bytes(
            (stage / "env/runtime-8399.sha256").read_bytes()
        )
        stamp(ref[1])
        cls.first, cls.second = (campaign(stage, ref, i) for i in range(2))
        cls.env = dict(
            PATH=str(stage) + os.pathsep + os.environ["PATH"],
            TEST_PYTHON=sys.executable,
            SBATCH_GPUS="8",
        )
        cls.digest = subprocess.check_output(
            ["bash", SCRIPT, "dry", cls.first.name, cls.second.name, "worker-2"],
            text=True,
        ).split()[-1]
        cls.script = SCRIPT.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        cls.tar = subprocess.check_output(
            ["tar", "cf", "-", *FILES], cwd=HERE.parents[2]
        )
        result = cls.local("submit")
        if result.returncode:
            raise AssertionError(result.stderr)
        folder, job = result.stdout.decode().splitlines()
        cls.out = cls.first.parent / folder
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
    def local(cls, action, **env):
        return subprocess.run(
            [
                "bash",
                "-c",
                cls.script,
                "bash",
                cls.stage,
                cls.first.name,
                cls.second.name,
                "worker-2",
                action,
                cls.digest,
            ],
            env=cls.env | env,
            capture_output=True,
            input=cls.tar
            if action == "submit"
            else (HERE / "residual_pair.py").read_bytes(),
        )

    def export(self):
        paths = (self.second / "baseline/src", self.first / "candidate/src")
        return subprocess.run(
            [sys.executable, "-B", "-S", "-m", MODULE, "export"],
            cwd=self.out,
            env=dict(PYTHONPATH=os.pathsep.join(map(str, paths))),
            capture_output=True,
            text=True,
        )

    def test_panel(self):
        self.assertTrue((self.out / "verified").is_file())
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"{i} {s} {seed}" for i, s, seed in driver.QUEUE],
        )
        text = (self.out / "result.json").read_text()
        for private in (
            "sha256",
            "native",
            "receiver",
            "bounded",
            "decoder",
            str(self.stage),
            *driver.panel.quality.PANEL,
        ):
            self.assertNotIn(private, text)
        report = json.loads(text)
        self.assertEqual(json.loads(self.export().stdout), report)
        self.assertEqual(
            (report["checkpoints"], report["evaluations"], report["targets"]),
            (4, 20, 4),
        )
        self.assertEqual(report["reference_job"], 9310)
        for pair, roles, jobs in zip(
            report["pairs"],
            (("stock", "packed"), ("plain", "fused")),
            ((9409, 9410), (9421, 9422)),
            strict=True,
        ):
            self.assertEqual(tuple(pair[role + "_job"] for role in roles), jobs)
            self.assertEqual([r["seed"] for r in pair["per_seed"]], list(range(5)))
            for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
                self.assertAlmostEqual(row["delta"], 0.001)
                self.assertEqual(row[roles[1]] - row[roles[0]], row["delta"])

    def test_pins(self):
        manifest = driver.panel.graph.read(self.out / "manifest.json")
        self.assertEqual(
            manifest["driver"], rerun.sha(HERE / "stack_kernel_quality.py")
        )
        self.assertEqual(
            manifest["comparisons"],
            [
                rerun.sha(HERE / name)
                for name in ("receiver_pair.py", "residual_pair.py")
            ],
        )
        self.assertEqual(manifest["launchers"], [rerun.BMM_RANK, rerun.RESIDUAL_FAST])
        hashes = self.out / "runner.sha256"
        self.assertEqual(rerun.sha(hashes), (self.out / "argument").read_text().strip())
        lines = hashes.read_text().splitlines()
        self.assertEqual(len(lines), len(FILES) + 19)
        for row in lines:
            value, path = row.split("  ", 1)
            self.assertEqual(rerun.sha(self.out / path), value)
        self.assertEqual(sum(line.endswith("/job") for line in lines), 4)
        self.assertEqual(
            sum(
                "compare-turbo" in line and line.endswith("/verified.json")
                for line in lines
            ),
            5,
        )

    def test_preflight(self):
        before = set(self.first.parent.iterdir())
        self.assertEqual(self.local("check").returncode, 0)
        for j in (9409, 9410, 9421, 9422):
            self.assertNotEqual(self.local("submit", FAILED=str(j)).returncode, 0)
        self.assertEqual(set(self.first.parent.iterdir()), before)
        with replaced(self.second / "submission/ids", "9422", "9421"):
            self.assertNotEqual(self.local("check").returncode, 0)
        self.assertIn(
            "#SBATCH --time=01:00:00", SCRIPT.with_suffix(".sbatch").read_text()
        )

    def test_changed_inputs(self):
        slot = driver.panel.folder(self.out, 2, "candidate", 4)
        packed = compare_runs.attempt(self.first, "candidate", "candidate-pack")
        fused = compare_runs.attempt(self.second, "candidate", "candidate-fused")
        for path, old, new in (
            (
                self.out / TOOLS / "residual_pair.py",
                "import sys",
                "import sys  # changed",
            ),
            (packed / "tools/bmm_rank.py", "import sys", "import sys  # changed"),
            (
                packed / "job",
                "exec python scripts/openbind/profiling/bmm_rank.py",
                "exec true",
            ),
            (
                packed / "rank-7/bmm-coverage.json",
                '"packed_products": 32',
                '"packed_products": 31',
            ),
            (fused / "rank-0/residual-coverage.json", '"step": 400', '"step": 401'),
            (
                self.first
                / "candidate/runs/compare-turbo-768-9409/checkpoints/epoch.ckpt",
                "9409",
                "9410",
            ),
            (slot / "scores.json", '"seed": 4', '"seed": 2'),
            (slot / "checked.json", '"quality_job": 9500', '"quality_job": 9501'),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                result = self.export()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr.strip(), "Kernel panel verification failed"
                )
