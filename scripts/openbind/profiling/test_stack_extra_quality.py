"""Offline execution of both index/gate panels on synthetic scheduler receipts."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack_extra_quality as driver
from scripts.openbind.profiling import test_stack_index_pair as index_fixture
from scripts.openbind.profiling.test_gate_rank import rows
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_residual_pair import SCHEDULES, stamp
from scripts.openbind.profiling.test_stack_receive_quality import (
    TOOLS,
    make_arm,
    reference,
    setup,
)

HERE = Path(__file__).parent
SCRIPT = HERE / "stack_extra_quality.sh"
BATCH = TOOLS / "stack_extra_quality.sbatch"
MODULE = "scripts.openbind.profiling.stack_extra_quality"
FILES = [
    TOOLS / f"{n}.py"
    for n in (
        "stack_extra_quality",
        "stack_receive_quality",
        "receiver_pair",
        "gate_pair",
        "zip_quality",
        "zip_results",
        "zip_compare",
        "zip_replay",
    )
] + [BATCH]


def campaign(stage, ref, i):
    root = stage / f"profiling/repeat-{i:08d}"
    if i == 0:
        index_fixture.adapt(root, index_fixture.prepare(root))
    else:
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
            gate_pair=True,
        )
        rerun.gate_pair_plan(plan)
        write(root / "plan.json", plan)
    subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
    )
    entries = []
    for slot, (key, job) in enumerate(zip(driver.KEYS[i], driver.JOBS[i], strict=True)):
        side = driver.SIDES[i][slot]
        dry = compare_runs.attempt(root, side, key)
        if i == 0:
            folder, run, _ = index_fixture.arm(root, ref, key, job, 4)
        else:
            folder, run, _ = make_arm(root, ref, key, job, 4)
            replay = run / "replay/epoch-00002"
            replay.mkdir(parents=True)
            for rank in range(8):
                (replay / f"rank-{rank:05d}.pt").write_text(f"state-{rank}")
                if slot:
                    write(
                        folder / f"rank-{rank}/gate-coverage.json",
                        rows(rank, list(map(int, SCHEDULES[42]))),
                    )
        shutil.copy(dry / "job", folder / "job")
        shutil.copytree(dry / "tools", folder / "tools")
        entries.append(f"{side} {key} {job}\n")
        target = run / "checkpoints/epoch.ckpt"
        target.parent.mkdir()
        target.write_text(run.name)
        target.with_name("last.ckpt").symlink_to(target.name)
        path = run / "verified.json"
        write(path, driver.panel.graph.read(path) | dict(sha256=rerun.sha(target)))
    (root / "submission/ids").write_text("".join(entries))
    return root


class ExtraPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        setup(stage)
        for n in ("srun", "sbatch", "stub.py"):
            p = stage / n
            p.write_text(
                p.read_text().replace("stack_receive_quality", "stack_extra_quality")
            )
        ref = reference((stage / driver.REFERENCE).parents[2], 9310, 5)
        (ref[1] / "runtime-8399.sha256").write_bytes(
            (stage / "env/runtime-8399.sha256").read_bytes()
        )
        stamp(ref[1])
        cls.smoke, _ = index_fixture.smoke(stage, ref)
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
            else (HERE / "gate_pair.py").read_bytes(),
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
            (("control", "indexed"), ("unfused", "gated")),
            ((9459, 9460), (9472, 9473)),
            strict=True,
        ):
            self.assertEqual(tuple(pair[role + "_job"] for role in roles), jobs)
            self.assertEqual([r["seed"] for r in pair["per_seed"]], list(range(5)))
            for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
                self.assertAlmostEqual(row["delta"], 0.001)
                self.assertEqual(row[roles[1]] - row[roles[0]], row["delta"])

    def test_pins(self):
        manifest = driver.panel.graph.read(self.out / "manifest.json")
        self.assertEqual(manifest["driver"], rerun.sha(HERE / "stack_extra_quality.py"))
        self.assertEqual(
            manifest["comparisons"],
            [
                rerun.sha(HERE / name)
                for name in ("stack_index_pair.py", "gate_pair.py")
            ],
        )
        self.assertEqual(
            manifest["launchers"], [driver.index_pair.RANK, rerun.GATE_RANK]
        )
        hashes = self.out / "runner.sha256"
        self.assertEqual(rerun.sha(hashes), (self.out / "argument").read_text().strip())
        lines = hashes.read_text().splitlines()
        self.assertEqual(len(lines), len(FILES) + 20)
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
        for j in (9459, 9460, 9472, 9473):
            self.assertNotEqual(self.local("submit", FAILED=str(j)).returncode, 0)
        self.assertEqual(set(self.first.parent.iterdir()), before)
        with replaced(self.second / "submission/ids", "9473", "9472"):
            self.assertNotEqual(self.local("check").returncode, 0)
        self.assertIn(
            "#SBATCH --time=01:00:00", SCRIPT.with_suffix(".sbatch").read_text()
        )

    def test_changed_inputs(self):
        slot = driver.panel.folder(self.out, 2, "candidate", 4)
        indexed = compare_runs.attempt(self.first, "candidate", "candidate-index")
        gated = compare_runs.attempt(self.second, "candidate", "candidate-gated")
        for path, old, new in (
            (
                self.out / TOOLS / "gate_pair.py",
                "import sys",
                "import sys  # changed",
            ),
            (
                indexed / "tools/stack_index_pair_rank.py",
                "import sys",
                "import sys  # changed",
            ),
            (
                indexed / "job",
                "exec python scripts/openbind/profiling/stack_index_pair_rank.py",
                "exec true",
            ),
            (self.smoke / "prefix.json", '"matched": 40', '"matched": 39'),
            (gated / "rank-0/gate-coverage.json", '"step": 400', '"step": 401'),
            (
                self.first
                / "baseline/runs/compare-turbo-768-9459/checkpoints/epoch.ckpt",
                "9459",
                "9460",
            ),
            (slot / "scores.json", '"seed": 4', '"seed": 2'),
            (slot / "checked.json", '"quality_job": 9500', '"quality_job": 9501'),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                result = self.export()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr.strip(), "Index/gate panel verification failed"
                )
