"""Synthetic seed-43 timing receipts, scheduler and ten-slot evaluator rehearsal."""

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack_seed_quality as driver
from scripts.openbind.profiling.stack_adds_pair_prepare import adapt
from scripts.openbind.profiling.stack_index_pair_prepare import _replace
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_adds_pair import prepare
from scripts.openbind.profiling.test_stack_receive_quality import TOOLS, setup

HERE = Path(__file__).parent
JOBS = (9700, 9701)
PARENT = 9636
ARGS = tuple(map(str, JOBS))
SCRIPT = TOOLS / "stack_seed_quality.sh"
BATCH = SCRIPT.with_suffix(".sbatch")
FILES = [
    TOOLS / f"{n}.py"
    for n in (
        "stack_seed_quality",
        "zip_quality",
        "zip_results",
        "zip_compare",
        "zip_replay",
    )
] + [BATCH]

# The actual timing reader has its own tests. Keep this fixture independent
# of the private parent and staged campaign and exercise the public interface.
READER = """
import json
KEYS = ("candidate-adds-original", "candidate-adds-fused")
ENTRY = "stack_adds_pair_rank.py"
def validate_plan(plan):
    if plan["train_seed"] != 43 or plan["stop"] != 400:
        raise ValueError
def extract(root, original, fused):
    if (original, fused) != (9700, 9701):
        raise ValueError
    return json.loads((root / "fixture.json").read_bytes())
"""


def example():
    result = dict(
        train_seed=43,
        audit384_job=9634,
        audit_job=9635,
        parent_job=PARENT,
        receiver_loop=True,
        world_size=8,
        crop=768,
        reference_job=JOBS[0],
        dispatch_reference=9310,
        smoke_job=9513,
        depth=8,
        updates=200,
        timed_updates=180,
        comparison=dict(
            matched_samples=1600,
            matched_rank_heights=1600,
            matched_replay_ranks=8,
            compiled_calls_per_run=51200,
            graphs_per_rank=1,
            lr_updates=200,
        ),
    )
    for job, role in zip(JOBS, driver.ROLES, strict=True):
        result[role] = dict(
            job=job,
            first_clip_calls=1,
            receiver=dict(warmup=dict(deliveries=160), timed=dict(deliveries=1440)),
            coverage=dict(
                ranks=8,
                updates=200,
                rank_updates=1600,
                forward=38400,
                recompute=38400,
                original=0,
                fused=0,
                strided=0,
                contiguous=0,
            ),
        )
        result[role]["coverage"][role] = 76800
    return result


def campaign(stage):
    root = stage / "profiling/repeat-00000001"
    plan = prepare(root, receiver_pair=True, receiver_loop=True)
    plan.update(nodes=1, per_node=8, train_seed=42)
    adapt(root, plan)
    plan.update(train_seed=43, parent_job=PARENT, audit384_job=9634, audit_job=9635)
    source = stage / "stack_seed_pair.py"
    source.write_text(READER)
    for side in driver.panel.ARMS:
        _replace(root / side, plan, "helpers", {str(TOOLS / source.name): source})
    write(root / "plan.json", plan)
    write(root / "fixture.json", example())
    (root / "submission").mkdir()
    (root / "candidate/plan").mkdir()
    ledger = []
    for job, key in zip(JOBS, driver.KEYS, strict=True):
        ledger.append(f"candidate {key} {job}\n")
        attempt = root / "candidate" / f"turbo-768-off.{job:08d}"
        run = root / "candidate/runs" / f"compare-turbo-768-{job}"
        (attempt / "tools").mkdir(parents=True)
        (root / "candidate/plan" / key).write_text(str(attempt))
        (attempt / "run").write_text(str(run))
        (attempt / "id").write_text(str(job))
        (attempt / "verified").touch()
        entry = "stack_adds_pair_rank.py"
        (attempt / "job").write_text(f"exec python {TOOLS}/{entry}\n")
        shutil.copyfile(
            root / "candidate/src" / TOOLS / entry, attempt / "tools" / entry
        )
        ckpt = run / "checkpoints/epoch.ckpt"
        ckpt.parent.mkdir(parents=True)
        ckpt.write_text(run.name)
        ckpt.with_name("last.ckpt").symlink_to(ckpt.name)
        write(run / "verified.json", dict(sha256=rerun.sha(ckpt)))
        write(run / "summary.json", {})
        write(run / "dispatch.json", {})
        shutil.copyfile(stage / "env/runtime-8399.sha256", run / "runtime-8399.sha256")
    (root / "submission/ids").write_text("".join(ledger))
    for path in (
        stage / f"runs/parent-cueq-384-{PARENT}/verified.json",
        stage / rerun.PHASE_PROBE_REFERENCE / "dispatch.json",
        stage / "profiling/repeat-rXuW5CWZ/plan.json",
        *(
            stage / f"audit-{j}/rank-{r:05d}.jsonl"
            for j in (9634, 9635)
            for r in range(8)
        ),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path, dict(private=True))
    return root


class SeedPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        setup(stage)
        for name, body in {
            "squeue": 'echo "${TEST_PENDING:-}"',
            "scontrol": "[[ $3 == worker-2 ]] || exit 1; echo worker-2",
        }.items():
            path = stage / name
            path.write_text("#!/bin/bash\n" + body + "\n")
            path.chmod(0o700)
        for name in ("srun", "sbatch", "stub.py"):
            path = stage / name
            path.write_text(
                path.read_text().replace("stack_receive_quality", "stack_seed_quality")
            )
        cls.root = campaign(stage)
        cls.snapshot = driver.snapshot(cls.root)
        package = stage / "package"
        (package / TOOLS).mkdir(parents=True)
        for name in (*FILES, SCRIPT):
            shutil.copyfile(HERE.parents[2] / name, package / name)
        path = package / FILES[0]
        path.write_text(path.read_text().replace(driver.SNAPSHOT, cls.snapshot))
        cls.launch = package / SCRIPT
        cls.digest = subprocess.check_output(
            ["bash", cls.launch, "dry", cls.root.name, "worker-2", *ARGS], text=True
        ).split()[-1]
        cls.env = dict(
            PATH=str(stage) + os.pathsep + os.environ["PATH"],
            TEST_PYTHON=sys.executable,
            TEST_JOB="9750",
            SBATCH_GPUS="8",
        )
        cls.script = (
            cls.launch.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        )
        cls.tar = subprocess.check_output(["tar", "cf", "-", *FILES], cwd=package)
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
    def local(cls, action, worker="worker-2", snapshot=None, **env):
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
                snapshot or cls.snapshot,
            ],
            env=cls.env | env,
            capture_output=True,
            input=cls.tar if action == "submit" else b"",
        )

    def export(self, source="baseline"):
        return subprocess.run(
            [sys.executable, "-BS", "-m", driver.__name__, "export"],
            cwd=self.out,
            env=dict(PYTHONPATH=str(self.root / source / "src")),
            capture_output=True,
            text=True,
        )

    def test_pending_placement(self):
        before = set(self.root.parent.iterdir())
        for pending in ("worker-2", "worker-invalid"):
            for action in ("submit", "check"):
                result = self.local(action, TEST_PENDING=pending)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"placement", result.stderr)
        self.assertEqual(set(self.root.parent.iterdir()), before)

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
            "private",
            str(self.stage),
            *driver.panel.quality.PANEL,
        ):
            self.assertNotIn(private, raw)
        row = json.loads(raw)
        self.assertEqual(json.loads(self.export().stdout), row)
        self.assertIs(row["background_delivery"], True)
        self.assertIs(row["receiver_loop"], True)
        for name, expected in dict(
            reference_job=JOBS[0],
            parent_job=PARENT,
            train_seed=43,
            audit384_job=9634,
            audit_job=9635,
            dispatch_reference=9310,
            smoke_job=9513,
            evaluations=10,
            checkpoints=2,
            targets=4,
            quality_job=9750,
        ).items():
            self.assertEqual(row[name], expected)
        (pair,) = row["pairs"]
        self.assertEqual((pair["original_job"], pair["fused_job"]), JOBS)
        self.assertEqual([r["seed"] for r in pair["per_seed"]], list(range(5)))
        for metric in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertAlmostEqual(metric["delta"], 0.001)
            self.assertEqual(metric["delta"], metric["fused"] - metric["original"])

    def test_checks(self):
        before = set(self.root.parent.iterdir())
        self.assertEqual(self.local("check").returncode, 0)
        for j in (9634, 9635, PARENT, *JOBS):
            self.assertNotEqual(self.local("submit", FAILED=str(j)).returncode, 0)
        self.assertNotEqual(self.local("submit", worker="worker-4").returncode, 0)
        for bad in ("unqualified", "a" * 64):
            self.assertNotEqual(self.local("submit", snapshot=bad).returncode, 0)
        self.assertEqual(set(self.root.parent.iterdir()), before)
        hashes = self.out / "runner.sha256"
        self.assertEqual(rerun.sha(hashes), (self.out / "argument").read_text().strip())
        lines = hashes.read_text().splitlines()
        self.assertEqual(len(lines), len(FILES) + 39)
        for row in lines:
            value, path = row.split("  ", 1)
            self.assertEqual(rerun.sha(self.out / path), value)
        text = (self.out / BATCH).read_text()
        self.assertIn("#SBATCH --time=00:39:00", text)
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", text)

    def test_arguments(self):
        for args in (
            ("repeat-ABCDEFGH", "worker-2", "9701", "9700"),
            ("repeat-ABCDEFGH", "worker-2", "9635", "9701"),
            ("repeat-ABCDEFGH", "worker-2", "09700", "9701"),
            ("repeat-ABCDEFGH", "worker-2", "9700", "9700"),
            ("repeat-ABCDEFGH", "worker-2", "9700"),
            ("repeat-ABCDEFGH", "worker-2,worker-3", *ARGS),
            ("../repeat-ABCDEFGH", "worker-2", *ARGS),
        ):
            result = subprocess.run(
                ["bash", self.launch, "dry", *args], capture_output=True
            )
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b"")

    def test_identity(self):
        plan = driver.panel.graph.read(self.root / "plan.json")
        report = example()
        for record in (
            plan,
            report,
            report["comparison"],
            report["original"]["coverage"],
        ):
            for key in record:
                if record is plan and key not in (
                    "audit_job",
                    "train_seed",
                    "nodes",
                    "jobs",
                ):
                    continue
                if key in ("comparison", "original", "fused"):
                    continue
                with self.subTest(key=key), self.assertRaises(ValueError):
                    saved = record[key]
                    try:
                        record[key] = float(saved) if type(saved) is int else None
                        driver.check_workload(plan, report, JOBS)
                    finally:
                        record[key] = saved
        for role in driver.ROLES:
            bad = copy.deepcopy(report)
            bad[role]["first_clip_calls"] = True
            with self.assertRaises(ValueError):
                driver.check_workload(plan, bad, JOBS)

    def test_export_rejects_changed_evidence(self):
        self.assertNotEqual(self.export("candidate").returncode, 0)
        first, last = [
            compare_runs.attempt(self.root, "candidate", k) for k in driver.KEYS
        ]
        scored = driver.panel.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (self.stage / "audit-9635/rank-00007.jsonl", "true", "false"),
            (
                self.stage / rerun.PHASE_PROBE_REFERENCE / "dispatch.json",
                "true",
                "false",
            ),
            (compare_runs.run_path(last) / "dispatch.json", "{}", '{"other": 1}'),
            (self.out / "config", "9700", "9701"),
            (self.root / "plan.json", '"train_seed": 43', '"train_seed": 42'),
            (
                self.root / "fixture.json",
                '"matched_rank_heights": 1600',
                '"matched_rank_heights": 1599',
            ),
            (
                self.root / "fixture.json",
                '"first_clip_calls": 1',
                '"first_clip_calls": 0',
            ),
            (self.root / "submission/ids", "9700", "9699"),
            (self.root / "baseline/preflight/helpers", ".py", ".py.bad"),
            (
                self.root / "candidate/src" / TOOLS / "queue_thread.py",
                "import ",
                "# drift\nimport ",
            ),
            (
                self.root / "baseline/src" / TOOLS / "stack_seed_pair.py",
                "import ",
                "# drift\nimport ",
            ),
            (compare_runs.run_path(first) / "checkpoints/epoch.ckpt", "9700", "9701"),
            (compare_runs.run_path(last) / "checkpoints/epoch.ckpt", "9701", "9700"),
            (first / "job", "exec python", "exec false"),
            (scored / "scores.json", '"seed": 4', '"seed": 3'),
            (scored / "checked.json", '"quality_job": 9750', '"quality_job": 9751'),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                result = self.export()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr.strip(), "Seed-43 quality verification failed"
                )
