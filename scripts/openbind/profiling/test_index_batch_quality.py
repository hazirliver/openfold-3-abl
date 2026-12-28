"""Check the private index panel with real readers and a local stub scheduler."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun, zip_quality
from scripts.openbind.profiling import index_batch_pair as timing
from scripts.openbind.profiling import index_batch_quality as panel
from scripts.openbind.profiling import test_index_batch_pair as training
from scripts.openbind.profiling import test_tpf_slot_share_quality as scheduler
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_placement_reader import campaign as reference

NAME = "repeat-1234567a"
JOBS = (9900, 9901)
JOB = "9902"


def campaign(stage):
    checkout = timing.stage(stage / "checkout")
    training.fixture(checkout)
    attempt, run, obs = reference(
        (stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5
    )
    shutil.copyfile(stage / "env/runtime-8399.sha256", run / "runtime-8399.sha256")
    # Spread the 810930 eligible tokens over 180 updates of the synthetic 9310 run.
    n, remainder = divmod(810930, 180 * 8)
    counts = [
        [n + (0 <= 8 * (i - 20) + r < remainder) for r in range(8)] for i in range(200)
    ]
    for r in range(8):
        path = run / f"metrics/rank-{r:05d}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row, batch in zip(rows[1:-2], counts, strict=True):
            row["microbatches"][0]["valid_tokens"] = batch[r]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write(run / "summary.json", compare_runs.load_run(run)[0])
    audit = attempt / "audit.json"
    data = json.loads(audit.read_bytes())
    data["epochs"][1]["input_hashes"]["valid_tokens"] = hashlib.sha256(
        json.dumps(counts).encode()
    ).hexdigest()
    write(audit, data)
    root = stage / "profiling" / NAME
    code = r"""
import sys, shutil, subprocess, json
from pathlib import Path
import scripts.openbind.profiling as package
package.__path__.append(sys.argv[1])
from scripts.openbind.profiling import test_stack_index_pair as f
from scripts.openbind.profiling import compare_runs, rerun
root, *ref = map(Path, sys.argv[2:])
f.smoke(root.parents[1], ref)
f.adapt(root, f.prepare(root))
subprocess.run(["bash","run_pair.sh","dry"], cwd=root, capture_output=True, check=True)
ledger = []
for i, (key, job) in enumerate(zip(f.pair.KEYS, f.JOBS, strict=True)):
    side = f.pair.side(key)
    dry = compare_runs.attempt(root, side, key)
    folder, run, _ = f.arm(root, ref, key, job, 5-i)
    shutil.copyfile(dry / "job", folder / "job")
    shutil.copytree(dry / "tools", folder / "tools", dirs_exist_ok=True)
    ckpt = run / "checkpoints/epoch.ckpt"
    ckpt.parent.mkdir()
    ckpt.write_text(run.name)
    ckpt.with_name("last.ckpt").symlink_to(ckpt.name)
    receipt = run / "verified.json"
    f.write(receipt, f.pair.read(receipt) | dict(sha256=rerun.sha(ckpt)))
    ledger.append(f"{side} {key} {job}\n")
(root / "submission/ids").write_text("".join(ledger))
print(json.dumps(f.pair.extract(root, *f.JOBS),allow_nan=False))
"""
    report = subprocess.check_output(
        [sys.executable, "-BS", "-c", code, rerun.HERE, root, attempt, run, obs],
        cwd=checkout.parents[2],
    )
    return root, json.loads(report)


class PanelHarness:
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        out = cls.snapshot = stage / "snapshot"
        cls.digest = cls.prepare(stage, out).split()[-1]
        cls.script = (
            (out / panel.SCRIPT)
            .read_text()
            .split("<<'REMOTE'\n")[1]
            .split("\nREMOTE\n")[0]
        )
        cls.archive = subprocess.check_output(
            ["tar", "cf", "-", panel.TOOLS, "timing.json"], cwd=out
        )
        cls.env = dict(
            PATH=f"{stage}:/usr/bin:/bin",
            TEST_PYTHON=sys.executable,
            TEST_JOB=JOB,
            SBATCH_GPUS="8",
            FAILED="",
            GPUS="1",
        )
        submitted = cls.local("submit")
        if submitted.returncode:
            raise AssertionError(submitted.stderr)
        folder, job = submitted.stdout.decode().splitlines()
        cls.out = cls.root.parent / folder
        worker = dict(
            cls.env,
            STAGE=str(stage),
            RUNTIME="8399",
            SLURM_NTASKS="1",
            SLURM_JOB_NUM_NODES="1",
            SLURM_CPUS_PER_TASK="8",
            SLURM_JOB_ID=job,
            SLURM_SUBMIT_DIR=str(cls.out),
        )
        args = [
            "bash",
            panel.SCRIPT.with_suffix(".sbatch"),
            (cls.out / "argument").read_text().strip(),
        ]
        result = subprocess.run(args, cwd=cls.out, env=worker)
        if result.returncode:
            raise AssertionError([p.read_text() for p in cls.out.glob("failure-*")])

    @classmethod
    def local(cls, action, job=JOB, **env):
        # Only the script body runs, using local stub commands without SSH.
        return subprocess.run(
            [
                "bash",
                "-c",
                cls.script,
                "bash",
                cls.stage,
                NAME,
                cls.out.name if action == "read" else "worker-2",
                action,
                cls.digest,
                job,
            ],
            input=cls.archive if action == "submit" else b"",
            env=cls.env | env,
            capture_output=True,
        )


class RepeatGuards(unittest.TestCase):
    def test_seed43_guards(self):
        shell = (rerun.HERE / panel.NAMES[0]).read_text()
        driver = (rerun.HERE / panel.NAMES[1]).read_text()
        stamp = "a" * 64
        launcher = panel.launcher(shell, stamp, seed43=True)
        evaluator = panel.driver(driver, seed43=True)
        self.assertNotIn("first_index_groups", panel.launcher(shell, stamp))
        self.assertNotIn("first_index_groups", panel.driver(driver))
        for source, row, slot in (
            (launcher, "result[role]", "i"),
            (evaluator, "arm", "slot"),
        ):
            expression = panel._repeat_guard(row, slot)
            self.assertEqual(source.count(expression), 1)
            check = eval(f"lambda result, role, i, arm, slot: {expression}")
            for i, role in enumerate(("control", "indexed")):
                arm = dict(
                    first_index_calls=24 * i,
                    first_batch_checks=12 * i,
                    first_index_groups=12,
                    first_index_completed=1,
                    first_index_splits=24,
                )
                self.assertTrue(check({role: arm}, role, i, arm, i))
                for key, count in arm.items():
                    for wrong in (count + 1, float(count), None):
                        with self.subTest(row=row, role=role, key=key, wrong=wrong):
                            bad = arm | {key: wrong}
                            self.assertFalse(check({role: bad}, role, i, bad, i))


class IndependentSchedule(PanelHarness, unittest.TestCase):
    @classmethod
    def prepare(cls, stage, out):
        from scripts.openbind.profiling import index_batch_seed as seed
        from scripts.openbind.profiling import test_index_batch_seed_replay as replay

        with patch.object(scheduler, "panel", panel):
            cls.root, cls.report = replay.campaign(stage, scheduler=scheduler.scheduler)
        out.mkdir()

        def mock_build(root):
            # Supply only the synthetic helper manifests, plans and worker code.
            for side in ("baseline", "candidate"):
                shutil.copytree(cls.root / side / "src", root / side / "src")
            shutil.copyfile(cls.root / "plan.json", root / "plan.json")
            return json.loads((root / "plan.json").read_bytes())

        with (
            patch.object(seed, "build", mock_build),
            patch.object(timing, "REPEAT_PARENT", cls.report["parent_job"]),
        ):
            return panel.stage(out, NAME, cls.report, seed43=True)

    def test_repeat(self):
        result = self.local("read")
        self.assertEqual(result.returncode, 0, result.stderr)
        header = json.loads(result.stdout)
        for k in (
            "reference_job",
            "dispatch_reference",
            "parent_job",
            "train_seed",
            "audit384_job",
            "audit_job",
            "smoke_job",
        ):
            self.assertEqual(header[k], self.report[k])
        self.assertEqual(header["evaluations"], 10)
        (row,) = header["pairs"]
        self.assertEqual((row["control_job"], row["indexed_job"]), JOBS)
        self.assertEqual(len(row["per_seed"]), 5)

    def test_reject_stale_parent(self):
        with replaced(self.root / "plan.json", '"train_seed": 43', '"train_seed": 42'):
            self.assertNotEqual(self.local("check").returncode, 0)
            self.assertNotEqual(self.local("read").returncode, 0)


class Quality(PanelHarness, unittest.TestCase):
    @classmethod
    def prepare(cls, stage, out):
        with patch.object(scheduler, "panel", panel):
            scheduler.scheduler(stage)
        cls.root, cls.report = campaign(stage)
        out.mkdir()
        return panel.stage(out, NAME, cls.report)

    def test_endpoints(self):
        script = (self.snapshot / panel.SCRIPT).read_text()
        batch = (self.snapshot / panel.SCRIPT.with_suffix(".sbatch")).read_text()
        self.assertIn("#SBATCH --time=00:39:00", batch)
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", batch)
        self.assertIn('PYTHONPATH="$root/baseline/src"', batch)
        self.assertNotRegex(script, r"\b(9490|9491|9452)\b|optimizer")
        self.assertEqual(rerun.sha(self.root / "plan.json"), panel.PLAN)
        for pin in (
            self.digest,
            panel.PLAN,
            timing.HELPERS,
            timing.REPORT,
            timing.ENTRY,
            timing.live.VERIFIER,
            timing.live.CORE,
        ):
            self.assertIn(pin, script)
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [
                f"1 {side} {seed}"
                for seed in range(5)
                for side in ("baseline", "candidate")
            ],
        )
        manifest = json.loads((self.out / "manifest.json").read_bytes())
        self.assertEqual(manifest["training"], [self.report])
        self.assertEqual(manifest["analysis_job"], JOBS[1])

    def test_read(self):
        self.assertEqual(self.local("check").returncode, 0)
        result = self.local("read")
        self.assertEqual(result.returncode, 0, result.stderr)
        header = json.loads(result.stdout)
        (pair,) = header.pop("pairs")
        self.assertEqual(
            header,
            dict(
                crop=768,
                depth=8,
                world_size=8,
                reference_job=9310,
                smoke_job=9721,
                train_seed=42,
                background_delivery=True,
                checkpoint_step=400,
                checkpoints=2,
                evaluations=10,
                targets=4,
                rollouts=5,
                quality_job=int(JOB),
                seeds=list(range(5)),
            ),
        )
        self.assertEqual((pair["control_job"], pair["indexed_job"]), JOBS)
        self.assertEqual([r["seed"] for r in pair["per_seed"]], list(range(5)))
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertEqual(row["delta"], row["indexed"] - row["control"])
        for private in (str(self.stage), "sha256", NAME, *zip_quality.quality.PANEL):
            self.assertNotIn(private, result.stdout.decode())

    def test_bound_runner(self):
        args = ["bash", self.snapshot / panel.SCRIPT, "dry", NAME]
        for worker in ("worker-11", "", "worker-2 --exclusive"):
            result = subprocess.run([*args, worker], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
        for path, old, new in (
            ("timing.json", '"smoke_job": 9721', '"smoke_job": 9452'),
            (panel.SCRIPT.with_suffix(".sbatch"), "00:39:00", "00:40:00"),
            (panel.TOOLS / "zip_quality.py", "import ", "# change\nimport "),
        ):
            with self.subTest(file=path), replaced(self.snapshot / path, old, new):
                result = subprocess.run([*args, "worker-0"], capture_output=True)
                self.assertNotEqual(result.returncode, 0)

    def test_timing_rejections(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        report = self.report
        for data in (
            dict(smoke_job=9452),
            dict(control=report["control"] | dict(job=9723)),
            dict(indexed=report["indexed"] | dict(first_batch_checks=0)),
            dict(indexed=report["indexed"] | dict(first_index_calls=4)),
            dict(comparison=report["comparison"] | dict(matched_replay_ranks=7)),
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                panel.stage(root, NAME, report | data)
        with (
            patch.object(timing, "prior", return_value=False),
            self.assertRaises(ValueError),
        ):
            panel.stage(root, NAME, report)
        for name in (timing.UPSTREAM, "repeat-../bad00", "repeat-12345678;"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                panel.stage(root, name, report)
        with patch.object(panel, "PANEL", "a" * 64), self.assertRaises(ValueError):
            panel.stage(root, NAME, report)
        self.assertEqual(list(root.iterdir()), [])

    def test_scheduler_rejections(self):
        before = set(self.root.parent.iterdir())
        for changes in (
            dict(PENDING="worker-2"),
            dict(FAILED=str(JOBS[0])),
            dict(FAILED=str(JOBS[1])),
        ):
            with self.subTest(changes=changes):
                self.assertNotEqual(self.local("submit", **changes).returncode, 0)
        self.assertEqual(before, set(self.root.parent.iterdir()))
        self.assertNotEqual(self.local("read", GPUS="2").returncode, 0)
        self.assertNotEqual(self.local("read", job="9999").returncode, 0)

    def test_worker_rejections(self):
        trial = compare_runs.attempt(self.root, "candidate", "candidate-index")
        for path, old, new in (
            (trial / "tools" / timing.RANK, "import ", "#changed\nimport "),
            (trial / "job", "exec python", "echo python"),
        ):
            with self.subTest(path=path), replaced(path, old, new):
                self.assertNotEqual(self.local("check").returncode, 0)

    def test_readback_rejections(self):
        trial = compare_runs.attempt(self.root, "candidate", "candidate-index")
        run = compare_runs.run_path(trial)
        scores = zip_quality.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (self.root / "submission/ids", "9901", "9900"),
            (self.root.parent / timing.UPSTREAM / "submission/ids", "9721", "9452"),
            (self.root / "plan.json", timing.HELPERS, "f" * 64),
            (self.root / "baseline/src" / panel.TOOLS / timing.READER, "9721", "9452"),
            (trial / "tools" / timing.RANK, "import ", "#changed\nimport "),
            (
                run / "dispatch.json",
                '"_checked_index_batch": 4',
                '"_checked_index_batch": 0',
            ),
            (run / "checkpoints/epoch.ckpt", "9901", "9900"),
            (self.out / "timing.json", '"smoke_job": 9721', '"smoke_job": 9452'),
            (self.out / "result.json", JOB, "9999"),
            (scores / "scores.json", '"seed": 4', '"seed": 3'),
        ):
            with self.subTest(file=path), replaced(path, old, new):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
