"""Exercise the private panel with synthetic receipts and a local stub scheduler."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun, zip_quality
from scripts.openbind.profiling import test_stack_joint_pair as fixture
from scripts.openbind.profiling import test_tpf_slot_share_quality as scheduler
from scripts.openbind.profiling import tpf_tri_pair as timing
from scripts.openbind.profiling import tpf_tri_quality as panel
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_tpf_tri_route import example

NAME = "repeat-1234567a"
JOBS = (98001, 98002)
JOB = "98003"
prefix = panel.prefix


class Trial:
    """Use the actual timing builder with synthetic jobs and no remote actions."""

    SMOKE, UPSTREAM = timing.SMOKE, timing.UPSTREAM
    TIMING, HELPERS = timing.TIMING, timing.HELPERS
    stage = staticmethod(timing.stage)
    validate = staticmethod(timing.validate)

    def prior(self):
        if not self.verified:
            raise ValueError("No smoke")
        timing.prior()


def build(attempt):
    write(
        attempt / "joint-build.json",
        prefix.builder._receipt(prefix.pins(), dict(input=0, output=0), True),
    )


def rows(rank, mode, recycles):
    return [
        dict(rank=rank, step=i, proof=example(n, "joint" if mode == "tiles" else mode))
        for i, n in enumerate(recycles, 201)
    ]


def campaign(stage, trial):
    folder = trial.stage(stage / "checkout")
    code = """
import sys
from pathlib import Path
from scripts.openbind.profiling import rerun, stack_joint_pair as pair
smoke, root = map(Path, sys.argv[1:])
def prepare(directory, **opts):
    directory.mkdir()
    return rerun.prepare(directory, "suite", rerun.BASE, 1, crop=768,
                         experiment="stack-compile", candidate_name="stack-compile",
                         candidate="turbo",
                         turbo_runtime=8399, shared_prefetch=8, **opts)
prepare(smoke, tpf_joint_check=True)
plan=prepare(root,receiver_pair=True)
plan.update(nodes=1,per_node=8,train_seed=42)
pair.adapt(root,plan)
"""
    smoke = stage / "profiling" / trial.UPSTREAM
    root = smoke.parent / NAME
    ref = fixture.campaign((stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5)
    fixture.stamp(ref[1])
    shutil.copyfile(stage / "env/runtime-8399.sha256", ref[1] / "runtime-8399.sha256")
    write(ref[1] / "summary.json", compare_runs.load_run(ref[1])[0])
    subprocess.run(
        [sys.executable, "-BS", "-c", code, smoke, root],
        cwd=folder.parents[2],
        check=True,
    )
    if rerun.sha(root / "candidate/preflight/helpers") != trial.HELPERS:
        raise ValueError("Changed timing helpers")
    base = smoke / "candidate"
    attempt = base / "turbo-768-markers.example"
    run = base / "runs" / f"compare-turbo-768-{trial.SMOKE}"
    for path in (smoke / "submission", base / "plan", attempt, run):
        path.mkdir()
    (smoke / "submission/ids").write_text(f"candidate candidate-smoke {trial.SMOKE}\n")
    (base / "plan/candidate-smoke").write_text(str(attempt))
    (attempt / "id").write_text(str(trial.SMOKE))
    (attempt / "run").write_text(str(run))
    (attempt / "partial-verified").touch()
    (attempt / "config").write_text("turbo 768 markers 202 204 205 0")
    write(attempt / "prefix.json", dict(first=201, last=205, ranks=8, matched=40))
    build(attempt)
    for rank in range(8):
        place = attempt / f"rank-{rank}"
        place.mkdir()
        write(place / "joint-checks.json", rows(rank, "shadow", (1, 3, 1, 2, 1)))
    subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
    )
    ledger = []
    for key, job in zip(fixture.pair.KEYS, JOBS, strict=True):
        ledger.append(f"candidate {key} {job}\n")
        with patch.multiple(fixture, build=build, example=rows):
            _, run = fixture.arm(root, ref, key, job, 4)
        ckpt = run / "checkpoints/epoch.ckpt"
        ckpt.parent.mkdir()
        ckpt.write_text(run.name)
        ckpt.with_name("last.ckpt").symlink_to(ckpt.name)
        receipt = run / "verified.json"
        write(receipt, json.loads(receipt.read_bytes()) | dict(sha256=rerun.sha(ckpt)))
    (root / "submission/ids").write_text("".join(ledger))
    result = subprocess.check_output(
        [
            sys.executable,
            "-BS",
            "-m",
            "scripts.openbind.profiling.stack_joint_pair",
            *map(str, JOBS),
        ],
        cwd=root,
        env=dict(PYTHONPATH="candidate/src"),
    )
    trial.verified = True
    trial.report = json.loads(result)
    return root


class Quality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        cls.enterClassContext(patch.object(prefix, "pins", return_value=prefix.pins()))
        with patch.object(scheduler, "panel", panel):
            scheduler.scheduler(stage)
        trial = cls.trial = Trial()
        cls.root = campaign(stage, trial)
        out = cls.snapshot = stage / "snapshot"
        out.mkdir()
        cls.digest = panel.stage(out, NAME, trial.report, trial).split()[-1]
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

    def test_pins_and_order(self):
        source = (self.snapshot / panel.SCRIPT).read_text()
        self.assertNotIn("ssh ", source)
        self.assertNotRegex(source, r"\b9571\b")
        self.assertIn(self.digest, source)
        self.assertIn(self.trial.HELPERS, source)
        self.assertIn(rerun.sha(self.root / "plan.json"), source)
        for path in (panel.READER, panel.RANK, panel.TIMING, *prefix.ADAPTERS):
            self.assertIn(
                rerun.sha(self.root / "baseline/src" / panel.TOOLS / path), source
            )
        for text in prefix.pins().values():
            self.assertIn(text, source)
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [
                f"1 {side} {seed}"
                for seed in range(5)
                for side in ("baseline", "candidate")
            ],
        )
        record = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(record["training"], [self.trial.report])
        for i, role in enumerate(("original", "tiles")):
            coverage = record["coverage"][role]
            for window, calls in (("warmup", 60736), ("timed", 510848)):
                proof = coverage[window]
                self.assertEqual(proof["forward"], calls)
                self.assertEqual(proof["joint_forward"], i * calls)
                self.assertEqual(proof["outgoing"], calls // 2)
                self.assertEqual(proof["stock64_forward"], calls // 104 * 16)
                self.assertEqual(proof["checked_forward"], 0)
                self.assertNotIn("joint_backward", proof)

    def test_launcher(self):
        job = (self.snapshot / panel.SCRIPT.with_suffix(".sbatch")).read_text()
        self.assertIn("#SBATCH --time=00:39:00", job)
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", job)
        args = ["bash", self.snapshot / panel.SCRIPT, "dry", NAME]
        for worker in ("worker-11", "", "worker-2 --exclusive"):
            result = subprocess.run([*args, worker], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
        for path, old, new in (
            ("timing.json", '"smoke_job": 9712', '"smoke_job": 9571'),
            (panel.SCRIPT.with_suffix(".sbatch"), "00:39:00", "00:40:00"),
            (panel.TOOLS / "zip_quality.py", "import ", "# change\nimport "),
        ):
            with self.subTest(file=path), replaced(self.snapshot / path, old, new):
                result = subprocess.run([*args, "worker-0"], capture_output=True)
                self.assertNotEqual(result.returncode, 0)

    def test_read(self):
        self.assertEqual(self.local("check").returncode, 0)
        result = self.local("read")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual((report["quality_job"], report["smoke_job"]), (int(JOB), 9712))
        self.assertEqual((report["checkpoints"], report["evaluations"]), (2, 10))
        self.assertEqual(report["seeds"], list(range(5)))
        (pair,) = report["pairs"]
        self.assertEqual((pair["original_job"], pair["tiles_job"]), JOBS)
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertEqual(row["delta"], row["tiles"] - row["original"])
        for private in (str(self.stage), "sha256", NAME, *zip_quality.quality.PANEL):
            self.assertNotIn(private, result.stdout.decode())

    def test_refuse(self):
        trial = self.trial
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for changes in ({"verified": False}, {"HELPERS": "a" * 64}):
            with patch.multiple(trial, **changes), self.assertRaises(ValueError):
                panel.stage(root, NAME, trial.report, trial)
        for data in (
            dict(smoke_job=9571),
            dict(tiles=dict(job=JOBS[0])),
            dict(comparison={}),
        ):
            with self.assertRaises(ValueError):
                panel.stage(root, NAME, trial.report | data, trial)
        # A one-ULP change must fail before cross-interpreter score checks.
        rounded = trial.report | {
            "comparison": trial.report["comparison"] | {"speedup": 1.0000000000000002}
        }
        with (
            patch.object(trial, "validate", return_value=rounded),
            self.assertRaisesRegex(ValueError, "Changed timing"),
        ):
            panel.stage(root, NAME, trial.report, trial)
        self.assertEqual(list(root.iterdir()), [])
        before = set(self.root.parent.iterdir())
        for changes in (
            dict(PENDING="worker-2"),
            dict(FAILED=str(JOBS[0])),
            dict(FAILED=str(JOBS[1])),
        ):
            self.assertNotEqual(self.local("submit", **changes).returncode, 0)
        self.assertEqual(before, set(self.root.parent.iterdir()))
        self.assertNotEqual(self.local("read", GPUS="2").returncode, 0)
        self.assertNotEqual(self.local("read", job="98004").returncode, 0)

    def test_tamper(self):
        trial = compare_runs.attempt(self.root, "candidate", fixture.pair.KEYS[1])
        scores = zip_quality.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (self.root / "submission/ids", "98002", "98001"),
            (self.root.parent / self.trial.UPSTREAM / "submission/ids", "9712", "9571"),
            (trial / "rank-7/joint-counts.json", '"outgoing": 156', '"outgoing": 155'),
            (trial / "joint-build.json", prefix.pins()["input"], "a" * 64),
            (compare_runs.run_path(trial) / "checkpoints/epoch.ckpt", "98002", "98001"),
            (self.out / "timing.json", '"smoke_job": 9712', '"smoke_job": 9571'),
            (self.out / "result.json", JOB, "98004"),
            (scores / "scores.json", '"seed": 4', '"seed": 3'),
        ):
            with self.subTest(file=path), replaced(path, old, new):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
