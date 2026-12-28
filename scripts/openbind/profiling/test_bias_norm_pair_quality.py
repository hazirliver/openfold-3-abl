"""Local 768 bias timing panel with synthetic checkpoints and ten score stubs."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import bias_norm_pair_quality as panel
from scripts.openbind.profiling import bias_norm_timing as timing
from scripts.openbind.profiling import compare_runs, rerun, zip_quality
from scripts.openbind.profiling import test_tpf_slot_pair as fixture
from scripts.openbind.profiling import test_tpf_slot_share_quality as archive
from scripts.openbind.profiling.test_graph_depth import replaced, write

training = panel.training
NAME, JOB = archive.NAME, archive.JOB


def prepare(stage, name):
    folder = training.stage(stage / (name + "-checkout"))
    root = stage / "profiling" / name
    root.mkdir()
    subprocess.run(
        [sys.executable, "-BS", "-c", fixture.BUILD, str(root)],
        cwd=folder.parents[2],
        check=True,
    )
    return root


def campaign(stage):
    ref = archive.scores.reference(
        (stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5
    )
    fixture.stamp(ref[1])
    shutil.copyfile(stage / "env/runtime-8399.sha256", ref[1] / "runtime-8399.sha256")
    write(ref[1] / "summary.json", compare_runs.load_run(ref[1])[0])
    diagnostic = archive.diagnostic(stage, training.DIAGNOSTIC)
    with patch.object(training, "DIAGNOSTIC", diagnostic):
        root = prepare(stage, NAME)
    subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
    )
    ledger = []
    for i, (key, job) in enumerate(zip(training.KEYS, fixture.JOBS, strict=True)):
        ledger.append(f"candidate {key} {job}\n")
        dry = compare_runs.attempt(root, "candidate", key)
        folder, run = fixture.arm(root, ref, key, job, 5 - i)
        shutil.copyfile(dry / "job", folder / "job")
        shutil.copytree(dry / "tools", folder / "tools", dirs_exist_ok=True)
        for rank in range(8):
            rows = [
                dict(
                    rank=rank, step=step, proof=timing._counts(timing.MODES[i], int(n))
                )
                for step, n in enumerate(fixture.SCHEDULES[42], 201)
            ]
            write(folder / f"rank-{rank}/norm-counts.json", rows)
        checkpoint = run / "checkpoints/epoch.ckpt"
        checkpoint.parent.mkdir()
        checkpoint.write_text(run.name)
        checkpoint.with_name("last.ckpt").symlink_to(checkpoint.name)
        path = run / "verified.json"
        write(path, dict(json.loads(path.read_bytes()), sha256=rerun.sha(checkpoint)))
    (root / "submission/ids").write_text("".join(ledger))
    report = subprocess.check_output(
        [
            sys.executable,
            "-BS",
            "-m",
            "scripts.openbind.profiling.bias_norm_pair",
            *map(str, fixture.JOBS),
        ],
        cwd=root,
        env=dict(PYTHONPATH="baseline/src"),
    )
    return root, json.loads(report)


class Quality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        with patch.object(archive, "panel", panel):
            archive.scheduler(stage)
        cls.root, cls.report = campaign(stage)
        root = cls.root
        out = stage / "snapshot"
        out.mkdir()
        # The fixture substitutes a synthetic 9696 campaign. This changes the
        # staged reader and both dependent manifests, checked separately below.
        with patch.multiple(
            panel,
            PLAN=rerun.sha(root / "plan.json"),
            HELPERS=rerun.sha(root / "candidate/preflight/helpers"),
            READER=rerun.sha(root / "candidate/src" / panel.TOOLS / training.READER),
        ):
            cls.digest = panel.build(out, NAME, cls.report).split()[-1]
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
        result = cls.local("submit")
        if result.returncode:
            raise AssertionError(result.stderr)
        folder, job = result.stdout.decode().splitlines()
        cls.out = root.parent / folder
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
        return archive.Quality.local.__func__(cls, action, job, **env)

    def test_pristine(self):
        root = prepare(self.stage, "pristine")
        self.assertEqual(rerun.sha(root / "plan.json"), panel.PLAN)
        for side in ("baseline", "candidate"):
            tools = root / side / "src" / panel.TOOLS
            self.assertEqual(rerun.sha(tools / training.READER), panel.READER)
            self.assertEqual(rerun.sha(tools / training.ENTRY), panel.RANK)
            self.assertEqual(rerun.sha(tools / "receiver_pair.py"), training.RECEIVER)
            self.assertEqual(rerun.sha(tools / "bias_norm_timing.py"), training.TIMING)
            self.assertEqual(
                rerun.sha(root / side / "preflight/helpers"), panel.HELPERS
            )

    def test_report(self):
        self.assertEqual(self.local("check").returncode, 0)
        result = self.local("read")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [
                f"1 {side} {seed}"
                for seed in range(5)
                for side in ("baseline", "candidate")
            ],
        )
        summary = json.loads(result.stdout)
        self.assertEqual(
            (summary["quality_job"], summary["screen_job"], summary["smoke_job"]),
            (int(JOB), 9694, 9696),
        )
        self.assertEqual(
            (
                summary["checkpoints"],
                summary["evaluations"],
                summary["targets"],
                summary["rollouts"],
            ),
            (2, 10, 4, 5),
        )
        self.assertEqual(summary["seeds"], list(range(5)))
        (pair,) = summary["pairs"]
        self.assertEqual((pair["original_job"], pair["direct_job"]), fixture.JOBS)
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertEqual(row["delta"], row["direct"] - row["original"])
        for private in (
            str(self.stage),
            "checkpoint_sha256",
            *zip_quality.quality.PANEL,
        ):
            self.assertNotIn(private, result.stdout.decode())
        manifest = json.loads((self.out / "manifest.json").read_bytes())
        for window, calls, grads in (("warmup", 28032, 7680), ("timed", 235776, 69120)):
            for role, other in (("original", "direct"), ("direct", "original")):
                counts = manifest["coverage"][role][window]
                self.assertEqual(
                    (counts[role], counts[other], counts["backward"]), (calls, 0, grads)
                )

    def test_reject(self):
        first, direct = self.report["original"], self.report["direct"]
        compare = self.report["comparison"]
        for row, changes in (
            (self.report, dict(smoke_job=9690)),
            (direct, dict(job=first["job"])),
            (compare, dict(matched_rank_heights=1599)),
            (compare, dict(graphs_per_rank=True)),
            (compare, dict(speedup=1.1)),
            (compare, dict(throughput_pct=100)),
            (first, dict(seconds_per_update=0)),
            (direct, dict(timed_seconds=1)),
            (direct, dict(timed_valid_tokens=first["timed_valid_tokens"] - 1)),
            (direct["coverage"], dict(direct=263807)),
            (first["coverage"], dict(backward=76799)),
            (direct["receiver"]["timed"], dict(deliveries=1439)),
            (first["checkpoint"], dict(step=399)),
        ):
            with (
                self.subTest(changes=changes),
                patch.dict(row, changes),
                self.assertRaises(ValueError),
            ):
                panel.qualification(self.report)
        before = set(self.root.parent.iterdir())
        for change in (
            dict(PENDING="worker-2"),
            *(dict(FAILED=str(job)) for job in fixture.JOBS),
        ):
            self.assertNotEqual(self.local("submit", **change).returncode, 0)
        self.assertEqual(before, set(self.root.parent.iterdir()))
        self.assertNotEqual(self.local("read", GPUS="2").returncode, 0)
        self.assertNotEqual(self.local("read", job="98001").returncode, 0)

    def test_tamper(self):
        trial = compare_runs.attempt(self.root, "candidate", training.KEYS[1])
        score = zip_quality.folder(self.out, 1, "candidate", 4)
        diag = self.root.parent / training.DIAGNOSTIC[1]
        for file, before, after in (
            (self.root / "submission/ids", "9701", "9700"),
            (diag / "submission/ids", "9696", "9690"),
            (
                diag / "candidate/attempt/rank-7" / training.DIAGNOSTIC[3],
                "9696",
                "9690",
            ),
            (trial / "rank-7/norm-counts.json", '"backward": 48', '"backward": 47'),
            (
                self.root / "baseline/src" / panel.TOOLS / "bias_norm_timing.py",
                "def mixed_norm(",
                "def replaced(",
            ),
            (compare_runs.run_path(trial) / "checkpoints/epoch.ckpt", "9701", "9700"),
            (self.out / "timing.json", '"smoke_job": 9696', '"smoke_job": 9690'),
            (self.out / "result.json", "98000", "98001"),
            (score / "scores.json", '"seed": 4', '"seed": 3'),
        ):
            with self.subTest(file=file), replaced(file, before, after):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
