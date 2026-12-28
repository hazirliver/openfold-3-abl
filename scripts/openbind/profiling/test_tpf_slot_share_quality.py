"""Local rehearsal with two synthetic 200-update runs and ten stub scores."""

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
from scripts.openbind.profiling import test_stack_receive_quality as scores
from scripts.openbind.profiling import test_tpf_slot_pair as fixture
from scripts.openbind.profiling import tpf_slot_share_quality as panel
from scripts.openbind.profiling.test_graph_depth import replaced, write

training = panel.training
NAME = "repeat-z3V782Xc"
JOB = "98000"


def diagnostic(stage, spec):
    job, name, mode, file, last, *_ = spec
    root = stage / "profiling" / name
    (root / "submission").mkdir(parents=True)
    (root / "submission/ids").write_text(f"candidate candidate-{mode} {job}\n")
    (root / "run_pair.sh").write_text("stub")
    manifests = {}
    for side in ("baseline", "candidate"):
        (root / side / "src").mkdir(parents=True)
        (root / side / "preflight").mkdir()
        for key in ("core", "helpers"):
            path = root / side / "preflight" / key
            path.touch()
            manifests[f"{side}/{key}"] = rerun.sha(path)
    plan = root / "plan.json"
    write(
        plan, dict(manifests=manifests, launcher_sha256=rerun.sha(root / "run_pair.sh"))
    )
    base = root / "candidate"
    attempt = base / "attempt"
    attempt.mkdir()
    (base / "plan").mkdir()
    (base / "plan" / f"candidate-{mode}").write_text(str(attempt))
    run = base / "runs" / f"compare-turbo-768-{job}"
    run.mkdir(parents=True)
    (attempt / "run").write_text(str(run))
    (attempt / "id").write_text(str(job))
    (attempt / "partial-verified").touch()
    write(
        attempt / "prefix.json",
        dict(first=201, last=last, ranks=8, matched=8 * (last - 200)),
    )
    digest = hashlib.sha256()
    for rank in range(8):
        path = attempt / f"rank-{rank}" / file
        path.parent.mkdir()
        write(path, dict(rank=rank, job=job))
        digest.update(rerun.sha(path).encode())
    return (*spec[:5], rerun.sha(plan), digest.hexdigest())


def scheduler(stage):
    scores.setup(stage)
    for name in ("sbatch", "srun", "stub.py"):
        path = stage / name
        path.write_text(path.read_text().replace("stack_receive_quality", panel.NEW))
    for command, body in {
        "squeue": 'echo "${PENDING:-}"',
        "scontrol": 'echo "$3"',
        "sacct": """if [[ $1 == -nXP ]]; then
    echo "$3|COMPLETED|0:0|8|1|39|96G|cpu=8,gres/gpu=$GPUS"
elif [[ $3 == "$FAILED" ]]; then
    echo 'FAILED|1:0'
else
    echo 'COMPLETED|0:0'
fi""",
    }.items():
        path = stage / command
        path.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
        path.chmod(0o700)


def campaign(stage):
    ref = scores.reference((stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5)
    fixture.stamp(ref[1])
    shutil.copyfile(stage / "env/runtime-8399.sha256", ref[1] / "runtime-8399.sha256")
    write(ref[1] / "summary.json", compare_runs.load_run(ref[1])[0])
    with (
        patch.object(training, "SMOKE", diagnostic(stage, training.SMOKE)),
        patch.object(training, "PROFILE", diagnostic(stage, training.PROFILE)),
    ):
        tools = training.stage(stage / "checkout")
    root = stage / "profiling" / NAME
    root.mkdir()
    subprocess.run(
        [sys.executable, "-BS", "-c", fixture.BUILD, str(root)],
        cwd=tools.parents[2],
        check=True,
    )
    subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
    )
    ledger = []
    for i, (key, job) in enumerate(zip(fixture.pair.KEYS, fixture.JOBS, strict=True)):
        ledger.append(f"candidate {key} {job}\n")
        dry = compare_runs.attempt(root, "candidate", key)
        folder, run = fixture.arm(root, ref, key, job, 5 - i)
        shutil.copyfile(dry / "job", folder / "job")
        shutil.copytree(dry / "tools", folder / "tools", dirs_exist_ok=True)
        if i:
            for rank in range(8):
                path = folder / f"rank-{rank}/slot-counts.json"
                rows = json.loads(path.read_bytes())
                for row in rows:
                    proof = row["proof"]
                    proof.update(storage_rebindings=proof["copy_count"], copy_count=0)
                write(path, rows)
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
            "scripts.openbind.profiling.tpf_slot_pair",
            *map(str, fixture.JOBS),
        ],
        cwd=root,
        env=dict(PYTHONPATH="baseline/src"),
    )
    return root, json.loads(result)


class Quality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        scheduler(stage)
        root, cls.report = campaign(stage)
        cls.root = root
        out = stage / "snapshot"
        out.mkdir()
        # Only these three hashes vary when replacing the archived diagnostics.
        with patch.multiple(
            panel,
            PLAN=rerun.sha(root / "plan.json"),
            HELPERS=rerun.sha(root / "candidate/preflight/helpers"),
            READER=rerun.sha(root / "candidate/src" / panel.TOOLS / "tpf_slot_pair.py"),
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
        submitted = cls.local("submit")
        if submitted.returncode:
            raise AssertionError(submitted.stderr)
        folder, job = submitted.stdout.decode().splitlines()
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

    def test_original_pins(self):
        checkout = training.stage(self.stage / "pristine")
        root = self.stage / "pristine-plan"
        root.mkdir()
        subprocess.run(
            [sys.executable, "-BS", "-c", fixture.BUILD, str(root)],
            cwd=checkout.parents[2],
            check=True,
        )
        self.assertEqual(rerun.sha(root / "plan.json"), panel.PLAN)
        self.assertEqual(rerun.sha(checkout / "tpf_slot_pair.py"), panel.READER)
        for side in ("baseline", "candidate"):
            self.assertEqual(
                rerun.sha(root / side / "preflight/helpers"), panel.HELPERS
            )

    def test_read(self):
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
        report = json.loads(result.stdout)
        self.assertEqual(
            (report["quality_job"], report["smoke_job"], report["window_job"]),
            (int(JOB), 9675, 9677),
        )
        self.assertEqual(
            (report["checkpoints"], report["evaluations"], report["targets"]),
            (2, 10, 4),
        )
        self.assertEqual(report["seeds"], list(range(5)))
        (pair,) = report["pairs"]
        self.assertEqual((pair["original_job"], pair["restore_job"]), fixture.JOBS)
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertEqual(row["delta"], row["restore"] - row["original"])
        for private in (
            str(self.stage),
            "checkpoint_sha256",
            "direct",
            *zip_quality.quality.PANEL,
        ):
            self.assertNotIn(private, result.stdout.decode())
        record = json.loads((self.out / "manifest.json").read_bytes())
        for k, n in (("warmup", 9600), ("timed", 86400)):
            self.assertEqual(record["coverage"]["original"][k]["restored"], 0)
            trial = record["coverage"]["restore"][k]
            self.assertEqual(
                (
                    trial["restored"],
                    trial["released"],
                    trial["copy_count"],
                    trial["storage_rebindings"],
                ),
                (n, n, 0, 3 * n),
            )

    def test_refuse(self):
        jobs = fixture.JOBS
        report = self.report
        for data, changes in (
            (report, dict(smoke_job=9668, window_job=9672)),
            (report["restore"], dict(job=jobs[0])),
            (report["comparison"], dict(matched_replay_ranks=7)),
            (report["restore"]["coverage"], dict(copy_count=1)),
            (report["restore"]["coverage"], dict(storage_rebindings=287999)),
        ):
            with patch.dict(data, changes), self.assertRaises(ValueError):
                panel.qualification(report)
        folders = set(self.root.parent.iterdir())
        for changes in (
            dict(PENDING="worker-2"),
            dict(FAILED=str(jobs[0])),
            dict(FAILED=str(jobs[1])),
        ):
            self.assertNotEqual(self.local("submit", **changes).returncode, 0)
        self.assertEqual(folders, set(self.root.parent.iterdir()))
        self.assertNotEqual(self.local("read", GPUS="2").returncode, 0)
        self.assertNotEqual(self.local("read", job="98001").returncode, 0)

    def test_tamper(self):
        trial = compare_runs.attempt(self.root, "candidate", fixture.pair.KEYS[1])
        scores = zip_quality.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (self.root / "submission/ids", "9701", "9700"),
            (self.root.parent / training.SMOKE[1] / "submission/ids", "9675", "9668"),
            (
                self.root.parent
                / training.PROFILE[1]
                / "candidate/attempt/rank-7"
                / training.PROFILE[3],
                "9677",
                "9672",
            ),
            (
                trial / "rank-7/slot-counts.json",
                '"storage_rebindings": 180',
                '"storage_rebindings": 179',
            ),
            (compare_runs.run_path(trial) / "checkpoints/epoch.ckpt", "9701", "9700"),
            (self.out / "timing.json", '"window_job": 9677', '"window_job": 9672'),
            (self.out / "result.json", "98000", "98001"),
            (scores / "scores.json", '"seed": 4', '"seed": 3'),
        ):
            with self.subTest(file=path), replaced(path, old, new):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
