"""Rehearse the private two-host panel without a scheduler, network or GPU."""

import inspect
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import (
    compare_runs,
    rerun,
    zip16_receive,
    zip16_receive_prepare,
    zip16_stage,
)
from scripts.openbind.profiling import zip16_quality as driver
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip16_compare import PLAN, arm
from scripts.openbind.profiling.test_zip16_receive import campaign as receiver_campaign
from scripts.openbind.profiling.test_zip_quality import evaluate

HERE = Path(__file__).parent
SCRIPT = HERE / "zip16_quality.sh"
BATCH = SCRIPT.with_suffix(".sbatch")
read = driver.panel.graph.read


def campaign(stage, decoder_first=False, *, bounded=False, name="repeat-ABCDEFGH"):
    if bounded:
        campaign(stage, name=zip16_receive.REFERENCE)
        name = driver.DELIVERY
    root = stage / "profiling" / name
    root.mkdir(parents=True)
    runtime = (stage / "env/runtime-8399.sha256").read_bytes()
    parent = stage / "runs/parent-native-384-8433"
    parent.mkdir(parents=True, exist_ok=True)
    (parent / "runtime-8399.sha256").write_bytes(runtime)
    write(
        parent / "verified.json", dict(global_step=200, next_epoch=1, sha256="a" * 64)
    )
    plan = (
        rerun.prepare(
            root,
            "S01",
            rerun.BASE,
            1,
            zip_wide_12=True,
            zip16_pair=True,
            turbo_runtime=8399,
        )
        | PLAN
    )
    jobs = driver.JOBS
    ledger = "baseline clean-1 9392\ncandidate clean-1 9393\n"
    if decoder_first:
        zip16_stage.decoder_first(root, plan)
        jobs = driver.DECODER_FIRST
        ledger = "candidate clean-1 9468\nbaseline clean-1 9469\n"
    if bounded:
        zip16_receive_prepare.adapt(root, plan, bounded=True)
        jobs = driver.BOUNDED
        runs = iter(receiver_campaign(root, jobs, bounded=True))
    else:
        write(root / "plan.json", plan)
        (root / "submission").mkdir()
        (root / "submission/ids").write_text(ledger)
    stream = zip16_stage.proof(root / "candidate/src")["stream"]
    for side, job in zip(driver.panel.ARMS, jobs, strict=True):
        if bounded:
            folder, run = next(runs)
        else:
            folder, run, _ = arm(root, side, job, 4)
        folder = folder.rename(folder.with_name(f"cueq-384-off.job{job:05d}"))
        (root / side / "plan/clean-1").write_text(str(folder))
        (run / "runtime-8399.sha256").write_bytes(runtime)
        write(run / "summary.json", compare_runs.load_run(run)[0])
        path = run / "checkpoints/last.ckpt"
        path.parent.mkdir()
        path.write_text(run.name)
        proof = run / "verified.json"
        write(proof, read(proof) | dict(sha256=rerun.sha(path)))
        if bounded:
            continue
        # Retain the actual pinned CPU volumes while synthesizing elapsed times.
        for rank in range(16):
            full, prefix, timed = (
                stream[w][side]["volume_by_rank"][rank]
                for w in ("201_400", "221_244", "221_400")
            )
            warm = {k: full[k] - timed[k] for k in full}
            first = {k: warm[k] + prefix[k] for k in full}
            for n, traffic in ((20, warm), (44, first), (200, full)):
                path = folder / "zip-stream" / f"{side}-{rank}-{n}.json"
                write(path, read(path) | traffic)
    return root


def fixture(stage):
    (stage / "pilot.env").write_text('STAGE="$PWD"\n')
    pilot = stage / "pilot.sha256"
    pilot.write_text("test")
    (stage / "pilot.verified").write_text(f"{rerun.sha(pilot)}  pilot.sha256\n")
    (stage / "pilot").mkdir()
    (stage / "pilot/train_pdb_subset.yaml").write_text("fixture")
    for name, code in {
        "python": 'exec "$TEST_PYTHON" -S "$@"',
        "sacct": """if [[ $3 == "${FAILED:-}" ]]; then
    echo 'FAILED|1:0'
else
    echo 'COMPLETED|0:0'
fi""",
        "sinfo": "echo worker-2 gpu:nvidia_h100_80gb_hbm3:8",
        "sbatch": """[[ $1 == --parsable && $2 == -w && $3 == worker-2 ]]
[[ $4 == --chdir="$PWD" ]]
[[ $5 == zip16_quality.sbatch && -z ${SBATCH_GPUS:-} ]]
echo "$6" > argument
echo "${TEST_JOB:-9500}" """,
        "srun": """[[ $1 == -N1 && $2 == -n1 && $3 == --mpi=none ]]
[[ $4 == python && $5 == -B ]]
[[ $6 == zip16_quality.py && $7 == score ]]
echo "$8 $9" >> "$STAGE/order"
exec python -B - "${@:7}" < "$STAGE/stub.py" """,
    }.items():
        path = stage / name
        path.write_text("#!/bin/bash\nset -eu\n" + code + "\n")
        path.chmod(0o700)
    (stage / "stub.py").write_text(
        """import json
from pathlib import Path
import zip16_quality as driver
zq = driver.panel
def write(path, row):
    path.write_text(json.dumps(row))
original = zq.digest
def digest(p):
    return zq.DATASET if Path(p).name == "train_pdb_subset.yaml" else original(p)
zq.digest = digest
"""
        + inspect.getsource(evaluate)
        + "\nzq.quality.evaluate = evaluate\ndriver.main()\n"
    )
    path = stage / "env/runtime-8399.tar"
    path.parent.mkdir()
    with tarfile.open(path, "w") as tar:
        tar.add(stage / "python", arcname="venv/bin/python")
    path.with_suffix(".sha256").write_text(f"{rerun.sha(path)}  {path.name}\n")


class Panel(unittest.TestCase):
    decoder_first = False
    bounded = False
    quality_job = 9500
    jobs = (9392, 9393)
    order = "9392/9393"

    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        fixture(cls.stage)
        cls.root = campaign(cls.stage, cls.decoder_first, bounded=cls.bounded)
        cls.env = os.environ | dict(
            PATH=str(cls.stage) + os.pathsep + os.environ["PATH"],
            TEST_PYTHON=sys.executable,
            TEST_JOB=str(cls.quality_job),
            SBATCH_GPUS="8",
        )
        cli = ["bash", SCRIPT, "dry", cls.root.name, "worker-2"]
        if cls.decoder_first:
            cli.append("--decoder-first")
        if cls.bounded:
            cli.append("--zip16-bounded")
        dry = subprocess.check_output(cli)
        if not dry.decode().startswith(cls.order + ","):
            raise AssertionError(dry)
        cls.digest = dry.decode().split()[-1]
        cls.script = SCRIPT.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        cls.tar = subprocess.check_output(
            [
                "tar",
                "cf",
                "-",
                "zip16_quality.py",
                "zip16_compare.py",
                "zip_quality.py",
                "zip_results.py",
                BATCH.name,
            ],
            cwd=HERE,
        )
        submitted = cls.local("submit")
        if submitted.returncode:
            raise AssertionError(submitted.stderr)
        name, job = submitted.stdout.decode().splitlines()
        cls.out = cls.root.parent / name
        cls.batch = cls.env | dict(
            STAGE=str(cls.stage),
            SLURM_SUBMIT_DIR=str(cls.out),
            SLURM_JOB_ID=job,
            SLURM_NTASKS="1",
            SLURM_JOB_NUM_NODES="1",
            SLURM_GPUS_ON_NODE="1",
            SLURM_CPUS_PER_TASK="8",
            RUNTIME="8399",
        )
        result = cls.worker()
        if result.returncode:
            raise AssertionError([p.read_text() for p in cls.out.glob("failure-*")])

    @classmethod
    def local(cls, action, worker="worker-2", order=None, **env):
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
                order or cls.order,
            ],
            env=cls.env | env,
            capture_output=True,
            input=cls.tar
            if action == "submit"
            else (HERE / "zip16_compare.py").read_bytes(),
        )

    @classmethod
    def worker(cls):
        return subprocess.run(
            ["bash", BATCH.name, (cls.out / "argument").read_text().strip()],
            cwd=cls.out,
            env=cls.batch,
            capture_output=True,
        )

    def export(self):
        if not self.bounded:
            return driver.export(self.out)
        # Import the original 16-rank queue helper in its private snapshot.
        result = self.cli_export("--zip16-bounded")
        if result.returncode:
            self.assertEqual(result.stdout, "")
            self.assertEqual(
                result.stderr.strip(), "Two-host ZIP panel verification failed"
            )
            raise ValueError("Failed to verify receiver")
        return json.loads(result.stdout)

    def cli_export(self, *options):
        return subprocess.run(
            [sys.executable, "-BS", "zip16_quality.py", "export", *options],
            cwd=self.out,
            env=dict(self.env, PYTHONPATH=str(self.root / "candidate/src")),
            capture_output=True,
            text=True,
        )

    def test_verified_export(self):
        self.assertTrue((self.out / "verified").is_file())
        self.assertFalse((self.root / "quality").exists())
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"{side} {seed}" for _, side, seed in driver.QUEUE],
        )
        text = (self.out / "result.json").read_text()
        for marker in (
            "sha256",
            "native",
            self.root.name,
            str(self.stage),
            *driver.panel.quality.PANEL,
        ):
            self.assertNotIn(marker, text)
        result = json.loads(text)
        self.assertEqual(result, self.export())
        self.assertEqual(
            (result["quality_job"], result["cpu_job"]), (self.quality_job, 9372)
        )
        self.assertEqual((result["checkpoints"], result["evaluations"]), (2, 10))
        self.assertEqual(result["targets"], 4)
        self.assertEqual(result["seeds"], list(range(5)))
        if self.decoder_first:
            self.assertIs(result["decoder_first"], True)
        else:
            self.assertNotIn("decoder_first", result)
        (pair,) = result["pairs"]
        if self.bounded:
            self.assertIs(result["zip16_bounded"], True)
            self.assertEqual(result["reference_job"], 9392)
            self.assertEqual((pair["sync_job"], pair["receive_job"]), self.jobs)
            self.assertNotIn("decoder", text)
            for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
                self.assertAlmostEqual(row["delta"], row["receive"] - row["sync"])
        else:
            self.assertNotIn("zip16_bounded", result)
            self.assertNotIn("reference_job", result)
            self.assertEqual((pair["bounded_job"], pair["decoder_job"]), self.jobs)
        # The synthetic evaluator adds job/1000. Reversal must flip its sign.
        expected = (self.jobs[1] - self.jobs[0]) / 1000
        self.assertAlmostEqual(pair["selection"]["delta"], expected)
        self.assertAlmostEqual(pair["rmsd"]["delta"], expected)
        for row in pair["per_seed"]:
            self.assertAlmostEqual(row["delta"], expected)
        self.assertNotEqual(self.worker().returncode, 0)

    def test_guards_and_accounting(self):
        for option in (
            "--gres=gpu:nvidia_h100_80gb_hbm3:1",
            "--time=00:39:00",
            "--no-requeue",
        ):
            self.assertIn(f"#SBATCH {option}\n", BATCH.read_text())
        for name, worker in (
            ("../repeat-12345678", "worker-2"),
            (self.root.name, "worker-1,worker-2"),
        ):
            self.assertEqual(
                subprocess.run(
                    ["bash", SCRIPT, "dry", name, worker], capture_output=True
                ).returncode,
                2,
            )
        before = set(self.root.parent.iterdir())
        self.assertEqual(self.local("check").returncode, 0)
        other = "9392/9393" if self.decoder_first else "9468/9469"
        self.assertNotEqual(self.local("submit", order=other).returncode, 0)
        for job in self.jobs:
            self.assertNotEqual(self.local("submit", FAILED=str(job)).returncode, 0)
        self.assertNotEqual(self.local("submit", worker="worker-3").returncode, 0)
        self.assertEqual(set(self.root.parent.iterdir()), before)

    def test_tamper_detection(self):
        slot = driver.panel.folder(self.out, 1, "baseline", 0)
        for path, old, new in (
            (slot / "scores.json", '"seed": 0', '"seed": false'),
            (slot / "scores.json", '"rasa": 10.0', '"rasa": 1.0'),
            (
                slot / "checked.json",
                f'"quality_job": {self.quality_job}',
                f'"quality_job": {self.quality_job + 1}',
            ),
            (self.root / "submission/ids", str(self.jobs[0]), "9391"),
            (self.root / "plan.json", '"audit_job": 8431', '"audit_job": 8432'),
            (
                self.root / "candidate/src/scripts/openbind/profiling/zip_worker.py",
                'plan["jobs"]',
                'plan["other"]',
            ),
            (
                self.out / "manifest.json",
                f'"analysis_job": {max(self.jobs)}',
                '"analysis_job": 9440',
            ),
        ):
            with (
                self.subTest(file=path.name),
                replaced(path, old, new),
                self.assertRaises(ValueError),
            ):
                self.export()
        extra = self.out / "scores.json"
        extra.touch()
        try:
            with self.assertRaises(ValueError):
                self.export()
        finally:
            extra.unlink()


class DecoderFirst(Panel):
    decoder_first = True
    jobs = (9469, 9468)
    order = "9468/9469"

    def test_order_and_plan_are_bound(self):
        for path, old, new in (
            (self.root / "plan.json", '"decoder_first": true', '"decoder_first": 1'),
            (
                self.root / "submission/ids",
                "candidate clean-1 9468\nbaseline clean-1 9469",
                "baseline clean-1 9469\ncandidate clean-1 9468",
            ),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                self.assertNotEqual(self.local("check").returncode, 0)
                with self.assertRaises(ValueError):
                    driver.manifest(self.out, self.root.name)


class BoundedDelivery(Panel):
    bounded = True
    jobs = (9515, 9516)
    order = "9515/9516"
    quality_job = 9600

    def test_delivery_requires_explicit_option_and_pinned_ledger(self):
        for name, flags in (
            (self.root.name, []),
            (self.root.name, ["--decoder-first"]),
            (self.root.name, ["--decoder-first", "--zip16-bounded"]),
            ("repeat-ABCDEFGH", ["--zip16-bounded"]),
        ):
            command = ["bash", SCRIPT, "dry", name, "worker-2", *flags]
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)
        self.assertNotEqual(self.cli_export().returncode, 0)
        self.assertNotEqual(self.cli_export("--zip16-bound").returncode, 0)
        self.assertEqual(
            (self.out / "config").read_text().split(),
            [self.root.name, rerun.sha(self.root / "plan.json"), "--zip16-bounded"],
        )
        receipts = read(self.out / "manifest.json")
        self.assertEqual(receipts["receiver"], driver.RECEIVER)
        self.assertEqual(receipts["comparison"], driver.COMPARISON)
        for path, old, new in (
            (self.root / "plan.json", '"zip16_bounded": true', '"zip16_bounded": 1'),
            (
                self.root / "submission/ids",
                "baseline clean-1 9515\ncandidate clean-1 9516",
                "candidate clean-1 9516\nbaseline clean-1 9515",
            ),
            (
                self.root / "candidate/src/scripts/openbind/profiling/zip16_receive.py",
                "9392, 9393",
                "9392, 9394",
            ),
            (
                self.root.parent / zip16_receive.REFERENCE / "submission/ids",
                "9392",
                "9391",
            ),
            (
                compare_runs.attempt(self.root, "candidate", "clean-1")
                / "rank-15/receiver.json",
                '"prefetch": 12',
                '"prefetch": 8',
            ),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                self.assertNotEqual(self.local("check").returncode, 0)
                with self.assertRaises(ValueError):
                    self.export()
