"""Local end-to-end rehearsal of the GC panel with synthetic receipts."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import zip_gc_quality as driver
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip16_quality import fixture
from scripts.openbind.profiling.test_zip_gc_clean import sample
from scripts.openbind.profiling.test_zip_gc_schedule import example
from scripts.openbind.profiling.test_zip_receive import arm

HERE = Path(__file__).parent
SCRIPT = HERE / "zip_gc_quality.sh"
BATCH = SCRIPT.with_suffix(".sbatch")
FILES = (
    "zip_gc_quality.py",
    "zip_receive_quality.py",
    "zip_quality.py",
    "zip_results.py",
    BATCH.name,
)


def campaign(stage, name, jobs, clean):
    fixture(stage)
    for script in ("sbatch", "srun", "stub.py"):
        path = stage / script
        path.write_text(path.read_text().replace("zip16_quality", "zip_gc_quality"))
    parent = stage / "runs/parent-cueq-384-8051"
    parent.mkdir(parents=True)
    write(
        parent / "verified.json", dict(global_step=200, next_epoch=1, sha256="a" * 64)
    )
    root = stage / "profiling" / name
    root.mkdir(parents=True)
    plan = rerun.prepare(
        root,
        "S01",
        rerun.BASE,
        1,
        turbo_runtime=8399,
        zip_wide_12=True,
        zip_receiver_pair=True,
        zip_gc_schedule=not clean,
        zip_gc_clean=clean,
        receiver_first=jobs[0] > jobs[1],
    )
    write(root / "plan.json", plan | dict(nodes=1, per_node=8, train_seed=42))
    (root / "submission").mkdir()
    order = sorted(enumerate(jobs, 1), key=lambda item: item[1])
    (root / "submission/ids").write_text(
        "".join(f"candidate clean-{k} {job}\n" for k, job in order)
    )
    attempts = []
    for k, job in enumerate(jobs, 1):
        seconds = 6 - k
        attempt, run, _ = arm(root, f"clean-{k}", job, seconds)
        attempts.append(attempt)
        for rank in range(8):
            folder = attempt / f"rank-{rank}"
            if clean:
                write(folder / "gc-counts.json", sample(rank, k == 2))
            else:
                payload, trace = example(rank, k == 2, seconds)
                write(folder / "gc-schedule.json", payload)
                write(folder / "trainer-gc.json", trace)
            if k == 2:
                dest = f"rank-{rank}/receiver.json"
                shutil.copyfile(attempt / dest, attempts[0] / dest)
        (run / "runtime-8399.sha256").write_bytes(
            (stage / "env/runtime-8399.sha256").read_bytes()
        )
        write(run / "summary.json", compare_runs.load_run(run)[0])
        checkpoint = run / "checkpoints/epoch.ckpt"
        checkpoint.parent.mkdir()
        checkpoint.write_text(run.name)
        checkpoint.with_name("last.ckpt").symlink_to(checkpoint.name)
        proof = run / "verified.json"
        write(
            proof, driver.panel.graph.read(proof) | dict(sha256=rerun.sha(checkpoint))
        )
    return root, attempts


class GCPanel(unittest.TestCase):
    clean = False
    name = "repeat-3XqU5YcH"
    jobs = (9457, 9458)
    order = "9457/9458"
    quality_job = 9500

    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, cls.attempts = campaign(cls.stage, cls.name, cls.jobs, cls.clean)
        cls.env = dict(
            PATH=str(cls.stage) + os.pathsep + os.environ["PATH"],
            TEST_PYTHON=sys.executable,
            TEST_JOB=str(cls.quality_job),
            SBATCH_GPUS="8",
        )
        # Both historical panels pin their archived readers. Only the disposable
        # driver and launcher should use the synthetic campaign's current reader.
        panel = cls.stage / "synthetic-panel"
        panel.mkdir()
        reader = rerun.sha(
            cls.root / "candidate/src/scripts/openbind/profiling/zip_receive.py"
        )
        for name in (SCRIPT.name, *FILES):
            text = (HERE / name).read_text()
            if name in (SCRIPT.name, FILES[0]):
                pinned = driver.CLEAN_PANELS.get(cls.name, (None, driver.READER))[1]
                if text.count(pinned) != 1:
                    raise AssertionError("Expected one archived reader pin")
                if cls.name == driver.CONTROL_FIRST:
                    if pinned != reader:
                        raise AssertionError("Expected exact control-first reader")
                else:
                    text = text.replace(pinned, reader)
            (panel / name).write_text(text)
        launcher = panel / SCRIPT.name
        argv = ["bash", launcher, "dry", cls.root.name, "worker-2"]
        if cls.clean:
            argv.append("--clean")
        dry = subprocess.check_output(argv, text=True)
        if not dry.startswith(cls.order + ","):
            raise AssertionError("Incorrect launch order")
        cls.digest = dry.split()[-1]
        cls.script = (
            launcher.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        )
        cls.tar = subprocess.check_output(["tar", "cf", "-", *FILES], cwd=panel)
        submitted = cls.local("submit")
        if submitted.returncode:
            raise AssertionError(submitted.stderr)
        folder, job = submitted.stdout.decode().splitlines()
        cls.out = cls.root.parent / folder
        cls.batch = cls.env | dict(
            STAGE=str(cls.stage),
            SLURM_SUBMIT_DIR=str(cls.out),
            SLURM_JOB_ID=job,
            SLURM_NTASKS="1",
            SLURM_JOB_NUM_NODES="1",
            SLURM_CPUS_PER_TASK="8",
            RUNTIME="8399",
        )
        cls.argument = (cls.out / "argument").read_text().strip()
        if cls.worker(SLURM_GPUS_ON_NODE="2").returncode == 0:
            raise AssertionError("Accepted two GPUs")
        result = cls.worker()
        if result.returncode:
            raise AssertionError([p.read_text() for p in cls.out.glob("failure-*")])

    @classmethod
    def local(cls, action, worker="worker-2", *, order=None, **env):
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
                cls.order if order is None else order,
            ],
            env=cls.env | env,
            capture_output=True,
            input=cls.tar if action == "submit" else b"",
        )

    @classmethod
    def worker(cls, **env):
        return subprocess.run(
            ["bash", BATCH.name, cls.argument],
            cwd=cls.out,
            env=cls.batch | env,
            capture_output=True,
        )

    def export(self):
        return subprocess.run(
            [sys.executable, "-B", "-S", FILES[0], "export"],
            cwd=self.out,
            env=dict(PYTHONPATH=str(self.root / "candidate/src")),
            capture_output=True,
            text=True,
        )

    def test_slots_and_roles(self):
        self.assertTrue((self.out / "verified").is_file())
        self.assertFalse((self.root / "quality").exists())
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [
                f"{side} {seed}"
                for seed in range(5)
                for side in ("baseline", "candidate")
            ],
        )
        text = (self.out / "result.json").read_text()
        for token in (
            "sha256",
            "native",
            "decoder",
            "bounded",
            str(self.stage),
            self.root.name,
            *driver.panel.quality.PANEL,
        ):
            self.assertNotIn(token, text)
        result = json.loads(text)
        self.assertEqual(
            (result["quality_job"], result["cpu_job"]), (self.quality_job, 9330)
        )
        self.assertEqual((result["checkpoints"], result["evaluations"]), (2, 10))
        self.assertEqual(result["seeds"], list(range(5)))
        self.assertEqual((result["targets"], result["rollouts"]), (4, 5))
        self.assertIs(result["gc_schedule"], True)
        self.assertIs(result["background_delivery"], True)
        if self.clean:
            self.assertIs(result["gc_clean"], True)
        else:
            self.assertNotIn("gc_clean", result)
        (pair,) = result["pairs"]
        self.assertEqual((pair["control_job"], pair["scheduled_job"]), self.jobs)
        self.assertEqual([r["seed"] for r in pair["per_seed"]], list(range(5)))
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertAlmostEqual(row["delta"], (self.jobs[1] - self.jobs[0]) / 1000)
            self.assertAlmostEqual(row["scheduled"] - row["control"], row["delta"])
        self.assertEqual(json.loads(self.export().stdout), result)
        self.assertNotEqual(self.worker().returncode, 0)

    def test_launch_pins(self):
        for option in (
            "--gres=gpu:nvidia_h100_80gb_hbm3:1",
            "--time=00:39:00",
            "--no-requeue",
        ):
            self.assertIn(f"#SBATCH {option}\n", BATCH.read_text())
        pins = self.out / "runner.sha256"
        self.assertEqual(self.argument, rerun.sha(pins))
        paths = [self.out / name for name in (*FILES, "config")]
        paths.append(self.root / "plan.json")
        self.assertEqual(
            (self.out / "config").read_text().strip(),
            self.root.name + (" --clean" if self.clean else ""),
        )
        for attempt, job in zip(self.attempts, self.jobs, strict=True):
            paths.append(
                self.root / f"candidate/runs/compare-cueq-384-{job}/verified.json"
            )
            if self.clean:
                paths.extend(attempt / f"rank-{r}/gc-counts.json" for r in range(8))
        self.assertEqual(
            pins.read_text().splitlines(),
            [f"{rerun.sha(p)}  {p.name if p.parent == self.out else p}" for p in paths],
        )

    def test_preflight(self):
        before = set(self.root.parent.iterdir())
        self.assertEqual(self.local("check").returncode, 0)
        for job in self.jobs:
            self.assertNotEqual(self.local("submit", FAILED=str(job)).returncode, 0)
        self.assertNotEqual(self.local("submit", worker="worker-3").returncode, 0)
        tools = self.root / "candidate/src/scripts/openbind/profiling"
        keys = (
            (
                "gc_counts_sha256",
                "receiver_first" if self.jobs[0] > self.jobs[1] else "receiver_sha256",
            )
            if self.clean
            else ("gc_schedule_sha256", "gc_rank_sha256")
        )
        receipt = "gc-counts.json" if self.clean else "gc-schedule.json"
        for path, old, new in (
            (self.root / "submission/ids", str(self.jobs[0]), str(self.jobs[1])),
            (tools / "quality.py", "import os", "# changed"),
            (tools / "zip_receive.py", "import json", "# changed"),
            (self.root / "plan.json", keys[0], "missing"),
            (self.root / "plan.json", keys[1], "missing"),
            (
                self.attempts[1] / "rank-4" / receipt,
                '"scheduled": true',
                '"scheduled": false',
            ),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                self.assertNotEqual(self.local("check").returncode, 0)
        self.assertEqual(set(self.root.parent.iterdir()), before)

    def test_tampering_rejected(self):
        slot = driver.panel.folder(self.out, 1, "candidate", 4)
        a, b = self.jobs
        for path, old, new in (
            (
                self.root
                / f"candidate/runs/compare-cueq-384-{a}/checkpoints/epoch.ckpt",
                str(a),
                str(b),
            ),
            (self.out / "manifest.json", f'"job": {a}', f'"job": {b}'),
            (
                slot / "checked.json",
                f'"quality_job": {self.quality_job}',
                f'"quality_job": {self.quality_job + 1}',
            ),
            (slot / "scores.json", '"seed": 4', '"seed": 3'),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                result = self.export()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertEqual(result.stderr.strip(), "GC panel verification failed")

    def test_reject_mode_mismatch(self):
        cmd = ["bash", SCRIPT, "dry", self.root.name, "worker-2"]
        if not self.clean:
            cmd.append("--clean")
        self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
        for order in {"9457/9458", "9482/9483", "9522/9523"} - {self.order}:
            self.assertNotEqual(self.local("check", order=order).returncode, 0)


class CleanGCPanel(GCPanel):
    clean = True
    name = "repeat-39cRGPrs"
    jobs = (9483, 9482)
    order = "9482/9483"

    def test_terminal_drains(self):
        manifest = self.out / "manifest.json"
        data = driver.panel.graph.read(manifest)
        self.assertIs(data["gc_clean"], True)
        self.assertEqual(data["analysis_job"], max(self.jobs))
        self.assertEqual(
            data["comparison"], rerun.sha(Path(driver.shared.zip_receive.__file__))
        )
        with replaced(manifest, '"gc_clean": true', '"gc_clean": 1'):
            self.assertNotEqual(self.export().returncode, 0)
        for attempt in self.attempts:
            path = attempt / "rank-7/gc-counts.json"
            original = path.read_text()
            for last in ([], [0], [0, 1]):
                bad = json.loads(original)
                bad["counts"][-1][2:] = last
                with replaced(path, original, json.dumps(bad)):
                    self.assertNotEqual(self.local("check").returncode, 0)
                    self.assertNotEqual(self.export().returncode, 0)


class ControlFirstGCPanel(CleanGCPanel):
    name = "repeat-ZwMqyEmt"
    jobs = (9522, 9523)
    order = "9522/9523"
    quality_job = 9600

    def test_exact_reader_and_order(self):
        self.assertNotEqual(driver.CONTROL_READER, driver.CLEAN_READER)
        self.assertEqual(rerun.sha(self.out / FILES[0]), rerun.sha(HERE / FILES[0]))
        plan = self.root / "plan.json"
        raw = plan.read_text()
        self.assertNotIn("receiver_first", json.loads(raw))
        for flag in (True, False, 1):
            wrong = dict(json.loads(raw), receiver_first=flag)
            with replaced(plan, raw, json.dumps(wrong)):
                self.assertNotEqual(self.local("check").returncode, 0)
                self.assertNotEqual(self.export().returncode, 0)
        with replaced(
            self.root / "submission/ids",
            "candidate clean-1 9522\ncandidate clean-2 9523",
            "candidate clean-2 9522\ncandidate clean-1 9523",
        ):
            self.assertNotEqual(self.local("check").returncode, 0)
            self.assertNotEqual(self.export().returncode, 0)
