"""Rehearse all retention panels with synthetic receipts and a stub evaluator."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import zip_suffix_quality as driver
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_zip_gc_clean import sample
from scripts.openbind.profiling.test_zip_index import arm
from scripts.openbind.profiling.test_zip_index_quality import setup
from scripts.openbind.profiling.test_zip_suffix import calls, marker

HERE = Path(__file__).parent
SCRIPT = HERE / "zip_suffix_quality.sh"
BATCH = SCRIPT.with_suffix(".sbatch")
FILES = (
    "zip_suffix_quality.py",
    "zip_index_quality.py",
    "zip_quality.py",
    "zip_results.py",
    BATCH.name,
)


def campaign(stage, i, *, reverse=False, scheduled=False):
    name = driver.REVERSE if reverse else f"repeat-{i:08d}"
    if scheduled:
        name = driver.SCHEDULED_REVERSE if reverse else driver.SCHEDULED
    root = stage / "profiling" / name
    root.mkdir(parents=True)
    plan = rerun.prepare(
        root,
        "S01",
        rerun.BASE,
        1,
        turbo_runtime=8399,
        zip_wide_12=True,
        zip_suffix_pair=True,
        zip_suffix_receiver=i == 2,
        zip_suffix_gc=scheduled,
        suffix_first=reverse,
    )
    write(root / "plan.json", plan | dict(nodes=1, per_node=8, train_seed=42))
    (root / "submission").mkdir()
    ledger = []
    jobs = (9487, 9486) if reverse else driver.JOBS[i - 1]
    if scheduled:
        jobs = (9570, 9569) if reverse else (9527, 9528)
    for side, job in zip(driver.SIDES, jobs, strict=True):
        ledger.append(f"{side} clean-1 {job}\n")
        attempt, run, _ = arm(root, side, job, 5)
        write(run / "dispatch.json", calls(side))
        if side == "candidate":
            with (attempt / "job.log").open("a") as log:
                log.writelines(marker(r) for r in range(8))
        if i == 2:
            for rank in range(8):
                folder = attempt / f"rank-{rank}"
                folder.mkdir()
                row = record(rank, 200)
                row["deliveries"]["prefetch"] = 12
                write(folder / "receiver.json", row)
                write(folder / "resource-check.json", row["resources"])
                if scheduled:
                    write(folder / "gc-counts.json", sample(rank, True))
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
    (root / "submission/ids").write_text("".join(ledger[::-1] if reverse else ledger))
    return root


class SuffixPanel(unittest.TestCase):
    reverse = False
    scheduled = False
    quality_job = 9500
    jobs = ((9418, 9419), (9455, 9456))

    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        setup(cls.stage)
        for filename in ("sbatch", "srun", "stub.py"):
            path = cls.stage / filename
            path.write_text(
                path.read_text().replace("zip_index_quality", "zip_suffix_quality")
            )
        if cls.reverse or cls.scheduled:
            cls.first = cls.second = campaign(
                cls.stage, 2, reverse=cls.reverse, scheduled=cls.scheduled
            )
            submit = cls.stage / "sbatch"
            submit.write_text(
                submit.read_text().replace(
                    "[[ $5 == zip_suffix_quality.sbatch",
                    "[[ $5 == --time=00:39:00 ]]\nshift\n"
                    "[[ $5 == zip_suffix_quality.sbatch",
                )
            )
        else:
            cls.first, cls.second = (campaign(cls.stage, i) for i in (1, 2))
        cls.env = dict(
            PATH=str(cls.stage) + os.pathsep + os.environ["PATH"],
            TEST_PYTHON=sys.executable,
            TEST_JOB=str(cls.quality_job),
            SBATCH_GPUS="8",
        )
        # Both historical panels pin their archived readers. Bind only the
        # disposable launcher and evaluator to each synthetic campaign.
        panel = cls.stage / "synthetic-panel"
        panel.mkdir()
        reader = rerun.sha(
            cls.second / "baseline/src/scripts/openbind/profiling/zip_suffix.py"
        )
        pinned = driver.REVERSE_READER if cls.reverse else driver.READER
        if cls.scheduled:
            pinned = driver.SCHEDULED_READER
        for name in (SCRIPT.name, *FILES):
            text = (HERE / name).read_text()
            if name in (SCRIPT.name, FILES[0]):
                if text.count(pinned) != 1:
                    raise AssertionError("Expected one archived reader pin")
                text = text.replace(pinned, reader)
            (panel / name).write_text(text)
        launcher = panel / SCRIPT.name
        cls.option = "--scheduled" if cls.scheduled else "--reverse"
        if cls.scheduled and cls.reverse:
            cls.option = "--scheduled-reverse"
        args = (
            ["worker-2", cls.option]
            if cls.first == cls.second
            else [cls.second.name, "worker-2"]
        )
        dry = subprocess.check_output(
            ["bash", launcher, "dry", cls.first.name, *args], text=True
        )
        if f"{len(cls.jobs) * 10} evaluations" not in dry:
            raise AssertionError("Unexpected panel size")
        cls.digest = dry.split()[-1]
        cls.script = (
            launcher.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        )
        cls.tar = subprocess.check_output(["tar", "cf", "-", *FILES], cwd=panel)
        submitted = cls.local("submit")
        if submitted.returncode:
            raise AssertionError(submitted.stderr)
        folder, job = submitted.stdout.decode().splitlines()
        cls.out = cls.first.parent / folder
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
    def local(cls, action, worker="worker-2", **env):
        return subprocess.run(
            [
                "bash",
                "-c",
                cls.script,
                "bash",
                cls.stage,
                cls.first.name,
                cls.second.name,
                worker,
                action,
                cls.digest,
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

    def export(self, root):
        return subprocess.run(
            [sys.executable, "-B", "-S", FILES[0], "export"],
            cwd=self.out,
            env=dict(PYTHONPATH=str(root / "baseline/src")),
            capture_output=True,
            text=True,
        )

    def test_all_slots_and_fresh_controls(self):
        self.assertTrue((self.out / "verified").is_file())
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"{i} {s} {seed}" for i, s, seed in driver.QUEUE if i <= len(self.jobs)],
        )
        text = (self.out / "result.json").read_text()
        for token in (
            "sha256",
            "native",
            "index",
            "decoder",
            "bounded",
            str(self.stage),
            self.first.name,
            self.second.name,
            *driver.panel.quality.PANEL,
        ):
            self.assertNotIn(token, text)
        result = json.loads(text)
        self.assertEqual(
            (result["quality_job"], result["cpu_job"]), (self.quality_job, 9330)
        )
        self.assertEqual(
            (result["checkpoints"], result["evaluations"]),
            (2, 10) if self.reverse or self.scheduled else (4, 20),
        )
        if self.reverse:
            self.assertIs(result["suffix_first"], True)
        else:
            self.assertNotIn("suffix_first", result)
        if self.scheduled:
            self.assertIs(result["suffix_gc"], True)
        else:
            self.assertNotIn("suffix_gc", result)
        self.assertEqual(result["seeds"], list(range(5)))
        self.assertEqual(result["targets"], 4)
        self.assertEqual(result["suffix_smoke_job"], 9034)
        self.assertEqual(result["retained_blocks"], 16)
        self.assertEqual(json.loads(self.export(self.second).stdout), result)
        if self.first != self.second:
            self.assertNotEqual(self.export(self.first).returncode, 0)
        for i, (pair, jobs) in enumerate(zip(result["pairs"], self.jobs, strict=True)):
            self.assertIs(
                pair["suffix_receiver_384"], self.reverse or self.scheduled or bool(i)
            )
            self.assertEqual((pair["control_job"], pair["suffix_job"]), jobs)
            self.assertEqual([r["seed"] for r in pair["per_seed"]], list(range(5)))
            for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
                self.assertAlmostEqual(row["delta"], -0.001 if self.reverse else 0.001)
                self.assertAlmostEqual(row["suffix"] - row["control"], row["delta"])
        self.assertNotEqual(self.worker().returncode, 0)

    def test_launch_limits_and_pins(self):
        for option in (
            "--gres=gpu:nvidia_h100_80gb_hbm3:1",
            "--time=01:00:00",
            "--no-requeue",
        ):
            self.assertIn(f"#SBATCH {option}\n", BATCH.read_text())
        paths = [self.out / name for name in (*FILES, "config")]
        roots = (
            (self.second,) if self.first == self.second else (self.first, self.second)
        )
        self.assertEqual(
            (self.out / "config").read_text().strip(),
            self.first.name
            + " "
            + (self.option if self.first == self.second else self.second.name),
        )
        for root, jobs in zip(roots, self.jobs, strict=True):
            self.assertFalse((root / "quality").exists())
            paths.append(root / "plan.json")
            for side, job in zip(driver.SIDES, jobs, strict=True):
                paths.append(root / side / f"runs/compare-cueq-384-{job}/verified.json")
                if self.scheduled:
                    attempt = compare_runs.attempt(root, side, "clean-1")
                    paths.extend(attempt / f"rank-{r}/gc-counts.json" for r in range(8))
        pins = self.out / "runner.sha256"
        self.assertEqual(self.argument, rerun.sha(pins))
        self.assertEqual(
            pins.read_text().splitlines(),
            [f"{rerun.sha(p)}  {p.name if p.parent == self.out else p}" for p in paths],
        )

    def test_preflight(self):
        before = set(self.first.parent.iterdir())
        self.assertEqual(self.local("check").returncode, 0)
        for job in {n for jobs in self.jobs for n in jobs}:
            self.assertNotEqual(self.local("submit", FAILED=str(job)).returncode, 0)
        self.assertNotEqual(self.local("submit", worker="worker-3").returncode, 0)
        tools = self.second / "baseline/src/scripts/openbind/profiling"
        first, last = self.jobs[0], self.jobs[-1]
        for path, old, new in (
            (self.first / "submission/ids", str(first[1]), str(first[0])),
            (tools / "quality.py", "import os", "# changed"),
            (tools / "zip_suffix.py", "import json", "# changed"),
            (
                self.second
                / f"candidate/runs/compare-cueq-384-{last[1]}/dispatch.json",
                "344",
                "376",
            ),
            (
                self.first / f"candidate/cueq-384-off.job{first[1]}/job.log",
                "retained=16",
                "retained=8",
            ),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                self.assertNotEqual(self.local("check").returncode, 0)
        self.assertEqual(set(self.first.parent.iterdir()), before)

    def test_tampering_rejected(self):
        slot = driver.panel.folder(self.out, len(self.jobs), "candidate", 4)
        control, suffix = self.jobs[0]
        for path, old, new in (
            (
                self.first
                / f"baseline/runs/compare-cueq-384-{control}/checkpoints/epoch.ckpt",
                str(control),
                str(suffix),
            ),
            (
                self.second / "plan.json",
                '"suffix_receiver_384": true',
                '"suffix_receiver_384": false',
            ),
            (
                slot / "checked.json",
                f'"quality_job": {self.quality_job}',
                f'"quality_job": {self.quality_job + 1}',
            ),
            (slot / "scores.json", '"seed": 4', '"seed": 3'),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                result = self.export(self.second)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr.strip(), "Suffix panel verification failed"
                )


class ReversePanel(SuffixPanel):
    reverse = True
    jobs = ((9487, 9486),)

    def test_one_reversed_campaign(self):
        record = driver.panel.graph.read(self.out / "manifest.json")
        self.assertNotEqual(driver.REVERSE_READER, driver.READER)
        self.assertEqual(record["suffix_reader"], rerun.sha(HERE / "zip_suffix.py"))
        self.assertEqual(record["analysis_job"], 9487)
        self.assertIs(record["suffix_first"], True)
        self.assertFalse((self.out / "round-2").exists())
        for args in (
            ["repeat-01234567", "worker-2", "--reverse"],
            [self.first.name, "worker-2"],
            [self.first.name, "repeat-12345678", "worker-2"],
        ):
            result = subprocess.run(["bash", SCRIPT, "dry", *args], capture_output=True)
            self.assertEqual(result.returncode, 2)
        with replaced(
            self.out / "manifest.json", '"suffix_first": true', '"suffix_first": 1'
        ):
            self.assertNotEqual(self.export(self.second).returncode, 0)
        with replaced(
            self.first / "plan.json", '"suffix_first": true', '"suffix_first": false'
        ):
            self.assertNotEqual(self.local("check").returncode, 0)
            self.assertNotEqual(self.export(self.second).returncode, 0)
        ids = self.first / "submission/ids"
        with replaced(
            ids, ids.read_text(), "baseline clean-1 9487\ncandidate clean-1 9486\n"
        ):
            self.assertNotEqual(self.local("check").returncode, 0)
            self.assertNotEqual(self.export(self.second).returncode, 0)


class ScheduledPanel(SuffixPanel):
    scheduled = True
    quality_job = 9600
    jobs = ((9527, 9528),)

    def test_only_scheduled_pair(self):
        record = driver.panel.graph.read(self.out / "manifest.json")
        self.assertEqual(record["analysis_job"], max(self.jobs[0]))
        self.assertEqual(record["suffix_reader"], rerun.sha(HERE / "zip_suffix.py"))
        self.assertIs(record["suffix_gc"], True)
        if self.reverse:
            self.assertIs(record["suffix_first"], True)
        else:
            self.assertNotIn("suffix_first", record)
        self.assertFalse((self.out / "round-2").exists())
        for args in (
            [driver.SCHEDULED, "worker-2", "--reverse"],
            [driver.SCHEDULED, "worker-2", "--scheduled-reverse"],
            [driver.SCHEDULED_REVERSE, "worker-2", "--scheduled"],
            [driver.SCHEDULED_REVERSE, "worker-2", "--reverse"],
            [driver.REVERSE, "worker-2", "--scheduled-reverse"],
            [driver.SCHEDULED_REVERSE, "repeat-01234567", "worker-2"],
            ["repeat-01234567", driver.SCHEDULED_REVERSE, "worker-2"],
            [driver.REVERSE, "worker-2", "--scheduled"],
            ["repeat-01234567", "worker-2", "--scheduled"],
            [driver.SCHEDULED, "repeat-01234567", "worker-2"],
            ["repeat-01234567", driver.SCHEDULED, "worker-2"],
        ):
            result = subprocess.run(["bash", SCRIPT, "dry", *args], capture_output=True)
            self.assertEqual(result.returncode, 2)
        with replaced(
            self.out / "manifest.json", '"suffix_gc": true', '"suffix_gc": 1'
        ):
            self.assertNotEqual(self.export(self.second).returncode, 0)
        ids = self.first / "submission/ids"
        with replaced(
            ids, ids.read_text(), "".join(ids.read_text().splitlines(True)[::-1])
        ):
            self.assertNotEqual(self.local("check").returncode, 0)
            self.assertNotEqual(self.export(self.second).returncode, 0)

    def test_receipts_on_both_sides(self):
        record = driver.panel.graph.read(self.out / "manifest.json")
        for side in driver.SIDES:
            attempt = compare_runs.attempt(self.first, side, "clean-1")
            counts = [attempt / f"rank-{i}/gc-counts.json" for i in range(8)]
            self.assertEqual(
                record["count_receipts"][side], list(map(rerun.sha, counts))
            )
            self.assertEqual(
                record["training"][0][side]["gen2"],
                dict(explicit=128, total=128, residual=0),
            )
            with replaced(counts[7], '"scheduled": true', '"scheduled": false'):
                self.assertNotEqual(self.local("check").returncode, 0)
                self.assertNotEqual(self.export(self.second).returncode, 0)
            # Preserve the counter totals. Even an encoding-only change must
            # invalidate the private manifest and the worker's source pins.
            with replaced(counts[0], '"rank": 0', '"rank":  0'):
                self.assertNotEqual(self.export(self.second).returncode, 0)
                check = subprocess.run(
                    ["sha256sum", "--quiet", "-c", "runner.sha256"],
                    cwd=self.out,
                    capture_output=True,
                )
                self.assertNotEqual(check.returncode, 0)


class ScheduledReversePanel(ScheduledPanel):
    reverse = True
    jobs = ((9570, 9569),)

    def test_reversed_scheduled_pins(self):
        self.assertEqual(self.first.name, "repeat-2mTT7rwC")
        self.assertEqual(self.option, "--scheduled-reverse")
        self.assertEqual(
            (self.first / "submission/ids").read_text(),
            "candidate clean-1 9569\nbaseline clean-1 9570\n",
        )
        for key in ("suffix_first", "suffix_gc"):
            with replaced(self.out / "manifest.json", f'"{key}": true', f'"{key}": 1'):
                self.assertNotEqual(self.export(self.second).returncode, 0)
        with replaced(
            self.first / "plan.json", '"suffix_first": true', '"suffix_first": false'
        ):
            self.assertNotEqual(self.local("check").returncode, 0)
            self.assertNotEqual(self.export(self.second).returncode, 0)
