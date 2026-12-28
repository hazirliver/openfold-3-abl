"""Local-only receiver audit staging with a simulated scheduler and CPU files."""

import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.test_replay_compare import HAVE_TORCH, campaign, write

PROBE = Path(__file__).with_name("replay_probe.sh")
BATCH = PROBE.with_suffix(".sbatch")
SMALL = ("repeat-A1b2C3d4", "9360", "9361")
LARGE = ("repeat-87654321", "9357", "9358")


def executable(path, code):
    write(path, code)
    path.chmod(0o700)


class LocalStage:
    @classmethod
    def setUpClass(cls):
        scratch = cls.enterClassContext(tempfile.TemporaryDirectory(prefix="PRIVATE-"))
        cls.stage = root = Path(scratch).resolve()
        cls.storage = root / "profiling"
        write(root / "pilot.env", 'STAGE="$PWD"\n')
        write(root / "pilot.sha256", "test")
        write(
            root / "pilot.verified",
            rerun.sha(root / "pilot.sha256") + "  pilot.sha256\n",
        )
        for args, keys in (
            (SMALL, ("clean-1", "clean-2")),
            (LARGE, ("candidate-sync", "candidate-receive")),
        ):
            repeat = cls.storage / args[0]
            write(repeat / "plan.json", {})
            write(
                repeat / "submission/ids",
                "".join(
                    f"candidate {k} {j}\n" for k, j in zip(keys, args[1:], strict=True)
                ),
            )
        # No real SSH, scheduler, runtime archive or CUDA access.
        for tool, code in {
            "ssh": """#!/usr/bin/env python3
import os,shlex,sys
opts = ["-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","fixture"]
assert sys.argv[1:-1] == opts
cmd = shlex.split(sys.argv[-1])
assert cmd[4] == "/data/fixture"
cmd[4] = os.environ["FIXTURE"]
os.execvp("bash",cmd)
""",
            "sinfo": "#!/bin/bash\necho worker-2\n",
            "sacct": """#!/bin/bash
[[ $1 == -nX && $2 == -j && $4 == -o && $5 == State,ExitCode && $6 == -P ]] || exit 1
echo "$3" >> "$FIXTURE/checked"
if [[ $3 == "$INCOMPLETE" ]]; then echo 'FAILED|1:0'; else echo 'COMPLETED|0:0'; fi
""",
            "sbatch": """#!/bin/bash
set -eu
[[ $1 == --parsable && $2 == -w && $3 == worker-2 && $4 == --chdir="$PWD" ]]
[[ $5 == replay_probe.sbatch && -z ${SBATCH_GRES:-} && -z ${SBATCH_GPUS:-} ]]
sha256sum --quiet -c sha256sums
echo "$6" > argument
echo 9678
""",
        }.items():
            executable(root / tool, code)
        cls.env = os.environ | dict(
            PATH=str(root) + os.pathsep + os.environ["PATH"],
            FIXTURE=str(root),
            OF3_HOST="fixture",
            OF3_STAGE="/data/fixture",
            SBATCH_GRES="gpu:8",
            SBATCH_GPUS="8",
            INCOMPLETE="",
        )
        executable(
            root / "python",
            """#!/bin/bash
set -eu
[[ -z $CUDA_VISIBLE_DEVICES && $OMP_NUM_THREADS == 1 && $PYTHONPATH == "$TMPDIR"/* ]]
test -s "$PYTHONPATH/scripts/openbind/profiling/queue_thread.py"
if [[ ${DIRTY_STDOUT:-} ]]; then echo '{"PRIVATE":42}'; exit 0; fi
exec "$INTERPRETER" "$@"
""",
        )
        runtime = root / "env/runtime-8399.tar"
        runtime.parent.mkdir()
        with tarfile.open(runtime, "w") as archive:
            archive.add(root / "python", arcname="venv/bin/python")
        write(runtime.with_suffix(".sha256"), f"{rerun.sha(runtime)}  {runtime.name}\n")

    def launch(self, *args, action="submit", worker="worker-2", **env):
        proc = subprocess.run(
            ["bash", PROBE, action, worker, *args],
            cwd=self.stage,
            env=self.env | env,
            capture_output=True,
            text=True,
        )
        self.assertNotIn("PRIVATE", proc.stderr + proc.stdout)
        return proc

    def submit(self, *args):
        proc = self.launch(*args)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        _, name, job = proc.stdout.splitlines()
        self.assertEqual(job, "9678")
        folder = self.storage / name
        self.assertEqual(folder.stat().st_mode & 0o777, 0o700)
        self.assertEqual((folder / "id").read_text(), "9678\n")
        return folder


class ProbeTests(LocalStage, unittest.TestCase):
    def test_dry_and_scope(self):
        batch = BATCH.read_text()
        for option in (
            "--time=00:15:00",
            "--mem=16G",
            "--nodes=1",
            "--ntasks=1",
            "--cpus-per-task=2",
            "--no-requeue",
        ):
            self.assertIn(f"#SBATCH {option}\n", batch)
        self.assertNotIn("--gres", batch)
        for args in (SMALL, LARGE, SMALL + LARGE, LARGE + SMALL):
            self.assertEqual(
                self.launch(*args, action="dry", OF3_HOST="").returncode, 0
            )
        for args in (
            (),
            SMALL[:2],
            SMALL + SMALL,
            LARGE + LARGE,
            LARGE + SMALL + LARGE,
            SMALL + (SMALL[0], *LARGE[1:]),
            ("../repeat-ABCD1234", *SMALL[1:]),
            (SMALL[0], "9361", "9360"),
            (LARGE[0], "9357", "9361"),
        ):
            self.assertEqual(self.launch(*args, action="dry").returncode, 2)
        self.assertEqual(
            self.launch(*SMALL, action="dry", worker="worker-2,worker-4").returncode, 2
        )

    def test_accounting_and_placement(self):
        for args, env in (
            (SMALL + LARGE, dict(INCOMPLETE="9358")),
            (LARGE + SMALL, dict(INCOMPLETE="9360")),
            ((SMALL[0], *LARGE[1:]), {}),
            (SMALL, dict(worker="worker-7")),
        ):
            before = set(self.storage.iterdir())
            result = self.launch(*args, **env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Replay submission failed during", result.stderr)
            self.assertEqual(set(self.storage.iterdir()), before)

    def test_two_pairs(self):
        write(self.stage / "checked", "")
        work = self.submit(*LARGE, *SMALL)
        self.assertEqual(
            (self.stage / "checked").read_text().splitlines(), [*LARGE[1:], *SMALL[1:]]
        )
        self.assertEqual(
            (work / "replay_probe.sbatch").read_bytes(), BATCH.read_bytes()
        )
        self.assertEqual(len((work / "request").read_text().splitlines()), 2)


@unittest.skipUnless(HAVE_TORCH, "Synthetic CPU checkpoints require PyTorch and NumPy")
class BatchTests(LocalStage, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        runtime = cls.stage / "env/runtime-8399.sha256"
        for crop, key in ((384, SMALL[0]), (768, LARGE[0])):
            root = cls.storage / key
            if crop == 384:
                plan = rerun.prepare(
                    root,
                    "S01",
                    rerun.BASE,
                    1,
                    zip_wide_12=True,
                    zip_receiver_pair=True,
                    turbo_runtime=8399,
                )
                plan.update(nodes=1, per_node=8, train_seed=42)
            else:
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
                    receiver_pair=True,
                )
                rerun.receiver_pair_plan(plan)
            campaign(root, crop)
            write(root / "plan.json", plan)
            for run in (root / "candidate/runs").iterdir():
                write(run / runtime.name, runtime.read_text())
                path = run / "summary.json"
                parsed = json.loads(path.read_text())
                parsed["provenance"]["runtime"] = runtime.read_text().split()[0]
                write(path, parsed)

    def execute(self, work, failure=None, **env):
        settings = dict(
            SLURM_JOB_ID="9678",
            SLURM_NTASKS="1",
            SLURM_JOB_NUM_NODES="1",
            SLURM_CPUS_PER_TASK="2",
            STAGE=str(self.stage),
            RUNTIME="8399",
            SLURM_JOB_GPUS="",
            SLURM_GPUS_ON_NODE="0",
            SLURM_SUBMIT_DIR=str(work),
            CUDA_VISIBLE_DEVICES="7",
            INTERPRETER=sys.executable,
        )
        proc = subprocess.run(
            ["bash", "replay_probe.sbatch", (work / "argument").read_text().strip()],
            cwd=work,
            capture_output=True,
            text=True,
            env=self.env | settings | env,
            timeout=90,
        )
        self.assertEqual(proc.stdout + proc.stderr, "")
        log = work / "failure-9678.log"
        if failure:
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse((work / "results").exists())
            self.assertEqual(
                log.read_text(), f"Replay verification failed during {failure}\n"
            )
        else:
            self.assertEqual(
                proc.returncode, 0, log.read_text() if log.exists() else ""
            )
            self.assertFalse(log.exists())

    def test_both_real_cpu_comparisons(self):
        work = self.submit(*SMALL, *LARGE)
        self.execute(work)
        files = sorted((work / "results").iterdir())
        self.assertEqual(
            [p.name for p in files], ["replay-384.json", "replay-768.json"]
        )
        for path, jobs in zip(files, ([9360, 9361], [9357, 9358]), strict=True):
            parsed = json.loads(path.read_text())
            self.assertEqual(parsed["jobs"], jobs)
            self.assertTrue(parsed["all_equal"])
            self.assertNotIn("PRIVATE", path.read_text())

    def test_refuse_mutation_and_bad_allocation(self):
        self.execute(self.submit(*SMALL), "allocation", SLURM_GPUS_ON_NODE="1")
        work = self.submit(*LARGE)
        write(work / "request", "private")
        self.execute(work, "manifest")
        root = self.storage / LARGE[0]
        for name in (
            "plan.json",
            "candidate/preflight/core",
            "candidate/preflight/helpers",
            "candidate/src/scripts/openbind/profiling/queue_thread.py",
        ):
            work = self.submit(*SMALL, *LARGE)
            path = root / name
            original = path.read_bytes()
            try:
                path.write_bytes(original + b" ")
                self.execute(work, "sources")
            finally:
                path.write_bytes(original)

    def test_no_partial_publication(self):
        work = self.submit(*SMALL, *LARGE)
        path = (
            self.storage
            / LARGE[0]
            / "candidate/runs/compare-turbo-768-9358/checkpoints/last.ckpt"
        )
        original = path.read_bytes()
        try:
            path.write_bytes(b"PRIVATE")
            self.execute(work, "comparison-768")
        finally:
            path.write_bytes(original)

    def test_reject_unexpected_stdout(self):
        self.execute(self.submit(*SMALL), "comparison-384", DIRTY_STDOUT="1")
