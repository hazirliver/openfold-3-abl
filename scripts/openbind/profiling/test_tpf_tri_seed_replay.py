"""Check a synthetic seed-43 triangle pair with the staged CPU-only readers."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import test_stack_seed_replay as replay
from scripts.openbind.profiling import test_tpf_tri_pair as triangle
from scripts.openbind.profiling import tpf_tri_seed as trial
from scripts.openbind.profiling.test_graph_depth import replaced, write

KEYS = ("candidate-joint-original", "candidate-joint-tiles")
JOBS = (9800, 9801)


def continuation(*args, loop):
    # The older fixture's data generator also serves its batched-optimizer pair.
    # Only the standard optimizer dispatch is valid for this test.
    return triangle.stock.arm(*args)


class SeedTriangle(unittest.TestCase):
    jobs = JOBS
    module = "stack_tri_seed_pair"

    @classmethod
    def upstream(cls, stage):
        # Use exactly the 9712 preflight shape and build evidence, independently
        # of the new schedule in the two synthetic timing jobs.
        staged = triangle.trial.stage(stage / "original")
        pins = triangle.trial.prefix.pins()
        receipt = triangle.builder._receipt(pins, dict(input=0, output=0), True)

        def build(folder):
            write(folder / "joint-build.json", receipt)

        cls.smoke = triangle.smoke(staged.parents[2], stage, build)
        return build, triangle.rows, receipt

    @classmethod
    def prepare_files(cls, stage, receipt):
        cls.scratch = stage / "scratch"
        cls.scratch.mkdir(mode=0o700)
        write(cls.scratch / "build.json", dict(receipt=receipt))

    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        cls.pins, cls.parent, digest = replay.seed_inputs(stage)
        ref = cls.archive = stage / rerun.PHASE_PROBE_REFERENCE
        reference = replay.campaign(ref.parents[2], 9310, 5)
        write(ref / "dispatch.json", replay.calls(reference=True))
        (ref / "runtime-8399.sha256").write_bytes(
            (stage / "env/runtime-8399.sha256").read_bytes()
        )
        write(ref / "summary.json", replay.audit.load_run(ref)[0])

        build, rows, receipt = cls.upstream(stage)
        root = cls.root = stage / "profiling/repeat-00000001"
        root.mkdir()
        trial._stage(root, replay.PARENT, digest)
        # The dry script implements sbatch as a local shell function.
        process = subprocess.run(
            ["bash", "run_pair.sh", "dry"],
            cwd=root,
            env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            timeout=45,
        )
        if process.returncode:
            raise AssertionError(process.stderr)
        (root / "submission/ids").write_text(
            "".join(f"candidate {k} {j}\n" for k, j in zip(KEYS, cls.jobs, strict=True))
        )
        dispatch = replay.calls()
        del dispatch[rerun.CLIP_CALL]
        with (
            patch.object(replay, "calls", return_value=dispatch),
            patch.object(replay, "arm", continuation),
            patch.object(triangle.stock, "build", build),
            patch.object(triangle.stock, "example", rows),
            patch.object(
                triangle.stock, "SCHEDULES", {42: replay.audit.SCHEDULE[200:]}
            ),
        ):
            cls.arms = [
                replay.continuation(root, reference, cls.parent, key, job, seconds)
                for key, job, seconds in zip(KEYS, cls.jobs, (5, 4), strict=True)
            ]
        cls.prepare_files(stage, receipt)

    def private(self, code, *args, side="candidate", ok=True, **env):
        # Only synthetic audit trust anchors are replaced. Both copied readers,
        # the role checks and all input and coverage validators are real.
        bootstrap = f"""
import json, os, sys
from pathlib import Path
from scripts.openbind.profiling import {self.module} as pair
from scripts.openbind.profiling import stack_joint_pair_rank as worker
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import stack_seed_evidence, receiver_pair
tools = Path("{side}/src/{replay.TOOLS}").resolve()
for module in (pair, worker, audit, stack_seed_evidence, receiver_pair):
    assert Path(module.__file__).resolve().parent == tools
for key, pin in {self.pins!r}.items():
    setattr(audit, key, pin)
"""
        outcome = subprocess.run(
            [sys.executable, "-BS", "-", *map(str, args)],
            cwd=self.root,
            env=dict(PYTHONPATH=f"{side}/src", OF3_AUDIT_RANKS="8", **env),
            input=bootstrap + code,
            text=True,
            capture_output=True,
            timeout=45,
        )
        self.assertEqual(outcome.returncode == 0, ok, outcome.stderr)
        if not ok:
            self.assertIn("ValueError", outcome.stderr)
            self.assertFalse(outcome.stdout)
        return outcome.stdout

    def extract(self, jobs=None, **options):
        if jobs is None:
            jobs = self.jobs
        return self.private(
            "print(json.dumps(pair.extract(Path.cwd(), *map(int, sys.argv[1:])), "
            "allow_nan=False))",
            *jobs,
            **options,
        )

    def check_worker(self, index, *, ok=True, **changes):
        key = KEYS[index]
        folder, run = self.arms[index]
        env = dict(
            PAIR_ROOT=str(self.root),
            STAGE=str(self.stage),
            ATTEMPT=str(folder),
            C=str(folder.parent),
            OF3_OBSERVE=str(self.root / "observations" / key),
            OF3_TPF_JOINT=str(self.scratch),
            RUN_KEY=key,
            MODE="off",
            STOP="400",
            ARM="turbo",
            OF3_TRIANGLE_BACKEND="turbo",
            OF3_NODES="1",
            OF3_PER_NODE="8",
            OF3_TRAIN_SEED="43",
            SLURM_NTASKS="8",
            SLURM_JOB_NUM_NODES="1",
            SLURM_JOB_ID=str(self.jobs[index]),
            RUNTIME="8399",
            PARENT=self.parent.name,
            TORCHINDUCTOR_COMPILE_THREADS="2",
        )
        if index == 0 and not (folder / "tools/prebuild.sh").exists():
            del env["OF3_TPF_JOINT"]
        script = (folder / "job").read_text()
        check = script.split("<<'RECEIVER'\n")[1].split("\nRECEIVER\n")[0]
        roles = """
for rank in range(8):
    os.environ.update(SLURM_PROCID=str(rank), SLURM_LOCALID=str(rank))
    assert worker.role(Path(sys.argv[1]) / "runner.yaml") == (
        Path(os.environ["ATTEMPT"]), rank,
        os.environ["RUN_KEY"].removeprefix("candidate-joint-"))
"""
        self.private(roles + check, run, ok=ok, **(env | changes))

    def test_pair(self):
        raw = self.extract()
        for marker in ("private", "sha256", str(self.root), "example"):
            self.assertNotIn(marker, raw)
        result = json.loads(raw)
        self.assertEqual(result, json.loads(self.extract(side="baseline")))
        self.assertEqual(result["reference_job"], JOBS[0])
        self.assertEqual(result["dispatch_reference"], 9310)
        self.assertEqual(result["smoke_job"], 9712)
        self.assertEqual(result["train_seed"], 43)
        self.assertEqual(result["parent_job"], replay.PARENT)
        self.assertEqual((result["audit384_job"], result["audit_job"]), (9634, 9635))
        self.assertNotIn("receiver_loop", result)
        comparison = result["comparison"]
        self.assertEqual(comparison["matched_samples"], 1600)
        self.assertEqual(comparison["matched_rank_heights"], 1600)
        self.assertEqual(comparison["compiled_calls_per_run"], 51200)
        self.assertEqual(comparison["matched_replay_ranks"], 8)
        self.assertEqual(comparison["speedup"], 1.25)
        for role, job in zip(("original", "tiles"), JOBS, strict=True):
            arm = result[role]
            self.assertEqual(arm["job"], job)
            self.assertNotIn("first_clip_calls", arm)
            self.assertEqual(arm["receiver"]["timed"]["deliveries"], 1440)
            counts = arm["coverage"]
            self.assertEqual(counts["recycles"], 8 * 317)
            self.assertEqual(counts["forward"], 596544)
            self.assertEqual(counts["joint_forward"], 596544 if role == "tiles" else 0)
            self.assertEqual(counts["backward"], 166400)
            self.assertEqual(counts["stock64_forward"], 91776)
            self.assertEqual(counts["stock64_backward"], 25600)
            self.assertEqual(counts["checked_forward"], 0)

    def test_dry_and_postchecks(self):
        commands = (self.root / "submission/commands").read_text().splitlines()
        self.assertEqual(len(commands), 2)
        self.assertNotIn("--dependency", commands[0])
        self.assertIn("--dependency=afterok:100", commands[1])
        self.assertIn("--kill-on-invalid-dep=yes", commands[1])
        for i, command in enumerate(commands):
            self.assertIn("-N1 -n8 --ntasks-per-node=8", command)
            self.assertIn("-t 01:00:00", command)
            job = (self.arms[i][0] / "job").read_text()
            self.assertLess(
                job.index('source "$ATTEMPT/tools/prebuild.sh"'), job.index("\nsrun -N")
            )
            self.check_worker(i)
        self.check_worker(0, ok=False, OF3_TRAIN_SEED="42")
        self.check_worker(1, ok=False, PARENT="parent-cueq-384-8051")
        folder, run = self.arms[1]
        for path, before, after in (
            (run / "dispatch.json", "{", '{"' + rerun.CLIP_CALL + '": 1, '),
            (run / "chunk-00007.json", '"height": 8779', '"height": 8778'),
            (folder / "rank-6/receiver.json", '"ordinal": 200', '"ordinal": 199'),
            (folder / "rank-7/joint-counts.json", '"backward": 104', '"backward": 103'),
            (self.scratch / "build.json", '"pinned": 1', '"pinned": 0'),
        ):
            with self.subTest(path=path.name), replaced(path, before, after):
                self.check_worker(1, ok=False)

    def test_prebuild_uses_seed_plan(self):
        # Exercise the actual guard before entering the compiler. Only the
        # builder is replaced, and its destination is an empty private folder.
        stub = """
from unittest.mock import Mock
from scripts.openbind.profiling import tpf_joint_build
stub = tpf_joint_build.build = Mock(return_value={"synthetic": True})
"""
        for folder, _ in self.arms:
            script = (folder / "tools/prebuild.sh").read_text()
            code = script.split("<<'BUILD'\n")[1].split("\nBUILD\n")[0]
            self.assertIn("signal.alarm(720)", code)
            check = (
                stub
                + code
                + """
stub.assert_called_once_with(expected=rerun.TPF_JOINT_TEXT)
"""
            )
            with tempfile.TemporaryDirectory() as tmp:
                env = dict(PAIR_ROOT=str(self.root), ATTEMPT=tmp)
                self.private(check, **env)
                self.assertEqual(
                    json.loads((Path(tmp) / "joint-build.json").read_bytes()),
                    {"synthetic": True},
                )
            with (
                tempfile.TemporaryDirectory() as tmp,
                replaced(
                    self.root / "plan.json", '"train_seed": 43', '"train_seed": 42'
                ),
            ):
                self.private(check, ok=False, PAIR_ROOT=str(self.root), ATTEMPT=tmp)
                self.assertFalse((Path(tmp) / "joint-build.json").exists())

    def test_invalid_evidence(self):
        self.extract(jobs=JOBS[::-1], ok=False)
        tools = self.root / "candidate/src" / replay.TOOLS
        folder, run = self.arms[1]
        for path, before, after in (
            (self.root / "plan.json", '"train_seed": 43', '"train_seed": 42'),
            (tools / "queue_thread.py", "import ", "# drift\nimport "),
            (self.parent / "runner.yaml", "data_seed: 43", "data_seed: 42"),
            (self.smoke / "prefix.json", '"matched": 40', '"matched": 39'),
            (
                self.archive / "dispatch.json",
                '"turbo_attention": 360',
                '"turbo_attention": 600',
            ),
            (run / "dispatch.json", '"turbo_trimul": 600', '"turbo_trimul": 360'),
            (run / "metrics/rank-00007.jsonl", '"recycles": 3', '"recycles": 1'),
            (run / "replay/epoch-00002/rank-00007.pt", "state-7", "changed"),
            (folder / "node", "private", "other"),
            (folder / "joint-build.json", '"pinned": 1', '"pinned": 0'),
            (folder / "rank-0/joint-counts.json", '"backward": 104', '"backward": 103'),
        ):
            with self.subTest(path=path.name), replaced(path, before, after):
                self.extract(ok=False)
