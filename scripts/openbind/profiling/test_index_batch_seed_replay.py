"""Local eight-rank replay for both private indexing snapshots and their panel."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import index_batch_seed as timing
from scripts.openbind.profiling import test_index_batch_pair as training
from scripts.openbind.profiling import test_stack_index_pair as index
from scripts.openbind.profiling import test_stack_seed_replay as replay
from scripts.openbind.profiling.test_graph_depth import replaced, write

NAME = "repeat-1234567a"
JOBS = (9900, 9901)
MODULE = "scripts.openbind.profiling.stack_index_seed_pair"


def _inputs(stage, scheduler):
    row = replay.fixture.row

    def draw(job, rank, i):
        result = row(job, rank, i)
        if job == replay.fixture.JOBS[1] and i >= 220:
            n, remainder = divmod(820614, 180 * 8)
            result["valid_tokens"] = n + (8 * (i - 220) + rank < remainder)
        return result

    runtime = replay.audit.RUNTIME
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if scheduler is not None:
            scheduler(folder)
            runtime = rerun.sha(folder / "env/runtime-8399.tar")
            for name in (
                "sbatch",
                "sacct",
                "srun",
                "sinfo",
                "squeue",
                "scontrol",
                "stub.py",
                "pilot.env",
            ):
                shutil.copy(folder / name, stage / name)
        with (
            patch.object(replay.fixture, "row", draw),
            patch.object(replay.audit, "RUNTIME", runtime),
        ):
            pins, parent, digest = replay.seed_inputs(stage)
        if scheduler is not None:
            shutil.copy(folder / "env/runtime-8399.tar", stage / "env")
    return pins | dict(RUNTIME=runtime), parent, digest


def _references(stage):
    """Replay the 9310 and 9721 guards using the synthetic historical runs."""
    old = stage / "runs/parent-cueq-384-8051"
    old.mkdir()
    write(old / "verified.json", dict(global_step=200, next_epoch=1, sha256="a" * 64))
    run = stage / rerun.PHASE_PROBE_REFERENCE
    reference = replay.campaign(run.parents[2], 9310, 5)
    write(run / "dispatch.json", replay.calls(reference=True))
    shutil.copy(stage / "env/runtime-8399.sha256", run)
    write(run / "summary.json", compare_runs.load_run(run)[0])
    tools = timing.trial.stage(stage / "checkout")
    training.fixture(tools)
    subprocess.run(
        [
            sys.executable,
            "-BS",
            "-c",
            """import sys
from pathlib import Path
import scripts.openbind.profiling as package
package.__path__.append(sys.argv[1])
from scripts.openbind.profiling import test_stack_index_pair as fixture
fixture.smoke(Path(sys.argv[2]), tuple(map(Path, sys.argv[3:])))
""",
            rerun.HERE,
            stage,
            *reference,
        ],
        cwd=tools.parents[2],
        check=True,
    )
    return reference


def _arm(*args, loop):
    return index.arm(*args)[:2]


def _read(root, side, *args):
    return subprocess.run(
        [sys.executable, "-BS", "-m", MODULE, *map(str, args)],
        cwd=root,
        env={"PYTHONPATH": f"{side}/src", "OF3_AUDIT_RANKS": "8"},
        capture_output=True,
        text=True,
        timeout=45,
    )


def campaign(stage, scheduler=None):
    """Populate an empty temporary stage with two synthetic, verified runs."""
    pins, parent, digest = _inputs(stage, scheduler)
    reference = _references(stage)
    root = stage / "profiling" / NAME
    root.mkdir()
    plan = timing._stage(root, replay.PARENT, digest)
    # Replace only the trust anchors for the fake parent, runtime and CPU audits.
    # The reader is excluded from its own digest, so only the plan hashes change.
    for side in ("baseline", "candidate"):
        src = root / side / "src"
        reader = src / replay.TOOLS / timing.READER
        reader.write_text(
            timing.replace_once(
                reader.read_text(),
                "def validate_plan(plan):",
                "".join(f"audit.{k} = {v!r}\n" for k, v in pins.items())
                + "\ndef validate_plan(plan):",
            )
        )
        manifest = src.parent / "preflight/helpers"
        names = [line.split("  ")[1] for line in manifest.read_text().splitlines()]
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in names})
        plan["manifests"][f"{side}/helpers"] = rerun.sha(manifest)
    write(root / "plan.json", plan)
    subprocess.run(
        ["bash", "run_pair.sh", "dry"],
        cwd=root,
        check=True,
        capture_output=True,
        env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    ledger = []
    for i, (key, job) in enumerate(zip(index.pair.KEYS, JOBS, strict=True)):
        side = index.pair.side(key)
        dry = compare_runs.attempt(root, side, key)
        calls = replay.calls()
        del calls[rerun.CLIP_CALL]
        calls.update(
            first_index_groups=12, first_index_completed=1, first_index_splits=24
        )
        if i:
            calls.update({rerun.INDEX_CALL: 24, "_checked_index_batch": 12})
        with (
            patch.object(replay, "arm", _arm),
            patch.object(replay, "calls", return_value=calls),
        ):
            folder, run = replay.continuation(root, reference, parent, key, job, 5 - i)
        shutil.copyfile(dry / "job", folder / "job")
        shutil.copytree(dry / "tools", folder / "tools", dirs_exist_ok=True)
        ckpt = run / "checkpoints/epoch.ckpt"
        ckpt.parent.mkdir()
        ckpt.write_text(run.name)
        ckpt.with_name("last.ckpt").symlink_to(ckpt.name)
        receipt = run / "verified.json"
        write(receipt, replay.audit._load(receipt) | dict(sha256=rerun.sha(ckpt)))
        ledger.append(f"{side} {key} {job}\n")
    (root / "submission/ids").write_text("".join(ledger))
    result = _read(root, "candidate", *JOBS)
    if result.returncode:
        raise AssertionError(result.stderr)
    return root, json.loads(result.stdout)


class SeedIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, cls.report = campaign(stage)

    def test_reader(self):
        report = self.report
        self.assertEqual(
            (report["reference_job"], report["dispatch_reference"]), (9900, 9310)
        )
        self.assertEqual(report["train_seed"], 43)
        self.assertEqual(report["smoke_job"], 9721)
        self.assertEqual(report["parent_job"], replay.PARENT)
        self.assertNotIn("receiver_loop", report)
        for i, key in enumerate(("control", "indexed")):
            arm = report[key]
            self.assertEqual(arm["job"], JOBS[i])
            self.assertEqual(arm["timed_valid_tokens"], 820614)
            self.assertEqual(arm["first_index_calls"], 24 * i)
            self.assertEqual(arm["first_batch_checks"], 12 * i)
            self.assertEqual(arm["first_index_groups"], 12)
            self.assertEqual(arm["first_index_completed"], 1)
            self.assertEqual(arm["first_index_splits"], 24)
        comparison = report["comparison"]
        self.assertEqual(comparison["matched_rank_heights"], 1600)
        self.assertEqual(comparison["compiled_calls_per_run"], 51200)
        self.assertEqual(comparison["matched_replay_ranks"], 8)
        self.assertEqual(comparison["speedup"], 1.25)

    def test_postchecks(self):
        for key in index.pair.KEYS:
            side = index.pair.side(key)
            folder = compare_runs.attempt(self.root, side, key)
            run = compare_runs.run_path(folder)
            result = _read(self.root, side, run, folder, key)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(result.stdout)

    def test_rank_guards(self):
        code = """
import os, sys
from pathlib import Path
from scripts.openbind.profiling import stack_index_pair_rank as worker
env = os.environ
for i in range(8):
    env.update(SLURM_PROCID=str(i), SLURM_LOCALID=str(i))
    assert worker.role(Path(sys.argv[1])) == (
        Path(env['ATTEMPT']), i, env['RUN_KEY'] == 'candidate-index')
env['OF3_TRAIN_SEED'] = '42'
try:
    worker.role(Path(sys.argv[1]))
except ValueError:
    pass
else:
    raise AssertionError("Accepted the other training seed")
"""
        for key, job in zip(index.pair.KEYS, JOBS, strict=True):
            side = index.pair.side(key)
            folder = compare_runs.attempt(self.root, side, key)
            cfg = compare_runs.run_path(folder) / "runner.yaml"
            env = dict(
                PYTHONPATH=f"{side}/src",
                PAIR_ROOT=str(self.root),
                ATTEMPT=str(folder),
                C=str(folder.parent),
                OF3_OBSERVE=str(self.root / "observations" / key),
                RUN_KEY=key,
                MODE="off",
                STOP="400",
                ARM="turbo",
                OF3_TRIANGLE_BACKEND="turbo",
                OF3_NODES="1",
                OF3_PER_NODE="8",
                OF3_AUDIT_RANKS="8",
                OF3_TRAIN_SEED="43",
                SLURM_NTASKS="8",
                SLURM_JOB_NUM_NODES="1",
                SLURM_JOB_ID=str(job),
                RUNTIME="8399",
                PARENT=f"parent-cueq-384-{replay.PARENT}",
                TORCHINDUCTOR_COMPILE_THREADS="2",
            )
            subprocess.run(
                [sys.executable, "-BS", "-c", code, cfg],
                cwd=self.root,
                env=env,
                timeout=30,
                check=True,
            )

    def test_failure(self):
        root = self.root
        baseline = compare_runs.attempt(root, "baseline", index.pair.KEYS[0])
        trial = compare_runs.attempt(root, "candidate", index.pair.KEYS[1])
        run = compare_runs.run_path(trial)
        for path, old, new in (
            (baseline / "audit.json", "audit-9635", "audit-8050"),
            (
                run / "dispatch.json",
                '"_checked_index_batch": 12',
                '"_checked_index_batch": 0',
            ),
            (run / "replay/epoch-00002/rank-00007.pt", "state-7", "state-0"),
            (root.parent / timing.trial.UPSTREAM / "submission/ids", "9721", "9452"),
        ):
            with self.subTest(path=path.name), replaced(path, old, new):
                result = _read(root, "candidate", *JOBS)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
