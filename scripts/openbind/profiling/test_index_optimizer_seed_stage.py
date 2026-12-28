"""Replay two synthetic eight-rank jobs through the seed-43 private snapshot."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import index_optimizer_seed_stage as stage
from scripts.openbind.profiling import test_index_batch_seed_replay as inputs
from scripts.openbind.profiling import test_stack_optimizer_pair as stock
from scripts.openbind.profiling import test_stack_optimizer_pair_rank as ranks
from scripts.openbind.profiling import test_stack_seed_replay as replay
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_adds_pair_rank import example

PAIR = stage.dry.pair.original
JOBS = (11001, 11000)


def fixture(root, pins, digest):
    """Change only the trust anchors for the synthetic parent and pilot."""
    plan = stage.verify(root)
    plan.update(parent_job=replay.PARENT, seed_receipt_sha256=digest)
    for side in PAIR.SIDES:
        src = root / side / "src"
        tools = src / replay.TOOLS
        reader = tools / stage.READER
        base = tools / stage.dry.pair.READER
        manifest = src.parent / "preflight/helpers"
        files = [s.split("  ")[1] for s in manifest.read_text().splitlines()]
        content = base.read_text()
        for old, new in (
            ("'parent_job': 9662", f"'parent_job': {replay.PARENT}"),
            (stage.dry.DIGEST, digest),
        ):
            content = replace_once(content, old, new)
        base.write_text(content)
        data = replace_once(
            reader.read_text(),
            "def sources(root, plan):",
            "".join(f"audit.{k} = {v!r}\n" for k, v in pins.items())
            + "\ndef sources(root, plan):",
        )
        rerun.manifest(
            manifest, {s: rerun.sha(src / s) for s in files if src / s != reader}
        )
        old = next(s for s in data.splitlines() if s.startswith("HELPERS = "))
        reader.write_text(replace_once(data, old, f'HELPERS = "{rerun.sha(manifest)}"'))
        rerun.manifest(manifest, {s: rerun.sha(src / s) for s in files})
        plan["manifests"][side + "/helpers"] = rerun.sha(manifest)
    write(root / "plan.json", plan)


def reference(stage_dir):
    old = stage_dir / "runs/parent-cueq-384-8051"
    old.mkdir()
    write(old / "verified.json", dict(global_step=200, next_epoch=1, sha256="a" * 64))
    run = stage_dir / rerun.PHASE_PROBE_REFERENCE
    archived = replay.campaign(run.parents[2], 9310, 5)
    write(run / "dispatch.json", replay.calls(reference=True))
    shutil.copy(stage_dir / "env/runtime-8399.sha256", run)
    write(run / "summary.json", compare_runs.load_run(run)[0])
    return archived


def _arm(root, archived, key, job, seconds, loop):
    i = PAIR.KEYS.index(key)
    with patch.object(stock, "JOBS", JOBS):
        return stock.fixture(root, archived, i)


def campaign(stage_dir):
    pins, parent, digest = inputs._inputs(stage_dir, None)
    archived = reference(stage_dir)
    root = stage_dir / "profiling/repeat-1234567a"
    root.mkdir()
    stage.build(root)
    fixture(root, pins, digest)
    subprocess.run(
        ["bash", "run_pair.sh", "dry"],
        cwd=root,
        check=True,
        capture_output=True,
        env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    stage.dry._ledger(root)
    rows = []
    for i, (key, job) in enumerate(zip(PAIR.KEYS, JOBS, strict=True)):
        side = PAIR.side(key)
        dry = compare_runs.attempt(root, side, key)
        calls = replay.calls()
        if not i:
            del calls[rerun.CLIP_CALL]
        calls.update(stage.dry.stack_index_seed_pair.FIRST)
        calls.update({rerun.INDEX_CALL: 24, "_checked_index_batch": 12})
        with (
            patch.object(replay, "arm", _arm),
            patch.object(replay, "calls", return_value=calls),
        ):
            folder, run = replay.continuation(root, archived, parent, key, job, 5 - i)
        shutil.copyfile(dry / "job", folder / "job")
        shutil.copytree(dry / "tools", folder / "tools", dirs_exist_ok=True)
        for rank in range(8):
            write(folder / f"rank-{rank}/adds-counts.json", example(rank, "fused"))
        rows.append(f"{side} {key} {job}\n")
    (root / "submission/ids").write_text("".join(rows[::-1]))
    return root


@contextmanager
def absent(*paths):
    saved = [(p, p.read_bytes()) for p in paths]
    try:
        for path, _ in saved:
            path.unlink()
        yield
    finally:
        for path, data in saved:
            path.write_bytes(data)


class SeedReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.root = campaign(Path(tmp).resolve())
        cls.folders = [
            compare_runs.attempt(cls.root, PAIR.side(k), k) for k in PAIR.KEYS
        ]
        cls.runs = list(map(compare_runs.run_path, cls.folders))

    def command(self, *args, side="candidate", good=True):
        proc = subprocess.run(
            [sys.executable, "-BS", "-m", PAIR.__name__, *map(str, args)],
            cwd=self.root,
            env={"PYTHONPATH": f"{side}/src", "OF3_AUDIT_RANKS": "8"},
            text=True,
            capture_output=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode == 0, good, proc.stderr)
        if not good:
            self.assertFalse(proc.stdout)
        return proc.stdout

    def postcheck(self, i, good=True):
        key = PAIR.KEYS[i]
        self.assertFalse(
            self.command(
                self.runs[i], self.folders[i], key, side=PAIR.side(key), good=good
            )
        )

    def test_read(self):
        out = self.command(*JOBS)
        self.assertNotIn(str(self.root), out)
        self.assertNotIn("sha256", out)
        data = json.loads(out)
        self.assertEqual(data["train_seed"], 43)
        self.assertTrue(data["trial_first"])
        self.assertEqual(data["reference_job"], JOBS[0])
        self.assertEqual(data["dispatch_reference"], 9310)
        c = data["comparison"]
        self.assertEqual(c["matched_samples"], 1600)
        self.assertEqual(c["matched_replay_ranks"], 8)
        self.assertEqual(c["compiled_calls_per_run"], 51200)
        self.assertEqual(c["speedup"], 1.25)
        for i, role in enumerate(("compiled", "batched")):
            r = data[role]
            self.assertEqual(r["job"], JOBS[i])
            self.assertEqual(r["timed_valid_tokens"], 820614)
            self.assertEqual(r["first_clip_calls"], i)
            self.assertEqual(r["first_index_calls"], 24)
            self.assertEqual(r["first_batch_checks"], 12)
            self.assertEqual(r["coverage"]["fused"], 76800)

    def test_rank_guards(self):
        source = """
import os
from pathlib import Path
from scripts.openbind.profiling import stack_optimizer_pair_rank as worker
env = os.environ
folder = Path(env["ATTEMPT"])
config = Path((folder / "run").read_text().strip()) / "runner.yaml"
for rank in range(8):
    env.update(SLURM_PROCID=str(rank), SLURM_LOCALID=str(rank))
    expected = (folder, rank, env["RUN_KEY"] == "candidate-batched")
    if worker.role(config) != expected:
        raise AssertionError("Swapped optimizer roles")
for name, wrong in (("OF3_TRAIN_SEED", "42"), ("PARENT", "parent-cueq-384-8051")):
    saved, env[name] = env[name], wrong
    try:
        worker.role(config)
    except ValueError:
        env[name] = saved
    else:
        raise AssertionError(name)
"""
        for i, key in enumerate(PAIR.KEYS):
            env = ranks.OptimizerWorkerTests.environment(self, key, 0)[0]
            env.update(
                PYTHONPATH=PAIR.side(key) + "/src",
                OF3_TRAIN_SEED="43",
                PARENT=f"parent-cueq-384-{replay.PARENT}",
                SLURM_JOB_ID=str(JOBS[i]),
                ATTEMPT=str(self.folders[i]),
            )
            subprocess.run(
                [sys.executable, "-BS", "-c", source],
                cwd=self.root,
                env=env,
                check=True,
                timeout=30,
            )

    def test_order(self):
        self.command(*JOBS[::-1], good=False)
        with replaced(
            self.root / "submission/ids", "candidate-batched", "candidate-compiled"
        ):
            self.command(*JOBS, good=False)
        self.postcheck(1, False)
        a, b = self.folders
        with absent(a / "verified", b / "verified"):
            self.postcheck(0, False)
            self.postcheck(1, False)
            with absent(a / "run"):
                self.postcheck(1)
                self.command(*JOBS, good=False)
                with replaced(
                    self.runs[1] / "dispatch.json",
                    '"_checked_index_batch": 12',
                    '"_checked_index_batch": 4',
                ):
                    self.postcheck(1, False)
        with absent(a / "verified"):
            self.postcheck(0)
            self.command(*JOBS, good=False)
            with replaced(
                self.runs[1] / "replay/epoch-00002/rank-00007.pt", "state-7", "state-0"
            ):
                self.postcheck(0, False)

    def test_tamper(self):
        a, b = self.folders
        left, right = self.runs
        for path, before, after in (
            (a / "audit.json", "audit-9635", "audit-8050"),
            (b / "node", "private", "other"),
            (b / "rank-7/adds-counts.json", '"fused": 48', '"fused": 47'),
            (
                left / "dispatch.json",
                '"first_index_groups": 12',
                '"first_index_groups": 4',
            ),
            (
                right / "dispatch.json",
                '"turbo_attention": 600',
                '"turbo_attention": 360',
            ),
            (right / "replay/epoch-00002/rank-00007.pt", "state-7", "state-0"),
            (self.root / "candidate.patch", "diff --git", "changed"),
        ):
            with self.subTest(path=path.name), replaced(path, before, after):
                self.command(*JOBS, good=False)
