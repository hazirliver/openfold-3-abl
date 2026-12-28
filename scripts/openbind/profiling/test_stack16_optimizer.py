"""Run the staged 2x8 optimizer workers and reader with CPU fixtures only."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack16_optimizer as pair
from scripts.openbind.profiling import stack16_optimizer_prepare as prepare
from scripts.openbind.profiling import stack16_optimizer_rank as worker
from scripts.openbind.profiling import test_stack16_delivery as base
from scripts.openbind.profiling import test_stack_optimizer_pair_rank as stock
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import record

JOBS = (9700, 9701)


def arm(root, control, key, job):
    """Attach matching measurements to the exact staged command for each role."""
    side = pair.side(key)
    attempt = pair.compare_runs.attempt(root, side, key)
    run = root / side / f"runs/compare-turbo-768-{job}"
    shutil.copytree(control, run)
    ref = pair.compare_runs.attempt(control.parents[2], "candidate", "candidate-scale")
    shutil.copy(ref / "job.log", attempt)
    for name, value in dict(id=job, run=run, node="one,two").items():
        (attempt / name).write_text(str(value))
    (attempt / "verified").touch()
    audit = pair.read(ref / "audit.json")
    audit["matches"][0]["run"] = run.name
    write(attempt / "audit.json", audit)
    path = run / "runner.yaml"
    path.write_text(path.read_text().replace(str(control), str(run)))
    inputs = run / "inputs.sha256"
    inputs.write_text(
        inputs.read_text()
        .replace(str(control), str(run))
        .replace(rerun.sha(control / "runner.yaml"), rerun.sha(path))
    )
    if side == "candidate":
        calls = run / "dispatch.json"
        write(calls, pair.read(calls) | {rerun.CLIP_CALL: 1})
    replay = run / "replay/epoch-00002"
    replay.mkdir(parents=True)
    obs = root / "observations" / key
    obs.mkdir(parents=True)
    for rank in pair.RANKS:
        (replay / f"rank-{rank:05d}.pt").write_text(f"replay {rank}")
        out = attempt / f"rank-{rank}"
        out.mkdir()
        handoff = record(rank, 200)
        write(out / "resource-check.json", handoff["resources"])
        write(out / "receiver.json", handoff)
        device = f"{600 + rank:064x}"
        path = run / f"metrics/rank-{rank:05d}.jsonl"
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        rows[0]["device_assignment"] = device
        base.lines(path, rows)
        name = f"gpu-{rank:05d}.json"
        sensor = pair.read(control.parents[2] / "observations/candidate-scale" / name)
        write(obs / name, dict(sensor, job=str(job), device=device))
    write(run / "summary.json", pair.load_run(run)[0])
    return attempt, run


def paired(stage, name="repeat-00000001", jobs=JOBS):
    from scripts.openbind.profiling.test_stack16_optimizer_prepare import fresh
    from scripts.openbind.profiling.test_stack16_optimizer_smoke import fixture

    base.stage_fixture(stage)
    _, _, smoke = base.campaign_fixture(stage, base.ArchiveJob(9367))
    _, _, control = base.campaign_fixture(stage, base.ArchiveJob(9368), smoke)
    prefix = fixture(stage, 9699) / "candidate/runs/compare-turbo-768-9699"
    root = stage / "profiling" / name
    root.mkdir()
    plan = prepare.adapt(root, fresh(root), str(prefix.relative_to(stage)))
    subprocess.run(
        ["bash", "run_pair.sh", "dry"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    (root / "submission/ids").write_text(
        "".join(
            f"{pair.side(k)} {k} {j}\n" for k, j in zip(pair.KEYS, jobs, strict=True)
        )
    )
    arms = [arm(root, control, key, j) for key, j in zip(pair.KEYS, jobs, strict=True)]
    return root, plan, arms


class Optimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, cls.plan, cls.arms = paired(cls.stage)
        cls.prefix = cls.stage / cls.plan["optimizer_smoke_reference"]
        path = cls.root / "baseline/src/scripts/openbind/dispatch.py"
        spec = spec_from_file_location("test_dispatch", path)
        cls.dispatch = module_from_spec(spec)
        with patch.dict(
            sys.modules, pytorch_lightning=SimpleNamespace(Callback=object)
        ):
            spec.loader.exec_module(cls.dispatch)

    def staged(self, key=None):
        cmd = [sys.executable, "-BS"]
        src = "candidate"
        if key is not None:
            src = pair.side(key)
            attempt, _ = self.arms[pair.KEYS.index(key)]
            cmd += ["-m", pair.__name__, self.root, attempt, key]
        else:
            cmd += ["-", *map(str, JOBS)]
        return subprocess.run(
            cmd,
            cwd=self.root,
            text=True,
            capture_output=True,
            env=dict(PYTHONPATH=f"{src}/src"),
            input=Path(pair.__file__).read_text() if key is None else None,
        )

    def test_reader(self):
        self.assertEqual(pair.preflight(self.root, self.stage), self.plan)
        result = self.staged()
        self.assertEqual(result.returncode, 0, result.stderr)
        for private in ("private", str(self.stage), "example", "one,two", "sha256"):
            self.assertNotIn(private, result.stdout)
        row = json.loads(result.stdout)
        self.assertEqual((row["smoke_job"], row["optimizer_smoke_job"]), (9367, 9699))
        self.assertEqual(row["reference_job"], 9368)
        self.assertEqual(row["matched_chunk_heights"], 3200)
        self.assertEqual(row["compiled_calls_per_arm"], 102400)
        self.assertEqual(row["comparison"]["matched_replay_ranks"], 16)
        self.assertEqual(row["comparison"]["throughput_pct"], 0)
        self.assertFalse(row["same_reference_placement"])
        for i, key in enumerate(("compiled", "batched")):
            arm = row[key]
            self.assertEqual((arm["job"], arm["first_clip_calls"]), (JOBS[i], i))
            self.assertEqual(arm["receiver"]["warmup"]["deliveries"], 320)
            self.assertEqual(arm["receiver"]["timed"]["deliveries"], 2880)
            self.assertEqual(arm["preclip"]["count"], 3200)
            self.assertEqual(arm["power"]["updates_near"], 2880)

    def test_worker_postchecks(self):
        for key, (attempt, _) in zip(pair.KEYS, self.arms, strict=True):
            marker = attempt / "verified"
            marker.unlink()
            try:
                result = self.staged(key)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(result.stdout)
                self.assertNotEqual(self.staged().returncode, 0)
            finally:
                marker.touch()
            with self.assertRaises(ValueError):
                pair.check_attempt(
                    self.root, attempt, pair.KEYS[1 - pair.KEYS.index(key)]
                )

    def test_plan(self):
        rerun.validate_stack16(pair.normalized(self.plan))
        for bad in (
            dict(stack16_optimizer=1),
            dict(expected_calls=[*self.plan["expected_calls"], rerun.CLIP_CALL]),
            dict(jobs=self.plan["jobs"][::-1]),
            dict(optimizer_smoke_reference=pair.delivery.SMOKE),
            dict(optimizer_smoke_reference="../escape"),
            dict(stack16_delivery=True),
            dict(receiver_sha256=rerun.RECEIVER_SHA256),
            dict(patch_sha256=rerun.STACK_LOOP_PATCH),
            dict(
                manifests=self.plan["manifests"] | {"candidate/core": rerun.PHASE_CORE}
            ),
            dict(optimizer_smoke_reference=pair.delivery.CONTROL),
        ):
            with self.subTest(override=bad), self.assertRaises(ValueError):
                pair.validate_plan(self.plan | bad)
        with self.assertRaises(ValueError):
            pair.extract(self.root, *JOBS[::-1])
        with self.assertRaises(ValueError):
            pair.delivery.validate_plan(self.plan)

    def test_receipts(self):
        (first, a), (second, b) = self.arms
        clip = f'"{rerun.CLIP_CALL}": 1'
        for file, old, new in (
            (a / "dispatch.json", "{", f'{{"{rerun.CLIP_CALL}": 0,'),
            (b / "dispatch.json", clip, clip[:-1] + "true"),
            (self.prefix / "dispatch.json", rerun.CLIP_CALL, "other"),
            (first / "rank-15/receiver.json", '"rank": 15', '"rank": 7'),
            (second / "rank-15/receiver.json", '"ordinal": 200', '"ordinal": 199'),
            (second / "node", "one,two", "two,one"),
            (b / "replay/epoch-00002/rank-00015.pt", "replay 15", "replay 7"),
            (first / "tools" / pair.ENTRY, "def role", "def other"),
            (b / "chunk-00015.json", '"calls": 32', '"calls": 31'),
        ):
            with self.subTest(file=file.name, field=old), replaced(file, old, new):
                result = self.staged()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn(str(self.stage), result.stderr)

    def environment(self, key, rank):
        i = pair.KEYS.index(key)
        attempt, run = self.arms[i]
        root = self.root / pair.side(key)
        env = dict(
            PAIR_ROOT=str(self.root),
            RUN_KEY=key,
            ATTEMPT=str(attempt),
            ARM="turbo",
            OF3_TRIANGLE_BACKEND="turbo",
            MODE="off",
            STOP="400",
            OF3_NODES="2",
            OF3_PER_NODE="8",
            OF3_TRAIN_SEED="42",
            OF3_AUDIT_RANKS="16",
            SLURM_NTASKS="16",
            SLURM_JOB_NUM_NODES="2",
            SLURM_LOCALID=str(rank % 8),
            SLURM_NODEID=str(rank // 8),
            SLURM_PROCID=str(rank),
            SLURM_JOB_ID=str(JOBS[i]),
            RUNTIME="8399",
            PARENT="parent-native-384-8433",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            C=str(root),
            OF3_OBSERVE=str(self.root / "observations" / key),
        )
        return env, attempt, run / "runner.yaml", root / "src" / pair.TOOLS / pair.ENTRY

    def test_rank_guards_and_dispatch(self):
        # Reuse the 9490/9491 CPU callback model with the new staged dispatch.
        for i, key in enumerate(pair.KEYS):
            env, attempt, path, entry = self.environment(key, 15)
            receipt = path.parent / "dispatch.json"
            original = receipt.read_bytes()
            self.addCleanup(receipt.write_bytes, original)
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(worker, "__file__", entry),
                patch.object(
                    worker.queue_thread, "__file__", entry.with_name("queue_thread.py")
                ),
                patch.object(
                    worker.receive_rank, "__file__", entry.with_name("receive_rank.py")
                ),
                patch.multiple(stock, worker=worker, pair=pair),
            ):
                self.assertEqual(worker.role(path), (attempt, 15, bool(i)))
                for wrong in (
                    dict(SLURM_LOCALID="15"),
                    dict(SLURM_NODEID="0"),
                    dict(OF3_AUDIT_RANKS="8"),
                    dict(RUN_KEY=pair.KEYS[1 - i]),
                    dict(OF3_REPLAY="1"),
                ):
                    with patch.dict(os.environ, wrong), self.assertRaises(ValueError):
                        worker.role(path)
                for rank in (0, 15):
                    stock.OptimizerWorkerTests.exercise(self, bool(i), rank)
                with self.assertRaisesRegex(ValueError, "optimizer route"):
                    stock.OptimizerWorkerTests.exercise(
                        self, bool(i), 15, mismatch=True
                    )
                if i:
                    with self.assertRaisesRegex(ValueError, "rescale count"):
                        stock.OptimizerWorkerTests.exercise(self, True, 0, repeats=2)
