"""Synthetic 16-rank schedule, matched delivery and fail-closed role gates."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun, stack16
from scripts.openbind.profiling import stack16_delivery as pair
from scripts.openbind.profiling import stack16_delivery_rank as worker
from scripts.openbind.profiling.stack16_delivery_prepare import adapt
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_stack16 import (
    campaign_fixture,
    lines,
    stage_fixture,
)

JOBS = (9600, 9601)


class ArchiveJob(int):
    """Reuse the stack16 fixture under the exact archived campaign names."""

    def __format__(self, spec):
        if spec == "08d":
            ref = pair.SMOKE if self == 9367 else pair.CONTROL
            return Path(ref).parents[2].name.removeprefix("repeat-")
        return super().__format__(spec)


def _arm(root, control, key, job):
    folder = pair.compare_runs.attempt(root, "candidate", key)
    run = root / "candidate/runs" / f"compare-turbo-768-{job}"
    shutil.copytree(control, run)
    for name, value in dict(id=job, node="one,two", run=run).items():
        (folder / name).write_text(str(value))
    src = pair.compare_runs.attempt(control.parents[2], "candidate", "candidate-scale")
    shutil.copy(src / "job.log", folder)
    (folder / "verified").touch()
    audit = pair.read(src / "audit.json")
    audit["matches"][0]["run"] = run.name
    write(folder / "audit.json", audit)
    for name in ("runner.yaml", "inputs.sha256"):
        path = run / name
        path.write_text(
            path.read_text()
            .replace(str(control), str(run))
            .replace(rerun.sha(control / "runner.yaml"), rerun.sha(run / "runner.yaml"))
        )
    obs = root / "observations" / key
    obs.mkdir(parents=True)
    for rank in pair.RANKS:
        start = folder / f"rank-{rank}"
        start.mkdir()
        receipt = record(rank, 200)
        write(start / "resource-check.json", receipt["resources"])
        if key == pair.KEYS[1]:
            write(start / "receiver.json", receipt)
        device = f"{600 + rank:064x}"
        log = run / f"metrics/rank-{rank:05d}.jsonl"
        rows = [json.loads(row) for row in log.read_text().splitlines()]
        rows[0]["device_assignment"] = device
        lines(log, rows)
        name = f"gpu-{rank:05d}.json"
        sensor = pair.read(control.parents[2] / "observations/candidate-scale" / name)
        write(obs / name, dict(sensor, job=str(job), device=device))
    write(run / "summary.json", pair.load_run(run)[0])
    return folder, run


def paired(stage):
    stage_fixture(stage)
    _, _, smoke = campaign_fixture(stage, ArchiveJob(9367))
    _, _, control = campaign_fixture(stage, ArchiveJob(9368), smoke)
    root = stage / "profiling/repeat-00000001"
    root.mkdir()
    plan = rerun.prepare(
        root,
        "suite",
        rerun.BASE,
        1,
        crop=768,
        candidate="turbo",
        turbo_runtime=8399,
        experiment="stack-compile",
        candidate_name="stack-compile",
        shared_prefetch=8,
        stack16=True,
    )
    for k in ("pairs", "seeds", "arms"):
        del plan[k]
    plan.update(
        case="candidate-scale",
        jobs=[["candidate", "candidate-scale", "off"]],
        backend="turbo",
        nodes=2,
        per_node=8,
        train_seed=42,
        parent_job=8433,
        audit_job=8432,
        stop=400,
        observe=1,
        stack16_smoke_reference=pair.SMOKE,
    )
    adapt(root, plan)
    write(root / "plan.json", plan)
    proc = subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, capture_output=True, text=True
    )
    if proc.returncode:
        raise AssertionError(proc.stderr)
    (root / "submission/ids").write_text(
        "".join(f"candidate {k} {j}\n" for k, j in zip(pair.KEYS, JOBS, strict=True))
    )
    arms = [_arm(root, control, k, j) for k, j in zip(pair.KEYS, JOBS, strict=True)]
    return root, plan, arms


class Delivery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, cls.plan, cls.arms = paired(cls.stage)
        cls.tools = cls.root / "candidate/src/scripts/openbind/profiling"

    def staged(self, *args):
        cmd = [sys.executable, "-BS"]
        if args:
            cmd += ["-m", pair.__name__, self.root, *args]
        else:
            cmd += ["-", *map(str, JOBS)]
        return subprocess.run(
            cmd,
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            text=True,
            capture_output=True,
            input=None if args else Path(pair.__file__).read_text(),
        )

    def test_archive_and_pair(self):
        pair.preflight(self.root, self.stage)
        self.assertEqual(
            stack16.extract((self.stage / pair.CONTROL).parents[2], 9368)["smoke_job"],
            9367,
        )
        result = self.staged()
        self.assertEqual(result.returncode, 0, result.stderr)
        for marker in ("private", "example", str(self.stage), "sha256", "one,two"):
            self.assertNotIn(marker, result.stdout)
        data = json.loads(result.stdout)
        self.assertFalse(data["same_reference_placement"])
        self.assertEqual(data["matched_chunk_heights"], 3200)
        self.assertEqual(data["comparison"]["throughput_pct"], 0)
        self.assertEqual(data["receive"]["receiver"]["timed"]["deliveries"], 2880)
        self.assertEqual(data["receive"]["receiver"]["warmup"]["deliveries"], 320)
        self.assertNotIn("receiver", data["sync"])
        for arm in ("sync", "receive"):
            self.assertEqual(data[arm]["preclip"]["count"], 3200)
            self.assertEqual(data[arm]["power"]["updates_near"], 2880)
            self.assertEqual(data[arm]["resources"]["max_open_fds"], 115)

    def test_worker_postcheck_before_marker(self):
        for key, (folder, _) in zip(pair.KEYS, self.arms, strict=True):
            done = folder / "verified"
            done.unlink()
            try:
                p = self.staged(folder, key)
                self.assertEqual(p.returncode, 0, p.stderr)
            finally:
                done.touch()
        self.assertNotEqual(self.staged(self.arms[0][0], pair.KEYS[1]).returncode, 0)

    def test_plans(self):
        rerun.validate_stack16(pair.normalized(self.plan))
        for override in (
            dict(jobs=self.plan["jobs"][::-1]),
            dict(stack16_delivery=1),
            dict(receiver_sha256=rerun.RECEIVER_SHA256),
            dict(observe=0),
            dict(stack16_control_reference=pair.SMOKE),
            dict(stack16_smoke_reference=pair.CONTROL),
            dict(shared_prefetch=12),
            dict(audit_job=8431),
            dict(nodes=1),
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                pair.validate_plan(self.plan | override)
        with self.assertRaises(ValueError):
            pair.extract(self.root, *JOBS[::-1])
        with (
            replaced(self.tools / "queue_thread.py", "range(16)", "range(8)"),
            self.assertRaises(ValueError),
        ):
            pair.check_files(self.tools)

    def test_receipts(self):
        sync, receive = (a for a, _ in self.arms)
        path = receive / "rank-15/receiver.json"
        for file, old, new in (
            (path, '"ordinal": 200', '"ordinal": 199'),
            (path, '"rank": 15', '"rank": 7'),
            (path, '"threaded": true', '"threaded": false'),
            (path, '"prefetch": 8', '"prefetch": 12'),
            (path, '"fds": 115', '"fds": 116'),
            (receive / "node", "one,two", "two,one"),
        ):
            with self.subTest(old=old), replaced(file, old, new):
                self.assertNotEqual(self.staged().returncode, 0)
        unexpected = sync / "rank-15/receiver.json"
        unexpected.symlink_to(path)
        try:
            with self.assertRaises(ValueError):
                pair.resources(sync, pair.KEYS[0])
        finally:
            unexpected.unlink()

    def test_rank_mapping(self):
        for i, ((attempt, run), key) in enumerate(
            zip(self.arms, pair.KEYS, strict=True)
        ):
            env = dict(
                PAIR_ROOT=str(self.root),
                ATTEMPT=str(attempt),
                RUN_KEY=key,
                MODE="off",
                STOP="400",
                ARM="turbo",
                OF3_TRIANGLE_BACKEND="turbo",
                OF3_NODES="2",
                OF3_PER_NODE="8",
                OF3_TRAIN_SEED="42",
                OF3_AUDIT_RANKS="16",
                SLURM_NTASKS="16",
                SLURM_JOB_NUM_NODES="2",
                SLURM_LOCALID="7",
                SLURM_NODEID="1",
                SLURM_PROCID="15",
                SLURM_JOB_ID=str(JOBS[i]),
                RUNTIME="8399",
                PARENT="parent-native-384-8433",
                TORCHINDUCTOR_COMPILE_THREADS="2",
                C=str(self.root / "candidate"),
                OF3_OBSERVE=str(self.root / "observations" / key),
            )
            path = run / "runner.yaml"
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(worker, "__file__", self.tools / pair.ENTRY),
                patch.object(
                    worker.queue_thread, "__file__", self.tools / "queue_thread.py"
                ),
                patch.object(
                    worker.receive_rank, "__file__", self.tools / "receive_rank.py"
                ),
                patch.object(worker.receive_rank, "run") as invoke,
            ):
                worker.run(path, None, None)
                self.assertEqual(
                    invoke.call_args.args[:4],
                    (
                        path,
                        15,
                        ("candidate-sync", "candidate-receive")[i],
                        attempt / "rank-15",
                    ),
                )
                for wrong in (
                    dict(SLURM_LOCALID="15"),
                    dict(SLURM_NODEID="0"),
                    dict(RUN_KEY=pair.KEYS[1 - i]),
                    dict(OF3_AUDIT_RANKS="8"),
                ):
                    with patch.dict(os.environ, wrong), self.assertRaises(ValueError):
                        worker.role(path)
