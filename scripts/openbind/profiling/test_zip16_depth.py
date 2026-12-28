"""Rehearse the two 384-token depth roles with isolated synthetic receipts."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import (
    lead_cpu,
    rerun,
    zip16_receive,
    zip16_receive_prepare,
    zip16_stage,
)
from scripts.openbind.profiling import test_queue_thread as fixture
from scripts.openbind.profiling import zip16_depth as depth
from scripts.openbind.profiling import zip16_depth_prepare as prepare
from scripts.openbind.profiling import zip16_depth_rank as ranker
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack16 import stage_fixture
from scripts.openbind.profiling.test_zip16_compare import JOBS, PLAN
from scripts.openbind.profiling.test_zip16_receive import campaign

MODULE = "scripts.openbind.profiling.zip16_depth"


def _fresh(root):
    root.mkdir()
    return (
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


def _decoder_reference(root):
    write(root / "plan.json", _fresh(root))
    (_, _), (folder, _) = campaign(root, zip16_receive.JOBS)
    stream = zip16_stage.proof(rerun.ROOT)["stream"]
    for rank in range(16):
        full, first, timed = (
            stream[k]["candidate"]["volume_by_rank"][rank]
            for k in ("201_400", "221_244", "221_400")
        )
        warm = {k: v - timed[k] for k, v in full.items()}
        for n, volume in (
            (20, warm),
            (44, {k: warm[k] + v for k, v in first.items()}),
            (200, full),
        ):
            file = folder / f"zip-stream/candidate-{rank}-{n}.json"
            write(file, depth.read(file) | volume)


def _payload(rank):
    batch = fixture.record(rank, 200)
    q, r = divmod(lead_cpu.TENSORS, 3200)
    for i, d in enumerate(batch["deliveries"]["draws"]):
        d["cpu_unpinned"] = q + int(rank * 200 + i < r)
    return batch


def _receive_reference(root):
    zip16_receive_prepare.build(root, bounded=True)
    runs = campaign(root, depth.JOBS, bounded=True)
    for side, (folder, _) in zip(depth.SIDES, runs, strict=True):
        path = folder.rename(folder.with_name(folder.name + "x"))
        (root / side / "plan/clean-1").write_text(str(path))
    for rank, rows in enumerate(lead_cpu.schedule()):
        batch = _payload(rank)
        batch["deliveries"]["prefetch"] = 12
        for d, (_, lag, wait) in zip(batch["deliveries"]["draws"], rows, strict=True):
            d.update(ready_minus_request_ns=lag, wait_ns=wait)
        write(path / f"rank-{rank}/receiver.json", batch)


def _pair(root):
    plan = prepare.adapt(root, _fresh(root))
    runs = campaign(root, JOBS, bounded=True)
    for side, (attempt, _) in zip(depth.SIDES, runs, strict=True):
        for rank in range(16):
            folder = attempt / f"rank-{rank}"
            effective = depth.DEPTHS[side]
            batch = _payload(rank)
            batch["deliveries"]["prefetch"] = effective
            write(folder / "receiver.json", batch)
            write(
                folder / "depth.json",
                dict(
                    version=1,
                    rank=rank,
                    depth=effective,
                    requests_ns=[i * 4_000_000_000 for i in range(200)],
                    waits_ns=[40] * 200,
                    samples=[
                        dict(
                            batch["resources"][0], step=s, fd_limit=65536, worker_fds=24
                        )
                        for s in ranker.SAMPLES
                    ],
                ),
            )
    return plan, runs


class Campaign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        stage_fixture(stage)
        parent = stage / "profiling"
        _decoder_reference(parent / zip16_receive.REFERENCE)
        cls.ref = parent / depth.REFERENCE
        _receive_reference(cls.ref)
        cls.root = parent / "repeat-depth"
        cls.plan, cls.runs = _pair(cls.root)

    def invoke(self, *args, side="candidate", stdin=False, ok=True):
        p = subprocess.run(
            [
                sys.executable,
                "-BS",
                *(["-"] if stdin else ["-m", MODULE]),
                *map(str, args),
            ],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH=side + "/src"),
            input=(rerun.HERE / "zip16_depth.py").read_bytes() if stdin else None,
            capture_output=True,
        )
        if ok:
            self.assertEqual(p.returncode, 0, p.stderr)
        else:
            self.assertNotEqual(p.returncode, 0)
            self.assertEqual(p.stdout, b"")
            self.assertNotIn(str(self.root).encode(), p.stderr)
        return p.stdout

    def test_preflight(self):
        self.invoke("check")
        self.invoke("preflight")
        with replaced(self.ref / "submission/ids", "9516", "9517"):
            self.invoke("preflight", ok=False)
        with replaced(
            self.root.parents[1] / "audit-8431/rank-00015.jsonl",
            '"valid_tokens": 301',
            '"valid_tokens": 300',
        ):
            self.invoke("preflight", ok=False)
        for side in depth.SIDES:
            tools = self.root / side / "src" / zip16_stage.TOOLS
            depth.check_rank_files(tools)
            self.assertFalse((tools / "zip16_receive_rank.py").exists())
            with replaced(tools / "queue_thread.py", "DEPTH = 12", "DEPTH = 16"):
                self.invoke("check", ok=False)
            with replaced(tools / depth.TIMINGS, "9548", "9549"):
                self.invoke("check", ok=False)

    def test_both_roles(self):
        for side, (attempt, run) in zip(depth.SIDES, self.runs, strict=True):
            marker = attempt / "verified"
            marker.rename(attempt / "pending")
            try:
                self.invoke(run, attempt, depth.KEY, side=side)
            finally:
                (attempt / "pending").rename(marker)
        report = json.loads(self.invoke(*JOBS, stdin=True))
        self.assertEqual(report["depth_order"], [16, 12])
        self.assertEqual(report["depth16"]["job"], JOBS[0])
        self.assertEqual(report["depth12"]["job"], JOBS[1])
        self.assertEqual(report["reference_job"], 9516)
        self.assertEqual(report["cpu_job"], 9548)
        self.assertAlmostEqual(report["comparison"]["throughput_pct"], -20)
        self.assertEqual(report["comparison"]["seconds_saved_per_update"], -1)
        for d in (12, 16):
            arm = report[f"depth{d}"]
            self.assertEqual(arm["depth"], d)
            self.assertEqual(arm["receiver"]["timed"]["deliveries"], 2880)
            self.assertEqual(arm["handoff"]["371_400"]["late_steps"], 15)
            self.assertEqual(arm["queue_resources"]["samples"], 128)
            self.assertEqual(arm["stream"]["201_400"]["native_members"], 0)

    def test_reject_drift(self):
        for extra in (
            dict(zip16_depth_pair=1),
            dict(zip16_depths=[12, 16]),
            dict(zip16_depths=[16.0, 12]),
            dict(decoder_first=True),
            dict(zip16_bounded=False),
            dict(zip16_depth_cpu_sha256="1" * 64),
            dict(jobs=self.plan["jobs"][::-1]),
        ):
            with self.assertRaises(ValueError):
                depth.validate_plan(self.plan | extra)
        self.invoke(*JOBS[::-1], ok=False)
        (first, _), (second, _) = self.runs
        for path, before, after in (
            (first / "rank-15/receiver.json", '"prefetch": 16', '"prefetch": 12'),
            (second / "rank-2/depth.json", '"depth": 12', '"depth": 16'),
            (first / "rank-0/depth.json", '"worker_fds": 24', '"worker_fds": 65536'),
            (second / "rank-3/depth.json", '"waits_ns": [40', '"waits_ns": [41'),
            (first / "rank-11/depth.json", '"requests_ns": [0', '"requests_ns": [1'),
            (first / "job.log", "depth=12", "depth=16"),
            (first / "node", "private", "other"),
            (self.root / "submission/ids", "90002", "90004"),
        ):
            with self.subTest(path=path.name), replaced(path, before, after):
                self.invoke(*JOBS, ok=False)

    def test_dry(self):
        cmd = [
            sys.executable,
            "-BS",
            str(rerun.HERE / "rerun.py"),
            "S01",
            "--zip-wide-12",
            "--zip16-pair",
            "--zip16-receive",
            "--zip16-bounded",
            "--zip16-depth-pair",
            "--pairs",
            "1",
            "--parent-job",
            "8433",
            "--audit-job",
            "8431",
            "--node",
            "worker-1,worker-2",
        ]
        result = subprocess.run(cmd, check=True, text=True, capture_output=True)
        depth.validate_plan(json.JSONDecoder().raw_decode(result.stdout)[0])
        self.assertIn("baseline clean-1 100\ncandidate clean-1 101", result.stdout)
        self.assertIn("Local rehearsal only", result.stdout)
        cmd.remove("--zip16-bounded")
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)


class SyntheticData(fixture.PrefixDataset):
    def __len__(self):
        return 3200

    def __getitem__(self, i):
        sample = super().__getitem__(i)
        sample["token_mask"] = sample["token_mask"][:, :384].clone()
        return sample


class Data(fixture.PrefixData):
    def __init__(self):
        super().__init__()
        self.trainer.num_nodes = 2
        self.trainer.world_size = 16
        self.epoch_len = 3200
        self.crop.token_crop.token_budget = 384
        self.datasets_by_mode["train"] = SyntheticData()

    def train_dataloader(self):
        import torch

        dataset = self.datasets_by_mode["train"]
        sampler = torch.utils.data.DistributedSampler(
            dataset, num_replicas=16, rank=0, shuffle=False, seed=42
        )
        sampler.set_epoch(1)
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            sampler=sampler,
            num_workers=1,
            generator=self.generators["train"],
            collate_fn=fixture.first,
            worker_init_fn=fixture.worker_init,
            prefetch_factor=12,
            multiprocessing_context="forkserver",
            timeout=30,
        )


class Receiver(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "Needs CPU Torch")
    def test_live_iterator(self):
        import torch

        if not str(torch.__version__).startswith("2.10."):
            self.skipTest("Requires PyTorch 2.10")
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        tools = root / zip16_stage.TOOLS
        tools.mkdir(parents=True)
        zip16_receive_prepare.handoff(root)
        source = tools / "queue_thread.py"
        prepare.instrument(source)
        self.assertEqual(rerun.sha(source), depth.PINS["queue_thread.py"])
        self.enterContext(patch.object(sys, "path", [str(tools), *sys.path]))
        previous = sys.modules.pop("queue_thread", None)
        if previous is not None:
            self.addCleanup(sys.modules.__setitem__, "queue_thread", previous)
        self.addCleanup(sys.modules.pop, "queue_thread", None)
        queue = importlib.import_module("queue_thread")
        usage = queue.usage
        types = ("train", torch.utils.data.DistributedSampler, fixture.first)
        results = []
        for d in (16, 12):
            data = Data()
            clock = ranker.Clock(queue, 0, d)
            with (
                fixture.simulated_cuda(),
                patch.object(queue, "_training_types", return_value=types),
                patch.object(queue, "CLOCK", clock),
                patch.object(queue, "DEPTH", d),
                # The login shell may have a different descriptor limit.
                patch.object(queue, "usage", lambda i: usage(i) | {"fd_limit": 65536}),
                queue.startup_guard(),
                queue.training_prefix(0, count=200) as state,
            ):
                state.attach(data.trainer)
                loader = data.trainer.train_dataloader = data.train_dataloader()
                self.assertEqual(loader.prefetch_factor, 12)
                it = iter(loader)
                self.assertEqual(it._prefetch_factor, d)
                rows = [next(it)["draw"][2].tolist() for _ in range(200)]
                results.append(rows)
                self.assertIsNone(next(it, None))
                ranker.validate(clock.receipt(), state.receipt(), 0, d)
            self.assertFalse(it._pin_memory_thread.is_alive())
        self.assertEqual(*results)

    def test_worker_assignment(self):
        for side in depth.SIDES:
            root = Path(self.enterContext(tempfile.TemporaryDirectory()))
            route = SimpleNamespace(DEPTH=12, CLOCK=None)
            worker = SimpleNamespace(
                _config=lambda path, side=side, root=root: (root, side, 12)
            )

            def abort(
                path,
                rank,
                key,
                folder,
                metrics,
                pilot,
                q,
                *,
                side=side,
                worker=worker,
                root=root,
            ):
                self.assertEqual(key, "candidate-receive")
                self.assertEqual(worker._config(path), (root, "baseline", 12))
                self.assertEqual(q.DEPTH, depth.DEPTHS[side])
                raise RuntimeError("abort")

            with self.assertRaisesRegex(RuntimeError, "abort"):
                ranker.run(
                    "runner", worker, SimpleNamespace(run=abort), route, None, None
                )
            self.assertEqual(worker._config("runner"), (root, side, 12))
            self.assertIsNone(route.CLOCK)
            self.assertEqual(route.DEPTH, 12)
