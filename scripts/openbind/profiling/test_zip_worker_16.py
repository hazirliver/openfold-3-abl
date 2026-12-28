"""Verify the isolated 2×8 synchronous worker against the existing ZIP fixtures."""

import importlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind import profiling
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import test_zip_worker as fixture

HERE = Path(__file__).resolve().parent
TOOLS = "scripts/openbind/profiling"
JOBS = [["baseline", "clean-1", "off"], ["candidate", "clean-1", "off"]]
WORKER = "910f15c3b6713dbc7d3eba72b3b3f50e3151340e769f0028a5752a87bb9c5cf5"
REPLAY = "6aff3c293ca216236464727b31e3b674b00c59092b12d303d3af13b301b4b61a"


def overlay(src):
    tools = src / TOOLS
    tools.mkdir(parents=True)
    for name in ("zip_worker.py", "zip_replay.py", "archive_cost.py", "zip_stream.py"):
        shutil.copyfile(HERE / name, tools / name)
    for patches in (
        ("zip-wide.patch", "zip-worker-wide.patch"),
        ("zip-worker-16.patch",),
    ):
        subprocess.run(
            ["git", "apply", f"--directory={TOOLS}", *(HERE / p for p in patches)],
            check=True,
            cwd=src,
            capture_output=True,
        )
    return tools


@contextmanager
def staged(side, rank):
    with fixture._snapshot(side) as (path, attempt):
        root = attempt.parent.parent
        tools = overlay(attempt.parent / "src")
        plan_file = root / "plan.json"
        plan = json.loads(plan_file.read_bytes())
        plan.update(
            zip16_pair=True,
            experiment="zip-wide-12",
            nodes=2,
            parent_job=8433,
            audit_job=8431,
            jobs=JOBS,
        )
        plan_file.write_text(json.dumps(plan))
        env = dict(
            SLURM_PROCID=str(rank),
            SLURM_LOCALID=str(rank % 8),
            SLURM_NODEID=str(rank // 8),
            SLURM_NTASKS="16",
            SLURM_JOB_NUM_NODES="2",
            OF3_NODES="2",
            OF3_PER_NODE="8",
            OF3_AUDIT_RANKS="16",
            PARENT="parent-native-384-8433",
            AUDIT_384="audit-8431",
            OF3_OBSERVE=str(root / f"observations/{side}-clean-1"),
        )
        # Give forkserver a real importable initializer from the temporary tree.
        with (
            patch.dict(os.environ, env),
            patch.object(sys, "path", [str(tools), *sys.path]),
            patch.dict(sys.modules),
        ):
            for name in ("zip_replay", "zip_worker"):
                sys.modules.pop(name, None)
            replay = importlib.import_module("zip_replay")
            with patch.object(profiling, "zip_replay", replay):
                worker = importlib.import_module("zip_worker")
            yield worker, path, attempt


def data(rank):
    dm = fixture._DataModule()
    dm.world_size = 16
    dm.epoch_len = 3200
    dm.global_rank = rank
    dm.loader.prefetch_factor = 12
    dm.loader.sampler = SimpleNamespace(
        rank=rank, num_replicas=16, seed=42, epoch_len=3200
    )
    return dm


class Worker16Test(unittest.TestCase):
    def test_pins_and_rank_mapping(self):
        self.assertEqual(profiling.zip_replay.RANKS, range(8))
        with staged("baseline", 8) as (worker, path, attempt):
            self.assertEqual(rerun.sha(Path(worker.__file__)), WORKER)
            self.assertEqual(rerun.sha(Path(worker.zip_replay.__file__)), REPLAY)
            for rank in range(16):
                with patch.dict(
                    os.environ,
                    SLURM_PROCID=str(rank),
                    SLURM_NODEID=str(rank // 8),
                    SLURM_LOCALID=str(rank % 8),
                ):
                    self.assertEqual(worker._config(path), (attempt, "baseline", rank))
            for key, value in (
                ("SLURM_PROCID", "16"),
                ("SLURM_NODEID", "0"),
                ("SLURM_LOCALID", "8"),
                ("SLURM_NTASKS", "8"),
                ("SLURM_JOB_NUM_NODES", "1"),
                ("OF3_PER_NODE", "4"),
                ("OF3_AUDIT_RANKS", "8"),
                (
                    "OF3_OBSERVE",
                    str(attempt.parent.parent / "observations/candidate-clean-1"),
                ),
                ("RUN_KEY", "clean-2"),
                ("AUDIT_384", "audit-8047"),
                ("PARENT", "parent-cueq-384-8051"),
                ("RUNTIME", "8400"),
                ("MODE", "markers"),
                ("STOP", "244"),
            ):
                with (
                    self.subTest(key=key),
                    patch.dict(os.environ, {key: value}),
                    self.assertRaises(ValueError),
                ):
                    worker._config(path)
        self.assertEqual(profiling.zip_replay.RANKS, range(8))

    def test_wrong_plans(self):
        with staged("candidate", 15) as (worker, path, attempt):
            file = attempt.parent.parent / "plan.json"
            plan = json.loads(file.read_bytes())
            self.assertEqual(worker._config(path), (attempt, "candidate", 15))
            for change in (
                dict(zip16_pair=1),
                dict(zip_stream=False),
                dict(experiment="zip-stream"),
                dict(nodes=1),
                dict(train_seed=43),
                dict(parent_job=8051),
                dict(audit_job=8047),
                dict(shared_readinto=False),
                dict(shared_graph_loop=False),
                dict(jobs=JOBS[::-1]),
                dict(jobs=JOBS + JOBS),
                dict(receiver_pair_384=True),
                dict(index_pair_384=True),
                dict(norm_pair_384=True),
            ):
                file.write_text(json.dumps(plan | change))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    worker._config(path)

    def test_reject_wrong_loader_before_receipts(self):
        original = fixture._DataModule.train_dataloader
        with staged("candidate", 9) as (worker, path, _):
            with (
                self.assertRaisesRegex(RuntimeError, "teardown"),
                worker.training(path),
            ):
                for target, key, value in (
                    ("data", "global_rank", 1),
                    ("data", "world_size", 8),
                    ("data", "epoch_len", 1600),
                    ("loader", "prefetch_factor", 8),
                    ("loader", "num_workers", 2),
                    ("loader", "persistent_workers", True),
                    ("loader", "in_order", False),
                    ("sampler", "num_replicas", 8),
                    ("sampler", "rank", 1),
                    ("sampler", "seed", 43),
                    ("sampler", "epoch_len", 1600),
                ):
                    dm = data(9)
                    objects = dict(data=dm, loader=dm.loader, sampler=dm.loader.sampler)
                    setattr(objects[target], key, value)
                    with (
                        self.subTest(target=target, key=key),
                        self.assertRaises(ValueError),
                    ):
                        dm.train_dataloader()
                data(9).train_dataloader()
                with self.assertRaises(ValueError):
                    data(9).train_dataloader()
                raise RuntimeError("teardown")
            self.assertIs(fixture._DataModule.train_dataloader, original)
            with self.assertRaises(ValueError), worker.training(path):
                data(9).train_dataloader()  # no worker receipts

    def test_both_decoders_and_global_worker_receipts(self):
        for side, rank in (("baseline", 8), ("candidate", 15)):
            with staged(side, rank) as (worker, path, attempt):
                dm = data(rank)
                settings = vars(dm.loader).copy()
                with worker.training(path):
                    loader = dm.train_dataloader()
                    self.assertEqual(dm.val_dataloader(), "validation")
                    for field, value in settings.items():
                        if field != "worker_init_fn":
                            self.assertIs(getattr(loader, field), value)
                    init = loader.worker_init_fn
                    self.assertIs(init.func, worker.zip_replay.install)
                    self.assertIs(init.keywords["original"], fixture._seed)
                    self.assertEqual(init.keywords["rank"], rank)
                    self.assertEqual(init.keywords["side"], side)
                    args = dict(target=fixture._child, args=(init, side))
                    proc = loader.multiprocessing_context.Process(**args)
                    try:
                        proc.start()
                    except PermissionError:
                        proc = multiprocessing.get_context("spawn").Process(**args)
                        proc.start()
                    proc.join(30)
                    if proc.is_alive():
                        proc.terminate()
                        proc.join()
                    self.assertEqual(proc.exitcode, 0)
                for n in (20, 44, 200):
                    f = attempt / f"zip-stream/{side}-{rank}-{n}.json"
                    row = json.loads(f.read_bytes())
                    self.assertEqual((row["rank"], row["count"]), (rank, n))
                    self.assertEqual(
                        row["native_members"], n if side == "candidate" else 0
                    )
                    self.assertEqual(row["fallback_members"], 0)
                rss = json.loads((attempt / f"zip-rss/{side}-{rank}.json").read_bytes())
                self.assertEqual((rss["rank"], rss["count"]), (rank, 200))
                self.assertGreater(rss["peak_kib"], 0)
                with self.assertRaises(ValueError), worker.training(path):
                    self.fail("A second attempt reused the old receipts")

    def test_three_paired_windows(self):
        with staged("candidate", 15) as (worker, _, attempt):
            replay = worker.zip_replay
            folders = {}
            for side in ("baseline", "candidate"):
                folder = folders[side] = attempt / side
                folder.mkdir()
                for rank in range(16):
                    for n in (20, 44, 200):
                        v = n * (rank + 1) if side == "candidate" else 0
                        row = dict(
                            rank=rank,
                            count=n,
                            elapsed_ns=1000 * n,
                            cpu_ns=900 * n,
                            native_members=v,
                            native_ns=10 * v,
                            native_input_bytes=20 * v,
                            native_output_bytes=300 * v,
                            fallback_members=0,
                            fallback_ns=0,
                            fallback_input_bytes=0,
                            fallback_output_bytes=0,
                        )
                        path = folder / f"{side}-{rank}-{n}.json"
                        path.write_text(json.dumps(row))

            def read():
                return replay.summarize(
                    folders["baseline"], 200, candidate_folder=folders["candidate"]
                )

            windows = read()
            for name, n in (("201_400", 200), ("221_244", 24), ("221_400", 180)):
                rows = windows[name]
                self.assertEqual(rows["baseline"]["total"]["native_members"], 0)
                self.assertEqual(
                    [v["native_members"] for v in rows["candidate"]["volume_by_rank"]],
                    [n * (r + 1) for r in range(16)],
                )
            path.write_text(json.dumps(row | {"rank": 7}))
            with self.assertRaises(ValueError):
                read()
            path.unlink()
            with self.assertRaises(ValueError):
                read()
