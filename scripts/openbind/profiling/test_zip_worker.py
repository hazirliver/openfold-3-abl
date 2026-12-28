"""Exercise the private launcher hook with a synthetic one-worker loader."""

import json
import multiprocessing
import os
import random
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import zip_replay, zip_stream, zip_worker

MODULE = "openfold3.core.data.framework.data_module"
HERE = Path(__file__).resolve().parent
SEEDED = []


def _seed(worker_id):
    SEEDED.append(worker_id)
    random.seed(413)


def _child(initializer, side):
    """The forkserver imports this function afresh, as in the actual loader."""
    stats = zip_replay.ZERO.copy()
    reader = SimpleNamespace(_BoundedArchive="bounded")

    class Data:
        def create_msa_features(self, number):
            if reader._BoundedArchive == "native":
                for k in stats:
                    if k.startswith("native_"):
                        stats[k] += 1
            return number

    original = Data.create_msa_features
    modules = {
        "openfold3.core.data.io.sequence.msa": reader,
        "openfold3.core.data.framework.single_datasets.base_of3": SimpleNamespace(
            BaseOF3Dataset=Data
        ),
    }
    with (
        patch.dict(sys.modules, modules),
        patch.object(zip_stream, "stats", side_effect=stats.copy),
        patch.object(zip_stream, "wrap", return_value="native"),
    ):
        initializer(0)
        data = Data()
        if any(data.create_msa_features(i) != i for i in range(200)):
            raise ValueError("Worker changed synthetic output")
        if (
            SEEDED != [0]
            or random.getstate() != random.Random(413).getstate()
            or reader._BoundedArchive != "bounded"
            or Data.create_msa_features is not original
            or stats["native_members"] != (200 if side == "candidate" else 0)
        ):
            raise ValueError("Incorrect worker initialization or cleanup")


class _DataModule:
    global_rank = 3
    world_size = 8
    data_seed = 42
    epoch_len = 1600

    def __init__(self):
        self.loader = SimpleNamespace(
            batch_size=1,
            num_workers=1,
            persistent_workers=False,
            prefetch_factor=8,
            in_order=True,
            multiprocessing_context=multiprocessing.get_context("forkserver"),
            generator=object(),
            worker_init_fn=_seed,
        )

    def train_dataloader(self):
        return self.loader

    def val_dataloader(self):
        return "validation"


@contextmanager
def _snapshot(side):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        campaign = root / side
        attempt = campaign / "cueq-384-off.aB12cd34"
        attempt.mkdir(parents=True)
        path = campaign / "runs/compare-cueq-384-123/runner.yaml"
        (attempt / "config").write_text("cueq 384 off 232 238 400 0\n")
        (attempt / "run").write_text(str(path.parent) + "\n")
        (campaign / "plan").mkdir()
        (campaign / "plan/clean-1").write_text(str(attempt) + "\n")
        plan = dict(
            zip_stream=True,
            shared_graph_loop=True,
            shared_readinto=True,
            case="S01",
            backend="cueq",
            crop=384,
            nodes=1,
            per_node=8,
            train_seed=42,
            turbo_runtime=8399,
            jobs=[[side, "clean-1", "off"]],
        )
        (root / "plan.json").write_text(json.dumps(plan))
        env = dict(
            PAIR_ROOT=str(root),
            C=str(campaign),
            ATTEMPT=str(attempt),
            RUN_KEY="clean-1",
            SLURM_PROCID="3",
            SLURM_LOCALID="3",
            SLURM_JOB_ID="123",
            SLURM_JOB_NUM_NODES="1",
            SLURM_NTASKS="8",
            OF3_TRIANGLE_BACKEND="cueq",
            OF3_SHARED_GRAPH_LOOP="1",
            OF3_TRAIN_SEED="42",
            RUNTIME="8399",
            MODE="off",
            STOP="400",
        )
        staged = campaign / "src/scripts/openbind/profiling/zip_worker.py"
        with (
            patch.dict(os.environ, env),
            patch.object(zip_worker, "__file__", str(staged)),
            patch.dict(sys.modules, {MODULE: SimpleNamespace(DataModule=_DataModule)}),
        ):
            yield path, attempt


class WorkerTest(unittest.TestCase):
    def test_staged_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "scripts/openbind/pilot_rank.py"
            target.parent.mkdir(parents=True)
            target.write_bytes((HERE.parent / "pilot_rank.py").read_bytes())
            subprocess.run(
                ["git", "apply", HERE / "zip-worker.patch"], cwd=tmp, check=True
            )
            source = target.read_text()
            self.assertIn(
                "with zip_worker.training(path):\n        runner.run()", source
            )
            compile(source, str(target), "exec")

    def test_forkserver(self):
        original = _DataModule.train_dataloader
        for side in ("baseline", "candidate"):
            with _snapshot(side) as (path, attempt):
                data = _DataModule()
                settings = vars(data.loader).copy()
                with zip_worker.training(path):
                    loader = data.train_dataloader()
                    self.assertIs(loader, data.loader)
                    self.assertEqual(data.val_dataloader(), "validation")
                    self.assertIs(loader.worker_init_fn.keywords["original"], _seed)
                    for name, value in settings.items():
                        if name != "worker_init_fn":
                            self.assertIs(getattr(loader, name), value)
                    proc = loader.multiprocessing_context.Process(
                        target=_child, args=(loader.worker_init_fn, side)
                    )
                    try:
                        proc.start()
                    except PermissionError:
                        # Some CI sandboxes prohibit the forkserver's Unix
                        # socket. Still exercise initializer serialization.
                        proc = multiprocessing.get_context("spawn").Process(
                            target=_child, args=(loader.worker_init_fn, side)
                        )
                        proc.start()
                    proc.join(30)
                    if proc.is_alive():
                        proc.terminate()
                        proc.join()
                    self.assertEqual(proc.exitcode, 0)
                self.assertIs(_DataModule.train_dataloader, original)
                for count in (20, 44, 200):
                    receipt = attempt / f"zip-stream/{side}-3-{count}.json"
                    row = json.loads(receipt.read_bytes())
                    self.assertEqual(row["rank"], 3)
                    self.assertEqual(row["count"], count)
                    self.assertEqual(
                        row["native_members"], count if side == "candidate" else 0
                    )
                rss = json.loads((attempt / f"zip-rss/{side}-3.json").read_bytes())
                self.assertEqual((rss["rank"], rss["count"]), (3, 200))
                self.assertGreater(rss["peak_kib"], 0)

    def test_reject_context_and_restore(self):
        original = _DataModule.train_dataloader
        with _snapshot("candidate") as (path, attempt):
            for key, bad in (
                ("MODE", "markers"),
                ("SLURM_LOCALID", "1"),
                ("RUN_KEY", "candidate-1"),
                ("C", str(attempt.parent.parent / "baseline")),
                ("OF3_SHARED_GRAPH_LOOP", "0"),
                ("RUNTIME", "1234"),
            ):
                with patch.dict(os.environ, {key: bad}), self.assertRaises(ValueError):
                    zip_worker._config(path)
            with self.assertRaises(ValueError):
                zip_worker._config(path.with_name("wrong"))
            for field, value in (
                ("num_workers", 2),
                ("prefetch_factor", 12),
                ("in_order", False),
                ("persistent_workers", True),
                ("worker_init_fn", None),
            ):
                data = _DataModule()
                setattr(data.loader, field, value)
                with self.assertRaises(ValueError), zip_worker.training(path):
                    data.train_dataloader()
                self.assertIs(_DataModule.train_dataloader, original)
            with self.assertRaises(ValueError), zip_worker.training(path):
                _DataModule().train_dataloader()  # skipped worker produces no receipt
            with self.assertRaises(ValueError), zip_worker.training(path):
                wrong_rank = _DataModule()
                wrong_rank.global_rank = 4
                wrong_rank.train_dataloader()
            with (
                self.assertRaisesRegex(RuntimeError, "trainer"),
                zip_worker.training(path),
            ):
                raise RuntimeError("trainer")
            self.assertIs(_DataModule.train_dataloader, original)
            plan = attempt.parent.parent / "plan.json"
            plan.write_text(
                json.dumps({**json.loads(plan.read_text()), "zip_stream": False})
            )
            with self.assertRaises(ValueError):
                zip_worker._config(path)

    def test_separate_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, candidate = (Path(tmp) / side for side in ("baseline", "candidate"))
            for folder in (base, candidate):
                folder.mkdir()
                for rank in range(8):
                    for n in (20, 44, 200):
                        values = dict.fromkeys(
                            zip_replay.FIELDS, n if folder == candidate else 0
                        )
                        row = dict(
                            rank=rank,
                            count=n,
                            elapsed_ns=100 * n,
                            cpu_ns=80 * n,
                            **values,
                        )
                        (folder / f"{folder.name}-{rank}-{n}.json").write_text(
                            json.dumps(row)
                        )
            result = zip_replay.summarize(base, 200, candidate_folder=candidate)
            self.assertEqual(
                result["221_400"]["candidate"]["total"]["native_members"], 8 * 180
            )
            for wrong in (base, Path(tmp)):
                with self.assertRaises(ValueError):
                    zip_replay.summarize(base, 200, candidate_folder=wrong)
            with self.assertRaises(ValueError):
                zip_replay.summarize(candidate, 200, candidate_folder=base)
            for folder in (base, candidate):
                extra = folder / "unexpected"
                extra.touch()
                with self.assertRaises(ValueError):
                    zip_replay.summarize(base, 200, candidate_folder=candidate)
                extra.unlink()
            (candidate / "candidate-1-200.json").unlink()
            with self.assertRaises(ValueError):
                zip_replay.summarize(base, 200, candidate_folder=candidate)


if __name__ == "__main__":
    unittest.main()
