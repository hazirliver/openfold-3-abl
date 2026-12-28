"""Apply the receiver and wide-reader patches only inside a temporary snapshot."""

import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import test_queue_thread as fixture
from scripts.openbind.profiling import test_zip_worker as worker
from scripts.openbind.profiling import zip_replay, zip_stream

HERE = Path(__file__).resolve().parent
TOOLS = "scripts/openbind/profiling"
READER = "openfold3.core.data.io.sequence.msa"
DATA = "openfold3.core.data.framework.single_datasets.base_of3"
ORIGINAL = "b617508b440cfcfc758daf317c30ddeb7f8cf58dd5ef714573f2504f794ec725"
PATCHED = "e087f359222f012eafee5f4d3aef6ac4e8d52786c3d9acf13bf726e67d289552"


@contextmanager
def staged(root):
    target = root / TOOLS
    target.mkdir(parents=True)
    for name in ("queue_thread.py", "zip_worker.py", "archive_cost.py"):
        shutil.copyfile(HERE / name, target / name)
    subprocess.run(
        [
            "git",
            "apply",
            f"--directory={TOOLS}",
            HERE / "zip-worker-wide.patch",
            HERE / "zip-wide.patch",
            HERE / "receiver-384.patch",
        ],
        cwd=root,
        check=True,
    )
    # Bare module names let the real forkserver unpickle the staged collator.
    with patch.object(sys, "path", [str(target), *sys.path]):
        names = ("queue_thread", "zip_worker")
        previous = {k: sys.modules.pop(k, None) for k in names}
        try:
            yield tuple(importlib.import_module(k) for k in names)
        finally:
            for k, value in previous.items():
                sys.modules.pop(k, None)
                if value is not None:
                    sys.modules[k] = value


class ScopeTest(unittest.TestCase):
    def test_patch_and_receipts(self):
        self.assertEqual(
            hashlib.sha256((HERE / "queue_thread.py").read_bytes()).hexdigest(),
            ORIGINAL,
        )
        with tempfile.TemporaryDirectory() as tmp, staged(Path(tmp)) as (probe, _):
            path = Path(probe.__file__)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), PATCHED)
            for rank in range(8):
                row = fixture.record(rank, 200)
                with self.assertRaises(ValueError):
                    probe.check_record(row, rank, count=200)
                row["deliveries"]["prefetch"] = 12
                probe.check_record(row, rank, count=200)
                probe.validate_resources(row["resources"], count=200)
                directory = Path(tmp) / f"rank-{rank}"
                directory.mkdir()
                (directory / "receiver.json").write_text(json.dumps(row))
            stats = probe.prefix_stats(Path(tmp), count=200)
            self.assertEqual(stats["timed"]["deliveries"], 1440)
            self.assertEqual(stats["warmup"]["deliveries"], 160)
            short = fixture.record(0, 44)
            short["deliveries"]["prefetch"] = 12
            with self.assertRaises(ValueError):
                probe.check_record(short, 0, count=44)
            with self.assertRaises(ValueError), probe.training_prefix(0, count=44):
                self.fail("Accepted a short prefix")
            row["deliveries"]["draws"][-1]["ordinal"] = 199
            with self.assertRaises(ValueError):
                probe.check_record(row, 7)


def initialize(worker_id):
    """Only the isolated worker sees the tiny stand-ins for the dataset and reader."""
    from scripts.openbind.profiling.test_deflate_probe import _bounded

    fixture.worker_init(worker_id)
    zip_stream.cost = importlib.import_module("archive_cost")
    if zip_stream.cost.OUTPUT_LIMIT != 768 << 20:
        raise ValueError("Expected staged wide reader")
    sys.modules[READER] = SimpleNamespace(_BoundedArchive=_bounded())
    sys.modules[DATA] = SimpleNamespace(BaseOF3Dataset=Dataset)


class Dataset(fixture.PrefixDataset):
    def __init__(self, path, width):
        self.path = path
        self.width = width

    def create_msa_features(self):
        import numpy as np

        with np.load(self.path, allow_pickle=False) as archive:
            archive.zip = sys.modules[READER]._BoundedArchive(archive.zip)
            return archive["numbers"]

    def __getitem__(self, index):
        import torch

        batch = fixture.TinyDataset.__getitem__(self, index)
        batch["token_mask"] = torch.from_numpy(
            self.create_msa_features()[:, : self.width]
        )
        return batch


class Data(fixture.PrefixData):
    global_rank = 0
    world_size = 8

    def __init__(self, path, width=384):
        super().__init__()
        self.crop.token_crop.token_budget = 384
        self.datasets_by_mode["train"] = Dataset(path, width)

    def train_dataloader(self):
        loader = super().train_dataloader()
        loader.prefetch_factor = 12
        loader.worker_init_fn = initialize
        return loader


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
    "Requires PyTorch and NumPy",
)
class LoaderTest(unittest.TestCase):
    def setUp(self):
        import torch

        if not str(torch.__version__).startswith("2.10.") or sys.platform != "linux":
            self.skipTest("Requires PyTorch 2.10 on Linux")
        self.types = ("train", torch.utils.data.DistributedSampler, fixture.first)

    def epoch(self, receive, width=384):
        import numpy as np

        with worker._snapshot("candidate") as (path, attempt):
            root = attempt.parent.parent
            plan = root / "plan.json"
            plan.write_text(
                json.dumps(
                    json.loads(plan.read_bytes()) | {"experiment": "zip-wide-12"}
                )
            )
            source = attempt / "numeric.npz"
            numbers = np.arange(768, dtype=np.int32)[None, :]
            np.savez_compressed(source, numbers=numbers)
            data = Data(source, width)
            sys.modules[worker.MODULE].DataModule = Data
            outputs = []
            with (
                staged(attempt.parent / "src") as (probe, hook),
                patch.dict(os.environ, SLURM_LOCALID="0", SLURM_PROCID="0"),
                fixture.simulated_cuda() as (_, device, pin),
                patch.object(probe, "_training_types", return_value=self.types),
                probe.startup_guard(),
                probe.training_prefix(0, count=200)
                if receive
                else nullcontext() as state,
                hook.training(path),
            ):
                if receive:
                    state.attach(data.trainer)
                loader = data.trainer.train_dataloader = data.train_dataloader()
                init = loader.worker_init_fn
                self.assertIsInstance(init, partial)
                self.assertIs(init.func, zip_replay.install)
                self.assertIs(init.keywords["original"], initialize)
                self.assertEqual(init.keywords["side"], "candidate")
                self.assertEqual(init.keywords["stop"], 200)
                it = iter(loader)
                self.addCleanup(it._shutdown_workers)
                self.assertIs(loader.worker_init_fn, init)
                self.assertIs(it._worker_init_fn, init)
                self.assertIs(loader.collate_fn, fixture.first)
                self.assertFalse(loader.pin_memory)
                self.assertEqual(it._prefetch_factor, 12)
                self.assertEqual(it._pin_memory, receive)
                for i in range(200):
                    batch = next(it)
                    mask = batch["token_mask"]
                    self.assertTrue(mask.is_shared() and not mask.is_pinned())
                    self.assertTrue(np.array_equal(mask.numpy(), numbers[:, :384]))
                    self.assertEqual(it._send_idx, min(200, i + 13))
                    self.assertEqual(batch["index"], 8 * i)
                    x, y, z = batch["draw"]
                    outputs.append((batch["index"], x, y, z.tolist()))
                with self.assertRaises(StopIteration):
                    next(it)
                if receive:
                    receipt = state.receipt()
                    probe.validate(receipt, 200)
                    self.assertEqual(receipt["prefetch"], 12)
                    self.assertTrue(
                        all(r["cpu_unpinned"] == 5 for r in receipt["draws"])
                    )
                    self.assertFalse(it._pin_memory_thread.is_alive())
                    device.assert_called_once_with(0)
                pin.assert_not_called()
                self.assertTrue(all(not w.is_alive() for w in it._workers))
            self.assertNotIn("train_dataloader", vars(data))
            self.assertNotIn("_get_iterator", vars(loader))
            self.assertNotIn("_next_data", vars(it))
            for n in (20, 44, 200):
                receipt = attempt / "zip-stream" / f"candidate-0-{n}.json"
                row = json.loads(receipt.read_bytes())
                key = "native" if zip_stream._library() else "fallback"
                self.assertEqual(row[f"{key}_members"], n)
                self.assertEqual(row["native_members"] + row["fallback_members"], n)
                self.assertGreater(row[f"{key}_output_bytes"], 0)
            return outputs, loader.generator.get_state().numpy().tobytes()

    def test_forkserver_order_rng_and_archive(self):
        self.assertEqual(self.epoch(False), self.epoch(True))

    def test_invalid_loaded_mask(self):
        with self.assertRaisesRegex(ValueError, "Unexpected background loader"):
            self.epoch(True, width=768)

    def test_reject_depth_and_crop(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            staged(Path(tmp)) as (probe, _),
            patch.object(probe, "_training_types", return_value=self.types),
            fixture.simulated_cuda(),
        ):
            with self.assertRaises(ValueError), probe.install(fixture.loader()):
                self.fail("Accepted a depth-eight loader")
            with self.assertRaises(ValueError), probe.training_prefix(0) as state:
                state.attach(fixture.PrefixData().trainer)
                self.fail("Accepted a 768-token loader")
