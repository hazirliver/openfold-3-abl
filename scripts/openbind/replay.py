"""Epoch-boundary random state for the short OpenBind-0 pilot.

Append EpochReplay(runner.output_dir, runner.ckpt_path) to runner.callbacks
before training. Retain the source run's replay/ alongside checkpoints/.
Each process owns one GPU and its own nonpersistent DataLoader workers.
"""

import hashlib
import io
import os
import random
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch

from openfold3.core.data.framework.data_module import DatasetMode


def _path(run, epoch, rank):
    return run / "replay" / f"epoch-{epoch:05d}" / f"rank-{rank:05d}.pt"


def _identity(trainer, epoch, step):
    data = trainer.datamodule
    if data.num_workers and data.persistent_workers:
        raise ValueError("Epoch replay requires nonpersistent training workers")
    return {
        "format": 1,
        "rank": trainer.global_rank,
        "world_size": trainer.world_size,
        "epoch": epoch,
        "step": step,
        "data_seed": data.data_seed,
        "workers": data.num_workers,
        "batch_size": data.batch_size,
        "epoch_len": data.epoch_len,
        "device": trainer.strategy.root_device.type,
    }


class EpochReplay(pl.Callback):
    def __init__(self, output_dir: str | Path, checkpoint: str | Path | None):
        self.output = Path(output_dir)
        self.source = Path(checkpoint).parent.parent if checkpoint else None
        self.pending = None
        self.digests = None

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        identity = _identity(trainer, epoch, trainer.global_step)
        device = pl_module.device
        alg, keys, pos, has_gauss, cached = np.random.get_state()
        state = {
            "identity": identity,
            "python": random.getstate(),
            "numpy": (alg, keys.tolist(), pos, has_gauss, cached),
            "recycles": pl_module.model.synced_generator.bit_generator.state,
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "loader": trainer.datamodule.generators[DatasetMode.train].get_state(),
        }
        path = _path(self.output, epoch, trainer.global_rank)
        path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
        partial = path.with_suffix(".pt.partial")
        buffer = io.BytesIO()
        torch.save(state, buffer)
        payload = buffer.getvalue()
        with partial.open("xb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        partial.replace(path)

        # Keep the ordered SHA-256 list in the full checkpoint. Every rank
        # participates before Lightning's monitoring callbacks publish the file.
        digest = torch.tensor(
            list(hashlib.sha256(payload).digest()), dtype=torch.uint8, device=device
        )
        gathered = trainer.strategy.all_gather(digest).reshape(trainer.world_size, 32)
        self.digests = [bytes(row).hex() for row in gathered.tolist()]

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        if self.digests is None:
            raise RuntimeError("Cannot checkpoint before the epoch-end replay files")
        checkpoint["openbind_replay_sha256"] = self.digests

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        epoch = checkpoint["epoch"] + 1
        digests = checkpoint["openbind_replay_sha256"]
        if self.source is None or len(digests) != trainer.world_size:
            raise ValueError("Missing replay source or different world size")
        path = _path(self.source, epoch, trainer.global_rank)
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != digests[trainer.global_rank]:
            raise ValueError(f"Checkpoint replay digest mismatch for {path}")
        state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        expected = _identity(trainer, epoch, checkpoint["global_step"])
        data = trainer.datamodule
        if state["identity"] != expected or data.next_epoch != epoch:
            raise ValueError(f"Incompatible rank, loader or epoch state in {path}")

        # Lightning builds its first iterator before on_train_start, consuming
        # the generator for the worker seed. OF3 reuses this entry when present.
        data.generators[DatasetMode.train] = torch.Generator().set_state(
            state["loader"]
        )
        self.pending = state

    def on_train_start(self, trainer, pl_module):
        _identity(trainer, trainer.current_epoch, trainer.global_step)
        if self.source is not None and self.pending is None:
            raise RuntimeError("The requested source checkpoint was never restored")

    def on_train_epoch_start(self, trainer, pl_module):
        if self.pending is None:
            return
        state = self.pending
        if state["identity"] != _identity(
            trainer, trainer.current_epoch, trainer.global_step
        ):
            raise ValueError("Restored training loop disagrees with the replay state")
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        pl_module.model.synced_generator.bit_generator.state = state["recycles"]
        torch.set_rng_state(state["cpu"])
        if pl_module.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"], pl_module.device)
        self.pending = None
