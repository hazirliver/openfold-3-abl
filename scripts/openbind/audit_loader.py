"""Preview the PDB-only pilot loader on 8 or 16 independent CPU ranks.

Run from the staged source tree with the same runtime and PYTHONHASHSEED=42
as the training jobs. Compare the JSONL crop hashes with GPU training metrics.
Epoch two assumes an uninterrupted loader or a successful replay restore.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from docs.research.baseline import make_config
from openfold3.core.utils.callbacks import set_seed_for_rank
from openfold3.entry_points.experiment_runner import TrainingExperimentRunner
from openfold3.entry_points.validator import TrainingExperimentConfig


def build_loader(stage, output, crop, rank, world=8):
    seed = int(os.environ.get("OF3_TRAIN_SEED", 42))
    cfg = make_config(
        yaml.safe_load((stage / "pilot/train_pdb_subset.yaml").read_text()),
        "parent",
        stage / "of3-ob-2025-06-30-174k.pt",
        output,
        "cueq",
        crop,
        seed,
        "high",
        nodes=world // 8,
    )
    # Only construct the DataModule. No runner.setup(), Lightning trainer,
    # distributed process group, checkpoint load or model initialization.
    config = TrainingExperimentConfig.model_validate(cfg)
    data = TrainingExperimentRunner(config).lightning_data_module
    data.trainer = SimpleNamespace(global_rank=rank, world_size=world)
    set_seed_for_rank(seed, rank)
    data.setup("fit")
    loader = data.train_dataloader()
    if (
        data.next_dataset_indices
        or data.data_seed != seed
        or data.num_workers != 1
        or data.persistent_workers
        or data.batch_size != 1
        or len(loader) != 200
        or len(loader.sampler.datasets) != 1
        or loader.sampler.datasets[0].debug_mode
    ):
        raise ValueError("Unexpected pilot sampler or worker configuration")
    return loader


def inspect_batch(batch, expected, crop):
    for field in ("pdb_id", "preferred_chain_or_interface"):
        if batch[field] != [str(expected[field])]:
            raise ValueError(f"Expected {expected[field]}, received {batch[field]}")
    for key, value in batch.items():
        items = value.items() if isinstance(value, dict) else [(key, value)]
        for name, tensor in items:
            if (
                torch.is_tensor(tensor)
                and tensor.is_floating_point()
                and not torch.isfinite(tensor).all()
            ):
                raise ValueError(f"Non-finite feature {name}")
    # Exactly the fields, order and dtype of UpdateMetrics.on_train_batch_start.
    keys = ("token_mask", "asym_id", "residue_index", "token_index")
    tokens = torch.stack([batch[key].long() for key in keys])
    valid = int(tokens[0].sum())
    if not 0 < valid <= crop or not batch["ground_truth"]["atom_resolved_mask"].any():
        raise ValueError("Empty, oversized or unresolved crop")
    return {
        "pdb_id": batch["pdb_id"],
        "preferred_chain_or_interface": batch["preferred_chain_or_interface"],
        "tokens": tokens.shape[-1],
        "valid_tokens": valid,
        "crop_sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
    }


def audit(loader, rank, crop, epochs, out):
    table = loader.sampler.datasets[0].datapoint_cache
    for epoch in range(epochs):
        loader.sampler.set_epoch(epoch)
        # This sampler is stateless for weighted PDB. There are no ordered
        # monomer cursors, so an independent pass gives expected row IDs.
        expected = list(loader.sampler)
        batches = iter(loader)
        digest = hashlib.sha256()
        for i, (_, index) in enumerate(expected):
            point = table.iloc[index]
            try:
                record = inspect_batch(next(batches), point, crop)
            except Exception as exc:
                raise RuntimeError(
                    f"rank={rank} epoch={epoch} batch={i} index={index} "
                    f"pdb_id={point['pdb_id']} "
                    f"preferred={point['preferred_chain_or_interface']}"
                ) from exc
            record.update(rank=rank, epoch=epoch, batch_idx=i, datapoint_index=index)
            line = json.dumps(record, sort_keys=True) + "\n"
            digest.update(line.encode())
            out.write(line)
            if (i + 1) % 50 == 0:
                print(f"rank={rank} epoch={epoch} checked={i + 1}", flush=True)
        if len(expected) != len(loader) or next(batches, None) is not None:
            raise ValueError("Observed sample count differs from plan")
        print(f"rank={rank} epoch={epoch} SHA256={digest.hexdigest()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=2, choices=[1, 2])
    parser.add_argument("--crop", type=int, default=384, choices=[384, 640, 768])
    args = parser.parse_args()
    rank = int(os.environ["SLURM_PROCID"])
    world = int(os.environ["SLURM_NTASKS"])
    if world not in (8, 16) or not 0 <= rank < world:
        parser.error("Expected one task per rank for 8 or 16 ranks")
    if os.environ.get("PYTHONHASHSEED") != "42":
        parser.error("Set PYTHONHASHSEED=42 as in pilot.sbatch")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"rank-{rank:05d}.jsonl"
    if path.exists():
        raise FileExistsError(path)
    partial = path.with_suffix(".jsonl.partial")
    with partial.open("x", buffering=1) as out:
        loader = build_loader(args.stage, args.output, args.crop, rank, world)
        audit(loader, rank, args.crop, args.epochs, out)
    partial.replace(path)


if __name__ == "__main__":
    main()
