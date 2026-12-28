"""Run a small, instrumented OF3 training experiment under srun."""

import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from openfold3.entry_points.import_utils import _configure_torch_backend


def main(path: Path):
    _configure_torch_backend()
    from pytorch_lightning.callbacks import ModelCheckpoint

    from openfold3.entry_points.experiment_runner import TrainingExperimentRunner
    from openfold3.entry_points.validator import TrainingExperimentConfig
    from scripts.openbind.dispatch import DispatchCounts
    from scripts.openbind.metrics import UpdateMetrics
    from scripts.openbind.replay import EpochReplay

    config = TrainingExperimentConfig.model_validate(yaml.safe_load(path.read_text()))
    ranks = config.pl_trainer_args.devices
    nodes = config.pl_trainer_args.num_nodes
    if (
        int(os.environ["SLURM_NTASKS"]) != ranks * nodes
        or int(os.environ["SLURM_JOB_NUM_NODES"]) != nodes
        or torch.cuda.device_count() != ranks
    ):
        raise RuntimeError("Unexpected Slurm placement or visible device count")
    local_rank = int(os.environ["SLURM_LOCALID"])
    torch.cuda.set_device(local_rank)
    print(f"Rank {local_rank} selected {torch.cuda.get_device_name(local_rank)}")
    seed = config.experiment_settings.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    runner = TrainingExperimentRunner(config)
    # The OF3 schema accepts only a boolean for save_last. On this POSIX stage,
    # let Lightning link last.ckpt to the verified epoch file to avoid a second
    # multi-GiB write. Keep the full checkpoints directory together.
    for callback in runner.callbacks:
        if isinstance(callback, ModelCheckpoint) and callback.save_top_k == 1:
            callback.save_last = "link"
    runner.callbacks.append(UpdateMetrics(runner.output_dir))
    dispatch = DispatchCounts(runner.output_dir)
    runner.callbacks.append(dispatch)
    backend = os.getenv("OF3_TRIANGLE_BACKEND", "native")
    if backend.startswith("turbo"):
        from scripts.openbind.turbo import install

        install(runner.lightning_module.model, backend, dispatch.record)
    runner.callbacks.append(EpochReplay(runner.output_dir, runner.ckpt_path))
    runner.setup()
    print("FP32 matmul precision", torch.get_float32_matmul_precision())
    runner.run()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
