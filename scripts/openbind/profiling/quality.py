"""Run the reference OF3 evaluator on one verified endpoint and one seed."""

import hashlib
import json
import math
import os
import sys
from pathlib import Path

if __package__:
    from scripts.openbind.profiling.compare_runs import attempt, require, run_path
else:
    from compare_runs import attempt, require, run_path

ARMS = ("native", "triton", "cueq", "candidate")
PANEL = {"7ohe", "7kud", "7vus", "7fb8"}
EXTRA = {"gdt_ts", "rmsd", "dockq_protein_protein_w", "lddt_intra_complex"}


def endpoint(root, arm, index=1):
    side = "candidate" if arm == "candidate" else "baseline"
    d = attempt(root, side, f"{arm}-{index}")
    require((d / "verified").is_file(), f"Missing audit for {arm} round {index}")
    return run_path(d)


def config(base, checkpoint, output, seed):
    from docs.research.baseline import make_config

    cfg = make_config(base, "smoke", checkpoint, output, "native", 384, seed, "high")
    cfg["experiment_settings"]["mode"] = "eval"
    cfg["data_module_args"]["data_seed"] = 42
    custom = cfg["model_update"]["custom"]
    custom["settings"]["memory"]["eval"] = {
        "use_triton_triangle_kernels": True,
        "use_cueq_triangle_kernels": False,
        "use_deepspeed_evo_attention": False,
    }
    custom["architecture"]["shared"]["diffusion"]["no_full_rollout_samples"] = 5
    return cfg


def evaluate(root, arm, seed):
    import random

    import numpy as np
    import torch
    import yaml

    from openfold3.entry_points.import_utils import _configure_torch_backend

    _configure_torch_backend()
    from openfold3.entry_points.experiment_runner import TrainingExperimentRunner
    from openfold3.entry_points.validator import TrainingExperimentConfig

    require(torch.cuda.device_count() == 1, "Expected one visible GPU")
    run = endpoint(root, arm)
    checkpoint = run / "checkpoints/last.ckpt"
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    require(
        digest == json.loads((run / "verified.json").read_text())["sha256"],
        "Checkpoint changed",
    )
    stage = Path(os.environ["STAGE"])
    base = (stage / "pilot/train_pdb_subset.yaml").read_bytes()
    output = root / "quality" / arm / str(seed)
    output.mkdir(parents=True, exist_ok=True)
    cfg = config(yaml.safe_load(base), checkpoint, output, seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    runner = TrainingExperimentRunner(TrainingExperimentConfig.model_validate(cfg))
    runner.setup()
    module = runner.lightning_module
    require(len(module.ema.params) > 1, "Missing EMA weights")
    weights = dict(module.model_selection_weights)
    targets = {}
    original = module._get_metrics

    def capture(batch, outputs, train=True):
        metrics = original(batch, outputs, train=train)
        (target,) = batch["pdb_id"]
        target = target.lower()
        require(
            not train and target not in targets,
            "Unexpected or duplicate validation batch",
        )
        require(
            outputs["atom_positions_predicted"].shape[-3] == 5, "Expected five rollouts"
        )
        require(
            torch.isfinite(outputs["atom_positions_predicted"]).all().item(),
            "Invalid coordinates",
        )
        row = {
            k: float(metrics[k].item())
            for k in sorted((weights.keys() | EXTRA) & metrics.keys())
        }
        require(
            "gdt_ts" in row and "rmsd" in row and all(map(math.isfinite, row.values())),
            f"Invalid metrics for {target}",
        )
        targets[target] = row
        return metrics

    module._get_metrics = capture
    runner.run()
    require(
        targets.keys() == PANEL, "Validation panel differs from the pinned smoke set"
    )
    record = dict(
        arm=arm,
        seed=seed,
        checkpoint=digest,
        weights=weights,
        targets=targets,
        dataset=hashlib.sha256(base).hexdigest(),
        torch=torch.__version__,
    )
    (output / "scores.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    plan = json.loads((root / "plan.json").read_text())
    seeds = plan["seeds"]
    arms = plan.get("arms", ARMS)
    if len(sys.argv) == 2:
        for seed in seeds:
            for arm in arms:
                print(arm, seed)
    else:
        arm, seed = sys.argv[2], int(sys.argv[3])
        require(arm in arms and seed in seeds, "Unexpected arm or seed")
        evaluate(root, arm, seed)
