"""Prepare one OF3 runner YAML. Run in the worker filesystem namespace.

See README.md for the experiment design. This does not download or train.
"""

import argparse
from copy import deepcopy
from pathlib import Path

import yaml


def make_config(
    base, stage, checkpoint, output, backend, crop, seed, precision, nodes=1, per_node=8
):
    """Use the generated subset YAML only for its data settings and paths."""
    if set(base["dataset_configs"]["train"]) != {"weighted-pdb"}:
        raise ValueError("Expected the generated PDB subset YAML")
    devices = 1 if stage == "smoke" else per_node
    updates = 200 if stage in {"parent", "compare"} else 5
    resume = stage in {"replay", "compare"}
    datasets = deepcopy(base["dataset_configs"])
    for group in datasets.values():
        for source in group.values():
            source["config"]["debug_mode"] = False
    dataset = datasets["train"]["weighted-pdb"]
    dataset["weight"] = 1.0
    dataset["config"]["crop"]["token_crop"]["token_budget"] = crop
    return {
        "experiment_settings": {
            "mode": "train",
            "seed": seed,
            "output_dir": str(output),
            "fp32_matmul_precision": precision,
            "restart_checkpoint_path": str(checkpoint),
            "preemption_safe_resume": False,
            "ckpt_load_settings": {
                "manual_checkpoint_loading": not resume,
                "strict_loading": True,
                "init_from_ema_weights": False,
                "restore_lr_scheduler": False,
                "restore_time_step": False,
            },
        },
        "data_module_args": {
            "batch_size": 1,
            "data_seed": seed,
            "num_workers": 0 if devices == 1 else 1,
            "num_workers_validation": 0,
            "persistent_workers": False,
            "epoch_len": nodes * devices * updates,
        },
        "logging_config": {"log_lr": False, "wandb_config": None},
        "pl_trainer_args": {
            "devices": devices,
            "num_nodes": nodes,
            "cluster_environment": "slurm",
            "precision": "bf16-mixed",
            "accumulate_grad_batches": 1,
            "deepspeed_config_path": None,
            "max_epochs": 2 if resume or stage == "continuous" else 1,
            "enable_progress_bar": False,
            "num_sanity_val_steps": 0,
            "limit_val_batches": 1.0 if stage == "smoke" else 0,
        },
        "checkpoint_config": {
            "every_n_epochs": 1,
            "save_last": True,
            "save_top_k": 1,
            "save_on_train_epoch_end": True,
        },
        "model_update": {
            "presets": ["train"],
            "custom": {
                "settings": {
                    "train_confidence_only": False,
                    "model_selection_weight_scheme": "fine_tuning",
                    "optimizer": {"learning_rate": 0.0003},
                    "lr_scheduler": {"base_lr": 0.0, "warmup_no_steps": 100},
                    "ema": {"decay": 0.999},
                    "memory": {
                        "train": {
                            "msa_module": {"swiglu_seq_chunk_size": 1024},
                            "use_cueq_triangle_kernels": backend == "cueq",
                            "use_triton_triangle_kernels": backend == "triton",
                            "use_deepspeed_evo_attention": backend == "ds",
                            "use_lma": False,
                        }
                    },
                },
                "architecture": {
                    "shared": {
                        "use_confidence_emb_prob": 0.8,
                        "diffusion": {"no_samples": 32, "use_conditioning_prob": 0.8},
                    },
                    "loss_module": {"diffusion": {"chunk_size": 2}},
                },
            },
        },
        "dataset_configs": datasets,
        "dataset_paths": base["dataset_paths"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["smoke", "node", "continuous", "replay", "parent", "compare"]
    )
    parser.add_argument("subset_yaml", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("run_dir", type=Path, help="New directory for YAML and output")
    parser.add_argument(
        "--backend",
        choices=["native", "cueq", "triton", "ds", "turboatt", "turbomul", "turbo"],
        default="cueq",
    )
    parser.add_argument("--crop", type=int, choices=[384, 640, 768], default=384)
    parser.add_argument("--precision", choices=["highest", "high"], default="high")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nodes", type=int, default=1, choices=(1, 2))
    parser.add_argument("--per-node", type=int, default=8, choices=(1, 4, 8))
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    if not checkpoint.is_file():
        parser.error("Expected a file")
    if args.stage in {"replay", "compare"}:
        if checkpoint.suffix != ".ckpt":
            parser.error("A restart needs a full training .ckpt")
    elif (
        checkpoint.name != "of3-ob-2025-06-30-174k.pt"
        or checkpoint.stat().st_size != 2287872989
    ):
        parser.error("Expected the published OpenBind-0 file (check name and size)")
    output = args.run_dir.resolve()
    if output.exists():
        parser.error("Use a new run directory")
    config = make_config(
        yaml.safe_load(args.subset_yaml.read_text()),
        args.stage,
        checkpoint,
        output,
        args.backend,
        args.crop,
        args.seed,
        args.precision,
        args.nodes,
        args.per_node,
    )
    # Run on the staging host inside the OF3 environment, once before srun.
    from openfold3.entry_points.experiment_runner import TrainingExperimentRunner
    from openfold3.entry_points.validator import TrainingExperimentConfig

    runner = TrainingExperimentRunner(
        TrainingExperimentConfig.model_validate(deepcopy(config))
    )
    _ = runner.data_module_config
    path = output / "runner.yaml"
    with path.open("x") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    print(path)


if __name__ == "__main__":
    main()
