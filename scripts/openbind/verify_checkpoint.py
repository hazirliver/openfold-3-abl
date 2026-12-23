"""Check an epoch-boundary checkpoint from the PDB-only OpenBind-0 pilot.

Use the OF3 training environment and trusted local files. Comparison reports
absolute changes without imposing a numerical tolerance or claiming exact replay.
"""

import argparse
import hashlib
import json
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

import torch


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def tensor_check(tensor, shape, name):
    require(tensor.shape == shape, f"Unexpected shape for {name}")
    require(torch.isfinite(tensor).all(), f"Nonfinite values in {name}")


def compare(current, reference):
    require(current.keys() == reference.keys(), "Comparison keys differ")
    changed = 0
    max_abs = trunk_max_abs = 0.0
    for key, value in current.items():
        require(value.shape == reference[key].shape, f"Shape differs for {key}")
        delta = (value.float() - reference[key].float()).abs().max().item()
        require(math.isfinite(delta), f"Nonfinite difference for {key}")
        changed += delta > 0
        max_abs = max(max_abs, delta)
        if key.startswith("pairformer_stack."):
            trunk_max_abs = max(trunk_max_abs, delta)
    return {"changed": changed, "max_abs": max_abs, "trunk_max_abs": trunk_max_abs}


def verify(ckpt, model, step, next_epoch):
    require(step > 0 and ckpt["global_step"] == step, "Wrong global step")
    require(next_epoch > 0 and ckpt["epoch"] == next_epoch - 1, "Wrong epoch")
    data = ckpt["DataModule"]
    require(data["next_epoch"] == next_epoch, "Wrong data epoch")
    require(data["next_dataset_indices"] == {}, "Unexpected ordered sampler cursors")
    loops = ckpt["loops"]["fit_loop"]
    progress = loops["epoch_loop.manual_optimization.optim_step_progress"]
    require(progress["total"]["completed"] == step, "Wrong optimizer loop step")

    online = ckpt["state_dict"]
    ema = ckpt["ema"]["params"]
    expected = model.state_dict()
    require(online.keys() == {"model." + k for k in expected}, "Wrong model keys")
    require(ema.keys() == expected.keys(), "Wrong EMA keys")
    require(0 < ckpt["ema"]["decay"] < 1, "Invalid EMA decay")
    for prefix, tensors in (("model.", online), ("", ema)):
        for key, value in expected.items():
            tensor_check(tensors[prefix + key], value.shape, prefix + key)
        require(
            torch.equal(tensors[prefix + "version_tensor"], model.version_tensor),
            "Wrong model version",
        )

    (optimizer,) = ckpt["optimizer_states"]
    (group,) = optimizer["param_groups"]
    (scheduler,) = ckpt["lr_schedulers"]
    lr = group["lr"]
    require(math.isfinite(lr) and lr > 0, "Invalid learning rate")
    require(scheduler["last_epoch"] == step, "Wrong scheduler step")
    require(scheduler["_last_lr"] == [lr], "Scheduler and optimizer LR differ")
    # The full-trunk per-sample gradient manager assigns a gradient to every
    # trainable parameter on every optimizer step, including zero contributions.
    params = list(model.named_parameters())
    ids = list(range(len(params)))
    states = optimizer["state"]
    require(group["params"] == ids and states.keys() == set(ids), "Wrong Adam slots")
    for idx, (key, param) in enumerate(params):
        state = states[idx]
        require(state["step"] == step, f"Wrong Adam step for {key}")
        for moment in ("exp_avg", "exp_avg_sq"):
            tensor_check(state[moment], param.shape, f"{key}/{moment}")
        require(state["exp_avg_sq"].min() >= 0, f"Negative Adam variance for {key}")

    return {
        "global_step": step,
        "next_epoch": next_epoch,
        "lr": lr,
        "model_entries": len(online),
        "ema_entries": len(ema),
        "adam_slots": len(states),
    }


def check_file(args):
    # Importing the experiment runner registers the OF3 checkpoint safe globals.
    from openfold3.entry_points.experiment_runner import skip_random_init
    from openfold3.projects.of3_all_atom.model import OpenFold3
    from openfold3.projects.of3_all_atom.project_entry import (
        OF3ProjectEntry,
        TrainingModelUpdate,
    )

    config = OF3ProjectEntry().get_model_config_with_update(TrainingModelUpdate())
    with torch.device("meta"), skip_random_init():
        model = OpenFold3(config)
    ckpt = load(args.checkpoint)
    result = verify(ckpt, model, args.step, args.next_epoch)
    if args.compare:
        ref = load(args.compare)
        raw = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()}
        ref_raw = {
            k.removeprefix("model."): v for k, v in ref.get("state_dict", ref).items()
        }
        result["online_delta"] = compare(raw, ref_raw)
        result["ema_delta"] = compare(
            ckpt["ema"]["params"], ref.get("ema", {}).get("params", ref)
        )
    with args.checkpoint.open("rb") as f:
        result["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--next-epoch", type=int, required=True)
    parser.add_argument("--compare", type=Path, help="Trusted .ckpt or bare .pt")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        with redirect_stdout(sys.stderr):
            result = check_file(args)
    except Exception as error:
        parser.exit(
            1, f"Checkpoint verification failed ({type(error).__name__}) {error}\n"
        )
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
