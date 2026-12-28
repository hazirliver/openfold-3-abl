"""Compare two trusted, verified OF3 pilot checkpoints on CPU.

Run after verify_checkpoint.py with the restarted endpoint first and the
uninterrupted endpoint second. Keep the replay/ directories in both runs.
Exit 0 means the training progress and random streams agree. Inspect tensor
differences separately. Exit 1 indicates differing random streams and exit 2
indicates invalid inputs or incompatible training states.
"""

import argparse
import hashlib
import io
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
    ckpt = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    step = ckpt["global_step"]
    data = ckpt["DataModule"]
    require(step > 0 and data["next_epoch"] == ckpt["epoch"] + 1, "Wrong data epoch")
    fit = ckpt["loops"]["fit_loop"]
    progress = fit["epoch_loop.manual_optimization.optim_step_progress"]
    require(progress["total"]["completed"] == step, "Wrong training loop step")
    (scheduler,) = ckpt["lr_schedulers"]
    (optimizer,) = ckpt["optimizer_states"]
    (group,) = optimizer["param_groups"]
    require(scheduler["last_epoch"] == step, "Wrong scheduler step")
    require(scheduler["_last_lr"] == [group["lr"]], "Wrong scheduler LR")
    require(math.isfinite(group["lr"]), "Nonfinite LR")
    states = optimizer["state"]
    require(states and states.keys() == set(group["params"]), "Missing Adam slots")
    require(all(s["step"] == step for s in states.values()), "Wrong Adam step")
    return ckpt


def sidecar(path, ckpt, rank):
    epoch = ckpt["DataModule"]["next_epoch"]
    folder = path.parent.parent / "replay" / f"epoch-{epoch:05d}"
    payload = (folder / f"rank-{rank:05d}.pt").read_bytes()
    digests = ckpt["openbind_replay_sha256"]
    require(
        hashlib.sha256(payload).hexdigest() == digests[rank],
        f"Damaged replay file at rank {rank} in {folder}",
    )
    state = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    identity = state["identity"]
    require(
        identity["rank"] == rank
        and identity["world_size"] == len(digests)
        and identity["epoch"] == epoch
        and identity["step"] == ckpt["global_step"],
        f"Incorrect replay file at rank {rank} in {folder}",
    )
    return state


def compare_rng(paths, replay, continuous):
    # Compare decoded streams too. Different serialization can change an
    # archive's digest even if the generators would produce identical draws.
    hashes = replay["openbind_replay_sha256"]
    other = continuous["openbind_replay_sha256"]
    require(hashes and len(hashes) == len(other), "Different world sizes")
    mismatches = {}
    for rank in range(len(hashes)):
        left = sidecar(paths[0], replay, rank)
        right = sidecar(paths[1], continuous, rank)
        require(left["identity"] == right["identity"], f"Rank {rank} loader mismatch")
        for key in ("python", "numpy", "recycles", "cpu", "cuda", "loader"):
            a, b = left[key], right[key]
            if key in ("cpu", "cuda", "loader"):
                if key == "cuda" and left["identity"]["device"] == "cpu":
                    require(a is None and b is None, "Unexpected CUDA state")
                    continue
                equal = torch.equal(a, b)
            else:
                equal = a == b
            if not equal:
                mismatches.setdefault(key, []).append(rank)
    return {
        "world_size": len(hashes),
        "rng_digest_equal": hashes == other,
        "rng_equal": not mismatches,
        "rng_changed_ranks": mismatches,
    }


def chunks(a, b):
    # Narrow before flattening to bound copies for strided checkpoints too.
    if a.numel() <= 1 << 20:
        yield a.flatten(), b.flatten()
        return
    axis = next(i for i, size in enumerate(a.shape) if size > 1)
    for x, y in zip(a.chunk(2, axis), b.chunk(2, axis), strict=True):
        yield from chunks(x, y)


def byte_view(x):
    # A singleton with zero stride passes is_contiguous() but not view(uint8).
    if x.stride(0) != 1:
        x = x.clone(memory_format=torch.contiguous_format)
    return x.view(torch.uint8)


def tensor_deltas(replay, continuous):
    require(replay and replay.keys() == continuous.keys(), "Tensor names differ")
    elements = changed = 0
    max_abs = squared = reference_squared = 0.0
    worst = None
    for key, a in replay.items():
        b = continuous[key]
        require(a.shape == b.shape and a.dtype == b.dtype, f"Layout differs for {key}")
        elements += a.numel()
        different = False
        for x, y in chunks(a, b):
            if not x.numel():
                continue
            # Comparing the byte views also catches +0 versus -0. The temporary
            # FP64 buffers used for RMS never span more than one chunk.
            reference_squared += torch.linalg.vector_norm(y.double()).item() ** 2
            if torch.equal(byte_view(x), byte_view(y)):
                continue
            different = True
            delta = x.double() - y.double()
            squared += torch.dot(delta, delta).item()
            peak = delta.abs().max().item()
            if peak > max_abs:
                max_abs, worst = peak, key
        changed += different
    require(elements and math.isfinite(squared + reference_squared), "Nonfinite tensor")
    return {
        "bitwise_equal": changed == 0,
        "changed": changed,
        "tensors": len(replay),
        "max_abs": max_abs,
        "max_abs_key": worst,
        "rms": math.sqrt(squared / elements),
        "relative_l2": math.sqrt(squared / reference_squared)
        if reference_squared
        else None,
    }


@torch.no_grad()
def compare(replayed_path, continuous_path):
    # Register the upstream OF3 classes used in Lightning hyperparameters.
    from openfold3.projects.of3_all_atom import safe_globals  # noqa: F401

    require(
        not replayed_path.samefile(continuous_path), "Same checkpoint supplied twice"
    )
    a, b = load(replayed_path), load(continuous_path)
    for key in ("global_step", "epoch", "DataModule", "lr_schedulers"):
        require(a[key] == b[key], f"{key} differs")
    require(a["ema"]["decay"] == b["ema"]["decay"], "EMA decay differs")
    x, y = a["optimizer_states"][0], b["optimizer_states"][0]
    require(x["param_groups"] == y["param_groups"], "Adam settings differ")
    result = compare_rng((replayed_path, continuous_path), a, b)
    result.update(
        global_step=a["global_step"],
        next_epoch=a["DataModule"]["next_epoch"],
        lr=x["param_groups"][0]["lr"],
        online=tensor_deltas(a["state_dict"], b["state_dict"]),
        ema=tensor_deltas(a["ema"]["params"], b["ema"]["params"]),
    )
    for moment in ("exp_avg", "exp_avg_sq"):
        result[moment] = tensor_deltas(
            {i: s[moment] for i, s in x["state"].items()},
            {i: s[moment] for i, s in y["state"].items()},
        )
    groups = [result[k] for k in ("online", "ema", "exp_avg", "exp_avg_sq")]
    if not result["rng_equal"]:
        status = "rng_mismatch"
    elif any(g["max_abs"] > 0 for g in groups):
        status = "numerical_drift"
    elif not result["rng_digest_equal"] or not all(g["bitwise_equal"] for g in groups):
        status = "representation_drift"
    else:
        status = "bitwise_equal"
    return {"status": status, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("continuous", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        with redirect_stdout(sys.stderr):
            result = compare(args.replay, args.continuous)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except Exception as exc:
        print(json.dumps({"status": "invalid_checkpoint", "error": str(exc)}))
        raise SystemExit(2) from exc
    if not result["rng_equal"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
