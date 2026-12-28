"""Synchronized repeats for the 384-token integer check, separate from throughput.

Inline these functions only in a private copy of verify_index_batch.py.
Keep the instrumented reference check and one real candidate call per draw.
Never include those dispatch-wrapped calls in the repeated timing.
"""

import inspect


def _snapshot(value):
    """Preserve metadata and bytes of every argument, including nested tables."""
    import torch

    if torch.is_tensor(value):
        data = value.detach().contiguous().reshape(-1).view(torch.uint8)
        return (
            id(value),
            value.dtype,
            value.device,
            tuple(value.shape),
            tuple(value.stride()),
            data.cpu().numpy().tobytes(),
        )
    if isinstance(value, dict):
        return type(value), tuple(
            (_snapshot(k), _snapshot(v)) for k, v in value.items()
        )
    if isinstance(value, (tuple, list)):
        return type(value), tuple(map(_snapshot, value))
    if isinstance(value, (int, str)) or value is None:
        return type(value), value
    # Numpy scalar keys can occur in molecule maps.
    import numpy as np

    if isinstance(value, np.generic):
        return type(value), value.tobytes()
    raise TypeError("Unknown index argument type")


def _repeat(
    step, rank, stock, trial, args, kwargs, expected, state, inputs, rng, equal
):
    from time import perf_counter_ns

    import torch

    device = expected.device

    def verify():
        if _snapshot((args, kwargs)) != inputs or rng(device) != state:
            raise ValueError("Index input mutation or RNG drift")

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    verify()
    rounds = []
    # Rank zero has a first-batch DispatchCounts wrapper. Do not add calls
    # anywhere on that batch. Reverse the leading arm across ranks and steps.
    if step > 201:
        for i in range(2):
            order = ("stock", "batched")
            if (rank + step + i) % 2:
                order = order[::-1]
            elapsed = {}
            for name in order:
                function = stock if name == "stock" else trial
                sync()
                start = perf_counter_ns()
                result = function(*args, **kwargs)
                sync()
                elapsed[name] = perf_counter_ns() - start
                equal(result, expected)
                verify()
                del result
            rounds.append(dict(order=list(order), ns=elapsed))
    return dict(step=step, rank=rank, unchanged=True, device=device.type, rounds=rounds)


def _publish(rows):
    import json
    import os
    from pathlib import Path

    rank = int(os.environ["SLURM_PROCID"])
    root = Path(os.environ["OUT"])
    if (
        root != Path(os.environ["ATTEMPT"]) / f"rank-{rank}"
        or root.resolve(strict=True) != root
        or not 0 <= rank < 8
        or len(rows) != 5
        or any(r["device"] != "cuda" or r["rank"] != rank for r in rows)
    ):
        raise ValueError("Invalid index timing destination or device")
    with (root / "index-times.json").open("x") as f:
        json.dump(rows, f, allow_nan=False)


def edits():
    functions = "\n\n".join(
        inspect.getsource(f) for f in (_snapshot, _repeat, _publish)
    )
    return [
        ("def _reference():", functions + "\n\ndef _reference():", 1),
        ("    receipts = []", "    receipts = []\n    intervals = []", 1),
        (
            "            ref_keys = []",
            "            inputs = _snapshot((args, kwargs))\n            ref_keys = []",
            1,
        ),
        (
            "            # Resolve the live helper",
            """            if _snapshot((args, kwargs)) != inputs:
                raise ValueError("Stock input mutation")
            # Resolve the live helper""",
            1,
        ),
        (
            "            if step == 205:\n                validate(receipts, rank)",
            """            intervals.append(_repeat(
                step, rank, stock, original, args, kwargs, expected,
                state, inputs, rng, equal
            ))
            if step == 205:
                validate(receipts, rank)
                _publish(intervals)""",
            1,
        ),
    ]
