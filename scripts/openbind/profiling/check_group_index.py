"""Compare final index construction on synthetic ragged tensors.

Run with --hopper --tokens 384 for two JSONL records in check.log. The default
is a small CPU correctness check. No training data or checkpoints are used.
"""

import argparse
import importlib.util
import inspect
import json
import math
import random
import shutil
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from openfold3.core.utils import permutation_alignment as stock

ARMS = ["stock", "candidate"]


def candidate():
    here = Path(__file__).resolve()
    rel = Path("openfold3/core/utils/permutation_alignment.py")
    source = here.parents[3] / rel
    if Path(stock.__file__).resolve() != source or hasattr(
        stock, "_split_ordered_groups"
    ):
        raise ValueError("Expected the stock implementation in the staged source")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / rel
        target.parent.mkdir(parents=True)
        shutil.copyfile(source, target)
        subprocess.run(
            ["git", "apply", here.with_name("group-index.patch")], cwd=tmp, check=True
        )
        spec = importlib.util.spec_from_file_location("_group_index", target)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    if inspect.signature(module.get_final_atom_permutation_index) != inspect.signature(
        stock.get_final_atom_permutation_index
    ):
        raise AssertionError("Changed index function signature")
    return module


def fixture(tokens, layout, device):
    """Known integer answer, including stock's sorted-key output on shuffled IDs."""
    if layout not in ("sorted", "unsorted") or tokens < 8 or tokens % 8:
        raise ValueError("Expected batches of eight ragged groups")
    gen = torch.Generator().manual_seed(42)
    widths = 8 + torch.randperm(tokens, generator=gen) % 8
    labels = torch.arange(tokens)
    if layout == "unsorted":
        labels = labels.reshape(-1, 2).flip(1).reshape(-1)
    components = (labels * 7 + 11).int()
    keys = labels * 3 + 13
    total = int(widths.sum())
    positions = torch.randn(total, 3, generator=gen)
    mask = torch.rand(total, generator=gen) > 0.15
    choices, selected = {}, {}
    offset = 0
    for label, key, size in zip(
        labels.tolist(), keys.tolist(), widths.tolist(), strict=True
    ):
        order = torch.arange(size, dtype=torch.int32)
        options = [order]
        if label % 4 == 0:
            options.append(order.flip(0))
        choices[key] = torch.stack(options).to(device)
        # Half the multi-choice groups select the second row. Keep a resolved
        # endpoint in every group so reversal has a unique optimum.
        selected[label] = options[int(label % 8 == 0)].long() + offset
        mask[offset] = True
        offset += size
    predicted = positions[torch.cat(list(selected.values()))]
    expected = torch.cat([selected[i] for i in range(tokens)])
    batch = dict(
        gt_positions=positions.to(device),
        gt_resolved_mask=mask.to(device),
        pred_positions_aligned=predicted.to(device),
        pred_ref_space_uid=keys.repeat_interleave(widths).to(device),
        pred_ref_space_uid_to_perm=choices,
        optimal_mol_permutation={(1, 1): (1, 1)},
    )
    for side in ("gt", "pred"):
        batch[side + "_mol_entity_id"] = torch.ones_like(components, device=device)
        batch[side + "_mol_sym_id"] = torch.ones_like(components, device=device)
        batch[side + "_mol_sym_component_id"] = components.clone().to(device)
        batch[side + "_num_atoms_per_token"] = widths.int().to(device)
    return batch, expected.to(device)


def rng(gpu):
    kind, keys, i, cached, value = np.random.get_state()
    return (
        random.getstate(),
        (kind, keys.tobytes(), i, cached, value),
        torch.get_rng_state().numpy().tobytes(),
        torch.cuda.get_rng_state().numpy().tobytes() if gpu else None,
    )


def exact(x, y):
    if type(x) is not type(y):
        raise AssertionError("Type changed")
    if isinstance(x, torch.Tensor):
        if x.device != y.device or x.dtype != y.dtype or not torch.equal(x, y):
            raise AssertionError("Tensor mismatch")
    elif isinstance(x, dict):
        if list(x) != list(y):
            raise AssertionError("Mapping changed")
        for key in x:
            exact(x[key], y[key])
    elif x != y:
        raise AssertionError("Value changed")


def measure(functions, batch, expected, synchronize):
    samples = []
    for i in range(10):
        order = ARMS[::-1] if i % 2 else ARMS
        times = {}
        for arm in order:
            fn = functions[arm]
            synchronize()
            start = perf_counter()
            out = fn(**batch)
            synchronize()
            elapsed = (perf_counter() - start) * 1000
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise AssertionError("Invalid timing")
            times[arm] = elapsed
            exact(out, expected)
            del out
        samples.append(dict(order=order, wall_ms=times, warmup=i < 2))
    measured = [r["wall_ms"] for r in samples[2:]]
    return dict(
        samples=samples,
        median_wall_ms={a: median(r[a] for r in measured) for a in ARMS},
        median_paired_speedup=median(r["stock"] / r["candidate"] for r in measured),
        median_saved_ms=median(r["stock"] - r["candidate"] for r in measured),
    )


@torch.no_grad()
def run(module, tokens, layout, gpu):
    device = "cuda" if gpu else "cpu"
    batch, expected = fixture(tokens, layout, device)
    original = deepcopy(batch)
    state = rng(gpu)
    functions = {
        "stock": stock.get_final_atom_permutation_index,
        "candidate": module.get_final_atom_permutation_index,
    }

    def unchanged():
        exact(batch, original)
        if rng(gpu) != state:
            raise AssertionError("Changed RNG state")

    exact(functions["stock"](**batch), expected)
    unchanged()
    with (
        patch.object(
            module, "_split_ordered_groups", wraps=module._split_ordered_groups
        ) as helper,
        patch.object(
            module, "split_feats_by_id", wraps=module.split_feats_by_id
        ) as fallback,
    ):
        exact(functions["candidate"](**batch), expected)
        dispatch = dict(helper=helper.call_count, fallback=fallback.call_count)
    if dispatch != dict(helper=2, fallback=2 if layout == "unsorted" else 0):
        raise AssertionError("Unexpected group split dispatch")
    unchanged()
    result = dict(
        scope="synthetic group indexing",
        tokens=tokens,
        device=torch.cuda.get_device_name() if gpu else device,
        torch=torch.__version__,
        simulated=not gpu,
        layout=layout,
        rows=expected.numel(),
        multiple_choices=sum(
            v.shape[0] > 1 for v in batch["pred_ref_space_uid_to_perm"].values()
        ),
        exact=True,
        inputs_unchanged=True,
        rng_equal=True,
        dispatch=dispatch,
    )
    if gpu:
        result.update(measure(functions, batch, expected, torch.cuda.synchronize))
        unchanged()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true")
    parser.add_argument("--tokens", type=int, choices=(384,))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Stock index checks require Python assertions")
    if not args.hopper and args.tokens is not None:
        parser.error("Use --tokens only with --hopper")
    if args.hopper:
        torch.cuda.set_device(0)
        if (
            torch.cuda.get_device_capability() != (9, 0)
            or "H100" not in torch.cuda.get_device_name()
        ):
            parser.error("Expected an H100")
    torch.set_num_threads(2)
    module = candidate()
    records = [
        run(module, 384 if args.hopper else 16, layout, args.hopper)
        for layout in ("sorted", "unsorted")
    ]
    for record in records:
        print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
