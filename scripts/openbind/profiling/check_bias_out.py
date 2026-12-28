"""Isolate synthetic FP32 score-view mutation from ordered-add fusion.

Run with --hopper --tokens 768. No flags exercises just the small CPU fixture.
Each panel uses six warmups then all six orders twice, in plain and checkpoint
mode. The 9505 helper's timing, byte checks and fused implementation are shared.

  mutation   inplace       native       fused
  layout     native        contiguous   fused

inplace is the original strided pair of += operations. native and contiguous
use two out-of-place torch additions, with the latter paying for a contiguous
bias. fused uses the original strided bias. X_to_Y reports paired X minus Y,
so positive values favor Y. Under panels.mutation.plain, inspect
median_paired_saved_ms.inplace_to_native.backward_ms for backward without
replay. CopySlices counts refer to the score path from QK to softmax,
excluding query scaling. They measure autograd nodes. The speed predicate
uses panels.layout.checkpoint only. Never add independent panel medians.
"""

import argparse
import json
import math
from contextlib import contextmanager
from itertools import combinations
from statistics import median
from unittest.mock import patch

if __package__:
    from scripts.openbind.profiling import check_bias_adds as adds
else:
    import check_bias_adds as adds

layout = adds.layout
PANELS = {
    "mutation": ("inplace", "native", "fused"),
    "layout": ("native", "contiguous", "fused"),
}
PATHS = {
    # (CopySlices, AddBackward0, OrderedBackward) before reaching QK.
    "inplace": (2, 0, 0),
    "native": (0, 2, 0),
    "contiguous": (0, 2, 0),
    "fused": (0, 0, 1),
}
COUNTS = ("copy_slices", "native_adds", "fused_adds")
FLOOR_MS = {"native": 6.0, "contiguous": 1.0}


def require(ok):
    if not ok:
        raise ValueError("Inconsistent score mutation probe")


def native(inputs, mask, meta, role):
    """Match the original projection order, releasing each score after use."""
    import torch
    from torch.nn.functional import linear

    require(role in ("native", "contiguous"))
    x, z, weight, wq, bq, wk, wv, _, _ = inputs
    h, d = meta["heads"], meta["head_width"]
    bias = linear(z, weight).permute(0, 1, 4, 2, 3)
    if role == "contiguous":
        bias = bias.contiguous()

    def project(w, b=None):
        return linear(x, w, b).view(*x.shape[:-1], h, d).transpose(-2, -3)

    q, k, v = project(wq, bq), project(wk), project(wv)
    q /= math.sqrt(d)
    scores = torch.einsum("...qc, ...kc->...qk", q, k)
    scores = scores + mask
    scores = scores + bias
    return scores, bias, v


def score_path(data, meta, role):
    """Count only the first parent chain up to the score matrix product."""
    import torch

    inputs, mask, _ = data
    if role == "inplace":
        scores, bias, _ = layout.prepare(inputs, mask, "strided", meta, True)
        scores += bias
    elif role == "fused":
        scores, bias, _ = adds._candidate(inputs, mask, meta)
    else:
        scores, bias, _ = native(inputs, mask, meta, role)
    shapes = meta["layout"]
    stride = "contiguous" if role == "contiguous" else "strided"
    require(
        scores.dtype == bias.dtype == mask.dtype == torch.float32
        and list(scores.shape) == shapes["scores_shape"]
        and list(scores.stride()) == shapes["scores_stride"]
        and list(bias.shape) == shapes["bias_shape"]
        and list(bias.stride()) == shapes["bias_stride"][stride]
        and (scores._base is not None) == (role == "inplace")
    )
    node = scores.grad_fn
    chain = []
    while node is not None and node.name() != "BmmBackward0":
        require(len(chain) < 12 and node.next_functions)
        chain.append(node.name().split("::")[-1])
        node = node.next_functions[0][0]
    require(node is not None)
    counts = tuple(
        chain.count(k) for k in ("CopySlices", "AddBackward0", "OrderedBackward")
    )
    require(counts == PATHS[role])
    return dict(zip(COUNTS, counts, strict=True))


@contextmanager
def panel(name):
    """Remap only private helper calls in this single-process synthetic run.

    The original block's fused branch accepts complete logits. Supply native
    logits there to avoid its += bias, keeping the softmax, gate, checkpoint,
    audit and timers intact. Install outside all measured intervals.
    """
    roles = dict(zip(adds.ARMS, PANELS[name], strict=True))
    original, fused = adds.block, adds._candidate
    require(not getattr(original, "_panel_active", False))
    selected = None

    def prepare(inputs, mask, meta):
        if selected == "fused":
            return fused(inputs, mask, meta)
        return native(inputs, mask, meta, selected)

    def block(data, meta, arm, mode, events=None, audit=None):
        nonlocal selected
        require(selected is None)
        selected = roles[arm]
        try:
            branch = "strided" if selected == "inplace" else "fused"
            return original(data, meta, branch, mode, events=events, audit=audit)
        finally:
            selected = None

    block._panel_active = True
    with patch.object(adds, "_candidate", prepare), patch.object(adds, "block", block):
        yield


def rename(rows, source, dest):
    """Use meaningful arm names in the receipt, including every timed order."""
    names = dict(zip(source, dest, strict=True))
    result = []
    require(type(rows) is list and len(rows) == adds.WARMUP + adds.PAIRS)
    for row in rows:
        require(type(row) is dict and type(row.get("order")) is list)
        mapped = dict(row, order=[names[a] for a in row["order"]])
        for key in (*adds.TIMES, "extra_peak_mib"):
            require(type(row[key]) is dict and row[key].keys() == names.keys())
            mapped[key] = {names[a]: t for a, t in row[key].items()}
        result.append(mapped)
    return result


def summarize(rows, roles):
    measured = rows[adds.WARMUP :]
    differences = {
        f"{x}_to_{y}": {
            k: [row[k][x] - row[k][y] for row in measured] for k in adds.TIMES
        }
        for x, y in combinations(roles, 2)
    }
    return dict(
        pairs=rows,
        median_ms={
            k: {a: median(r[k][a] for r in measured) for a in roles} for k in adds.TIMES
        },
        median_paired_saved_ms={
            key: {k: median(v) for k, v in deltas.items()}
            for key, deltas in differences.items()
        },
        wins={
            key: {k: sum(d > 0 for d in v) for k, v in deltas.items()}
            for key, deltas in differences.items()
        },
        max_extra_peak_mib={
            a: max(r["extra_peak_mib"][a] for r in measured) for a in roles
        },
    )


def checks(paths):
    audit = adds.checks()
    audit["calls"] = {
        key: {mode: dict.fromkeys(roles, n) for mode, n in adds.CALLS.items()}
        for key, roles in PANELS.items()
    }
    return dict(**audit, score_path=paths)


def receipt(pairs, paths):
    panels = {
        key: {mode: summarize(rows, PANELS[key]) for mode, rows in modes.items()}
        for key, modes in pairs.items()
    }
    deltas = panels["layout"]["checkpoint"]["median_paired_saved_ms"]
    return dict(
        **layout.metadata(768),
        version=1,
        torch="2.10.0+cu128",
        matmul="high",
        kernel="out_of_place_fp32_adds",
        checks=checks(paths),
        panels=panels,
        checkpoint_floor_ms=FLOOR_MS.copy(),
        speed_credit=all(
            deltas[f"{role}_to_fused"][metric] > floor
            for role, floor in FLOOR_MS.items()
            for metric in ("block_ms", "wall_ms")
        ),
    )


def validate(row, tokens=768):
    """Recheck both panels and all derived values using only the stdlib."""
    require(type(tokens) is int and tokens == 768 and type(row) is dict)
    paths = {k: dict(zip(COUNTS, v, strict=True)) for k, v in PATHS.items()}
    pairs = {}
    try:
        for key, roles in PANELS.items():
            cases = row["panels"][key]
            pairs[key] = {mode: cases[mode]["pairs"] for mode in adds.CALLS}
            canonical = {
                mode: rename(rows, roles, adds.ARMS)
                for mode, rows in pairs[key].items()
            }
            # Reuse 9505's strict order, event consistency and peak checks.
            adds.validate(adds.receipt(canonical), tokens)
        layout.exact(row, receipt(pairs, paths))
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError("Invalid score mutation receipt") from exc


def run(gpu=False, tokens=13):
    import torch

    require(tokens == (768 if gpu else 13))
    meta = layout.metadata(tokens, gpu)
    if gpu:
        torch.cuda.set_device(0)
        torch.set_float32_matmul_precision("high")
        require(
            torch.cuda.get_device_capability() == (9, 0)
            and torch.cuda.get_device_name() == meta["device"]
            and str(torch.__version__) == "2.10.0+cu128"
            and torch.get_float32_matmul_precision() == "high"
        )
    before = layout.state(gpu)
    data = layout.fixture(meta)
    tensors = (*data[0], *data[1:])
    snapshots = [t.detach().clone() for t in tensors]
    paths = {role: score_path(data, meta, role) for role in PATHS}
    # Both panels must pass against the same stock result before timing.
    stock = None
    for key in PANELS:
        with panel(key):
            result = adds.parity(data, meta, gpu)
            if stock is None:
                stock = result
            adds.same(stock, result)
        adds.same(snapshots, tensors)
        layout.same(before, layout.state(gpu))
    del result
    if not gpu:
        return dict(**meta, checks=checks(paths))
    pairs = {}
    for key, roles in PANELS.items():
        with panel(key):
            pairs[key] = {
                mode: rename(adds.measure(data, meta, mode, stock), adds.ARMS, roles)
                for mode in adds.CALLS
            }
        adds.same(snapshots, tensors)
        layout.same(before, layout.state(gpu))
    row = receipt(pairs, paths)
    validate(row, tokens)
    return row


def main():
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError("Invalid arguments")

    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--hopper", action="store_true")
    parser.add_argument("--tokens", type=int, choices=(768,))
    try:
        args = parser.parse_args()
        require(args.hopper == (args.tokens is not None))
        row = run(args.hopper, args.tokens or 13)
        print(json.dumps(row, allow_nan=False, separators=(",", ":")))
    except adds.Mismatch as exc:
        raise SystemExit(json.dumps(dict(mismatched_elements=exc.count))) from None
    except Exception:
        raise SystemExit('{"errors":1}') from None


if __name__ == "__main__":
    main()
