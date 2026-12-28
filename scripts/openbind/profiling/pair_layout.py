"""Inspect one eager training batch with pair-norm.patch enabled.

Install on the OpenFold3 instance and close at the first batch end. Update
inputs are live residuals. Outputs precede dropout and addition. The next
input includes any intervening transpose, and pair_block.out is the final
residual. Norm hooks see the public boundary outside the FP32 conversions.
"""

from collections import Counter
from contextlib import ExitStack
from itertools import pairwise

_STACKS = {
    "msa": "msa_module",
    "trunk": "pairformer_stack",
    "confidence": "aux_heads.pairformer_embedding.pairformer_stack",
}
_UPDATES = (
    "tri_mul_out",
    "tri_mul_in",
    "tri_att_start",
    "tri_att_end",
    "pair_transition",
)
_NORMS = tuple(f"{site}.layer_norm" for site in _UPDATES[2:])


def _edges():
    """One unchunked PairBlock in execution order, including nested calls."""
    for update in _UPDATES:
        yield update, "in"
        norm = f"{update}.layer_norm"
        if norm in _NORMS:
            yield norm, "in"
            yield norm, "out"
        yield update, "out"
    yield "pair_block", "out"


_ORDER = tuple(_edges())


class _Tracker:
    def __init__(self):
        self.blocks = {}
        self._counts = Counter()
        self._hooks = ExitStack()

    def _watch(self, family, site, module):
        from torch import is_grad_enabled

        def record(edge, x):
            key = (
                family,
                site,
                edge,
                str(x.dtype).removeprefix("torch."),
                tuple(x.shape),
                tuple(x.stride()),
                int(is_grad_enabled()),
            )
            self._counts[key] += 1

        def before(module, args):
            record("in", args[0])

        def after(module, args, output):
            record("out", output)

        # All eight submodules take their first tensor positionally. Count
        # entries independently of returns for early-stop recomputations.
        if site != "pair_block":
            self._hooks.callback(module.register_forward_pre_hook(before).remove)
        self._hooks.callback(module.register_forward_hook(after).remove)

    def remove(self):
        """Remove only this observer's hooks, including after a failed batch."""
        self._hooks.close()

    def close(self):
        """Stop observing and return JSON-safe metadata with no tensor references."""
        self.remove()
        records = []
        for key, count in sorted(self._counts.items()):
            family, site, edge, dtype, shape, stride, grad = key
            records.append(
                dict(
                    family=family,
                    site=site,
                    edge=edge,
                    dtype=dtype,
                    shape=list(shape),
                    stride=list(stride),
                    grad_enabled=grad,
                    count=count,
                )
            )
        return dict(blocks=self.blocks.copy(), records=records)


def install(model):
    """Attach instance-local hooks only to width-128 patched training stacks."""
    tracker = _Tracker()
    try:
        for family, path in _STACKS.items():
            blocks = model.get_submodule(path).blocks
            tracker.blocks[family] = 0
            for block in blocks:
                pair = block.pair_stack
                if pair.pair_transition.layer_norm.c_in != (128,):
                    continue
                for site in _UPDATES + _NORMS:
                    layer = pair.get_submodule(site)
                    if site in _NORMS and (
                        type(layer).__name__ != "_PairLayerNorm" or layer.c_in != (128,)
                    ):
                        raise ValueError("Expected width-128 pair-norm.patch layers")
                    tracker._watch(family, site, layer)
                tracker._watch(family, "pair_block", pair)
                tracker.blocks[family] += 1
    except BaseException:
        tracker.remove()
        raise
    return tracker


def validate(receipt, crop):
    """Check per-family coverage and return the number of public norm inputs.

    In a nonreentrant replay, a prefix of the block can run again without
    completing the block. Its hooks must still be a prefix in execution order.
    """
    if not isinstance(receipt, dict) or receipt.keys() != {"blocks", "records"}:
        raise ValueError("Invalid pair layout receipt")
    blocks, records = receipt["blocks"], receipt["records"]
    if (
        not isinstance(blocks, dict)
        or blocks.keys() != _STACKS.keys()
        or any(type(n) is not int or n < 1 for n in blocks.values())
        or not isinstance(records, list)
    ):
        raise ValueError("Invalid pair layout receipt")
    fields = {
        "family",
        "site",
        "edge",
        "dtype",
        "shape",
        "stride",
        "grad_enabled",
        "count",
    }
    counts = Counter()
    seen = set()
    for row in records:
        if not isinstance(row, dict) or row.keys() != fields:
            raise ValueError("Invalid pair layout fields")
        family, site, edge = row["family"], row["site"], row["edge"]
        grad, count = row["grad_enabled"], row["count"]
        stride = row["stride"]
        if (
            not isinstance(family, str)
            or family not in _STACKS
            or (site, edge) not in _ORDER
            or row["dtype"] not in ("float32", "bfloat16")
            or row["shape"] != [1, crop, crop, 128]
            or any(type(n) is not int for n in row["shape"])
            or not isinstance(stride, list)
            or len(stride) != 4
            or any(type(n) is not int or n < 0 for n in stride)
            or type(grad) is not int
            or grad not in (0, 1)
            or type(count) is not int
            or count < 1
        ):
            raise ValueError("Invalid pair layout record")
        key = (family, site, edge, grad, row["dtype"], tuple(stride))
        if key in seen:
            raise ValueError("Duplicate pair layout record")
        seen.add(key)
        counts[family, site, edge, grad] += count

    for family, n in blocks.items():
        for grad in (0, 1):
            calls = [counts[family, site, edge, grad] for site, edge in _ORDER]
            if any(a < b for a, b in pairwise(calls)):
                raise ValueError(f"Inconsistent {family} pair layout counts")
            if not grad and calls[0] != calls[-1]:
                raise ValueError(f"Partial {family} no-grad pass")
            if grad and calls[-1] < n:
                raise ValueError(f"Missing {family} training pass")
    return sum(
        count
        for (_, site, edge, _), count in counts.items()
        if site in _NORMS and edge == "in"
    )
