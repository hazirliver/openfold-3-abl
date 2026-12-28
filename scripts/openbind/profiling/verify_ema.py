"""Rank-local EMA check for the five-update OF3 smoke only.

Install after any update timing wrapper. Computing a reference from the live
pre-update EMA costs one temporary copy of the state (~2.13 GiB at FP32), and
comparing bytes synchronizes the local device. Exclude this run from timings.
"""

from functools import wraps

import torch


@torch.no_grad()
def _reference(ema, sources):
    """Apply stock arithmetic to detached copies, including shared-key entries."""
    if not sources or sources.keys() != ema.params.keys():
        raise AssertionError("Incomplete EMA state")
    expected = {}
    updated = 0
    prefixes = ema.submodules_to_update
    for key, source in sources.items():
        stored = ema.params[key].detach().clone()
        if prefixes is None or any(
            key == prefix or key.startswith(prefix + ".") for prefix in prefixes
        ):
            diff = stored - source
            diff *= 1 - ema.decay
            stored -= diff
            updated += 1
        expected[key] = stored
    if not updated:
        raise AssertionError("No EMA fields selected")
    return expected, updated


@torch.no_grad()
def _verify(expected, actual):
    if expected.keys() != actual.keys():
        raise AssertionError("EMA keys changed")
    for key, ref in expected.items():
        value = actual[key]
        if (ref.dtype, ref.device, ref.shape) != (
            value.dtype,
            value.device,
            value.shape,
        ):
            raise AssertionError("EMA tensor metadata changed")
        # Include signed zero, scalar buffers and NaN payloads in the comparison.
        left = ref.contiguous().reshape(-1).view(torch.uint8)
        right = value.contiguous().reshape(-1).view(torch.uint8)
        if not torch.equal(left, right):
            raise AssertionError("EMA bytes differ from the stock update")


def install(pl_module, trainer):
    """Wrap exactly this rank's live EMA and return its list of numeric receipts."""
    ema = pl_module.ema
    original = ema.update
    if getattr(original, "_verify_ema_installed", False):
        raise RuntimeError("EMA verification already installed")
    receipts = []

    @wraps(original)
    def update(model):
        if model is not pl_module.model:
            raise AssertionError("Unexpected model for EMA update")
        sources = model.state_dict()
        versions = tuple(t._version for t in sources.values())
        decay = ema.decay
        expected, updated = _reference(ema, sources)
        result = original(model)
        if decay != ema.decay or versions != tuple(
            t._version for t in sources.values()
        ):
            raise AssertionError("EMA update changed decay or model tensors")
        _verify(expected, ema.params)
        receipts.append(
            dict(
                rank=int(trainer.global_rank),
                step=int(trainer.global_step),
                fields=len(expected),
                updated=updated,
                bytes=sum(t.nbytes for t in expected.values()),
                exact=1,
            )
        )
        return result

    update._verify_ema_installed = True
    ema.update = update
    return receipts
