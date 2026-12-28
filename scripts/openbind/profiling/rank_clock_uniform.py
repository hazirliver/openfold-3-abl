"""Draw-count diagnostic for a guarded, complete checkpoint restore only.

The caller must run check_sampler once, restrict advance to fresh construction
and verify that all placeholder weights were overwritten before use. Neither
function installs hooks. A single temporary uniform array uses 8 bytes per
element, matching SciPy's draw exactly without constructing inverse CDF values.
"""

import math
import random
import struct


def _require(ok):
    if not ok:
        raise ValueError("Unsupported resume initializer or random stream")


def _binding(initialization):
    import numpy as np
    import torch
    from scipy.stats import truncnorm
    from scipy.stats._continuous_distns import truncnorm_gen
    from scipy.stats._distn_infrastructure import rv_generic

    rng = np.random.mtrand._rand
    _require(
        getattr(initialization, "np", None) is np
        and getattr(initialization, "torch", None) is torch
        and getattr(initialization, "truncnorm", None) is truncnorm
        and type(truncnorm) is truncnorm_gen
        and getattr(truncnorm.rvs, "__func__", None) is rv_generic.rvs
        and getattr(truncnorm._rvs, "__func__", None) is rv_generic._rvs
        and type(rng) is np.random.RandomState
        and truncnorm.random_state is rng
        and getattr(np.random.uniform, "__self__", None) is rng
        and getattr(np.random.get_state, "__self__", None) is rng
    )
    return rng


def _mt(rng):
    name, keys, pos, cached, value = rng.get_state()
    _require(name == "MT19937" and keys.shape == (624,))
    return keys.tobytes(), pos, cached, struct.pack(">d", value)


def _discard(rng, size):
    rng.uniform(size=(size,))


def check_sampler(initialization):
    """Verify SciPy's positive-scale draw path using only private generators."""
    rng = _binding(initialization)
    np, torch = initialization.np, initialization.torch
    before = _mt(rng), random.getstate(), torch.get_rng_state()
    calls = []

    class Trace(np.random.RandomState):
        def uniform(self, *args, **kwargs):
            calls.append((args, kwargs))
            return super().uniform(*args, **kwargs)

    stock = Trace(2741)
    trial = np.random.RandomState(2741)
    # Construct an independent distribution. Never rebind the live singleton.
    sampler = type(initialization.truncnorm)(name="truncnorm", seed=stock)
    _require(sampler.random_state is stock)
    for rows, cols, scale, cache in (
        (1, 1, 1.0, False),
        (17, 31, 2.0, True),
        (513, 128, 1.0, True),
    ):
        if cache and not _mt(stock)[2]:
            stock.standard_normal()
            trial.standard_normal()
            _require(_mt(stock)[2] == 1)
        calls.clear()
        size = rows * cols
        std = math.sqrt(scale / cols) / sampler.std(a=-2, b=2, loc=0, scale=1)
        _require(math.isfinite(std) and std > 0)
        sampler.rvs(a=-2, b=2, loc=0, scale=std, size=size)
        _discard(trial, size)
        _require(
            calls == [((), {"size": (size,)})]
            and _mt(stock) == _mt(trial)
            and _mt(stock)[2] == int(cache)
        )
    _require(
        _mt(rng) == before[0]
        and random.getstate() == before[1]
        and torch.equal(torch.get_rng_state(), before[2])
    )


def advance(initialization, weights, scale=1.0, fan="fan_in"):
    """Consume the stock MT19937 draw, then zero this temporary parameter."""
    rng = _binding(initialization)
    torch = initialization.torch
    _require(
        type(fan) is str
        and fan == "fan_in"
        and type(scale) is float
        and scale in (1.0, 2.0)
        and type(weights) is torch.nn.Parameter
        and weights.device.type == "cpu"
        and weights.dtype == torch.float32
        and weights.layout == torch.strided
        and weights.ndim == 2
        and weights.numel() > 0
        and weights.stride() == (weights.shape[1], 1)
        and weights.storage_offset() == 0
        and weights.untyped_storage().nbytes() == weights.numel() * 4
        and weights.is_leaf
        and weights.grad is None
        and not weights.is_neg()
        and not weights.is_inference()
    )
    _discard(rng, weights.numel())
    with torch.no_grad():
        weights.zero_()
