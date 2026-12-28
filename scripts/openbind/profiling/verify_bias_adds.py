"""One-update FP32 addition diagnostic. Never replace a training operation.

Observe the first and one rotating attention call. Keep only detached copies
of their inputs, masked logits, outputs and gradients until backward completes.
Run the candidate VJP in isolation with the actual incoming gradients. Hooks
and synchronous comparisons make these updates unsuitable for timing.
"""

import hashlib
import math
from collections import Counter
from functools import wraps
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import check_bias_adds as adds

_ATTENTION = "30fe5433982ee73e3d7ce5341fa6b510b1ea332dbde072d56129632cc53f0746"
_ADDS = "cc7b2672a703f3e3b841c84d4d001a47d330928c7ef5815915689c42c48aef5c"
_LAYOUT = "0850bfd65eff2e6fbce3b1ef6e39a9d6e9d2405abde45b3e41b4925a2f008023"
_GRADS = dict(upstream=2, score_grads=2, input_grads=6, bias_grads=2)


def _require(ok, what):
    if not ok:
        raise ValueError(f"Invalid ordered additions check for {what}")


def positions(rank, step):
    """Cover all 24 positions across eight ranks and the five updates."""
    _require(
        type(rank) is int
        and rank in range(8)
        and type(step) is int
        and step in range(201, 206),
        "sample selection",
    )
    return 1, 2 + ((step - 201) * 8 + rank) % 23


def validate(proof, crop=768, *, rank=None, step=None):
    """Check one flat receipt and optionally its enclosing rank and step."""
    _require(
        type(crop) is int
        and crop == 768
        and type(proof) is dict
        and all(type(x) is int for x in proof.values()),
        "fields",
    )
    if rank is None:
        rank = proof.get("rank")
    if step is None:
        step = proof.get("step")
    first, rotating = positions(rank, step)
    counts = dict(
        version=1,
        crop=crop,
        rank=rank,
        step=step,
        forward=24,
        recompute=24,
        first=first,
        rotating=rotating,
        logits=2,
        outputs=2,
        rng_checks=2,
        **_GRADS,
    )
    for name, n in _GRADS.items():
        key = f"strided_{name}"
        counts[key] = proof.get(key)
        _require(counts[key] in range(n + 1), key)
    _require(proof == counts, "coverage")
    return proof


def _strides(t):
    return tuple(s for n, s in zip(t.shape, t.stride(), strict=True) if n > 1)


def _copy(t):
    # A clone preserves permutations of dense tensors. Never silently flatten
    # a strided incoming VJP to make a comparison pass.
    saved = t.detach().clone()
    _require(_strides(t) == _strides(saved), "capture strides")
    return saved


def _check(t, device, shape, grad, name):
    import torch

    _require(
        t.device == device
        and t.dtype == torch.float32
        and t.layout == torch.strided
        and not t.is_neg()
        and list(t.shape) == list(shape)
        and t.requires_grad == grad,
        name,
    )


def _equal(a, b, name):
    import torch

    b = b.detach()
    _check(b, a.device, a.shape, False, name)
    _require(_strides(a) == _strides(b), f"{name} strides")
    _require(torch.equal(a.view(torch.int32), b.view(torch.int32)), name)
    lo, hi = torch.aminmax(a)
    _require(math.isfinite(lo.item()) and math.isfinite(hi.item()), f"{name} finite")


class _Sample:
    def __init__(self, args, handles):
        self.args = tuple(_copy(x) for x in args)
        self.grads = {}
        self.logits = None
        self.handles = handles
        for name, arg in zip(
            ("q", "k", "v", "bias"), (*args[:3], args[4]), strict=True
        ):
            self.watch(name, arg)

    def watch(self, name, t):
        import torch

        shape, device = t.shape, t.device

        def capture(dy):
            _require(
                torch._C._current_graph_task_id() >= 0 and name not in self.grads,
                f"{name} gradient hook",
            )
            _check(dy, device, shape, False, name)
            self.grads[name] = _copy(dy)
            # Returning None preserves the original gradient.

        self.handles.append(t.register_hook(capture))

    def observe(self, module, invoke, meta):
        import torch

        softmax = module.softmax_no_cast
        device = self.args[0].device
        before = adds.layout.state(device.type == "cuda")

        def checked(t, dim=-1):
            _check(t, device, meta["scores_shape"], True, "masked scores")
            _require(
                self.logits is None
                and t.is_contiguous()
                and dim == -1
                and (
                    not torch.is_autocast_enabled(device.type)
                    or torch.get_autocast_dtype(device.type) == torch.float32
                ),
                "stock softmax",
            )
            self.logits = _copy(t)
            self.watch("scores", t)
            return softmax(t, dim=dim)

        with patch.object(module, "softmax_no_cast", checked):
            y = invoke()
        _require(self.logits is not None, "missing logits")
        _check(y, device, meta["qkv_shape"], True, "stock output")
        self.output = _copy(y)
        self.watch("upstream", y)
        adds.layout.same(before, adds.layout.state(device.type == "cuda"))
        return y

    def compare(self, softmax, meta, counts):
        import torch

        _require(
            self.grads.keys() == {"q", "k", "v", "bias", "scores", "upstream"},
            "VJP hooks",
        )
        dy = self.grads["upstream"]
        device, gpu = dy.device, dy.is_cuda
        with (
            torch.random.fork_rng(devices=[device.index] if gpu else []),
            torch.enable_grad(),
            torch.autocast(device.type, enabled=False),
        ):
            before = adds.layout.state(gpu)
            norm = torch.linalg.vector_norm(dy, dtype=torch.float64).item()
            _require(math.isfinite(norm) and norm > 0, "upstream norm")
            q, k, v, mask, bias = self.args
            # Only normalize the two singleton strides, before making a leaf.
            bias = bias.as_strided(bias.shape, meta["bias_stride"]["strided"])
            leaves = (q, k, v, bias)
            for x in leaves:
                x.requires_grad_()
            # The captured query has already been scaled by the stock projection.
            raw = torch.einsum("...qc, ...kc->...qk", q, k)
            logits = adds.fused()(raw, mask, bias)
            _equal(self.logits, logits, "logits")
            counts["logits"] += 1
            y = torch.einsum("...qk, ...kc->...qc", softmax(logits, dim=-1), v)
            _equal(self.output, y, "output")
            counts["outputs"] += 1
            grads = torch.autograd.grad(y, (*leaves, raw), dy)
            # The two stock additions have identity derivative on raw scores.
            names = ("q", "k", "v", "bias", "scores")
            for name, grad in zip(names, grads, strict=True):
                _equal(self.grads[name], grad, f"{name} gradient")
            groups = ("input_grads",) * 3 + ("bias_grads", "score_grads", "upstream")
            for name, key in zip((*names, "upstream"), groups, strict=True):
                counts[key] += 1
                counts[f"strided_{key}"] += int(not self.grads[name].is_contiguous())
            adds.layout.same(before, adds.layout.state(gpu))
            counts["rng_checks"] += 1


class _Tracker:
    def __init__(self, module, device, rank, step):
        import torch

        self.rank, self.step = rank, step
        self.selected = positions(rank, step)
        self.forward = self.recompute = 0
        self.samples, self.handles = {}, []
        self.module = module
        self.original = original = module._attention
        _require(not getattr(original, "_adds_observed", False), "nested observer")
        gpu = device.type == "cuda"
        self.meta = m = adds.layout.metadata(768 if gpu else 13, gpu)["layout"]

        @wraps(original)
        def checked(query, key, value, biases, *args, **kwargs):
            def invoke():
                return original(query, key, value, biases, *args, **kwargs)

            if not torch.is_grad_enabled() or list(query.shape) != m["qkv_shape"]:
                return invoke()
            _require(len(biases) == 2, "bias order")
            for t in (query, key, value):
                _check(t, device, m["qkv_shape"], True, "qkv")
                _require(t.stride()[-4:] == tuple(m["qkv_stride"][-4:]), "qkv strides")
            mask, bias = biases
            _check(mask, device, m["mask_shape"], False, "mask")
            _check(bias, device, m["bias_shape"], True, "bias")
            _require(
                mask.is_contiguous()
                and bias.stride()[-3:] == tuple(m["bias_stride"]["strided"][-3:]),
                "bias strides",
            )
            # Count on entry, since non-reentrant checkpointing may stop early.
            if torch._C._current_graph_task_id() >= 0:
                self.recompute += 1
            else:
                self.forward += 1
                if self.forward in self.selected:
                    sample = _Sample((query, key, value, mask, bias), self.handles)
                    self.samples[self.forward] = sample
                    return sample.observe(module, invoke, m)
            return invoke()

        checked._adds_observed = True
        self.checked = module._attention = checked

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()

    def remove(self):
        if self.module._attention is self.checked:
            self.module._attention = self.original
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.samples.clear()

    def close(self):
        import torch

        active = self.module._attention is self.checked
        samples, self.samples = self.samples, {}
        self.remove()
        _require(
            active
            and tuple(samples) == self.selected
            and self.forward == self.recompute == 24
            and torch._C._current_graph_task_id() < 0,
            "call counts",
        )
        counts = Counter()
        for position in self.selected:
            samples.pop(position).compare(
                self.module.softmax_no_cast, self.meta, counts
            )
        return validate(
            dict(
                version=1,
                crop=768,
                rank=self.rank,
                step=self.step,
                forward=self.forward,
                recompute=self.recompute,
                first=self.selected[0],
                rotating=self.selected[1],
                **counts,
            )
        )


def install(model, crop=768, *, rank, step):
    """Install once at batch start. Close after backward or remove on abort."""
    import torch

    _require(
        type(crop) is int
        and crop == 768
        and model.training
        and torch.cuda.is_available()
        and torch.__version__ == "2.10.0+cu128"
        and torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_name() == "NVIDIA H100 80GB HBM3"
        and torch.get_float32_matmul_precision() == "high",
        "runtime",
    )
    module = import_module("openfold3.core.model.primitives.attention")
    for src, sha in ((module, _ATTENTION), (adds, _ADDS), (adds.layout, _LAYOUT)):
        _require(
            hashlib.sha256(Path(src.__file__).read_bytes()).hexdigest() == sha, "source"
        )
    return _Tracker(
        module, torch.device("cuda", torch.cuda.current_device()), rank, step
    )
