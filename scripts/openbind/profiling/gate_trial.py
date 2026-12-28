"""One-update shadow of the dense BF16 gate, for the fixed 768 smoke only.

The two projections execute once in their original order and autocast context.
Only the fused result participates in the graph. The diagnostic autograd bridge
passes the actual saved tensors to the pinned kernels and the native VJP. Read
ctx.saved_tensors once because a checkpoint unpack can trigger recomputation.
No activation or gradient is kept by the tracker. This path synchronizes and
must not be used for timing.
"""

import hashlib
import inspect
from collections import Counter
from contextlib import ExitStack
from functools import cache, wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_KERNEL = "fe50c9c6601b002f84cdad136280c85467440de1f6c72079768d317e99b39a49"
_ACTIVATION = "ec16ee2cf444be541706a7b31c13a77a5d2737d0af511430924571bddc0913dc"
_SOURCE = "6d153188f0f5e87ddf715f4e02c9917f4c498b5b0b90aebc067492d92858b71e"
_STACKS = (("msa_module", 4), ("pairformer_stack", 48))
_BLOCKS = 52


def _require(ok, reason):
    if not ok:
        raise ValueError(f"Invalid BF16 gate {reason}")


def _validate(row, crop, *, shadow):
    _require(type(row) is dict and all(type(v) is int for v in row.values()), "fields")
    r = row.get("recycles", -1)
    _require(r in range(4), "recycles")
    n = _BLOCKS * (r + 2)
    expected = dict(
        version=1,
        crop=crop,
        blocks=_BLOCKS,
        recycles=r,
        no_grad=_BLOCKS * r,
        forward=_BLOCKS,
        recompute=_BLOCKS,
        backward=_BLOCKS,
        fused_calls=n,
        grad_dense=_BLOCKS,
    )
    if shadow:
        expected.update(
            verified_outputs=n, verified_grads=2 * _BLOCKS, rng_checks=n + _BLOCKS
        )
    _require(row == expected, "coverage")
    return row


def validate(payload, crop=768):
    """Check one diagnostic receipt using only the standard library."""
    _require(type(crop) is int and crop == 768, "crop")
    return _validate(payload, crop, shadow=True)


def _swish(layer):
    import torch

    child = layer.swish
    _require(
        layer.training
        and type(child) is torch.nn.SiLU
        and child.training
        and not child.inplace
        and "forward" not in vars(child)
        and not child._forward_hooks
        and not child._forward_pre_hooks
        and not child._backward_hooks
        and not child._backward_pre_hooks,
        "activation hooks or mode",
    )
    return child


class _Scope:
    """Common binding, tensor contracts and per-site counts for both variants."""

    def __init__(self, crop, device, op):
        import torch

        self.torch = torch
        self.crop, self.device, self.op = crop, device, op
        self.shape = (1, crop, crop, 512)
        self.stride = (crop * crop * 512, crop * 512, 512, 1)
        self.visits = [Counter() for _ in range(_BLOCKS)]
        self.counts = Counter()
        self.replayed = {}
        self.hooks = ExitStack()
        self.closed = False

    def _dense(self, t):
        torch = self.torch
        _require(
            t is not None
            and t.device == self.device
            and t.dtype == torch.bfloat16
            and t.layout == torch.strided
            and t.shape == self.shape
            and t.stride() == self.stride
            and not t.is_neg()
            and t.storage_offset() == 0
            and t.untyped_storage().nbytes() == t.numel() * 2,
            "dense BF16 tensor",
        )
        ptr = t.data_ptr()
        _require(ptr and ptr % 16 == 0, "alignment")
        return ptr

    def _phase(self, site):
        torch = self.torch
        visits = self.visits[site]
        if not torch.is_grad_enabled():
            _require(not visits["forward"] and visits["no_grad"] < 3, "recycle order")
            return "no_grad"
        replay = torch._C._current_graph_task_id() >= 0
        phase = "recompute" if replay else "forward"
        _require(
            not visits[phase] and visits["forward"] == int(replay), "forward order"
        )
        return phase

    def _project(self, layer, x, phase):
        # Preserve both real child calls including autograd, AMP, and module hooks.
        a = layer.linear_a(x)
        b = layer.linear_b(x)
        pair = self._dense(a), self._dense(b)
        _require(
            a.requires_grad == b.requires_grad == (phase != "no_grad")
            and len({*pair, x.untyped_storage().data_ptr()}) == 3,
            "projection aliases or history",
        )
        return a, b, pair

    def _output(self, site, phase, pair, y):
        _require(
            self._dense(y) not in pair and y.requires_grad == (phase != "no_grad"),
            "product alias or history",
        )
        if phase == "recompute":
            # Only pointer values survive until the corresponding VJP. Never
            # keep a reference to a checkpointed allocation or emit its address.
            self.replayed[site] = pair
        self.visits[site][phase] += 1
        self.counts["fused_calls"] += 1
        return y

    def _grad(self, site, dy, da, db):
        v = self.visits[site]
        _require(
            not self.closed
            and not self.torch.is_grad_enabled()
            and v["forward"] == v["recompute"] == 1
            and not v["backward"]
            and site in self.replayed,
            "backward order",
        )
        pair = self.replayed.pop(site)
        _require(
            len({*pair, self._dense(dy), self._dense(da), self._dense(db)}) == 5,
            "gradient aliases",
        )
        v["backward"] += 1
        self.counts["grad_dense"] += 1

    def bind(self, layer, site):
        torch = self.torch

        @wraps(layer.forward)
        def wrapped(x, use_kernel=False):
            _require(not self.closed and use_kernel is False, "alternate route")
            _require(
                x.device == self.device
                and x.shape == (1, self.crop, self.crop, 128)
                and x.dtype in (torch.bfloat16, torch.float32)
                and (
                    not torch.is_autocast_enabled(self.device.type)
                    or torch.get_autocast_dtype(self.device.type) == torch.bfloat16
                ),
                "input or autocast",
            )
            _swish(layer)
            return self._step(site, self._phase(site), layer, x)

        self.hooks.enter_context(patch.object(layer, "forward", wrapped))

    def _finish(self, *, shadow):
        _require(not self.closed and not self.replayed, "incomplete backward")
        r = self.visits[0]["no_grad"]
        expected = Counter(no_grad=r, forward=1, recompute=1, backward=1)
        _require(all(v == expected for v in self.visits), "site coverage")
        counts = self.counts.copy()
        for v in self.visits:
            counts.update(v)
        counts.setdefault("no_grad", 0)
        row = dict(version=1, crop=self.crop, blocks=_BLOCKS, recycles=r, **counts)
        return _validate(row, self.crop, shadow=shadow)

    def remove(self):
        self.closed = True
        self.replayed.clear()
        self.hooks.close()


def _rng(device):
    import torch

    cpu = torch.get_rng_state()
    return (cpu,) if device.type == "cpu" else (cpu, torch.cuda.get_rng_state(device))


def _same_rng(before, after):
    import torch

    _require(all(torch.equal(a, b) for a, b in zip(before, after, strict=True)), "RNG")


def _same(actual, expected, label):
    import torch

    _require(
        actual.dtype == expected.dtype == torch.bfloat16
        and actual.shape == expected.shape
        and actual.stride() == expected.stride()
        and torch.equal(
            actual.detach().view(torch.int16), expected.detach().view(torch.int16)
        )
        and bool(torch.isfinite(torch.stack(torch.aminmax(actual.detach()))).all()),
        label,
    )


@cache
def _bridge():
    import torch

    class Checked(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, b, scope, site):
            ctx.scope, ctx.site = scope, site
            return scope.op._Gate.forward(ctx, a, b)

        @staticmethod
        def backward(ctx, dy):
            _require(not torch.is_grad_enabled(), "higher order gradient")
            # One unpack only. No saved-tensor hook or extra replay.
            da, db = ctx.scope._backward(ctx.site, ctx.saved_tensors, dy)
            return da, db, None, None

    return Checked


class _Trial(_Scope):
    def __init__(self, crop, device, op):
        super().__init__(crop, device, op)
        self.states = {}

    def _step(self, site, phase, layer, x):
        torch = self.torch
        start = _rng(self.device)
        if phase == "forward":
            self.states[site] = start
        elif phase == "recompute":
            _same_rng(self.states.pop(site), start)
        a, b, pair = self._project(layer, x, phase)
        self.op._dense(a, b)
        self.op._device(a)
        versions = a._version, b._version
        with torch.no_grad():
            expected = layer.swish(a) * b
        y = _bridge().apply(a, b, self, site)
        _require(versions == (a._version, b._version), "projection mutation")
        self._output(site, phase, pair, y)
        _same(y, expected, "product bits")
        _same_rng(start, _rng(self.device))
        self.counts["verified_outputs"] += 1
        self.counts["rng_checks"] += 1
        return y

    def _backward(self, site, saved, dy):
        torch = self.torch
        a, b = saved
        start = _rng(self.device)
        pair = self._dense(a), self._dense(b)
        _require(
            self.replayed.get(site) == pair and self._dense(dy) not in pair,
            "saved projections or upstream",
        )
        versions = a._version, b._version, dy._version
        # _Gate.backward reads only ctx.saved_tensors. Reuse the unpacked
        # references in this call, then release them with the native VJP.
        da, db = self.op._Gate.backward(SimpleNamespace(saved_tensors=saved), dy)
        self._grad(site, dy, da, db)
        _require(versions == (a._version, b._version, dy._version), "backward mutation")
        # Match stock MulBackward's BF16 ds before calling ATen SiLU backward.
        # Compare sequentially so the two full reference gradients never coexist.
        _same(
            da, torch.ops.aten.silu_backward.default(dy * b, a), "first gradient bits"
        )
        _same(db, dy * torch.nn.functional.silu(a), "second gradient bits")
        _same_rng(start, _rng(self.device))
        self.counts["verified_grads"] += 2
        self.counts["rng_checks"] += 1
        return da, db

    def close(self):
        try:
            _require(not self.states, "missing replay")
            return self._finish(shadow=True)
        finally:
            self.remove()

    def remove(self):
        self.states.clear()
        super().remove()


def _install(model, crop, device, tracker, op):
    import torch

    from openfold3.core.model.primitives.activations import SwiGLU
    from openfold3.core.model.primitives.linear import Linear

    _require((device.type, crop) in (("cpu", 3), ("cuda", 768)), "device or crop")
    _require(
        model.training and getattr(model, "_turbo_backend", None) == "turbo", "backend"
    )
    _require(
        not hasattr(SwiGLU.forward, "__wrapped__")
        and hashlib.sha256(inspect.getsource(SwiGLU.forward).encode()).hexdigest()
        == _SOURCE
        and hashlib.sha256(Path(inspect.getfile(SwiGLU)).read_bytes()).hexdigest()
        == _ACTIVATION,
        "activation source",
    )
    module = torch.nn.modules.module
    _require(
        not any(
            (
                module._global_forward_hooks,
                module._global_forward_pre_hooks,
                module._global_backward_hooks,
                module._global_backward_pre_hooks,
            )
        ),
        "global hooks",
    )
    scope = tracker(crop, device, op)
    seen = set()
    try:
        for path, count in _STACKS:
            blocks = model.get_submodule(path).blocks
            _require(len(blocks) == count, "stack count")
            for block in blocks:
                layer = block.pair_stack.pair_transition.swiglu
                _require(
                    type(layer) is SwiGLU
                    and id(layer) not in seen
                    and "forward" not in vars(layer)
                    and (layer.c_in, layer.c_out) == (128, 512)
                    and layer.linear_a is not layer.linear_b
                    and all(
                        type(linear) is Linear
                        and linear.training
                        and "forward" not in vars(linear)
                        and linear.weight.shape == (512, 128)
                        and linear.weight.device == device
                        for linear in (layer.linear_a, layer.linear_b)
                    ),
                    "gate or projection",
                )
                _swish(layer)
                scope.bind(layer, len(seen))
                seen.add(id(layer))
    except BaseException:
        scope.remove()
        raise
    return scope


def _live(model, crop, tracker):
    import torch

    from scripts.openbind.profiling import gate_bf16

    _require(
        type(crop) is int
        and crop == 768
        and torch.cuda.is_available()
        and torch.__version__ == "2.10.0+cu128"
        and torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_name() == "NVIDIA H100 80GB HBM3"
        and torch.get_float32_matmul_precision() == "high",
        "768 H100 runtime",
    )
    _require(
        hashlib.sha256(Path(gate_bf16.__file__).read_bytes()).hexdigest() == _KERNEL,
        "kernel source",
    )
    return _install(
        model,
        crop,
        torch.device("cuda", torch.cuda.current_device()),
        tracker,
        gate_bf16,
    )


def install(model, crop=768):
    """Bind before a single update, close after backward, remove on abort."""
    return _live(model, crop, _Trial)
