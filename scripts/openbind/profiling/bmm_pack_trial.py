"""One diagnostic batch of exact BMM shadowing at the eight 9394 sites.

Use install(model) before forward and close() after backward. Always remove()
on abort. Each dispatch computes both products and returns the packed one
only after checking operands, result, layout and local RNG state. The
comparisons synchronize the device. Do not use this probe for timing.
"""

import hashlib
import json
from functools import wraps
from threading import get_ident
from unittest.mock import patch

if __package__:
    from scripts.openbind.profiling import bmm_observer as obs
    from scripts.openbind.profiling import check_bmm_pack as probe
else:
    import bmm_observer as obs
    import check_bmm_pack as probe


# Canonical observation object in bmm-observer-768.json, after ordering
# each site's visits by phase. A checkpoint can replay inside the node.
OBSERVATION = "38b97ec4a56aeee6ecd746501603d465a3786640fff9c387a9283697ab44e314"


def require(ok):
    if not ok:
        raise ValueError("BMM shadow verification failed")


def validate(row, crop=768):
    """Check the deterministic per-rank proof with the standard library."""
    require(type(crop) is int and crop == 768)
    expected = dict(
        version=1,
        crop=768,
        sites=8,
        forward=8,
        recompute=8,
        backward=16,
        verified_operands=64,
        verified_products=32,
        verified_strides=32,
        rng_checks=32,
    )
    require(type(row) is dict and row == expected)
    require(all(type(n) is int for n in row.values()))
    return row


def fingerprint(observation):
    encoded = json.dumps(
        observation, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def context():
    import torch

    node = torch._C._current_autograd_node()
    return (
        torch._C._current_graph_task_id(),
        node._sequence_nr() if node is not None else None,
        torch.is_grad_enabled(),
    )


class _Trial(obs._Tracker):
    """Reuse the observer's scope, handle cleanup and metadata verification."""

    def __init__(self, crop, device):
        super().__init__(crop)
        self.device = device
        self.checks = 0
        self.dispatching = set()
        self.failed = False

    def product(self, func, args, record, swapped):
        import torch

        phase = record["phase"]
        index = len(record["calls"])
        require(index < (2 if phase == "backward" else 1))
        offset = {"forward": 0, "recompute": 1, "backward": 2}[phase]
        spec = probe.expected_calls(swapped, self.crop)[offset + index]
        shape = (128, self.crop, self.crop)
        dense = (self.crop**2, self.crop, 1)
        require(len(args) == 2)
        for x, stride in zip(args, spec["strides"], strict=True):
            require(
                x.device == self.device
                and x.layout == torch.strided
                and x.shape == shape
                and list(x.stride()) == stride
                and x.dtype == getattr(torch, spec["dtype"])
                and not x.is_conj()
                and not x.is_neg()
            )
        gpu = self.device.type == "cuda"
        before = probe.rng(gpu)
        stock = func(*args)
        packed = tuple(probe.pack(x) for x in args)
        require(all(x.stride() == dense for x in packed))
        probe.same(args, packed)
        result = func(*packed)
        require(stock.shape == shape and stock.dtype == args[0].dtype)
        require(
            stock.device == self.device and stock.stride() == result.stride() == dense
        )
        probe.same((stock,), (result,))
        probe.same(before, probe.rng(gpu))
        record["calls"].append([obs.layout(t) for t in (*args, result)])
        self.checks += 1
        return result

    def mode(self, record, swapped):
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode

        owner = context()
        trial = self

        class Shadow(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                # A pack and its reference can redispatch through a still
                # active outer mode while a checkpoint is being unpacked.
                thread = get_ident()
                if (
                    func is not torch.ops.aten.bmm.default
                    or thread in trial.dispatching
                    or owner != context()
                    or trial.failed
                ):
                    return func(*args, **(kwargs or {}))
                trial.dispatching.add(thread)
                try:
                    require(not kwargs)
                    return trial.product(func, args, record, swapped)
                except ValueError:
                    trial.failed = True
                    if record["phase"] != "backward":
                        raise
                    # Let the same engine thread pop its mode in the post-hook
                    # before surfacing a rejected comparison. No proof survives.
                    return func(*args, **(kwargs or {}))
                finally:
                    trial.dispatching.remove(thread)

        return Shadow()

    def hook_node(self, node, visits, swapped):
        key = object()

        def before(grads):
            require(not self.failed and key not in self.active and len(grads) == 1)
            require(grads[0] is not None and grads[0].device == self.device)
            v = obs.visit("backward")
            v["upstream"] = obs.layout(grads[0])
            require(
                v["upstream"]
                == dict(
                    shape=[128, self.crop, self.crop],
                    stride=[1, self.crop * 128, 128],
                    dtype="float32",
                )
            )
            visits.append(v)
            mode = self.mode(v, swapped)
            mode.__enter__()
            self.active[key] = (get_ident(), mode)

        def after(grad_inputs, grad_outputs):
            self._exit(key)
            require(not self.failed)

        self.hooks.callback(node.register_prehook(before).remove)
        self.hooks.callback(node.register_hook(after).remove)

    def watch(self, block, swapped, layer):
        import torch

        original = layer._combine_projections
        require(callable(original) and layer._outgoing is (not swapped))
        visits = []
        self.sites.append(dict(block=block, swapped=swapped, visits=visits))

        @wraps(original)
        def wrapped(*args, **kwargs):
            require(not self.failed and torch.is_grad_enabled())
            phase = "recompute" if torch._C._current_graph_task_id() >= 0 else "forward"
            require(all(v["phase"] != phase for v in visits))
            v = obs.visit(phase)
            visits.append(v)
            with self.mode(v, swapped):
                result = original(*args, **kwargs)
            require(len(v["calls"]) == 1)
            if phase == "forward":
                node = obs._node(result)
                require(node is not None)
                self.hook_node(node, visits, swapped)
                v["hooked"] = True
            return result

        self.hooks.enter_context(patch.object(layer, "_combine_projections", wrapped))

    def close(self):
        observation = super().close()
        summary = observation["summary"]
        require(not self.failed and not self.dispatching and summary["matches"])
        require(self.checks == 32)
        if self.device.type == "cuda":
            for site in observation["sites"]:
                site["visits"].sort(key=lambda v: obs.PHASES.index(v["phase"]))
            require(fingerprint(observation) == OBSERVATION)
        row = dict(
            version=1,
            crop=self.crop,
            **{k: summary[k] for k in ("sites", "forward", "recompute", "backward")},
            verified_operands=2 * self.checks,
            verified_products=self.checks,
            verified_strides=self.checks,
            rng_checks=self.checks,
        )
        if self.device.type == "cuda":
            validate(row)
        return row


def _install(model, crop, device):
    require((device.type, crop) in (("cpu", 8), ("cuda", 768)))
    tracker = _Trial(crop, device)
    blocks = model.get_submodule(obs.STACK).blocks
    require(len(blocks) == 4)
    seen = set()
    try:
        for i, block in enumerate(blocks):
            for orientation, name in enumerate(obs.SITES):
                layer = getattr(block.pair_stack, name)
                require(id(layer) not in seen)
                seen.add(id(layer))
                tracker.watch(i, bool(orientation), layer)
    except BaseException:
        tracker.remove()
        raise
    return tracker


def install(model, crop=768):
    import torch

    require(type(crop) is int and crop == 768 and torch.cuda.is_available())
    require(
        torch.__version__ == probe.TORCH
        and torch.get_float32_matmul_precision() == "high"
    )
    require(
        torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_name() == probe.GPU
    )
    return _install(model, crop, torch.device("cuda", torch.cuda.current_device()))
