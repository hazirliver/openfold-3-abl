"""Compare a checkpoint-local restore to fresh attention with the live gradient.

A diagnostic only. The actual recomputation buffers receive the saved bytes.
The original kernel also runs into separate buffers, used to check delta and
the four local gradients before returning to autograd. No timings from this
probe qualify as savings.
"""

from contextlib import contextmanager
from unittest.mock import patch

from scripts.openbind.profiling import tpf_joint_route as route
from scripts.openbind.profiling import tpf_slot_inputs as inputs

slots = inputs.slots
require = slots.require
LIMIT = slots.LIMIT
DELTA = "turbopairformer_triangle_delta_shadow_out"
SR = "turbopairformer_triangle_sr_backward"
EXTRA = {
    "restored": LIMIT,
    "restore_tensors": 3 * LIMIT,
    "delta_pairs": LIMIT,
    "vjp_pairs": LIMIT,
    "vjp_tensors": 4 * LIMIT,
    "vjp_memory_samples": 2 * LIMIT,
    "vjp_rng_checks": 2 * LIMIT,
}


def _validate(row, crop):
    require(type(row) is dict and all(type(v) is int for v in row.values()), "types")
    require(all(row.get(k) == v for k, v in EXTRA.items()), "gradient coverage")
    base = {k: v for k, v in row.items() if k not in EXTRA}
    minimum = base.pop("min_vjp_free_bytes", -1)
    inputs._validate(base, crop)
    require(slots.HEADROOM <= minimum <= row["total_bytes"], "gradient headroom")
    return row


def validate(row, crop=768):
    require(type(crop) is int and crop == 768, "crop")
    return _validate(row, crop)


def signature(*args):
    return tuple(
        (t.device, t.dtype, tuple(t.shape), t.stride(), t.data_ptr(), t._version)
        for t in args
    )


def compare(a, b, label):
    import torch

    require(
        a.device == b.device
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.is_contiguous()
        and a.data_ptr() != b.data_ptr(),
        label,
    )
    route._compare(torch, a, b, label)


class _Tracker(inputs._Tracker):
    def __init__(self, crop, device, extension, memory):
        super().__init__(crop, device, extension, memory)
        self.fresh = {}
        self.reductions = {}
        self.watched = False
        self.minimum = self.samples[0][1]

    def _restore(self, launch, *args):
        import torch

        if self.pending is None or self.pending[1] != "recompute":
            return launch(*args)
        key, _, same = self.pending
        require(same and key in self.saved, "packed input replay")
        stored, versions, layout, _ = self.saved[key]
        dest = args[5:]
        require(
            tuple(t._version for t in stored) == versions
            and tuple(t.stride() for t in args) == layout
            and not torch.is_grad_enabled()
            and not self.closed,
            "slot version",
        )
        # A new set for the reference, including both backward statistics.
        fresh = tuple(torch.full_like(t, float("nan")) for t in dest)
        require(launch(*args[:5], *fresh) is None, "forward result")
        for a, b, c in zip(dest, stored, fresh, strict=True):
            require(a.data_ptr() != b.data_ptr(), "restore alias")
            a.copy_(b)
            compare(a, c, "restore bytes")
            self.counts["restore_tensors"] += 1
        ptr = dest[0].data_ptr()
        require(ptr not in self.fresh, "pending output")
        self.fresh[ptr] = (signature(*args[:5]), signature(*dest), fresh)
        self.counts["restored"] += 1

    @contextmanager
    def _check(self, *args):
        import torch

        require(not self.closed and not torch.is_grad_enabled(), "backward context")
        stream = route._stream(torch, self.device)
        initial = signature(*args)
        with route._unchanged_rng(torch, self.device):
            yield
        require(
            stream == route._stream(torch, self.device) and signature(*args) == initial,
            "backward mutation",
        )
        free, total, *_, retries, ooms = self.measure(self.device)
        first = self.samples[0]
        require(
            slots.HEADROOM <= free <= total
            and (total, retries, ooms) == (first[1], *first[-2:]),
            "backward memory",
        )
        self.minimum = min(free, self.minimum)
        self.counts["vjp_memory_samples"] += 1
        self.counts["vjp_rng_checks"] += 1

    def _delta(self, original, dy, out, shadow, delta):
        import torch

        item = self.fresh.pop(out.data_ptr(), None)
        if item is None:
            return original(dy, out, shadow, delta)
        operands, saved, (y, lse, residual) = item
        require(signature(out, shadow) == (saved[0], saved[2]), "delta binding")
        with self._check(dy, out, shadow, y, residual):
            ref = torch.full_like(delta, float("nan"))
            require(original(dy, out, shadow, delta) is None, "live delta")
            require(original(dy, y, residual, ref) is None, "reference delta")
            compare(delta, ref, "delta bytes")
            ptr = delta.data_ptr()
            require(ptr not in self.reductions, "pending delta")
            self.reductions[ptr] = (operands, saved[1], signature(dy, delta), lse, ref)
        self.counts["delta_pairs"] += 1

    def _sr(self, original, q, k, v, dy, lse, delta, mask, bias, **kw):
        import torch

        args = (q, k, v, dy, lse, delta, mask, bias)
        item = self.reductions.pop(delta.data_ptr(), None)
        if item is None:
            return original(*args, **kw)
        operands, saved, upstream, ref_lse, ref_delta = item
        require(
            not kw
            and signature(q, k, v, mask, bias) == operands
            and signature(lse) == (saved,)
            and signature(dy, delta) == upstream,
            "gradient binding",
        )
        with self._check(*args, ref_lse, ref_delta):
            current = original(*args)
            reference = original(q, k, v, dy, ref_lse, ref_delta, mask, bias)
            for a, b, shape, dtype in zip(
                current,
                reference,
                (q.shape, k.shape, v.shape, bias.shape),
                (q.dtype, k.dtype, v.dtype, torch.float32),
                strict=True,
            ):
                require(a.shape == shape and a.dtype == dtype, "gradient layout")
                compare(a, b, "gradient bytes")
                self.counts["vjp_tensors"] += 1
        self.counts["vjp_pairs"] += 1
        return current

    def watch(self, delta_module, sr_module):
        from functools import partial

        require(not self.watched and not self.closed, "duplicate observer")
        self.watched = True
        try:
            restore = partial(self._restore, self.launch)
            for module, attr, handler in (
                (self.ext, slots.ENTRY, restore),
                (self, "launch", restore),
                (
                    delta_module,
                    DELTA,
                    partial(self._delta, getattr(delta_module, DELTA)),
                ),
                (sr_module, SR, partial(self._sr, getattr(sr_module, SR))),
            ):
                self.hooks.enter_context(patch.object(module, attr, handler))
        except BaseException:
            self.remove()
            raise
        return self

    def remove(self):
        self.fresh.clear()
        self.reductions.clear()
        super().remove()

    def close(self):
        consumed = self.watched and not self.fresh and not self.reductions
        row = super().close()
        require(consumed, "unmatched gradients")
        row.update(
            min_vjp_free_bytes=self.minimum, **{k: self.counts[k] for k in EXTRA}
        )
        return _validate(row, self.n)


def install(model, crop=768):
    from turbopairformer import _triangle_attention as adapter
    from turbopairformer import triangle_dq_dbias as sr

    delta = adapter._delta_extension()
    route._verify_wheel(
        adapter, sr, adapter._forward_extension(), delta, sr.load_extension()
    )
    slots._pin(slots, inputs.OBSERVER)
    require(slots._Tracker is inputs._Tracker.__base__, "observer class")
    with patch.object(slots, "_Tracker", _Tracker):
        tracker = slots.install(model, crop)
    return tracker.watch(delta, sr)
