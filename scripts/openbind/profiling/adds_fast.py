"""Time one ordered FP32 additions variant over a complete 768 run.

Install before the first-batch dispatch counter. Collect one receipt after
each backward. Only the additions change, with no gradient hooks, tensor
comparisons or stream synchronization on this path.
"""

import hashlib
from functools import wraps
from importlib import import_module
from pathlib import Path

MODES = ("original", "strided", "contiguous", "fused")
_VERIFIER = "66b8f9bb687bfb4a79798ee3ed221c3aa1cd48bf35751d270b23ed3c14b719ac"


def _require(ok, field):
    if not ok:
        raise ValueError(f"Invalid additions timing {field}")


def validate(row, mode):
    """Verify one update, including actual branch counts, without torch."""
    _require(type(mode) is str and mode in MODES, "mode")
    expected = dict(version=1, crop=768, mode=mode, forward=24, recompute=24)
    expected.update(dict.fromkeys(MODES, 0))
    expected[mode] = 48
    _require(
        type(row) is dict
        and row == expected
        and all(type(row[k]) is type(v) for k, v in expected.items()),
        "coverage",
    )
    return row


class _Timing:
    def __init__(self, module, device, mode):
        import torch

        from scripts.openbind.profiling import verify_bias_adds as trial

        _require(type(mode) is str and mode in MODES, "mode")
        self.module, self.mode = module, mode
        self.original = original = module._attention
        _require(
            not hasattr(original, "__wrapped__")
            and not getattr(original, "_adds_observed", False),
            "installation order",
        )
        self.forward = self.recompute = self.updates = 0
        self.counts = dict.fromkeys(MODES, 0)
        gpu = device.type == "cuda"
        n = 768 if gpu else 13
        meta = trial.adds.layout.metadata(n, gpu)["layout"]
        target = tuple(meta["qkv_shape"])
        qkv_stride = tuple(meta["qkv_stride"][-4:])
        bias_stride = tuple(meta["bias_stride"]["strided"])
        fused = trial.adds.fused() if mode == "fused" else None
        self.active = True

        @wraps(original)
        def timed(query, key, value, biases, use_high_precision=False):
            if not self.active or not torch.is_grad_enabled() or query.shape != target:
                return original(query, key, value, biases, use_high_precision)

            # Same fail-closed input contract as the stock upstream VJP probe.
            _require(len(biases) == 2, "bias order")
            for t in (query, key, value):
                trial._check(t, device, target, True, "qkv")
                _require(t.stride()[-4:] == qkv_stride, "qkv strides")
            mask, bias = biases
            trial._check(mask, device, meta["mask_shape"], False, "mask")
            trial._check(bias, device, meta["bias_shape"], True, "bias")
            _require(
                mask.is_contiguous() and bias.stride()[-3:] == bias_stride[-3:],
                "bias strides",
            )
            if torch._C._current_graph_task_id() >= 0:
                self.recompute += 1
            else:
                self.forward += 1

            # Non-reentrant checkpoint replay can stop at the final einsum.
            if mode == "original":
                self.counts["original"] += 1
                return original(query, key, value, biases, use_high_precision)

            in_dtype = query.dtype
            attn_dtype = torch.float32 if use_high_precision else in_dtype
            with torch.amp.autocast("cuda", dtype=attn_dtype):
                scores = torch.einsum("...qc, ...kc->...qk", query, key)
                if mode == "strided":
                    scores = scores + mask
                    scores = scores + bias
                    self.counts["strided"] += 1
                elif mode == "contiguous":
                    scores = scores + mask
                    scores = scores + bias.contiguous()
                    self.counts["contiguous"] += 1
                else:
                    if bias.stride() != bias_stride:
                        # Only the two singleton strides may differ. Canonicalize
                        # with views to keep both input and gradient copy-free.
                        bias = (
                            bias.movedim(2, -1)
                            .view(1, 1, n, n, target[2])
                            .movedim(-1, 2)
                        )
                    scores = fused(scores, mask, bias)
                    self.counts["fused"] += 1
                scores = module.softmax_no_cast(scores, dim=-1)
                attention = torch.einsum("...qk, ...kc->...qc", scores, value)
            return attention.to(dtype=in_dtype)

        self.timed = module._attention = timed

    def receipt(self):
        """Verify and reset exactly one update, including checkpoint replays."""
        owner = self.module._attention
        _require(
            self.active
            and (
                owner is self.timed or getattr(owner, "__wrapped__", None) is self.timed
            ),
            "binding",
        )
        row = validate(
            dict(
                version=1,
                crop=768,
                mode=self.mode,
                forward=self.forward,
                recompute=self.recompute,
                **self.counts,
            ),
            self.mode,
        )
        self.updates += 1
        self.forward = self.recompute = 0
        self.counts = dict.fromkeys(MODES, 0)
        return row

    def remove(self):
        """Restore the original function without clobbering a later wrapper."""
        self.active = False
        if self.module._attention is self.timed:
            self.module._attention = self.original

    def close(self):
        try:
            _require(
                self.active
                and self.module._attention is self.timed
                and self.updates > 0
                and self.forward == self.recompute == 0
                and not any(self.counts.values()),
                "unfinished run",
            )
        finally:
            self.remove()


def install(model, mode, crop=768):
    """Install once at train start, before DispatchCounts wraps _attention."""
    import torch

    from scripts.openbind.profiling import verify_bias_adds as trial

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
    for src, sha in (
        (trial, _VERIFIER),
        (module, trial._ATTENTION),
        (trial.adds, trial._ADDS),
        (trial.adds.layout, trial._LAYOUT),
    ):
        _require(
            hashlib.sha256(Path(src.__file__).read_bytes()).hexdigest() == sha, "source"
        )
    return _Timing(module, torch.device("cuda", torch.cuda.current_device()), mode)
