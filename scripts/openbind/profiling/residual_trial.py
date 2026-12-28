"""One-update, all-rank BF16 residual shadow for the pinned 768 stack.

The real row dropout supplies both the native product and the single mask
used by the candidate. Only the candidate participates in autograd. Compare
the VJP at its node, before branch accumulation. No replay is forced. The
observed nonreentrant early stop is downstream of these four additions.
Comparisons synchronize the device. This diagnostic cannot measure speed.
"""

import hashlib
import inspect
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from unittest.mock import patch

_BASE = "80a9399f6eff521f209ecf4fb0acc85dc647dc38b51278c6b149407ac0e3e019"
_KERNEL = "ca95484ff25b91b2d3f1e557dbc69002fd0db4c79e2c76afc39d754bf32253c3"
_TM = "e303d7de650fd731fcd98da8b9ce5e55cac6022059692da02e1d0d8205da5267"
_TA = "df54933eef53f7277a1eae9ab8ea20d6f20994e1f90beba0f4799681dd916ed6"
_METHODS = {"tri_mul_out_in": _TM, "tri_att_start_end": _TA}
_DROPOUT = "27d9864901ccd0a1654d8eb5fb2d6ba7f372af4bd3ea756fec26b0525258d6be"
_ADD = "375888cc87d53276b3328467c1f56e79a2a0f812f8e185e43f013cf1b9adc787"
_STACKS = (("msa_module", 4), ("pairformer_stack", 48))
_SITES = ("tri_mul_out", "tri_mul_in", "tri_att_start", "tri_att_end")
_BLOCKS = sum(n for _, n in _STACKS)
_COUNT = len(_SITES) * _BLOCKS


def _require(ok, reason):
    if not ok:
        raise ValueError(f"Residual trial failed: {reason}")


def _validate(row, crop):
    _require(type(row) is dict and all(type(v) is int for v in row.values()), "fields")
    r = row.get("recycles", -1)
    d = row.get("grad_dense", -1)
    _require(0 <= r <= 3 and 0 <= d <= _COUNT, "counts")
    _require(
        row
        == dict(
            version=1,
            crop=crop,
            blocks=_BLOCKS,
            recycles=r,
            no_grad=r * _COUNT,
            forward=_COUNT,
            recompute=_COUNT,
            backward=_COUNT,
            dense=3 * _BLOCKS * (r + 2),
            transposed=_BLOCKS * (r + 2),
            verified_outputs=_COUNT * (r + 2),
            verified_masks=_COUNT,
            verified_grads=2 * _COUNT,
            rng_checks=_COUNT * (r + 2),
            grad_dense=d,
            grad_transposed=_COUNT - d,
        ),
        "coverage",
    )
    return row


def validate(row, crop=768):
    """Verify one complete rank/update with the standard library alone."""
    _require(type(crop) is int and crop == 768, "crop")
    return _validate(row, crop)


def _source(fn, digest):
    _require(
        inspect.isfunction(fn) and not hasattr(fn, "__wrapped__"), "wrapped method"
    )
    _require(
        hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() == digest, "source"
    )


def _file(obj, digest):
    _require(
        hashlib.sha256(Path(inspect.getfile(obj)).read_bytes()).hexdigest() == digest,
        "file",
    )


def _dropout(pair):
    import torch

    from openfold3.core.model.primitives.dropout import DropoutRowwise

    row = pair.ps_dropout_row_layer
    _require(
        pair.training
        and type(row) is DropoutRowwise
        and row.training
        and row.batch_dim == [-3]
        and row.r == 0.25
        and type(row.dropout) is torch.nn.Dropout
        and row.dropout.training
        and row.dropout.p == 0.25
        and row.dropout.inplace is False,
        "training dropout",
    )
    # The stock branch runs without grad. Refuse instrumented dropout modules
    # whose existing hooks could observe or modify a different autograd path.
    for module in (row, row.dropout):
        _require(
            "forward" not in vars(module)
            and not module._forward_hooks
            and not module._forward_pre_hooks
            and not module._backward_hooks
            and not module._backward_pre_hooks,
            "dropout override or hooks",
        )
    return row


def _same(x, y, label):
    import torch

    _require(
        x is not None
        and x.device == y.device
        and x.shape == y.shape
        and x.stride() == y.stride()
        and x.dtype == y.dtype == torch.bfloat16
        and torch.equal(x.detach().view(torch.int16), y.detach().view(torch.int16)),
        label,
    )


def _finite(x):
    import torch

    # Only two scalars need a finite check, even for a 144 MiB activation.
    _require(
        bool(torch.isfinite(torch.stack(torch.aminmax(x.detach()))).all()), "nonfinite"
    )


def _rng(device):
    import torch

    cpu = torch.get_rng_state()
    if device.type == "cpu":
        return (cpu,)
    return cpu, torch.cuda.get_rng_state(device)


def _same_rng(x, y):
    import torch

    _require(all(torch.equal(a, b) for a, b in zip(x, y, strict=True)), "RNG")


class _Tracker:
    def __init__(self, crop, device, kernel):
        self.crop = crop
        self.device = device
        self.kernel = kernel
        self.shape = (1, crop, crop, 128)
        self.dense = (crop * crop * 128, crop * 128, 128, 1)
        self.transposed = (crop * crop * 128, 128, crop * 128, 1)
        self.visits = [Counter() for _ in range(_COUNT)]
        self.counts = Counter()
        self.saved = {}
        self.pending = {}
        self.hooks = ExitStack()
        self.closed = False

    def _layout(self, x):
        import torch

        _require(
            x is not None
            and x.device == self.device
            and x.dtype == torch.bfloat16
            and x.layout == torch.strided
            and x.shape == self.shape
            and x.stride() in (self.dense, self.transposed)
            and not x.is_conj()
            and not x.is_neg(),
            "BF16 activation",
        )
        return "dense" if x.stride() == self.dense else "transposed"

    def _draw(self, pair, update):
        import torch

        row = _dropout(pair)
        masks = []
        before = _rng(self.device)
        # Invoke the original parent and child exactly once. No second
        # MulBackward or checkpoint save is created for this native product.
        with (
            torch.no_grad(),
            row.dropout.register_forward_hook(
                lambda module, args, output: masks.append(output)
            ),
        ):
            product = row(update)
        after = _rng(self.device)
        _same_rng(before[:-1], after[:-1])
        _require(not torch.equal(before[-1], after[-1]), "missing dropout draw")
        _require(len(masks) == 1, "mask count")
        mask = masks[0]
        # The nonzero value is 1/(1-p) rounded once to BF16.
        _require(
            mask.shape == (1, 1, self.crop, 128)
            and mask.stride() == (self.crop * 128, self.crop * 128, 128, 1)
            and mask.device == self.device
            and mask.dtype == torch.bfloat16
            and not mask.requires_grad
            and not product.requires_grad
            and self._layout(product) == "dense"
            and bool(((mask == 0) | (mask == 1.3359375)).all()),
            "row mask or product",
        )
        return product, mask, before, after

    def _watch_grad(self, site, node):
        import torch

        def before(outputs):
            _require(site not in self.pending and len(outputs) == 1, "backward entry")
            self.pending[site] = _rng(self.device)

        def after(inputs, outputs):
            _require(
                site in self.pending
                and self.visits[site]["backward"] == 0
                and len(inputs) == 3
                and inputs[2] is None
                and not torch.is_grad_enabled(),
                "backward coverage",
            )
            (grad,) = outputs
            layout = self._layout(grad)
            mask = self.saved[site][0]
            _same(inputs[0], grad, "residual gradient")
            _same(inputs[1], grad * mask, "update gradient")
            _finite(grad)
            _finite(inputs[1])
            _same_rng(self.pending.pop(site), _rng(self.device))
            self.visits[site]["backward"] += 1
            self.counts["grad_" + layout] += 1
            self.counts["verified_grads"] += 2

        self.hooks.callback(node.register_prehook(before).remove)
        self.hooks.callback(node.register_hook(after).remove)

    def _add(self, site, pair, z, update):
        import torch

        layout = self._layout(z)
        expected = "transposed" if site % 4 == 3 else "dense"
        _require(layout == expected and self._layout(update) == "dense", "site layout")
        visits = self.visits[site]
        if not torch.is_grad_enabled():
            phase = "no_grad"
            _require(not visits["forward"] and visits["no_grad"] < 3, "recycle order")
        else:
            phase = "recompute" if torch._C._current_graph_task_id() >= 0 else "forward"
            _require(
                z.requires_grad and update.requires_grad and not visits[phase],
                "gradient path",
            )
            _require((site in self.saved) == (phase == "recompute"), "replay order")

        product, mask, before, after = self._draw(pair, update)
        if phase == "forward":
            # Only the compact mask and RNG states survive this call. No
            # reference to either activation is held by the gradient hooks.
            self.saved[site] = (mask.clone(), before, after)
        elif phase == "recompute":
            original, start, end = self.saved[site]
            _same(mask, original, "replayed mask")
            _same_rng(before, start)
            _same_rng(after, end)
            self.counts["verified_masks"] += 1
        reference = z.detach() + product
        del product
        versions = (z._version, update._version, mask._version)
        result = self.kernel(z, update, mask)
        _require(
            self._layout(result) == layout
            and result.data_ptr() not in (z.data_ptr(), update.data_ptr())
            and versions == (z._version, update._version, mask._version),
            "output layout or mutation",
        )
        _same(result, reference, "residual output")
        _finite(result)
        _same_rng(after, _rng(self.device))
        _require(result.requires_grad == (phase != "no_grad"), "output history")
        if phase == "forward":
            self._watch_grad(site, result.grad_fn)
        visits[phase] += 1
        self.counts[layout] += 1
        self.counts["verified_outputs"] += 1
        self.counts["rng_checks"] += 1
        return result

    def bind(self, pair, start):
        # Narrow copies of only the non-inplace branch. Preserve the provider
        # modules' __call__ paths, including all their existing hooks.
        @wraps(pair.tri_mul_out_in)
        def multiply(
            z,
            pair_mask,
            inplace_safe,
            use_cueq_triangle_kernels=False,
            use_triton_triangle_kernels=False,
        ):
            _require(
                pair.training
                and inplace_safe is False
                and use_cueq_triangle_kernels is False
                and use_triton_triangle_kernels is False,
                "multiply mode",
            )
            for offset, layer in enumerate((pair.tri_mul_out, pair.tri_mul_in)):
                update = layer(
                    z,
                    mask=pair_mask,
                    inplace_safe=inplace_safe,
                    _add_with_inplace=True,
                    use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                    use_triton_triangle_kernels=use_triton_triangle_kernels,
                )
                z = self._add(start + offset, pair, z, update)
                del update
            return z

        @wraps(pair.tri_att_start_end)
        def attention(
            z,
            _attn_chunk_size,
            pair_mask,
            use_deepspeed_evo_attention,
            use_cueq_triangle_kernels,
            use_triton_triangle_kernels=False,
            use_lma=False,
            inplace_safe=False,
        ):
            _require(
                pair.training
                and inplace_safe is False
                and _attn_chunk_size is None
                and use_deepspeed_evo_attention is False
                and use_cueq_triangle_kernels is False
                and use_triton_triangle_kernels is False
                and use_lma is False,
                "attention mode",
            )
            options = dict(
                chunk_size=_attn_chunk_size,
                use_deepspeed_evo_attention=use_deepspeed_evo_attention,
                use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                use_triton_triangle_kernels=use_triton_triangle_kernels,
                use_lma=use_lma,
                inplace_safe=inplace_safe,
            )
            update = pair.tri_att_start(z, mask=pair_mask, **options)
            z = self._add(start + 2, pair, z, update).transpose(-2, -3)
            del update
            update = pair.tri_att_end(
                z, mask=pair_mask.transpose(-1, -2), transpose_bias=True, **options
            )
            return self._add(start + 3, pair, z, update).transpose(-2, -3)

        self.hooks.enter_context(patch.object(pair, "tri_mul_out_in", multiply))
        self.hooks.enter_context(patch.object(pair, "tri_att_start_end", attention))

    def remove(self):
        """Restore only this tracker's methods and hooks, including on abort."""
        self.closed = True
        self.hooks.close()
        self.saved.clear()
        self.pending.clear()

    def close(self):
        try:
            _require(
                not self.closed and not self.pending and len(self.saved) == _COUNT,
                "incomplete step",
            )
            r = self.visits[0]["no_grad"]
            expected = Counter(no_grad=r, forward=1, recompute=1, backward=1)
            _require(all(v == expected for v in self.visits), "missing site")
            phases = sum(self.visits, Counter())
            row = dict(version=1, crop=self.crop, blocks=_BLOCKS, recycles=r)
            for key in ("no_grad", "forward", "recompute", "backward"):
                row[key] = phases[key]
            for key in (
                "dense",
                "transposed",
                "verified_outputs",
                "verified_masks",
                "verified_grads",
                "rng_checks",
                "grad_dense",
                "grad_transposed",
            ):
                row[key] = self.counts[key]
            return _validate(row, self.crop)
        finally:
            self.remove()


def _install(model, crop, device):
    import torch

    from openfold3.core.model.latent import base_blocks
    from openfold3.core.model.primitives.dropout import DropoutRowwise
    from scripts.openbind.profiling.residual_bf16 import residual_bf16

    _require((device.type, crop) in (("cpu", 8), ("cuda", 768)), "device/crop")
    _require(
        model.training and getattr(model, "_turbo_backend", None) == "turbo", "backend"
    )
    if device.type == "cuda":
        _file(base_blocks.PairBlock, _BASE)
    _file(residual_bf16, _KERNEL)
    for name, digest in _METHODS.items():
        _source(getattr(base_blocks.PairBlock, name), digest)
    _source(DropoutRowwise.forward, _DROPOUT)
    _source(base_blocks.add, _ADD)
    # A global module hook would see the reference branch under no_grad.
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
    tracker = _Tracker(crop, device, residual_bf16)
    seen = set()
    try:
        for path, count in _STACKS:
            blocks = model.get_submodule(path).blocks
            _require(len(blocks) == count, "block count")
            for block in blocks:
                pair = block.pair_stack
                _require(
                    type(pair) is base_blocks.PairBlock and id(pair) not in seen,
                    "block identity",
                )
                _require(
                    all(name not in vars(pair) for name in _METHODS), "method override"
                )
                _dropout(pair)
                _require(
                    all(getattr(pair, name).training for name in _SITES), "update mode"
                )
                if device.type == "cuda":
                    for layer in (
                        pair.tri_att_start,
                        pair.tri_att_end,
                        pair.pair_transition,
                    ):
                        norm = layer.layer_norm
                        _require(
                            type(norm) is base_blocks._PairLayerNorm
                            and norm.c_in == (128,),
                            "stack norm",
                        )
                tracker.bind(pair, len(seen) * len(_SITES))
                seen.add(id(pair))
    except BaseException:
        tracker.remove()
        raise
    return tracker


def install(model, crop=768):
    """Attach for exactly one training update on the current H100."""
    import torch

    _require(
        type(crop) is int and crop == 768 and torch.cuda.is_available(), "768 CUDA"
    )
    _require(
        torch.__version__ == "2.10.0+cu128"
        and torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_name() == "NVIDIA H100 80GB HBM3"
        and torch.get_float32_matmul_precision() == "high",
        "runtime",
    )
    return _install(model, crop, torch.device("cuda", torch.cuda.current_device()))
