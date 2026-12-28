"""Opt-in, instance-local TurboPairFormer routing for the OpenBind runner.

Install after constructing the model. Retain the original modules and parameters,
so optimizers, EMA and native checkpoint keys are unchanged.
"""

from functools import wraps

import torch

BACKENDS = ("turboatt", "turbomul", "turbo")


def _attention(mha, api, record):
    stock = mha.forward

    @wraps(stock)
    def forward(q_x, kv_x, biases=None, *args, **kw):
        if (
            not mha.training
            or args
            or biases is None
            or len(biases) != 2
            or any(
                kw.get(k)
                for k in (
                    "use_lma",
                    "use_high_precision",
                    "use_cueq_triangle_kernels",
                    "use_triton_triangle_kernels",
                    "use_deepspeed_evo_attention",
                )
            )
        ):
            return stock(q_x, kv_x, biases, *args, **kw)
        # The provider scales Q internally and returns [..., O, N, H, D].
        q, k, v = mha._prep_qkv(q_x, kv_x, apply_scale=False)
        mask, bias = biases
        supported, _ = api.is_triangle_attention_supported(q, k, v, mask, bias)
        if not supported:
            record("turbo_attention_fallback")
            return stock(q_x, kv_x, biases, **kw)
        out = api.turbo_attention(q, k, v, res_mask=mask, pair_bias=bias)
        record("turbo_attention")
        return mha._wrap_up(out, q_x)

    return forward


def _multiply(module, api, record):
    stock = module.forward

    @wraps(stock)
    def forward(z, mask=None, *args, **kw):
        if (
            not module.training
            or args
            or kw.get("inplace_safe")
            or kw.get("use_cueq_triangle_kernels")
            or kw.get("use_triton_triangle_kernels")
        ):
            return stock(z, mask, *args, **kw)
        # A residual can be stored in FP32 inside the BF16 autocast region.
        x = z
        if (
            z.dtype == torch.float32
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        ):
            x = z.bfloat16()
        if not api.check_trimul_support(module, x, mask):
            record("turbo_trimul_fallback")
            return stock(z, mask, **kw)
        out = api.turbo_trimul(module, x, mask)
        record("turbo_trimul")
        return out

    return forward


def install(model, backend, record):
    import turbopairformer as api

    from openfold3.core.model.layers.triangular_attention import TriangleAttention
    from openfold3.core.model.layers.triangular_multiplicative_update import (
        TriangleMultiplicativeUpdate,
    )

    if backend not in BACKENDS or api.__version__ != "0.1.3.post1":
        raise ValueError("Expected a Turbo backend and turbopairformer==0.1.3.post1")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("The TurboPairFormer suite requires Hopper SM90")
    if getattr(model, "_turbo_backend", None):
        raise RuntimeError("TurboPairFormer already installed")
    model._turbo_backend = backend
    for layer in model.modules():
        if isinstance(layer, TriangleAttention) and backend in ("turboatt", "turbo"):
            layer.mha.forward = _attention(layer.mha, api, record)
        if isinstance(layer, TriangleMultiplicativeUpdate) and backend in (
            "turbomul",
            "turbo",
        ):
            layer.forward = _multiply(layer, api, record)
