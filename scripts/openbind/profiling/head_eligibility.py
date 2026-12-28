"""Identify the stock Q/K/V producers covered by the 9526 layout check.

Inspect sites before binding any instance-local _prep_qkv wrappers. This
module installs no hooks. The caller still owns mask/bias attestation and
the existing TurboPairFormer support and dispatch checks. In particular,
apply_scale=False alone does not distinguish TPF from the FP32 cuEq route.
"""

import hashlib
import inspect
from functools import cache
from pathlib import Path

CONFIG = "m64n128k128"
STACKS = (
    ("msa", "msa_module", 4),
    ("trunk", "pairformer_stack", 48),
    ("confidence", "aux_heads.pairformer_embedding.pairformer_stack", 4),
)
_KERNEL = "348fbdb4a58cfab7e2a779499c95350b5490f721ecfabb05f259f29eb71c10b1"
_ROUTER = "baae6dc307e1ccec1e6908bd2c4b345fe45084f4ef9b928bad9abe5e40e3ac91"
_ADAPTER = "203a8485e0ba928a8640673a00013de0be09d25b471cacfa572a520942561448"
_FORWARD = "f17ba655a956f94468e70ddfa0b1bb8fad514386f2e43681d9d8e3b338b5b712"
_ATTENTION = "30fe5433982ee73e3d7ce5341fa6b510b1ea332dbde072d56129632cc53f0746"
_LINEAR = "dc2da47e0ab77f9f4c73c8528e2d6d5069d267117f0327c2c0589411b97d3050"
_TRIANGLE = "7827662d7039453abc4085bf17d93107416edfd1d8a6a458664d7ae1fa052d19"
_PAIR = "80a9399f6eff521f209ecf4fb0acc85dc647dc38b51278c6b149407ac0e3e019"
_HYBRID = "3f686302843264e2e94c40a69512db04bcc3c2e31a8e08aa9ebb59c77e52b572"


def _require(ok, reason):
    if not ok:
        raise ValueError(f"Head projection guard failed ({reason})")


@cache
def _runtime():
    """Verify immutable sources once per process, outside the projection loop."""
    import torch
    import turbopairformer as api
    from turbopairformer import _triangle_attention as adapter

    from openfold3.core.model.heads import prediction_heads
    from openfold3.core.model.latent import base_blocks
    from openfold3.core.model.layers import triangular_attention
    from openfold3.core.model.primitives import attention, linear
    from scripts.openbind import turbo
    from scripts.openbind.profiling import head_projection

    _require(
        torch.__version__ == "2.10.0+cu128"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_name() == "NVIDIA H100 80GB HBM3"
        and torch.get_float32_matmul_precision() == "high"
        and api.__version__ == "0.1.3.post1"
        and head_projection.SIZE == 768
        and head_projection.CONFIGS[CONFIG] == (64, 128, 128, 4, 1),
        "runtime",
    )
    for module, digest in (
        (head_projection, _KERNEL),
        (turbo, _ROUTER),
        (attention, _ATTENTION),
        (linear, _LINEAR),
        (triangular_attention, _TRIANGLE),
        (base_blocks, _PAIR),
        (prediction_heads, _HYBRID),
        (adapter, _ADAPTER),
        (adapter._forward_extension(), _FORWARD),
    ):
        _require(
            hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == digest,
            "source",
        )
    return api, adapter


def sites(model, crop=768):
    """Enumerate both orientations per block, including FP32 bypasses."""
    from openfold3.core.model.latent.base_blocks import PairBlock
    from openfold3.core.model.layers.triangular_attention import TriangleAttention
    from openfold3.core.model.primitives.attention import Attention
    from scripts.openbind import turbo

    _require(
        type(crop) is int
        and crop == 768
        and model.training
        and getattr(model, "_turbo_backend", None) == "turbo",
        "stack",
    )
    api, _ = _runtime()
    result, seen = [], set()
    for family, path, size in STACKS:
        blocks = model.get_submodule(path).blocks
        _require(len(blocks) == size, "stack size")
        for block in blocks:
            pair = block.pair_stack
            _require(type(pair) is PairBlock and pair.training, "block")
            for layer in (pair.tri_att_start, pair.tri_att_end):
                # Marker mode wraps the outer layer from batch two onwards.
                original = inspect.unwrap(layer.forward)
                mha = layer.mha
                bound = mha.forward
                _require(
                    type(layer) is TriangleAttention
                    and layer.training
                    and getattr(original, "__self__", None) is layer
                    and original.__func__ is TriangleAttention.forward
                    and type(mha) is Attention
                    and mha.training
                    and "_prep_qkv" not in vars(mha)
                    and mha._prep_qkv.__func__ is Attention._prep_qkv
                    and inspect.isfunction(bound)
                    and bound.__code__ is turbo._attention(mha, api, None).__code__
                    and id(mha) not in seen,
                    "stock TPF site",
                )
                closure = inspect.getclosurevars(bound).nonlocals
                _require(
                    closure["api"] is api
                    and closure["mha"] is mha
                    and closure["stock"].__self__ is mha
                    and closure["stock"].__func__ is Attention.forward,
                    "TPF binding",
                )
                seen.add(id(mha))
                result.append((family, mha))
    return result


def eligible(mha, q_x, kv_x, apply_scale):
    """Check one prepared site without reading device values or changing RNG."""
    import torch

    from openfold3.core.model.primitives import linear
    from openfold3.core.model.primitives.attention import Attention
    from scripts.openbind.profiling import head_projection

    if (
        apply_scale is not False
        or q_x is not kv_x
        or not isinstance(q_x, torch.Tensor)
        or q_x.dtype != torch.bfloat16
        or type(mha) is not Attention
        or not mha.training
        or (mha.c_q, mha.c_k, mha.c_v, mha.no_heads, mha.c_hidden)
        != (128, 128, 128, 4, 32)
        or (
            linear.deepspeed_is_installed
            and linear.deepspeed.comm.comm.is_initialized()
        )
        or (
            torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") != torch.bfloat16
        )
    ):
        return False
    # Only the three linear module calls would be bypassed. Hooks on the
    # outer attention still run, as do hooks on the actual weight leaves.
    module = torch.nn.modules.module
    layers = (mha.linear_q, mha.linear_k, mha.linear_v)
    if (
        module._global_forward_hooks
        or module._global_forward_pre_hooks
        or module._global_backward_hooks
        or module._global_backward_pre_hooks
        or not all(
            type(layer) is linear.Linear
            and layer.training
            and "forward" not in vars(layer)
            and layer._compiled_call_impl is None
            and not layer._forward_hooks
            and not layer._forward_pre_hooks
            and not layer._backward_hooks
            and not layer._backward_pre_hooks
            and layer.bias is None
            and layer.precision is None
            and type(layer.weight) is torch.nn.Parameter
            and layer.weight.is_leaf
            and layer.weight.requires_grad
            for layer in layers
        )
    ):
        return False
    try:
        head_projection._layout(
            q_x, tuple(layer.weight for layer in layers), torch.float32
        )
    except ValueError:
        return False
    return True


def _direct(mha, q_x):
    from scripts.openbind.profiling import head_projection

    _runtime()
    return head_projection.project(
        q_x, mha.linear_q.weight, mha.linear_k.weight, mha.linear_v.weight, CONFIG
    )


def project(mha, q_x, kv_x, apply_scale):
    """Strict diagnostic entry. No fallback after a candidate is selected."""
    _require(eligible(mha, q_x, kv_x, apply_scale), "ineligible projection")
    return _direct(mha, q_x)


def route(family, mha, stock, counts, q_x, kv_x, apply_scale=True):
    """Count actual direct and stock calls for a wrapper on a verified site."""
    _require(family in ("msa", "trunk", "confidence"), "family")
    if family == "confidence" or not eligible(mha, q_x, kv_x, apply_scale):
        counts["stock"] += 1
        return stock(q_x, kv_x, apply_scale=apply_scale)
    counts["direct"] += 1
    return _direct(mha, q_x)


def pack(q, k, v):
    """Gather stock producer views with the same unpadded TPF branch as 9526."""
    import torch

    _, adapter = _runtime()
    shape = (1, 768, 4, 768, 32)
    _require(
        all(
            t.shape == shape
            and t.stride() == (75497472, 98304, 32, 128, 1)
            and t.device == q.device
            and t.dtype == torch.bfloat16
            and t.storage_offset() == 0
            and not t.is_neg()
            for t in (q, k, v)
        )
        and len({t.data_ptr() for t in (q, k, v)}) == 3,
        "producer layout",
    )
    outputs = adapter._PackQKV.apply(q, k, v, 768, 4, 768, 32)
    _require(
        len(outputs) == 3
        and all(
            t.shape == shape[1:]
            and t.is_contiguous()
            and t.device == q.device
            and t.dtype == torch.bfloat16
            for t in outputs
        )
        and len({t.data_ptr() for t in (q, k, v, *outputs)}) == 6,
        "TPF gather",
    )
    return tuple(t.view(shape) for t in outputs)
