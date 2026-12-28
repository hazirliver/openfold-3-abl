"""Detached replay from normalized BF16 input through gated attention output.

The caller supplies pre-update copies and the actual output gradient. Run
both variants after the live backward, then compare the returned bytes with
one another and with the live captures. No live module is called or patched.
The input receives all five contributions from bias, Q, K, V and gate.
"""

import math

KEYS = tuple(f"linear_{name}.weight" for name in "zqkvgo")


def _require(ok, reason):
    if not ok:
        raise ValueError(f"Invalid joint attention replay ({reason})")


def _dense(t):
    """Permit an outer transpose on the mask and incoming gradient."""
    stride = 1
    for step, size in sorted(zip(t.stride(), t.shape, strict=True)):
        if size > 1:
            if step != stride:
                return False
            stride *= size
    return True


def _finite(t):
    import torch

    lo, hi = torch.aminmax(t.detach())
    _require(math.isfinite(lo.item()) and math.isfinite(hi.item()), "nonfinite")
    return lo.item(), hi.item()


def _inputs(x, mask, params, dy, n):
    import torch

    _require(isinstance(params, dict) and params.keys() == set(KEYS), "weight names")
    weights = tuple(params[k] for k in KEYS)
    tensors = (x, mask, *weights, dy)
    _require(
        all(
            isinstance(t, torch.Tensor)
            and t.layout == torch.strided
            and t.device == x.device
            and not t.requires_grad
            and not t.is_neg()
            and t.storage_offset() == 0
            and _dense(t)
            for t in tensors
        )
        and x.shape == dy.shape == (1, n, n, 128)
        and x.dtype == dy.dtype == torch.bfloat16
        and x.is_contiguous()
        and mask.dtype in (torch.bfloat16, torch.float32)
        and mask.shape == (1, n, 1, 1, n)
        and all(
            w.shape == (4 if i == 0 else 128, 128)
            and w.dtype == torch.float32
            and w.is_contiguous()
            for i, w in enumerate(weights)
        ),
        "capture layout",
    )
    spans = sorted((t.data_ptr(), t.data_ptr() + t.nbytes) for t in tensors)
    _require(
        all(end <= start for (_, end), (start, _) in zip(spans, spans[1:])),
        "overlapping captures",
    )
    _require(_finite(mask)[1] == 0 and _finite(dy) != (0, 0), "mask or gradient")
    return tensors


def _linear(t, w):
    import torch

    # Stock Linear.forward explicitly casts FP32 leaves with AMP disabled.
    with torch.autocast(t.device.type, enabled=False):
        return torch.nn.functional.linear(t, w.bfloat16())


def _forward(x, mask, weights, reverse, direct, adapter):
    import torch

    from scripts.openbind.profiling import head_eligibility, head_projection

    n = x.shape[1]
    wz, wq, wk, wv, wg, wo = weights
    # Preserve graph construction order. The end site transposes only the
    # projected bias here; its normalized activation is already oriented.
    z = _linear(x, wz)
    bias = z.permute(0, 3, 2, 1) if reverse else z.permute(0, 3, 1, 2)
    bias = bias.unsqueeze(-4)
    if direct:
        qkv = head_projection.project(x, wq, wk, wv, head_eligibility.CONFIG)
        qkv = tuple(t.reshape(1, n, 4, n, 32) for t in qkv)
    else:
        raw = tuple(_linear(x, w) for w in (wq, wk, wv))
        rows = tuple(t.view(1, n, n, 4, 32) for t in raw)
        qkv = head_eligibility.pack(*(t.transpose(-2, -3) for t in rows))
        del raw, rows
    _require(
        len(qkv) == 3
        and all(
            t.shape == (1, n, 4, n, 32)
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            and t.requires_grad
            for t in qkv
        )
        and adapter.is_triangle_attention_supported(*qkv, mask, bias)[0],
        "packed inputs",
    )
    # Use the wheel's native autograd boundary directly. The public facade
    # increments a process-wide routing counter. At 768 and head width 32
    # there is no padding or prefix expansion. The separate source bias is
    # the gradient edge for the provider's exact reduction.
    out = adapter._TurboPairFormerTriangleAttention.apply(
        *qkv,
        mask.contiguous().float(),
        bias.contiguous().detach(),
        bias,
        (1,),
        (1,),
    )
    out = out.reshape(1, n, n, 4, 32)
    gate = torch.sigmoid(_linear(x, wg)).view(1, n, n, 4, 32)
    return _linear((out * gate).reshape(1, n, n, 128), wo)


def _evaluate(
    x, mask, params, dy, *, reverse, forward_amp, backward_amp, direct, n, adapter
):
    import torch

    _require(
        all(type(v) is bool for v in (reverse, forward_amp, backward_amp, direct))
        and not torch.is_inference_mode_enabled()
        and torch._C._current_graph_task_id() < 0,
        "replay phase",
    )
    captures = _inputs(x, mask, params, dy, n)
    versions = tuple(t._version for t in captures)
    adapter.validate_attention_policy()
    _require(adapter.distributed_execution_flag("TURBOPAIRFORMER_SR_SHADOW"), "shadow")
    calls = adapter.invocation_count()
    device = x.device

    def rng():
        cpu = torch.get_rng_state()
        return (cpu, torch.cuda.get_rng_state(device)) if x.is_cuda else (cpu,)

    before = rng()
    try:
        with torch.enable_grad():
            leaves = tuple(t.detach().requires_grad_() for t in (x, *captures[2:-1]))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=forward_amp):
                y = _forward(leaves[0], mask, leaves[1:], reverse, direct, adapter)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=backward_amp
            ):
                grads = torch.autograd.grad(y, leaves, dy)
        _require(
            all(
                value.shape == ref.shape
                and value.dtype == ref.dtype
                and value.device == device
                and value.is_contiguous()
                for value, ref in zip((y, *grads), (x, *leaves), strict=True)
            )
            and versions == tuple(t._version for t in captures)
            and calls == adapter.invocation_count(),
            "result, input mutation or live dispatch",
        )
        for t in (y, *grads):
            _finite(t)
        dx, *dw = (g.detach() for g in grads)
        return y.detach(), dx, dict(zip(KEYS, dw, strict=True))
    finally:
        if not all(torch.equal(a, b) for a, b in zip(before, rng(), strict=True)):
            torch.set_rng_state(before[0])
            if x.is_cuda:
                torch.cuda.set_rng_state(before[1], device)
            raise ValueError("Unexpected RNG use during joint attention replay")


def evaluate(x, mask, params, dy, *, reverse, forward_amp, backward_amp, direct):
    """Return detached (BF16 output, BF16 input gradient, FP32 weight gradients)."""
    import torch

    from scripts.openbind.profiling import head_eligibility

    _require(
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.device.index == torch.cuda.current_device()
        and head_eligibility.CONFIG == "m64n128k128",
        "768 H100 scope",
    )
    _, adapter = head_eligibility._runtime()
    return _evaluate(
        x,
        mask,
        params,
        dy,
        n=768,
        adapter=adapter,
        reverse=reverse,
        forward_amp=forward_amp,
        backward_amp=backward_amp,
        direct=direct,
    )
