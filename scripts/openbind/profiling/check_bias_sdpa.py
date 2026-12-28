"""Synthetic FP32 attention with broadcast additive mask and trainable bias.

No flags runs a small CPU math check. --hopper --tokens 768 requires the
efficient CUDA backend. Timings include projections, checkpoint replay and
all input and parameter gradients. A separate pass differentiates the mask.
"""

import argparse
import json
import math
from itertools import permutations
from statistics import median
from time import perf_counter_ns

if __package__:
    from scripts.openbind.profiling import check_bias_layout as layout
else:
    import check_bias_layout as layout

REFERENCES = layout.ARMS
ARMS = (*REFERENCES, "sdpa")
ORDERS = tuple(permutations(ARMS))
WARMUP, PAIRS = len(ORDERS), 2 * len(ORDERS)
TIMES = ("forward_ms", "backward_ms", "block_ms", "wall_ms")
VALUES = ("output", *("grad_" + k for k in layout.INPUTS), "bias_grad", "mask_grad")
TOLERANCE = 0.002
FLOOR_MS = {"strided": 10.0, "contiguous": 4.4}


def require(ok):
    if not ok:
        raise ValueError("Inconsistent FP32 SDPA probe")


def metadata(n, gpu=True):
    meta = layout.metadata(n, gpu)
    h, s = meta["heads"], meta["samples"]
    meta.update(
        scope="synthetic fp32 sdpa",
        backend="EFFICIENT_ATTENTION" if gpu else "MATH",
        scale=1.0,
        dropout=0.0,
        timed_mask_requires_grad=False,
        sdpa_bias_shape=[s, h, n, n],
        sdpa_bias_stride=[0, n * n, n, 1],
    )
    return meta


def order(i):
    return dict(order=list(ORDERS[i % len(ORDERS)]), warmup=i < WARMUP)


def summary(pairs):
    rows = pairs[WARMUP:]
    savings = {
        ref: {k: [r[k][ref] - r[k]["sdpa"] for r in rows] for k in TIMES}
        for ref in REFERENCES
    }
    saved = {ref: {k: median(v) for k, v in s.items()} for ref, s in savings.items()}
    return dict(
        median_ms={k: {a: median(r[k][a] for r in rows) for a in ARMS} for k in TIMES},
        median_paired_saved_ms=saved,
        wins={
            ref: {k: sum(x > 0 for x in v) for k, v in s.items()}
            for ref, s in savings.items()
        },
        max_extra_peak_mib={a: max(r["extra_peak_mib"][a] for r in rows) for a in ARMS},
        floor_ms=FLOOR_MS.copy(),
        timing_floor_met=all(
            saved[ref][k] >= FLOOR_MS[ref]
            for ref in REFERENCES
            for k in ("block_ms", "wall_ms")
        ),
    )


def checks(errors, dispatch):
    worst = max(e["relative_l2"] for e in errors["strided"].values())
    return dict(
        calls=dict.fromkeys(ARMS, 2),
        dispatch=dispatch,
        inputs_unchanged=True,
        rng_equal=True,
        references_exact=True,
        masked_grad_zero=True,
        finite=True,
        errors=errors,
        relative_l2_tolerance=TOLERANCE,
        max_relative_l2=worst,
        within_tolerance=worst <= TOLERANCE,
    )


def receipt(tokens, errors, pairs):
    metrics = summary(pairs)
    audit = checks(errors, dict(forward=2, backward=1))
    return dict(
        **metadata(tokens),
        torch="2.10.0+cu128",
        matmul="high",
        checks=audit,
        pairs=pairs,
        **metrics,
        speed_credit=audit["within_tolerance"] and metrics["timing_floor_met"],
    )


def validate(report, tokens):
    """Offline structural and numerical validation. Regressions remain reportable."""
    require(type(tokens) is int and tokens == 768 and type(report) is dict)
    require(type(report.get("checks")) is dict)
    errors = report["checks"].get("errors")
    require(type(errors) is dict and errors.keys() == set(REFERENCES))
    for values in errors.values():
        require(type(values) is dict and values.keys() == set(VALUES))
        for e in values.values():
            require(type(e) is dict and e.keys() == {"relative_l2", "max_abs"})
            require(
                all(
                    type(v) is float and math.isfinite(v) and v >= 0 for v in e.values()
                )
            )
            require((e["relative_l2"] == 0) == (e["max_abs"] == 0))
    layout.exact(*errors.values())
    pairs = report.get("pairs")
    require(type(pairs) is list and len(pairs) == WARMUP + PAIRS)
    metrics = (*TIMES, "extra_peak_mib")
    for i, row in enumerate(pairs):
        flags = dict(**order(i), rng_equal=True, references_exact=True)
        require(type(row) is dict and row.keys() == flags.keys() | set(metrics))
        layout.exact({k: row[k] for k in flags}, flags)
        for k in metrics:
            v = row[k]
            require(type(v) is dict and v.keys() == set(ARMS))
            require(
                all(type(x) is float and math.isfinite(x) and x > 0 for x in v.values())
            )
        for arm in ARMS:
            require(row["extra_peak_mib"][arm] < 60 * 1024)
            require(
                math.isclose(
                    row["block_ms"][arm],
                    row["forward_ms"][arm] + row["backward_ms"][arm],
                    rel_tol=1e-5,
                    abs_tol=0.002,
                )
            )
    layout.exact(report, receipt(tokens, errors, pairs))


def sdpa(inputs, mask, meta, observe):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import linear, scaled_dot_product_attention

    x, z, weight, wq, bq, wk, wv, _, _ = inputs
    h, d = meta["heads"], meta["head_width"]
    bias = linear(z, weight).permute(0, 1, 4, 2, 3).contiguous()
    # Add at the singleton sample dimension before expanding a zero-stride view.
    expanded = (bias + mask).squeeze(0).expand(*meta["sdpa_bias_shape"])

    def project(w, b=None):
        return linear(x, w, b).view(*x.shape[:-1], h, d).transpose(-2, -3).squeeze(0)

    q, k, v = project(wq, bq), project(wk), project(wv)
    q /= math.sqrt(d)
    if observe:
        for t in (q, k, v):
            require(list(t.shape) == meta["layout"]["qkv_shape"][1:])
            require(list(t.stride()) == meta["layout"]["qkv_stride"][1:])
            require(t.dtype == torch.float32)
        require(list(expanded.stride()) == meta["sdpa_bias_stride"])
        require(expanded.requires_grad and expanded.dtype == torch.float32)
    with sdpa_kernel(getattr(SDPBackend, meta["backend"])):
        result = scaled_dot_product_attention(
            q, k, v, expanded, dropout_p=0.0, scale=1.0
        )
    return result.unsqueeze(0).transpose(-2, -3), bias


def block(data, arm, meta, events=None, audit=None):
    import torch
    from torch.nn.functional import linear
    from torch.utils.checkpoint import checkpoint

    inputs, mask, upstream = data
    require(arm in ARMS and not mask.requires_grad)
    if audit is not None:
        mask = mask.detach().requires_grad_()

    def attention(*args):
        if arm == "sdpa":
            att, bias = sdpa(args, mask, meta, audit is not None)
        else:
            scores, bias, value = layout.prepare(
                args, mask, arm, meta, audit is not None
            )
            scores += bias
            prob = torch.softmax(scores, dim=-1)
            att = torch.einsum("...qk, ...kc->...qc", prob, value).transpose(-2, -3)
        if audit is not None:
            audit["calls"] += 1
            if audit["calls"] == 1:
                bias.register_hook(lambda g: audit.update(bias_grad=g.detach()))
        gate = linear(args[0], args[-2]).sigmoid().view(att.shape)
        return linear((att * gate).flatten(-2), args[-1])

    if events:
        events[0].record()
    out = checkpoint(attention, *inputs, use_reentrant=False)
    if events:
        events[1].record()
    grads = torch.autograd.grad(
        out, (*inputs, mask) if audit is not None else inputs, upstream
    )
    if events:
        events[2].record()
    if audit is None:
        return out.detach(), *grads
    require(audit["calls"] == 2 and "bias_grad" in audit)
    db, dm = audit["bias_grad"], grads[-1]
    require(list(db.shape) == meta["layout"]["bias_shape"])
    require(dm.shape == mask.shape)
    require(
        not db[..., -1].count_nonzero().item()
        and not dm[..., -1].count_nonzero().item()
    )
    return out.detach(), *grads[:-1], db, dm


def compare(answers, errors):
    """Track worst errors per tensor across the audit, warmup and all triplets."""
    import torch

    layout.same(answers["strided"], answers["contiguous"])
    names = VALUES if len(answers["sdpa"]) == len(VALUES) else VALUES[:-2]
    for ref in REFERENCES:
        for name, x, y in zip(names, answers[ref], answers["sdpa"], strict=True):
            require(x.shape == y.shape and x.dtype == y.dtype == torch.float32)
            norm = x.norm().item()
            require(math.isfinite(norm) and norm > 0)
            delta = (x - y).abs()
            diff = dict(
                max_abs=delta.max().item(), relative_l2=delta.norm().item() / norm
            )
            require(all(math.isfinite(v) for v in diff.values()))
            old = errors[ref].setdefault(name, diff)
            for k, v in diff.items():
                old[k] = max(old[k], v)


def parity(data, meta, gpu, errors):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    aten = torch.ops.aten
    forward, backward = (
        (
            aten._scaled_dot_product_efficient_attention.default,
            aten._scaled_dot_product_efficient_attention_backward.default,
        )
        if gpu
        else (aten._safe_softmax.default, aten._softmax_backward_data.default)
    )
    calls = dict(forward=0, backward=0)

    class Dispatch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            value = func(*args, **(kwargs or {}))
            if func is forward:
                calls["forward"] += 1
            if func is backward:
                calls["backward"] += 1
            return value

    answers = {}
    for arm in ARMS:
        before = layout.state(gpu)
        if arm == "sdpa":
            with Dispatch():
                answers[arm] = block(data, arm, meta, audit=dict(calls=0))
        else:
            answers[arm] = block(data, arm, meta, audit=dict(calls=0))
        layout.same(before, layout.state(gpu))
    require(calls == dict(forward=2, backward=1))
    compare(answers, errors)
    return calls


def measure(data, meta, errors):
    import torch

    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    pairs = []
    for i in range(WARMUP + PAIRS):
        row, answers = order(i), {}
        for arm in row["order"]:
            before = layout.state(True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = perf_counter_ns()
            answers[arm] = block(data, arm, meta, events)
            events[-1].synchronize()
            wall = (perf_counter_ns() - start) / 1e6
            fields = dict(
                forward_ms=events[0].elapsed_time(events[1]),
                backward_ms=events[1].elapsed_time(events[2]),
                block_ms=events[0].elapsed_time(events[2]),
                wall_ms=wall,
                extra_peak_mib=(torch.cuda.max_memory_allocated() - base) / 2**20,
            )
            for k, v in fields.items():
                row.setdefault(k, {})[arm] = v
            layout.same(before, layout.state(True))
        compare(answers, errors)
        row.update(rng_equal=True, references_exact=True)
        pairs.append(row)
    return pairs


def run(gpu=False, tokens=13):
    import torch

    require((gpu and tokens == 768) or (not gpu and tokens == 13))
    meta = metadata(tokens, gpu)
    if gpu:
        torch.cuda.set_device(0)
        torch.set_float32_matmul_precision("high")
        require(torch.cuda.get_device_capability() == (9, 0))
        require(torch.cuda.get_device_name() == meta["device"])
        require(str(torch.__version__) == "2.10.0+cu128")
        require(torch.get_float32_matmul_precision() == "high")
    data = layout.fixture(meta)
    shared = (*data[0], *data[1:])
    originals = [x.detach().clone() for x in shared]
    errors = {ref: {} for ref in REFERENCES}
    dispatch = parity(data, meta, gpu, errors)
    layout.same(shared, originals)
    if not gpu:
        return dict(**meta, checks=checks(errors, dispatch))
    pairs = measure(data, meta, errors)
    layout.same(shared, originals)
    report = receipt(tokens, errors, pairs)
    validate(report, tokens)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true")
    parser.add_argument("--tokens", type=int, choices=(768,))
    args = parser.parse_args()
    if args.hopper != (args.tokens is not None):
        parser.error("Pass both --hopper and --tokens 768 for a GPU run")
    print(
        json.dumps(
            run(args.hopper, args.tokens or 13), allow_nan=False, separators=(",", ":")
        )
    )
