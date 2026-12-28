"""Synthetic FP32 broadcast bias screen with no model or profiler dependencies.

With --hopper --tokens 768, measure the last in-place broadcast add and a
checkpointed attention block separately. The latter starts after normalization
and ends at the gated attention output projection. It excludes the surrounding
residual and transition. With no flags, exercise parity on a tiny CPU fixture.
"""

import argparse
import json
import math
from statistics import median
from time import perf_counter_ns

ARMS = ("strided", "contiguous")
WARMUP, PAIRS = 2, 12
TIMES = ("add_ms", "forward_ms", "backward_ms", "block_ms", "wall_ms")
INPUTS = ("input", "pair", "pair_weight", "q", "q_bias", "k", "v", "gate", "out")
VALUES = ("add", "output", "bias_grad", *("grad_" + name for name in INPUTS))
GPU_SHAPE = (32, 16, 48, 128)  # samples, heads, head width, pair channels
CPU_SHAPE = (3, 4, 8, 12)


def require(ok):
    if not ok:
        raise ValueError("Inconsistent bias layout probe")


def metadata(n, gpu=True):
    s, h, d, c = GPU_SHAPE if gpu else CPU_SHAPE
    square, features = n * n, n * h * d
    return dict(
        scope="synthetic fp32 broadcast bias",
        device="NVIDIA H100 80GB HBM3" if gpu else "cpu",
        tokens=n,
        samples=s,
        heads=h,
        head_width=d,
        pair_channels=c,
        seed=42,
        valid_tokens=n - 1,
        use_reentrant=False,
        layout=dict(
            qkv_shape=[1, s, h, n, d],
            qkv_stride=[s * features, features, d, h * d, 1],
            scores_shape=[1, s, h, n, n],
            scores_stride=[s * h * square, h * square, square, n, 1],
            mask_shape=[1, 1, 1, 1, n],
            bias_shape=[1, 1, h, n, n],
            bias_stride=dict(
                strided=[h * square, h * square, 1, h * n, h],
                contiguous=[h * square, h * square, square, n, 1],
            ),
        ),
    )


def summary(pairs):
    measured = pairs[WARMUP:]
    diff = {k: [r[k]["strided"] - r[k]["contiguous"] for r in measured] for k in TIMES}
    return dict(
        median_ms={
            k: {a: median(r[k][a] for r in measured) for a in ARMS} for k in TIMES
        },
        median_paired_saved_ms={k: median(ds) for k, ds in diff.items()},
        wins={k: sum(d > 0 for d in ds) for k, ds in diff.items()},
        max_extra_peak_mib={
            a: max(r["extra_peak_mib"][a] for r in measured) for a in ARMS
        },
    )


def exact(data, expected):
    """Match nested JSON strictly, including booleans and field names."""
    require(type(data) is type(expected))
    if isinstance(expected, dict):
        require(data.keys() == expected.keys())
        for k, v in expected.items():
            exact(data[k], v)
    elif isinstance(expected, list):
        require(len(data) == len(expected))
        for a, b in zip(data, expected, strict=True):
            exact(a, b)
    else:
        require(data == expected)


def validate(report, tokens):
    """Validate one whitelisted H100 report offline with the standard library."""
    require(type(tokens) is int and tokens in (384, 640, 768))
    require(type(report) is dict and type(report.get("pairs")) is list)
    pairs = report["pairs"]
    require(len(pairs) == WARMUP + PAIRS)
    for i, pair in enumerate(pairs):
        require(type(pair) is dict)
        flags = dict(
            order=list(ARMS if i % 2 == 0 else ARMS[::-1]),
            warmup=i < WARMUP,
            exact=True,
            rng_equal=True,
        )
        metrics = (*TIMES, "extra_peak_mib")
        require(pair.keys() == flags.keys() | set(metrics))
        exact({k: pair[k] for k in flags}, flags)
        for k in metrics:
            values = pair[k]
            require(type(values) is dict and values.keys() == set(ARMS))
            for v in values.values():
                require(type(v) is float and math.isfinite(v) and v > 0)
        for arm in ARMS:
            require(pair["extra_peak_mib"][arm] < 60 * 1024)
            require(
                math.isclose(
                    pair["block_ms"][arm],
                    pair["forward_ms"][arm] + pair["backward_ms"][arm],
                    abs_tol=0.002,
                    rel_tol=1e-5,
                )
            )
    errors = {name: dict(max_abs=0.0, relative_l2=0.0) for name in VALUES}
    expected = dict(
        **metadata(tokens),
        torch="2.10.0+cu128",
        matmul="high",
        checks=dict(
            calls=dict.fromkeys(ARMS, 2),
            inputs_unchanged=True,
            rng_equal=True,
            exact=True,
            finite=True,
            errors=errors,
        ),
        **summary(pairs),
    )
    exact({k: v for k, v in report.items() if k != "pairs"}, expected)


def fixture(meta):
    import torch

    device = "cpu" if meta["device"] == "cpu" else "cuda"
    gen = torch.Generator(device=device).manual_seed(meta["seed"])
    s, h, n, d = meta["layout"]["qkv_shape"][1:]
    w, c = h * d, meta["pair_channels"]

    def draw(*shape):
        t = torch.randn(shape, device=device, generator=gen, dtype=torch.float32)
        if len(shape) == 2:
            t.div_(math.sqrt(shape[-1]))
        return t.requires_grad_()

    # Pair and mask keep the singleton sample dimension. Only the token
    # activation and upstream gradient have 32 distinct samples.
    inputs = (
        draw(1, s, n, w),
        draw(1, 1, n, n, c),
        draw(h, c),
        draw(w, w),
        draw(w),
        draw(w, w),
        draw(w, w),
        draw(w, w),
        draw(w, w),
    )
    mask = torch.ones(1, 1, 1, 1, n, device=device, dtype=torch.float32)
    mask[..., -1] = 0
    return inputs, 1e9 * (mask - 1), draw(1, s, n, w).detach()


def prepare(inputs, mask, arm, meta, observe):
    import torch
    from torch.nn.functional import linear

    x, z, weight, wq, bq, wk, wv, _, _ = inputs
    h, d = meta["heads"], meta["head_width"]
    # attention_pair_bias.py project_pair_bias, then the only intervention.
    bias = linear(z, weight).permute(0, 1, 4, 2, 3)
    if arm == "contiguous":
        bias = bias.contiguous()

    # primitives/attention.py _prep_qkv and _attention. Keep the original
    # FP32 operation order including query scaling and both in-place adds.
    def project(w, b=None):
        return linear(x, w, b).view(*x.shape[:-1], h, d).transpose(-2, -3)

    q, k, v = project(wq, bq), project(wk), project(wv)
    q /= math.sqrt(d)
    scores = torch.einsum("...qc, ...kc->...qk", q, k)
    scores += mask
    if observe:
        layout = meta["layout"]
        for name, t in (
            ("qkv", q),
            ("qkv", k),
            ("qkv", v),
            ("scores", scores),
            ("bias", bias),
        ):
            stride = layout[name + "_stride"]
            require(
                list(t.shape) == layout[name + "_shape"] and t.dtype == torch.float32
            )
            require(list(t.stride()) == (stride[arm] if name == "bias" else stride))
        require(list(mask.shape) == layout["mask_shape"])
    return scores, bias, v


def block(inputs, mask, upstream, arm, meta, events=None, audit=None):
    import torch
    from torch.nn.functional import linear
    from torch.utils.checkpoint import checkpoint

    def attention(*args):
        scores, bias, value = prepare(args, mask, arm, meta, audit is not None)
        if audit is not None:
            audit["calls"] += 1
            if audit["calls"] == 1:
                bias.register_hook(lambda g: audit.update(bias_grad=g.detach()))
        scores += bias
        prob = torch.softmax(scores, dim=-1)
        att = torch.einsum("...qk, ...kc->...qc", prob, value).transpose(-2, -3)
        gate = linear(args[0], args[-2]).sigmoid().view(att.shape)
        return linear((att * gate).flatten(-2), args[-1])

    if events:
        events[0].record()
    out = checkpoint(attention, *inputs, use_reentrant=False)
    if events:
        events[1].record()
    grads = torch.autograd.grad(out, inputs, upstream)
    if events:
        events[2].record()
    return out.detach(), *grads


def add(scores, bias, arm, events=None):
    # Restore identical pre-masked scores outside the event interval.
    target = scores.clone()
    if events:
        events[0].record()
    if arm == "contiguous":
        bias = bias.contiguous()
    target += bias
    if events:
        events[1].record()
    return target


def state(gpu):
    import torch

    return [torch.get_rng_state()] + ([torch.cuda.get_rng_state()] if gpu else [])


def same(a, b):
    import torch

    for x, y in zip(a, b, strict=True):
        require(x.dtype == y.dtype and x.device == y.device and torch.equal(x, y))


def compare(x, y):
    import torch

    same([x], [y])
    require(x.dtype == torch.float32 and torch.isfinite(x).all().item())
    norm = x.norm().item()
    require(math.isfinite(norm) and norm > 0)
    delta = (x - y).abs()
    return dict(max_abs=delta.max().item(), relative_l2=delta.norm().item() / norm)


def parity(meta, data, scores, bias, gpu):
    inputs, mask, upstream = data
    shared = (*inputs, mask, upstream, bias, scores)
    originals = [t.detach().clone() for t in shared]
    start = state(gpu)
    calls, results = {}, []
    for arm in ARMS:
        audit = dict(calls=0)
        answer = block(*data, arm, meta, audit=audit)
        require(audit["calls"] == 2 and "bias_grad" in audit)
        calls[arm] = audit["calls"]
        out, *grads = answer
        results.append((add(scores, bias, arm), out, audit["bias_grad"], *grads))
        same(start, state(gpu))
        same(shared, originals)
    errors = {name: compare(x, y) for name, x, y in zip(VALUES, *results, strict=True)}
    return dict(
        calls=calls,
        inputs_unchanged=True,
        rng_equal=True,
        exact=True,
        finite=True,
        errors=errors,
    )


def measure(meta, data, scores, bias):
    import torch

    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    pairs = []
    for i in range(WARMUP + PAIRS):
        order = list(ARMS if i % 2 == 0 else ARMS[::-1])
        row = dict(order=order, warmup=i < WARMUP)
        answers, adds = [], []
        for arm in order:
            before = state(True)
            adds.append(add(scores, bias, arm, events[:2]))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = perf_counter_ns()
            answers.append(block(*data, arm, meta, events[2:]))
            events[-1].synchronize()
            elapsed = (perf_counter_ns() - start) / 1e6
            fields = dict(
                add_ms=events[0].elapsed_time(events[1]),
                forward_ms=events[2].elapsed_time(events[3]),
                backward_ms=events[3].elapsed_time(events[4]),
                block_ms=events[2].elapsed_time(events[4]),
                wall_ms=elapsed,
                extra_peak_mib=(torch.cuda.max_memory_allocated() - base) / 2**20,
            )
            for k, v in fields.items():
                row.setdefault(k, {})[arm] = v
            same(before, state(True))
        same(*answers)
        same([adds[0]], [adds[1]])
        row.update(exact=True, rng_equal=True)
        pairs.append(row)
    return pairs


def run(gpu=False, tokens=13):
    import torch

    if gpu:
        require(
            tokens in (384, 640, 768) and torch.cuda.get_device_capability(0) == (9, 0)
        )
        torch.cuda.set_device(0)
        torch.set_float32_matmul_precision("high")
    else:
        require(tokens == 13)
    meta = metadata(tokens, gpu)
    if gpu:
        require(torch.cuda.get_device_name(0) == meta["device"])
        require(
            str(torch.__version__) == "2.10.0+cu128"
            and torch.get_float32_matmul_precision() == "high"
        )
    data = fixture(meta)
    with torch.no_grad():
        scores, bias, _ = prepare(*data[:2], "strided", meta, True)
    checks = parity(meta, data, scores, bias, gpu)
    if not gpu:
        return dict(**meta, checks=checks)
    pairs = measure(meta, data, scores, bias)
    report = dict(
        **meta,
        torch=str(torch.__version__),
        matmul="high",
        checks=checks,
        pairs=pairs,
        **summary(pairs),
    )
    validate(report, tokens)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true")
    parser.add_argument("--tokens", type=int, choices=(384, 640, 768))
    args = parser.parse_args()
    if args.hopper != (args.tokens is not None):
        parser.error("Pass both --hopper and --tokens for a GPU run")
    print(
        json.dumps(
            run(args.hopper, args.tokens or 13), allow_nan=False, separators=(",", ":")
        )
    )
