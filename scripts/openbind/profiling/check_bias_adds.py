"""One synthetic H100 block with two ordered FP32 additions before softmax.

Run with --hopper --tokens 768. No flags checks a small CPU math fixture.
Both references use check_bias_layout.prepare. The candidate reads the same
strided bias and writes a new score tensor, charged to its time and peak.
Backward uses autograd's native broadcast reductions. Checkpoint backward
includes the recomputation. Only checkpointed block and wall medians gate
further testing. No estimate of distributed training throughput is implied.
"""

import argparse
import json
import math
from functools import cache
from itertools import permutations
from statistics import median
from time import perf_counter_ns

if __package__:
    from scripts.openbind.profiling import check_bias_layout as layout
else:
    import check_bias_layout as layout

ARMS = (*layout.ARMS, "fused")
ORDERS = tuple(permutations(ARMS))
WARMUP, PAIRS = len(ORDERS), 2 * len(ORDERS)
CALLS = {"plain": 1, "checkpoint": 2}
TIMES = ("forward_ms", "backward_ms", "block_ms", "wall_ms")
FLOOR_MS = {"strided": 6.0, "contiguous": 1.0}
VALUES = ("output", *("grad_" + name for name in layout.INPUTS))
OPTIONS = dict(num_warps=4, enable_reflect_ftz=False, enable_fp_fusion=False)


def require(ok):
    if not ok:
        raise ValueError("Inconsistent ordered addition probe")


def order(i):
    return dict(order=list(ORDERS[i % len(ORDERS)]), warmup=i < WARMUP)


def summary(rows):
    timed = rows[WARMUP:]
    diffs = {
        a: {k: [r[k][a] - r[k]["fused"] for r in timed] for k in TIMES}
        for a in layout.ARMS
    }
    return dict(
        median_ms={k: {a: median(r[k][a] for r in timed) for a in ARMS} for k in TIMES},
        median_paired_saved_ms={
            a: {k: median(v) for k, v in arm.items()} for a, arm in diffs.items()
        },
        wins={
            a: {k: sum(x > 0 for x in v) for k, v in arm.items()}
            for a, arm in diffs.items()
        },
        max_extra_peak_mib={
            a: max(r["extra_peak_mib"][a] for r in timed) for a in ARMS
        },
    )


def checks():
    return dict(
        calls={mode: dict.fromkeys(ARMS, n) for mode, n in CALLS.items()},
        audited=["logits", "probabilities", *VALUES, "bias_grad", "mask_grad"],
        timed_comparisons=list(VALUES),
        byte_equal=True,
        inputs_unchanged=True,
        finite=True,
        rng_equal=True,
        ordered_rounding=True,
        timed_mask_requires_grad=False,
    )


def receipt(pairs):
    cases = {k: dict(pairs=rows, **summary(rows)) for k, rows in pairs.items()}
    saved = cases["checkpoint"]["median_paired_saved_ms"]
    return dict(
        **layout.metadata(768),
        version=1,
        torch="2.10.0+cu128",
        matmul="high",
        kernel="ordered_fp32_adds",
        checks=checks(),
        cases=cases,
        checkpoint_floor_ms=FLOOR_MS.copy(),
        speed_credit=all(
            saved[a][k] > floor
            for a, floor in FLOOR_MS.items()
            for k in ("block_ms", "wall_ms")
        ),
    )


def validate(row, tokens=768):
    """Validate anonymous timing evidence, including regressions, without torch."""
    require(type(tokens) is int and tokens == 768 and type(row) is dict)
    cases = row.get("cases")
    require(type(cases) is dict and cases.keys() == CALLS.keys())
    pairs = {}
    for mode, case in cases.items():
        require(type(case) is dict)
        rows = case.get("pairs")
        require(type(rows) is list and len(rows) == WARMUP + PAIRS)
        pairs[mode] = rows
        for i, sample in enumerate(rows):
            flags = dict(**order(i), exact=True, rng_equal=True)
            fields = (*TIMES, "extra_peak_mib")
            require(
                type(sample) is dict and sample.keys() == flags.keys() | set(fields)
            )
            layout.exact({k: sample[k] for k in flags}, flags)
            for k in fields:
                v = sample[k]
                require(type(v) is dict and v.keys() == set(ARMS))
                require(
                    all(
                        type(t) is float and math.isfinite(t) and t > 0
                        for t in v.values()
                    )
                )
            for arm in ARMS:
                require(sample["extra_peak_mib"][arm] < 60 * 1024)
                require(
                    math.isclose(
                        sample["forward_ms"][arm] + sample["backward_ms"][arm],
                        sample["block_ms"][arm],
                        abs_tol=0.002,
                        rel_tol=1e-5,
                    )
                )
    layout.exact(row, receipt(pairs))


@cache
def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _ordered(X, M, B, Y):
        # 32 x 16 x 768 x 768. Each CTA reuses 128 strided bias elements
        # across 16 samples. Adjacent CTAs touch neighboring bias heads.
        pid = tl.program_id(0)
        head = pid % 16
        key = pid // 16 * 128 + tl.arange(0, 128)
        sample = tl.program_id(1) * 16 + tl.arange(0, 16)
        idx = (sample[:, None] * 16 + head) * (768 * 768) + key[None, :]
        scores = tl.load(X + idx)
        mask = tl.load(M + key % 768)
        bias = tl.load(B + key * 16 + head)
        result = tl.inline_asm_elementwise(
            "{ .reg .f32 tmp; add.rn.f32 tmp, $1, $2; add.rn.f32 $0, tmp, $3; }",
            constraints="=f,f,f,f",
            args=[scores, mask[None, :], bias[None, :]],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        tl.store(Y + idx, result)

    return _ordered


def _ordered(scores, mask, bias):
    import torch

    gpu = scores.is_cuda
    meta = layout.metadata(768 if gpu else 13, gpu)["layout"]
    for name, t in (("scores", scores), ("bias", bias), ("mask", mask)):
        require(
            t.dtype == torch.float32
            and t.device == scores.device
            and t.layout == torch.strided
            and not t.is_neg()
            and list(t.shape) == meta[name + "_shape"]
        )
    require(mask.is_contiguous() and scores.is_contiguous())
    require(list(bias.stride()) == meta["bias_stride"]["strided"])
    if not gpu:
        require(scores.device.type == "cpu")
        return (scores + mask) + bias
    require(scores.device.index == torch.cuda.current_device())
    out = torch.empty_like(scores)
    kernel()[(16 * 768 * 768 // 128, 2)](scores, mask, bias, out, **OPTIONS)
    return out


@cache
def fused():
    import torch

    class Ordered(torch.autograd.Function):
        @staticmethod
        def forward(ctx, scores, mask, bias):
            return _ordered(scores, mask, bias)

        @staticmethod
        def backward(ctx, dy):
            # Like AddBackward0, defer broadcast sum-to-size to the engine.
            return dy, dy if ctx.needs_input_grad[1] else None, dy

    return Ordered.apply


def _candidate(inputs, mask, meta):
    # The reference helper already applies mask. Reproduce just the projections
    # and scaled QK here so the fused path never pays for a separate mask add.
    import torch
    from torch.nn.functional import linear

    x, z, weight, wq, bq, wk, wv, _, _ = inputs
    h, d = meta["heads"], meta["head_width"]
    bias = linear(z, weight).permute(0, 1, 4, 2, 3)

    def project(w, b=None):
        return linear(x, w, b).view(*x.shape[:-1], h, d).transpose(-2, -3)

    q, k, v = project(wq, bq), project(wk), project(wv)
    q /= math.sqrt(d)
    scores = torch.einsum("...qc, ...kc->...qk", q, k)
    return fused()(scores, mask, bias), bias, v


def block(data, meta, arm, mode, events=None, audit=None):
    import torch
    from torch.nn.functional import linear
    from torch.utils.checkpoint import checkpoint

    inputs, mask, upstream = data
    require(mode in CALLS and arm in ARMS and not mask.requires_grad)
    if audit is not None:
        mask = mask.detach().requires_grad_()
    calls = 0

    def attention(*args):
        nonlocal calls
        if arm == "fused":
            scores, bias, value = _candidate(args, mask, meta)
        else:
            scores, bias, value = layout.prepare(
                args, mask, arm, meta, audit is not None
            )
            scores += bias
        prob = torch.softmax(scores, dim=-1)
        calls += 1
        if audit is not None:
            if calls == 1:
                bias.register_hook(lambda g: audit.update(bias_grad=g.detach()))
            audit.setdefault("intermediates", []).append(
                (scores.detach(), prob.detach())
            )
        att = torch.einsum("...qk, ...kc->...qc", prob, value).transpose(-2, -3)
        gate = linear(args[0], args[-2]).sigmoid().view(att.shape)
        return linear((att * gate).flatten(-2), args[-1])

    if events:
        events[0].record()
    if mode == "checkpoint":
        out = checkpoint(attention, *inputs, use_reentrant=False)
    else:
        out = attention(*inputs)
    if events:
        events[1].record()
    leaves = inputs if audit is None else (*inputs, mask)
    grads = torch.autograd.grad(out, leaves, upstream)
    if events:
        events[2].record()
    require(calls == CALLS[mode])
    if audit is not None:
        require("bias_grad" in audit and len(audit["intermediates"]) == calls)
        return out.detach(), *grads[:-1], audit["bias_grad"], grads[-1]
    return out.detach(), *grads


class Mismatch(ValueError):
    def __init__(self, count):
        self.count = count
        super().__init__("Ordered addition parity failure")


def same(expected, actual):
    import torch

    for x, y in zip(expected, actual, strict=True):
        require(
            x.shape == y.shape
            and x.device == y.device
            and x.dtype == y.dtype == torch.float32
        )
        a, b = x.view(torch.int32), y.view(torch.int32)
        if not torch.equal(a, b):
            raise Mismatch(int((a != b).count_nonzero().item()))


def rounding(meta, gpu):
    """The mask fixture alone need not distinguish reassociated additions."""
    import torch

    device = "cuda" if gpu else "cpu"
    info = meta["layout"]
    scores = torch.full(info["scores_shape"], 2.0**24, device=device)
    bias = torch.empty_strided(
        info["bias_shape"], info["bias_stride"]["strided"], device=device
    )
    bias.fill_(0.5)
    mask = torch.full(info["mask_shape"], -(2.0**24), device=device)
    for t in (scores, mask, bias):
        t[..., 0] = -0.0
    same(((scores + mask) + bias,), (_ordered(scores, mask, bias),))


def parity(data, meta, gpu):
    import torch

    before = layout.state(gpu)
    rounding(meta, gpu)
    expected = intermediate = None
    for mode in CALLS:
        for arm in ARMS:
            audit = {}
            actual = block(data, meta, arm, mode, audit=audit)
            if expected is None:
                expected = actual
                intermediate = audit["intermediates"][0]
                for x in (*expected, *intermediate):
                    require(torch.isfinite(x).all().item() and x.count_nonzero().item())
            for values in audit["intermediates"]:
                same(intermediate, values)
            same(expected, actual)
            layout.same(before, layout.state(gpu))
    # Also check the non-differentiated mask, with the original reference
    # implementation independent of the candidate's checkpoint wrapper.
    stock = layout.block(*data, "strided", meta)
    same(expected[: len(VALUES)], stock)
    layout.same(before, layout.state(gpu))
    return stock


def measure(data, meta, mode, stock):
    import torch

    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    pairs = []
    for i in range(WARMUP + PAIRS):
        row = order(i)
        for arm in row["order"]:
            before = layout.state(True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = perf_counter_ns()
            answer = block(data, meta, arm, mode, events=events)
            events[-1].synchronize()
            elapsed = (perf_counter_ns() - start) / 1e6
            fields = dict(
                forward_ms=events[0].elapsed_time(events[1]),
                backward_ms=events[1].elapsed_time(events[2]),
                block_ms=events[0].elapsed_time(events[2]),
                wall_ms=elapsed,
                extra_peak_mib=(torch.cuda.max_memory_allocated() - base) / 2**20,
            )
            for k, v in fields.items():
                row.setdefault(k, {})[arm] = v
            same(stock, answer)
            layout.same(before, layout.state(True))
            del answer
        row.update(exact=True, rng_equal=True)
        pairs.append(row)
    return pairs


def run(gpu=False, tokens=13):
    import torch

    require(tokens == (768 if gpu else 13))
    meta = layout.metadata(tokens, gpu)
    if gpu:
        torch.cuda.set_device(0)
        torch.set_float32_matmul_precision("high")
        require(
            torch.cuda.get_device_capability() == (9, 0)
            and torch.cuda.get_device_name() == meta["device"]
            and str(torch.__version__) == "2.10.0+cu128"
            and torch.get_float32_matmul_precision() == "high"
        )
    before = layout.state(gpu)
    data = layout.fixture(meta)
    tensors = (*data[0], *data[1:])
    snapshots = [t.detach().clone() for t in tensors]
    stock = parity(data, meta, gpu)
    same(snapshots, tensors)
    layout.same(before, layout.state(gpu))
    if not gpu:
        return dict(**meta, checks=checks())
    result = receipt({mode: measure(data, meta, mode, stock) for mode in CALLS})
    same(snapshots, tensors)
    layout.same(before, layout.state(gpu))
    validate(result)
    return result


def main():
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError("Invalid arguments")

    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--hopper", action="store_true")
    parser.add_argument("--tokens", type=int, choices=(768,))
    try:
        args = parser.parse_args()
        require(args.hopper == (args.tokens is not None))
        row = run(args.hopper, args.tokens or 13)
        print(json.dumps(row, allow_nan=False, separators=(",", ":")))
    except Mismatch as exc:
        raise SystemExit(json.dumps(dict(mismatched_elements=exc.count))) from None
    except Exception:
        raise SystemExit('{"errors":1}') from None


if __name__ == "__main__":
    main()
