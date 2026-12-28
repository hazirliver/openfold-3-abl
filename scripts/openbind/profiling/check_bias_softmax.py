"""Synthetic FP32 ordered additions + softmax at 768 on one H100.

Compare 9505's strided ordered adds followed by native softmax with two
fused layouts. Packed pays the copy every time, including during replay.
The operator case uses the full reference block's upstream probability
gradient. Backward in the checkpoint case includes the forward replay.
Only full checkpoint deltas are extrapolated. They assume 24 blocks with
no overlap and are a screening estimate for a later training experiment.
"""

import argparse
import json
import math
from itertools import permutations
from statistics import median
from unittest.mock import patch

if __package__:
    from scripts.openbind.profiling import bias_softmax
    from scripts.openbind.profiling import check_bias_adds as adds
else:
    import bias_softmax
    import check_bias_adds as adds

layout = adds.layout
REFERENCE = adds.block
ARMS = ("ordered", "strided", "packed")
ORDERS = tuple(permutations(ARMS))
CALLS = {"operator": 1, **adds.CALLS}
BLOCKS, FLOOR_MS = 24, 50.0


def require(ok):
    if not ok:
        raise ValueError("Inconsistent softmax screen")


def summary(rows):
    timed = rows[adds.WARMUP :]
    delta = {
        arm: {k: [r[k]["ordered"] - r[k][arm] for r in timed] for k in adds.TIMES}
        for arm in ARMS[1:]
    }
    return dict(
        pairs=rows,
        median_ms={
            k: {a: median(r[k][a] for r in timed) for a in ARMS} for k in adds.TIMES
        },
        median_paired_saved_ms={
            a: {k: median(v) for k, v in ds.items()} for a, ds in delta.items()
        },
        wins={
            a: {k: sum(t > 0 for t in v) for k, v in ds.items()}
            for a, ds in delta.items()
        },
        max_extra_peak_mib={
            a: max(r["extra_peak_mib"][a] for r in timed) for a in ARMS
        },
    )


def receipt(build, pairs=None, failure=None):
    row = dict(
        **layout.metadata(768),
        version=1,
        torch="2.10.0+cu128",
        matmul="high",
        kernel="ordered_fp32_softmax",
        build=build,
        no_spills=all(k["local_bytes"] == 0 for k in build.values()),
        failure=failure,
        speed_credit=False,
    )
    if failure is not None:
        return row
    cases = {name: summary(rows) for name, rows in pairs.items()}
    saved = cases["checkpoint"]["median_paired_saved_ms"]
    projected = {
        a: {k: BLOCKS * saved[a][k] for k in ("block_ms", "wall_ms")} for a in ARMS[1:]
    }
    peaks = [case["max_extra_peak_mib"] for case in cases.values()]
    eligible = {
        a: row["no_spills"]
        and min(projected[a].values()) >= FLOOR_MS
        and all(p[a] <= p["ordered"] for p in peaks)
        for a in ARMS[1:]
    }
    row.update(
        cases=cases,
        checks=dict(
            audited=["probabilities", "d_scores", "d_bias", "d_mask", *adds.VALUES],
            calls=CALLS.copy(),
            byte_equal=True,
            finite=True,
            rng_equal=True,
            inputs_unchanged=True,
            timed_mask_requires_grad=False,
            ordered_rounding=True,
            copy_charged=True,
        ),
        blocks_per_update=BLOCKS,
        floor_ms_per_update=FLOOR_MS,
        projected_ms_per_update=projected,
        eligible=eligible,
        speed_credit=any(eligible.values()),
    )
    return row


def validate(row, tokens=768):
    """Recompute all screening decisions without importing torch."""
    require(type(tokens) is int and tokens == 768 and type(row) is dict)
    try:
        build = bias_softmax.validate(row["build"])
        failure = row["failure"]
        if failure is not None:
            require(
                type(failure) is dict
                and failure.keys() == {"arm", "phase", "mismatched_elements"}
                and failure["arm"] in ARMS
                and failure["phase"] in ("rounding", *CALLS)
                and type(failure["mismatched_elements"]) is int
                and 0 < failure["mismatched_elements"] <= 32 * 16 * 768**2
            )
            layout.exact(row, receipt(build, failure=failure))
            return
        pairs = {}
        for mode in CALLS:
            rows = row["cases"][mode]["pairs"]
            require(type(rows) is list and len(rows) == adds.WARMUP + adds.PAIRS)
            pairs[mode] = rows
            for i, r in enumerate(rows):
                fields = (*adds.TIMES, "extra_peak_mib")
                flags = dict(
                    order=list(ORDERS[i % len(ORDERS)]),
                    warmup=i < adds.WARMUP,
                    exact=True,
                    rng_equal=True,
                )
                require(type(r) is dict and r.keys() == flags.keys() | set(fields))
                layout.exact({k: r[k] for k in flags}, flags)
                for k in fields:
                    v = r[k]
                    require(type(v) is dict and v.keys() == set(ARMS))
                    require(
                        all(
                            type(t) is float and math.isfinite(t) and 0 < t < 60000
                            for t in v.values()
                        )
                    )
                for a in ARMS:
                    require(
                        math.isclose(
                            r["forward_ms"][a] + r["backward_ms"][a],
                            r["block_ms"][a],
                            abs_tol=0.002,
                            rel_tol=1e-5,
                        )
                    )
        layout.exact(row, receipt(build, pairs))
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError("Invalid softmax receipt") from exc


def _parts(inputs, meta):
    """The same projection and score construction as 9505, before either add."""
    import torch
    from torch.nn.functional import linear

    x, z, weight, wq, bq, wk, wv, _, _ = inputs
    h, d = meta["heads"], meta["head_width"]
    bias = linear(z, weight).permute(0, 1, 4, 2, 3)

    def project(w, b=None):
        return linear(x, w, b).view(*x.shape[:-1], h, d).transpose(-2, -3)

    q, k, v = project(wq, bq), project(wk), project(wv)
    q /= math.sqrt(d)
    return torch.einsum("...qc, ...kc->...qk", q, k), bias, v


def _operator(arm, scores, mask, bias):
    import torch

    if arm == "ordered":
        return torch.softmax(adds.fused()(scores, mask, bias), dim=-1)
    require(arm in ARMS[1:])
    return bias_softmax.apply(
        scores, mask, bias.contiguous() if arm == "packed" else bias
    )


def block(data, meta, arm, mode, events=None, audit=None):
    import torch
    from torch.nn.functional import linear
    from torch.utils.checkpoint import checkpoint

    if mode != "operator" and arm == "ordered" and audit is None:
        # Retain exactly the measured control's intermediate lifetimes.
        return REFERENCE(data, meta, "fused", mode, events=events)
    inputs, mask, upstream = data
    require(not mask.requires_grad)
    if audit is not None:
        mask = mask.detach().requires_grad_()
    calls = 0

    def attention(*args):
        nonlocal calls
        scores, bias, value = _parts(args, meta)
        prob = _operator(arm, scores, mask, bias)
        del scores
        calls += 1
        if audit is not None:
            audit.setdefault("probabilities", []).append(prob.detach())
            if calls == 1:
                bias.register_hook(lambda g: audit.update(d_bias=g.detach()))
                prob.register_hook(lambda g: audit.update(d_prob=g.detach()))
        att = torch.einsum("...qk, ...kc->...qc", prob, value).transpose(-2, -3)
        gate = linear(args[0], args[-2]).sigmoid().view(att.shape)
        return linear((att * gate).flatten(-2), args[-1])

    if events:
        events[0].record()
    if mode == "operator":
        out = _operator(arm, inputs[0], mask, inputs[1])
        calls = 1
    elif mode == "checkpoint":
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
    return out.detach(), *grads


def _stock(data, meta):
    """Capture the actual probability gradient in an untimed block."""
    import torch

    audit = {}
    result = block(data, meta, "ordered", "plain", audit=audit)
    with torch.no_grad():
        scores, bias, _ = _parts(data[0], meta)
    info = meta["layout"]
    require(list(scores.stride()) == info["scores_stride"])
    require(list(bias.stride()) == info["bias_stride"]["strided"])
    operator = (
        (scores.requires_grad_(), bias.requires_grad_()),
        data[1],
        audit["d_prob"],
    )
    return operator, result, audit


def _rounding(meta, arm, gpu):
    """Reassociation erases a 0.5 difference between keys in this fixture."""
    import torch

    device = "cuda" if gpu else "cpu"
    info = meta["layout"]
    scores = torch.full(info["scores_shape"], 2.0**24, device=device)
    mask = torch.full(info["mask_shape"], -(2.0**24), device=device)
    bias = torch.empty_strided(
        info["bias_shape"], info["bias_stride"]["strided"], device=device
    )
    bias.fill_(0.5)
    bias[..., 0] = 0.0
    ref = _operator("ordered", scores, mask, bias)
    require((ref[..., 0] != ref[..., 1]).all().item())
    adds.same((ref,), (_operator(arm, scores, mask, bias),))


def _audit(data, meta, arm, mode):
    """Count actual custom forwards and backwards, outside measured intervals."""
    counts = [0, 0]

    def count(fn, slot):
        def wrapper(*args, **kwargs):
            if slot == 0:
                require(args[2].is_contiguous() == (arm == "packed"))
            counts[slot] += 1
            return fn(*args, **kwargs)

        return wrapper

    audit = {}
    with (
        patch.object(bias_softmax, "_forward", count(bias_softmax._forward, 0)),
        patch.object(bias_softmax, "_backward", count(bias_softmax._backward, 1)),
    ):
        result = block(data, meta, arm, mode, audit=audit)
    require(counts == ([0, 0] if arm == "ordered" else [CALLS[mode], 1]))
    return result, audit


def screen(data, meta, gpu, build):
    """All parity checks precede measurement. A mismatch drops all timings."""
    import torch

    before = layout.state(gpu)
    phase, arm = "rounding", "ordered"
    try:
        for arm in ARMS[1:]:
            _rounding(meta, arm, gpu)
        phase, arm = "plain", "ordered"
        operator, full, audit = _stock(data, meta)
        stock = full[:-1]
        adds.same(stock, REFERENCE(data, meta, "fused", "checkpoint"))
        tensors = (*data[0], *data[1:], *operator[0], operator[2])
        copies = tuple(t.detach().clone() for t in tensors)
        reference = block(operator, meta, "ordered", "operator", audit={})
        adds.same(
            (audit["probabilities"][0], audit["d_bias"], full[-1]),
            (reference[0], reference[2], reference[3]),
        )
        for t in (*reference, *full, operator[2]):
            require(torch.isfinite(t).all().item() and t.count_nonzero().item())
        for phase in CALLS:
            fixture = operator if phase == "operator" else data
            for arm in ARMS:
                result, check = _audit(fixture, meta, arm, phase)
                adds.same(reference if phase == "operator" else full, result)
                if phase != "operator":
                    for p in check["probabilities"]:
                        adds.same((reference[0],), (p,))
                    adds.same(
                        (audit["d_bias"], operator[2]),
                        (check["d_bias"], check["d_prob"]),
                    )
                adds.same(copies, tensors)
                layout.same(before, layout.state(gpu))
                del result, check
        if not gpu:
            return None
        pairs = {}

        def timed(*args, **kwargs):
            nonlocal arm
            arm = args[2]
            return block(*args, **kwargs)

        with patch.object(adds, "block", timed), patch.object(adds, "ORDERS", ORDERS):
            for phase in CALLS:
                isolated = phase == "operator"
                pairs[phase] = adds.measure(
                    operator if isolated else data,
                    meta,
                    phase,
                    reference[:-1] if isolated else stock,
                )
                adds.same(copies, tensors)
                layout.same(before, layout.state(gpu))
        return receipt(build, pairs)
    except adds.Mismatch as error:
        return receipt(
            build, failure=dict(phase=phase, arm=arm, mismatched_elements=error.count)
        )


def run():
    import torch

    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("high")
    meta = layout.metadata(768)
    require(
        torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_name() == meta["device"]
        and str(torch.__version__) == "2.10.0+cu128"
        and torch.get_float32_matmul_precision() == "high"
    )
    build = bias_softmax.validate(bias_softmax.build())
    before = layout.state(True)
    data = layout.fixture(meta)
    row = screen(data, meta, True, build)
    layout.same(before, layout.state(True))
    validate(row)
    return row


def main():
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError("Invalid arguments")

    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--hopper", action="store_true", required=True)
    parser.add_argument("--tokens", type=int, choices=(768,), required=True)
    try:
        parser.parse_args()
        print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
    except Exception:
        raise SystemExit('{"errors":1}') from None


if __name__ == "__main__":
    main()
