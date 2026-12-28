"""Replay stock and ordered FP32 additions against the same live VJP.

The pinned diagnostic captures stock tensors. Two additional passive hooks
record the autocast policy inside backward. The disabled_live comparison
repeats stock with autocast disabled in backward as a diagnostic control.
All other comparisons use the policy observed at the incoming gradient.
"""

import hashlib
import math
from functools import wraps
from inspect import unwrap
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import verify_bias_adds as trial

_VERIFIER = "66b8f9bb687bfb4a79798ee3ed221c3aa1cd48bf35751d270b23ed3c14b719ac"
_require = trial._require
PAIRS = ("stock_live", "fused_stock", "fused_live", "disabled_live")
FIELDS = ("logits", "output", "q", "k", "v", "bias", "scores")
COUNTS = (
    "bits",
    "values",
    "sign_zeros",
    "nonfinite",
    "stride_mismatches",
    "exact",
    "undefined_l2",
)
ERRORS = ("relative_l2", "max_abs")


def _valid_metric(m, n):
    _require(
        type(m) is dict
        and m.keys() == set(COUNTS + ERRORS)
        and all(type(m[k]) is int and 0 <= m[k] <= 2 * n for k in COUNTS)
        and all(
            type(m[k]) is float and math.isfinite(m[k]) and m[k] >= 0 for k in ERRORS
        ),
        "numeric evidence",
    )
    changed = m["values"] + m["sign_zeros"]
    bad = 2 - m["exact"]
    _require(
        0 <= bad <= 2
        and changed <= m["bits"] <= changed + m["nonfinite"] <= bad * n
        and m["stride_mismatches"]
        <= bad
        <= m["bits"] + m["nonfinite"] + m["stride_mismatches"]
        and m["undefined_l2"] <= min(bad, m["values"])
        and (m["values"] > 0) == (m["max_abs"] > 0)
        and (m["values"] > 0) == bool(m["relative_l2"] or m["undefined_l2"]),
        "difference counts",
    )


def _eligible(row):
    return int(
        row["valid_upstream"] == 2
        and sorted(row["hooks"]["upstream"], key=lambda x: x["position"])
        == sorted(row["hooks"]["q"], key=lambda x: x["position"])
        and all(
            row["comparisons"][pair][field]["exact"] == 2
            for pair in PAIRS[:3]
            for field in FIELDS
        )
    )


def validate(row, crop=768, *, rank=None, step=None):
    """Accept honest mismatch reports. Only eligible=1 establishes parity."""
    _require(type(row) is dict and type(crop) is int and crop == 768, "scope")
    if rank is None:
        rank = row.get("rank")
    if step is None:
        step = row.get("step")
    first, rotating = trial.positions(rank, step)
    fixed = dict(
        version=1,
        crop=crop,
        rank=rank,
        step=step,
        first=first,
        rotating=rotating,
        forward=24,
        recompute=24,
        sampled=2,
        rng_checks=2,
    )
    _require(
        row.keys()
        == fixed.keys()
        | {"valid_upstream", "peak_allocated_bytes", "hooks", "comparisons", "eligible"}
        and all(type(row[k]) is int and row[k] == v for k, v in fixed.items())
        and type(row["eligible"]) is int
        and type(row["valid_upstream"]) is int
        and row["valid_upstream"] in range(3)
        and type(row["peak_allocated_bytes"]) is int
        and 0 <= row["peak_allocated_bytes"] <= 80 * 2**30,
        "control receipt",
    )
    hooks = row["hooks"]
    _require(type(hooks) is dict and hooks.keys() == {"upstream", "q"}, "hook scope")
    for records in hooks.values():
        _require(type(records) is list and len(records) == 2, "hook count")
        for r in records:
            _require(
                type(r) is dict
                and r.keys()
                == {"position", "enabled", "dtype", "grad_enabled", "in_backward"}
                and all(type(v) is int for v in r.values())
                and r["enabled"] in (0, 1)
                and r["dtype"] in (1, 2, 3)
                and r["in_backward"] == 1
                and r["grad_enabled"] == 0,
                "hook metadata",
            )
        _require({r["position"] for r in records} == {first, rotating}, "positions")
    comparisons = row["comparisons"]
    _require(type(comparisons) is dict and comparisons.keys() == set(PAIRS), "controls")
    for metrics in comparisons.values():
        _require(type(metrics) is dict and metrics.keys() == set(FIELDS), "tensors")
        for field, m in metrics.items():
            numel = 32 * 16 * 768 * 48
            if field in ("scores", "logits"):
                numel = 32 * 16 * 768 * 768
            elif field == "bias":
                numel = 16 * 768 * 768
            _valid_metric(m, numel)
    _require(row["eligible"] == _eligible(row), "parity decision")
    return row


def _empty():
    return dict.fromkeys(COUNTS, 0) | dict.fromkeys(ERRORS, 0.0)


def _difference(ref, other):
    """Compare logical FP32 values and bit patterns, preserving signed zeros.

    Count elements with different bits, finite numeric differences, pairs
    containing a nonfinite, and stride mismatches separately. Error norms use
    finite pairs only. Tile the large score matrices along the sample axis.
    """
    import torch

    trial._check(other, ref.device, ref.shape, False, "comparison")
    m = _empty()
    m["stride_mismatches"] = int(trial._strides(ref) != trial._strides(other))
    if torch.equal(ref.view(torch.int32), other.view(torch.int32)):
        lo, hi = torch.aminmax(ref)
        if math.isfinite(lo.item()) and math.isfinite(hi.item()):
            m["exact"] = 1 - m["stride_mismatches"]
            return m

    sums = torch.zeros(6, device=ref.device, dtype=torch.float64)
    maximum = sums.new_zeros(())
    for x, y in zip(ref.split(2, 1), other.split(2, 1), strict=True):
        bits = torch.count_nonzero(x.view(torch.int32) != y.view(torch.int32))
        invalid = ~(torch.isfinite(x) & torch.isfinite(y))
        x, y = x.masked_fill(invalid, 0), y.masked_fill(invalid, 0)
        values = torch.count_nonzero(x != y)
        zeros = torch.count_nonzero(x.view(torch.int32) != y.view(torch.int32)) - values
        delta = y.double().sub_(x)
        sums += torch.stack(
            (
                bits,
                values,
                zeros,
                torch.count_nonzero(invalid),
                torch.linalg.vector_norm(delta).square(),
                torch.linalg.vector_norm(x, dtype=torch.float64).square(),
            )
        )
        maximum = torch.maximum(maximum, delta.abs_().amax())
    bits, values, zeros, nonfinite, diff2, ref2 = sums.tolist()
    m.update(
        bits=int(bits),
        values=int(values),
        sign_zeros=int(zeros),
        nonfinite=int(nonfinite),
        undefined_l2=int(diff2 > 0 and ref2 == 0),
        relative_l2=math.sqrt(diff2 / ref2) if ref2 else 0.0,
        max_abs=maximum.item(),
    )
    return m


def _record(totals, ref, other):
    for name in FIELDS:
        m = _difference(ref[name], other[name])
        for k in COUNTS:
            totals[name][k] += m[k]
        for k in ERRORS:
            totals[name][k] = max(totals[name][k], m[k])


def _dtypes(torch):
    return {1: torch.float16, 2: torch.bfloat16, 3: torch.float32}


def _replay(sample, stock, module, meta, policy, *, fused=False):
    import torch

    q, k, v, mask, bias = (x.detach() for x in sample.args)
    if fused:
        bias = bias.as_strided(bias.shape, meta["bias_stride"]["strided"])
    leaves = (q, k, v, bias)
    for t in leaves:
        t.requires_grad_()
    if fused:
        raw = torch.einsum("...qc, ...kc->...qk", q, k)
        logits = trial.adds.fused()(raw, mask, bias)
        output = torch.einsum(
            "...qk, ...kc->...qc", module.softmax_no_cast(logits, dim=-1), v
        )
    else:
        # Observe stock's in-place post-add tensor. Its derivative w.r.t.
        # pre-add scores is the identity. Keep the real softmax unchanged.
        seen = []
        softmax = module.softmax_no_cast

        def capture(t, dim=-1):
            seen.append(t)
            return softmax(t, dim=dim)

        with patch.object(module, "softmax_no_cast", capture):
            output = stock(q, k, v, [mask, bias], use_high_precision=True)
        (raw,) = seen
        logits = raw
    enabled = bool(policy["enabled"])
    dtype = _dtypes(torch)[policy["dtype"]]
    with torch.autocast(q.device.type, enabled=enabled, dtype=dtype):
        _require(
            torch.is_autocast_enabled(q.device.type) == enabled
            and (not enabled or torch.get_autocast_dtype(q.device.type) == dtype),
            "backward precision",
        )
        grads = torch.autograd.grad(output, (*leaves, raw), sample.grads["upstream"])
    return dict(zip(FIELDS, (logits.detach(), output.detach(), *grads), strict=True))


def _sample(sample, stock, tracker, policy, totals):
    import torch

    _require(
        sample.grads.keys() == {"upstream", "q", "k", "v", "scores", "bias"},
        "live gradients",
    )
    dy = sample.grads["upstream"]
    device, gpu = dy.device, dy.is_cuda
    live = dict(logits=sample.logits, output=sample.output, **sample.grads)
    args = sample, stock, tracker.module, tracker.meta
    with (
        torch.random.fork_rng(devices=[device.index] if gpu else []),
        torch.enable_grad(),
        torch.autocast(device.type, enabled=False),
    ):
        before = trial.adds.layout.state(gpu)
        norm = torch.linalg.vector_norm(dy, dtype=torch.float64).item()
        # Release the extra control before retaining both primary VJPs.
        if policy["enabled"]:
            disabled = _replay(*args, dict(policy, enabled=0))
            _record(totals["disabled_live"], live, disabled)
            del disabled
        reference = _replay(*args, policy)
        _record(totals["stock_live"], live, reference)
        if not policy["enabled"]:
            _record(totals["disabled_live"], live, reference)
        candidate = _replay(*args, policy, fused=True)
        _record(totals["fused_stock"], reference, candidate)
        _record(totals["fused_live"], live, candidate)
        trial.adds.layout.same(before, trial.adds.layout.state(gpu))
    return int(math.isfinite(norm) and norm > 0)


class _Control:
    def __init__(self, tracker):
        import torch

        self.tracker = tracker
        self.hooks = {"upstream": [], "q": []}
        self.stock = unwrap(tracker.original)
        checked = tracker.checked

        def observe(t, edge, position):
            def capture(grad):
                device = grad.device.type
                kinds = {v: k for k, v in _dtypes(torch).items()}
                self.hooks[edge].append(
                    dict(
                        position=position,
                        enabled=int(torch.is_autocast_enabled(device)),
                        dtype=kinds[torch.get_autocast_dtype(device)],
                        grad_enabled=int(torch.is_grad_enabled()),
                        in_backward=int(torch._C._current_graph_task_id() >= 0),
                    )
                )

            tracker.handles.append(t.register_hook(capture))

        @wraps(checked)
        def wrapped(query, *args, **kwargs):
            before = len(tracker.samples)
            result = checked(query, *args, **kwargs)
            if len(tracker.samples) != before:
                observe(result, "upstream", tracker.forward)
                observe(query, "q", tracker.forward)
            return result

        tracker.checked = tracker.module._attention = wrapped

    def remove(self):
        self.tracker.remove()

    def close(self):
        import torch

        tracker = self.tracker
        active = tracker.module._attention is tracker.checked
        samples, tracker.samples = tracker.samples, {}
        self.remove()
        _require(
            active
            and tuple(samples) == tracker.selected
            and tracker.forward == tracker.recompute == 24
            and torch._C._current_graph_task_id() < 0
            and all(len(rows) == 2 for rows in self.hooks.values()),
            "control coverage",
        )
        pairs = {p: {k: _empty() for k in FIELDS} for p in PAIRS}
        valid = 0
        policies = {r["position"]: r for r in self.hooks["upstream"]}
        device = samples[1].output.device
        for pos in tracker.selected:
            valid += _sample(
                samples.pop(pos), self.stock, tracker, policies[pos], pairs
            )
        row = dict(
            version=1,
            crop=768,
            rank=tracker.rank,
            step=tracker.step,
            first=tracker.selected[0],
            rotating=tracker.selected[1],
            forward=tracker.forward,
            recompute=tracker.recompute,
            sampled=len(policies),
            rng_checks=len(policies),
            valid_upstream=valid,
            hooks=self.hooks,
            comparisons=pairs,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else 0,
        )
        row["eligible"] = _eligible(row)
        return validate(row)


def install(model, crop=768, *, rank, step):
    """Bind the pinned live capture once for a single diagnostic update."""
    _require(
        hashlib.sha256(Path(trial.__file__).read_bytes()).hexdigest() == _VERIFIER,
        "capture source",
    )
    tracker = trial.install(model, crop, rank=rank, step=step)
    try:
        return _Control(tracker)
    except BaseException:
        tracker.remove()
        raise
