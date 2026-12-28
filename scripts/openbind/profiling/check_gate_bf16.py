"""Bitwise screen of an isolated BF16 SiLU product on one H100.

Inputs are synthetic. Times cover this pointwise operation and its autograd
dispatch. A failed vector sweep has no timings. A passing sweep is followed
by full-shape trials on fresh values, including forced checkpoint replay.
"""

import json
import math

from scripts.openbind.profiling.check_residual_bf16 import (
    ARMS,
    H100,
    MODES,
    PAIRS,
    TIMES,
    WARMUP,
    same,
    state,
    summary,
)

SHAPE = (1, 768, 768, 512)
FIELDS = ("y", "da", "db")
FINITE = 65280
SWEEPS = ("unit", "varying")


def require(check):
    if not check:
        raise ValueError("Invalid BF16 gate evidence")


def header():
    return dict(
        scope="synthetic BF16 SiLU(a) * b",
        shape=list(SHAPE),
        device=H100,
        torch="2.10.0+cu128",
        seed=42,
        finite_inputs_per_sweep=FINITE,
        use_reentrant=False,
        checkpoint_early_stop=False,
    )


def mode_info(mode):
    return dict(
        mode=mode,
        calls_per_arm=2 if mode == "checkpoint" else 1,
        exact=True,
        inputs_unchanged=True,
        independent_outputs=True,
        gradients=0 if mode == "no_grad" else 2,
        fresh_inputs=WARMUP + PAIRS,
    )


def validate(data):
    """Recompute the gate decision and all timing statistics using stdlib."""
    require(type(data) is dict and type(data.get("sweeps")) is dict)
    sweeps = data["sweeps"]
    require(set(sweeps) == set(SWEEPS))
    for row in sweeps.values():
        require(type(row) is dict and row.keys() == set(FIELDS))
        require(all(type(n) is int and 0 <= n <= FINITE for n in row.values()))
    passed = not any(n for row in sweeps.values() for n in row.values())
    modes = MODES if passed else ()
    require(type(data.get("cases")) is list and len(data["cases"]) == len(modes))
    rebuilt = []
    for case, mode in zip(data["cases"], modes, strict=True):
        require(type(case) is dict and type(case.get("pairs")) is list)
        rows = case["pairs"]
        require(len(rows) == WARMUP + PAIRS)
        for i, row in enumerate(rows):
            require(
                type(row) is dict
                and set(row)
                == {"exact", "rng_equal", "warmup", "order", *TIMES, "extra_peak_mib"}
            )
            require(
                row["exact"] is True
                and row["rng_equal"] is True
                and row["warmup"] is (i < WARMUP)
            )
            require(row["order"] == list(ARMS if i % 2 == 0 else ARMS[::-1]))
            for k in (*TIMES, "extra_peak_mib"):
                require(type(row[k]) is dict and set(row[k]) == set(ARMS))
                for v in row[k].values():
                    require(type(v) is float and math.isfinite(v))
                    require(
                        v == 0 if mode == "no_grad" and k == "backward_ms" else v > 0
                    )
            for a in ARMS:
                require(576 <= row["extra_peak_mib"][a] < 60 * 1024)
                require(
                    math.isclose(
                        row["total_ms"][a],
                        row["forward_ms"][a] + row["backward_ms"][a],
                        abs_tol=0.002,
                        rel_tol=1e-5,
                    )
                )
        rebuilt.append(dict(**mode_info(mode), pairs=rows, **summary(rows)))
    expected = dict(**header(), sweeps=sweeps, exact=passed, cases=rebuilt)
    require(
        json.dumps(expected, sort_keys=True)
        == json.dumps(data, sort_keys=True, allow_nan=False)
    )
    return passed


def native(a, b):
    from torch.nn import functional as F

    return F.silu(a) * b


def step(fn, mode, data, events=None):
    import torch
    from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

    a, b, dy = data
    calls = 0

    def operation(x, y):
        nonlocal calls
        calls += 1
        return fn(x, y)

    if events:
        events[0].record()
    with torch.set_grad_enabled(mode != "no_grad"):
        if mode == "checkpoint":
            with set_checkpoint_early_stop(False):
                y = checkpoint(operation, a, b, use_reentrant=False)
        else:
            y = operation(a, b)
    if events:
        events[1].record()
    grads = ()
    if mode != "no_grad":
        grads = torch.autograd.grad(y, (a, b), dy)
        if events:
            events[2].record()
    require(calls == (2 if mode == "checkpoint" else 1))
    outputs = (y.detach(), *grads)
    tensors = (*data, *outputs)
    require(
        all(
            t.shape == a.shape and t.dtype == torch.bfloat16 and t.is_contiguous()
            for t in tensors
        )
    )
    require(len({t.untyped_storage().data_ptr() for t in tensors}) == len(tensors))
    return outputs


def sweeps(fn, device):
    import torch

    bits = torch.arange(-32768, 32768, dtype=torch.int32, device=device)
    a = bits.to(torch.int16).view(torch.bfloat16)
    a = a[torch.isfinite(a)].requires_grad_()
    require(a.numel() == FINITE)
    rows = {}
    for label in SWEEPS:
        fill = torch.ones_like if label == "unit" else torch.randn_like
        data = (a, fill(a).requires_grad_(), fill(a))
        saved = tuple(t.detach().clone() for t in data)
        base = step(native, "plain", data)
        trial = step(fn, "plain", data)
        same(saved, data)
        rows[label] = {
            k: int((x.view(torch.int16) != y.view(torch.int16)).sum().item())
            for k, x, y in zip(FIELDS, base, trial, strict=True)
        }
    return rows


def measure(fn, mode):
    import torch

    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    pairs = []
    for i in range(WARMUP + PAIRS):
        # Regenerate all three operands between pairs, outside the event window.
        data = tuple(
            torch.randn(SHAPE, device="cuda", dtype=torch.bfloat16, requires_grad=j < 2)
            for j in range(3)
        )
        saved = tuple(t.detach().clone() for t in data)
        before = state(True)
        order = list(ARMS if i % 2 == 0 else ARMS[::-1])
        row = dict(order=order, warmup=i < WARMUP)
        results = []
        for arm in order:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            results.append(step(native if arm == "native" else fn, mode, data, events))
            start, middle, end = events
            if mode == "no_grad":
                end = middle
            end.synchronize()
            for k, v in dict(
                forward_ms=start.elapsed_time(middle),
                backward_ms=0.0 if end is middle else middle.elapsed_time(end),
                total_ms=start.elapsed_time(end),
                extra_peak_mib=(torch.cuda.max_memory_allocated() - base) / 2**20,
            ).items():
                row.setdefault(k, {})[arm] = v
            same(saved, data)
            same(before, state(True))
        same(*results)
        require(all(torch.isfinite(x).all().item() for x in results[0]))
        row.update(exact=True, rng_equal=True)
        pairs.append(row)
        del results, data, saved
    return dict(**mode_info(mode), pairs=pairs, **summary(pairs))


def run():
    import torch

    from scripts.openbind.profiling.gate_bf16 import gate_bf16, gate_bf16_vector

    torch.cuda.set_device(0)
    require(
        torch.cuda.get_device_name(0) == H100
        and torch.cuda.get_device_capability() == (9, 0)
    )
    require(torch.__version__ == header()["torch"])
    torch.manual_seed(42)
    rows = sweeps(gate_bf16_vector, "cuda")
    passed = not any(n for row in rows.values() for n in row.values())
    result = dict(
        **header(),
        sweeps=rows,
        exact=passed,
        cases=[measure(gate_bf16, m) for m in MODES] if passed else [],
    )
    validate(result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
