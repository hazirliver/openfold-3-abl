"""Synthetic BF16 multiply and residual addition, including row-shared dropout.

Use --hopper --tokens 768 for CUDA event timing. With no flags, check a small
CPU simulation. Checkpoint timings force a full replay of the isolated operation.
Autograd dispatch gaps can contribute to the observed CUDA event intervals.
"""

import argparse
import json
import math
from statistics import median

ARMS = ("native", "fused")
LAYOUTS = ("dense", "transposed")
MODES = ("no_grad", "plain", "checkpoint")
WARMUP, PAIRS = 4, 20
TIMES = ("forward_ms", "backward_ms", "total_ms")
H100 = "NVIDIA H100 80GB HBM3"


def require(ok):
    if not ok:
        raise ValueError("Inconsistent BF16 residual probe")


def metadata(tokens=768, device=H100, version="2.10.0+cu128"):
    return dict(
        scope="synthetic row-shared dropout and BF16 residual",
        tokens=tokens,
        device=device,
        torch=version,
        seed=42,
        simulated=device == "cpu",
        dropout=0.25,
        mask_shape=[1, 1, tokens, 128],
        shape=[1, tokens, tokens, 128],
        use_reentrant=False,
        checkpoint_early_stop=False,
    )


def case_metadata(n, layout, mode):
    dense = [n * n * 128, n * 128, 128, 1]
    stride = dense if layout == "dense" else [dense[0], 128, n * 128, 1]
    return dict(
        mode=mode,
        layout=layout,
        update_stride=dense,
        residual_stride=stride,
        output_stride=stride,
        upstream_stride=None if mode == "no_grad" else stride,
        checks=dict(
            calls_per_arm=2 if mode == "checkpoint" else 1,
            exact=True,
            gradients=0 if mode == "no_grad" else 2,
            inputs_unchanged=True,
            rng_equal=True,
            finite=True,
        ),
    )


def summary(pairs):
    measured = pairs[WARMUP:]
    delta = [p["total_ms"]["native"] - p["total_ms"]["fused"] for p in measured]
    return dict(
        median_ms={
            k: {a: median(p[k][a] for p in measured) for a in ARMS} for k in TIMES
        },
        median_paired_saved_ms=median(delta),
        wins=sum(d > 0 for d in delta),
        max_extra_peak_mib={
            a: max(p["extra_peak_mib"][a] for p in measured) for a in ARMS
        },
    )


def validate(report, tokens=768):
    """Verify the complete H100 receipt offline, including summary arithmetic."""
    require(type(tokens) is int and tokens == 768)
    require(type(report) is dict and type(report.get("cases")) is list)
    cases = report["cases"]
    expected = [(layout, mode) for layout in LAYOUTS for mode in MODES]
    require(len(cases) == len(expected))
    rebuilt = []
    for case, (layout, mode) in zip(cases, expected, strict=True):
        require(type(case) is dict and type(case.get("pairs")) is list)
        pairs = case["pairs"]
        require(len(pairs) == WARMUP + PAIRS)
        for i, p in enumerate(pairs):
            require(type(p) is dict)
            require(
                set(p)
                == {"order", "warmup", "exact", "rng_equal", *TIMES, "extra_peak_mib"}
            )
            require(p["order"] == list(ARMS if i % 2 == 0 else ARMS[::-1]))
            require(p["warmup"] is (i < WARMUP))
            require(p["exact"] is True and p["rng_equal"] is True)
            for key in (*TIMES, "extra_peak_mib"):
                require(type(p[key]) is dict and set(p[key]) == set(ARMS))
                for value in p[key].values():
                    require(type(value) is float and math.isfinite(value))
                    if key == "backward_ms" and mode == "no_grad":
                        require(value == 0)
                    else:
                        require(value > 0)
            for arm in ARMS:
                require(p["extra_peak_mib"][arm] < 60 * 1024)
                require(
                    math.isclose(
                        p["total_ms"][arm],
                        p["forward_ms"][arm] + p["backward_ms"][arm],
                        rel_tol=1e-5,
                        abs_tol=0.002,
                    )
                )
        rebuilt.append(
            dict(**case_metadata(tokens, layout, mode), pairs=pairs, **summary(pairs))
        )
    # JSON equality also distinguishes flags from integer counts.
    require(
        json.dumps(report, sort_keys=True, allow_nan=False)
        == json.dumps(dict(**metadata(), cases=rebuilt), sort_keys=True)
    )


def state(gpu):
    import torch

    return (torch.get_rng_state(), torch.cuda.get_rng_state() if gpu else None)


def restore(saved):
    import torch

    torch.set_rng_state(saved[0])
    if saved[1] is not None:
        torch.cuda.set_rng_state(saved[1])


def same(a, b):
    import torch

    require(len(a) == len(b))
    for x, y in zip(a, b, strict=True):
        if x is None:
            require(y is None)
            continue
        require(y is not None and x.dtype == y.dtype and x.stride() == y.stride())
        # Compare storage bits even for negative zero.
        require(torch.equal(x.detach().view(torch.int16), y.detach().view(torch.int16)))


def step(arm, mode, data, dropout, events=None, masks=None):
    import torch
    from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

    from scripts.openbind.profiling.residual_bf16 import residual_bf16

    residual, update, upstream = data

    def forward(x, u):
        # The same new_ones and nn.Dropout as DropoutRowwise, shared on axis -3.
        mask = dropout(u.new_ones((1, 1, u.size(2), 128)))
        if masks is not None:
            masks.append(mask)
        return x + u * mask if arm == "native" else residual_bf16(x, u, mask)

    if events:
        events[0].record()
    with torch.set_grad_enabled(mode != "no_grad"):
        if mode == "checkpoint":
            # The benchmark ends immediately after the addition. Without full
            # replay, early stopping can skip the add in only one of the arms.
            with set_checkpoint_early_stop(False):
                y = checkpoint(forward, residual, update, use_reentrant=False)
        else:
            y = forward(residual, update)
    if events:
        events[1].record()
    grads = ()
    if mode != "no_grad":
        grads = torch.autograd.grad(y, (residual, update), upstream)
        if events:
            events[2].record()
    return (y.detach(), *grads)


def check(mode, data, dropout):
    import torch

    x, u, dy = data
    copies = tuple(v.detach().clone() for v in data)
    initial = state(x.is_cuda)
    # One shared random draw must advance the RNG once, even with recomputation.
    mask = dropout(u.new_ones((1, 1, u.size(2), 128)))
    final = state(x.is_cuda)
    require(not torch.equal(initial[int(x.is_cuda)], final[int(x.is_cuda)]))
    require(0 < torch.count_nonzero(mask).item() < mask.numel())
    expected = (x.detach() + u.detach() * mask,)
    if mode != "no_grad":
        expected += (dy, dy * mask)
    require(all(torch.isfinite(v).all().item() for v in expected))
    require(expected[0].stride() == x.stride())
    for arm in ARMS:
        restore(initial)
        masks = []
        result = step(arm, mode, data, dropout, masks=masks)
        same(masks, [mask] * (2 if mode == "checkpoint" else 1))
        same(expected, result)
        same(copies, data)
        same(final, state(x.is_cuda))


def measure(mode, data, dropout):
    import torch

    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    pairs = []
    for i in range(WARMUP + PAIRS):
        order = list(ARMS if i % 2 == 0 else ARMS[::-1])
        row = dict(order=order, warmup=i < WARMUP)
        initial = state(True)
        results, states = [], []
        for arm in order:
            restore(initial)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            results.append(step(arm, mode, data, dropout, events))
            start, middle, end = events
            if mode == "no_grad":
                end = middle
            end.synchronize()
            states.append(state(True))
            metrics = dict(
                forward_ms=start.elapsed_time(middle),
                backward_ms=0.0 if end is middle else middle.elapsed_time(end),
                total_ms=start.elapsed_time(end),
                extra_peak_mib=(torch.cuda.max_memory_allocated() - base) / 2**20,
            )
            for key, value in metrics.items():
                row.setdefault(key, {})[arm] = value
        same(*states)
        same(*results)
        row.update(exact=True, rng_equal=True)
        pairs.append(row)
    return pairs


def run(gpu=False, tokens=16):
    import torch

    if gpu:
        torch.cuda.set_device(0)
        require(tokens == 768 and torch.cuda.get_device_capability(0) == (9, 0))
        require(torch.cuda.get_device_name(0) == H100)
    else:
        require(tokens == 16)
    device = "cuda" if gpu else "cpu"
    torch.manual_seed(42)
    dropout = torch.nn.Dropout(0.25).train()
    cases = []
    for layout in LAYOUTS:
        x = torch.randn(1, tokens, tokens, 128, dtype=torch.bfloat16, device=device)
        u = torch.randn_like(x, requires_grad=True)
        if layout == "transposed":
            x = x.transpose(1, 2)
        data = (x.requires_grad_(), u, torch.randn_like(x))
        for mode in MODES:
            check(mode, data, dropout)
            case = case_metadata(tokens, layout, mode)
            if gpu:
                pairs = measure(mode, data, dropout)
                case.update(pairs=pairs, **summary(pairs))
            cases.append(case)
    report = dict(
        **metadata(tokens, H100 if gpu else "cpu", str(torch.__version__)), cases=cases
    )
    if gpu:
        validate(report, tokens)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true")
    parser.add_argument("--tokens", type=int, choices=[768])
    args = parser.parse_args()
    if args.tokens and not args.hopper:
        parser.error("--tokens requires --hopper")
    print(json.dumps(run(args.hopper, 768 if args.hopper else 16), allow_nan=False))


if __name__ == "__main__":
    main()
