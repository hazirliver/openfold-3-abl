"""Screen non-reentrant checkpoint grouping in the final PairFormer pass.

Use --hopper --tokens 384 for the isolated cuEq screen. No flags run a small
native CPU rehearsal without timings. The GPU test includes checkpoint replay
and all input and parameter gradients, with no optimizer or distributed work.
"""

import argparse
import itertools
import json
import math
from collections import Counter
from contextlib import ExitStack
from statistics import median
from time import perf_counter
from unittest.mock import patch

ARMS = ("1", "2", "4")
ORDERS = tuple(itertools.permutations(ARMS))
WARMUP = 2
MAX_MIB = 60 * 1024
MEASURES = (
    "wall_ms",
    "forward_host_ms",
    "forward_cuda_ms",
    "backward_cuda_ms",
    "extra_peak_mib",
)


def require(test):
    if not test:
        raise ValueError("Inconsistent PairFormer checkpoint probe")


def summary(samples):
    measured = samples[WARMUP:]
    return dict(
        median_wall_ms={k: median(row["wall_ms"][k] for row in measured) for k in ARMS},
        median_paired_saved_ms={
            k: median(row["wall_ms"]["1"] - row["wall_ms"][k] for row in measured)
            for k in ARMS[1:]
        },
        max_extra_peak_mib={
            k: max(row["extra_peak_mib"][k] for row in measured) for k in ARMS
        },
    )


def metadata():
    return dict(
        scope="synthetic PairFormer checkpoint groups",
        device="NVIDIA H100 80GB HBM3",
        torch="2.10.0+cu128",
        tokens=384,
        blocks=48,
        parameter_gradients=2736,
        matmul="high",
        autocast="bfloat16",
        residual_inputs="float32",
        dropout=0.25,
        use_reentrant=False,
    )


def orders():
    return [ORDERS[0], ORDERS[-1], *ORDERS, *reversed(ORDERS)]


def validate(report):
    """Strictly validate the single H100 record without importing Torch.

    Finite discrepancies are results, even when they falsify parity. Report
    repeated-stock drift separately from the two grouping comparisons.
    """

    def exact(obj, fields):
        require(type(obj) is dict and obj.keys() == fields.keys())
        for key, value in fields.items():
            require(type(obj[key]) is type(value) and obj[key] == value)

    def number(x):
        return type(x) in (int, float) and math.isfinite(x)

    expected = metadata()
    require(type(report) is dict)
    require(
        report.keys()
        == expected.keys()
        | {
            "checks",
            "samples",
            "median_wall_ms",
            "median_paired_saved_ms",
            "max_extra_peak_mib",
        }
    )
    exact({k: report[k] for k in expected}, expected)
    checks = report["checks"]
    require(type(checks) is list and len(checks) == 2)
    for i, check in enumerate(checks):
        require(type(check) is dict and "comparisons" in check)
        exact(
            {k: v for k, v in check.items() if k != "comparisons"},
            dict(
                seed=101 + i,
                valid_tokens=383 - i,
                rng_equal=True,
                inputs_unchanged=True,
                replay_order_verified=True,
                cueq_attention=192,
                cueq_multiply=192,
            ),
        )
        comparisons = check["comparisons"]
        require(
            type(comparisons) is dict and comparisons.keys() == {"repeat", "2", "4"}
        )
        for parts in comparisons.values():
            sizes = dict(outputs=2, inputs=2, parameters=2736)
            require(type(parts) is dict and parts.keys() == sizes.keys())
            for name, size in sizes.items():
                result = parts[name]
                require(
                    type(result) is dict
                    and result.keys() == {"different", "max_relative_l2"}
                )
                count, error = result["different"], result["max_relative_l2"]
                require(type(count) is int and 0 <= count <= size)
                require(number(error) and error >= 0 and (count or error == 0))
    samples = report["samples"]
    require(type(samples) is list and len(samples) == len(orders()))
    for i, (order, row) in enumerate(zip(orders(), samples, strict=True)):
        require(
            type(row) is dict
            and row.keys()
            == set(MEASURES) | {"order", "warmup", "seed", "valid_tokens"}
        )
        require(row["order"] == list(order) and row["warmup"] is (i < WARMUP))
        require(type(row["seed"]) is int and row["seed"] == 201 + i)
        require(type(row["valid_tokens"]) is int and row["valid_tokens"] == 383 - i)
        for key in MEASURES:
            require(type(row[key]) is dict and row[key].keys() == set(ARMS))
            require(all(number(v) and v > 0 for v in row[key].values()))
        for k in ARMS:
            require(row["forward_host_ms"][k] <= row["wall_ms"][k])
            require(row["extra_peak_mib"][k] <= MAX_MIB)
    for key, values in summary(samples).items():
        exact(report[key], values)
    return report


def build(gpu):
    import torch

    from openfold3.core.model.latent.pairformer import PairFormerStack
    from openfold3.projects.of3_all_atom.config.model_config import model_config

    config = dict(model_config.architecture.pairformer)
    if not gpu:
        config.update(
            no_blocks=4,
            c_s=8,
            c_z=4,
            c_hidden_pair_bias=4,
            no_heads_pair_bias=2,
            c_hidden_mul=4,
            c_hidden_pair_att=2,
            no_heads_pair=2,
            transition_n=2,
        )
    require(config["pair_dropout"] == 0.25 and config["use_reentrant"] is False)
    require(config["no_blocks"] == (48 if gpu else 4))
    require((config["c_s"], config["c_z"]) == ((384, 128) if gpu else (8, 4)))
    # The probe supplies all weights, including normally zero output projections.
    # Avoid generating then throwing away the default large SciPy samples.
    with (
        torch.device("meta"),
        patch(
            "openfold3.core.model.primitives.initialization.trunc_normal_init_",
            new=lambda *a, **kw: None,
        ),
    ):
        stack = PairFormerStack(**config)
    stack.to_empty(device="cuda" if gpu else "cpu").train()
    require(not list(stack.buffers()))
    with torch.no_grad():
        for name, p in stack.named_parameters():
            if p.ndim == 2:
                p.normal_(std=0.5 / math.sqrt(p.shape[1]))
            elif name.endswith(".weight"):
                p.fill_(1)
            else:
                p.zero_()
    require(len(tuple(stack.parameters())) == len(stack.blocks) * 57)
    return stack


def draw(gpu, seed, pad):
    import torch

    device = "cuda" if gpu else "cpu"
    n, cs, cz = (384, 384, 128) if gpu else (8, 8, 4)
    generator = torch.Generator(device=device).manual_seed(seed)

    def random(*shape):
        return torch.randn(
            *shape, device=device, dtype=torch.float32, generator=generator
        )

    s = random(1, n, cs).requires_grad_()
    z = random(1, n, n, cz).requires_grad_()
    mask = torch.ones(1, n, device=device)
    mask[:, -pad:] = 0
    pair = mask[:, :, None] * mask[:, None, :]
    upstream = random(*s.shape) * mask[..., None], random(*z.shape) * pair[..., None]
    return (s, z, mask, pair), upstream


def forward(stack, tensors, k):
    import torch

    gpu = tensors[0].is_cuda
    stack.blocks_per_ckpt = int(k)
    with torch.autocast("cuda", torch.bfloat16, enabled=gpu):
        return stack(*tensors, use_cueq_triangle_kernels=gpu)


def inspected(stack, tensors, upstream, params, k, seed):
    import torch

    from openfold3.core.model.layers import triangular_multiplicative_update as mult
    from openfold3.core.model.primitives import attention

    gpu = tensors[0].is_cuda
    calls = Counter()
    order = []

    def counted(fn, name):
        # A mock with call history would retain large recomputed activations.
        def run(*args, **kwargs):
            calls[name] += 1
            return fn(*args, **kwargs)

        return run

    def rng():
        return [torch.get_rng_state()] + ([torch.cuda.get_rng_state()] if gpu else [])

    def same(a, b):
        return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))

    saved = [x.detach().clone() for x in (*tensors, *upstream)]
    with ExitStack() as hooks:
        for i, block in enumerate(stack.blocks):
            hook = block.register_forward_pre_hook(lambda *_args, i=i: order.append(i))
            hooks.callback(hook.remove)
        if gpu:
            for module, attr, key in (
                (attention, "_cueq_triangle_attn", "cueq_attention"),
                (mult, "_cueq_triangle_mult", "cueq_multiply"),
            ):
                hooks.enter_context(
                    patch.object(module, attr, counted(getattr(module, attr), key))
                )
        torch.manual_seed(seed)
        before = rng()
        out = forward(stack, tensors, k)
        after = rng()
        require(not torch.equal(before[-1], after[-1]))
        grads = torch.autograd.grad(out, (*tensors[:2], *params), upstream)
        require(same(after, rng()) and same(saved, (*tensors, *upstream)))
    n, size = len(stack.blocks), int(k)
    expected = list(range(n))
    for start in reversed(range(0, n, size)):
        expected.extend(range(start, start + size))
    require(order == expected)
    dispatch = dict(
        cueq_attention=calls["cueq_attention"], cueq_multiply=calls["cueq_multiply"]
    )
    require(all(v == (4 * n if gpu else 0) for v in dispatch.values()))
    return (*[x.detach() for x in out], *grads), after, dispatch


def compare(reference, result):
    import torch

    def part(left, right):
        different, worst = 0, 0.0
        for a, b in zip(left, right, strict=True):
            require(a.shape == b.shape and a.dtype == b.dtype)
            require(torch.isfinite(a).all() and torch.isfinite(b).all())
            aa, bb = (t.contiguous().view(torch.uint8) for t in (a, b))
            if not torch.equal(aa, bb):
                different += 1
                delta = (a.float() - b.float()).norm() / a.float().norm().clamp_min(
                    1e-12
                )
                require(math.isfinite(delta.item()))
                worst = max(worst, delta.item())
        return dict(different=different, max_relative_l2=worst)

    return dict(
        outputs=part(reference[:2], result[:2]),
        inputs=part(reference[2:4], result[2:4]),
        parameters=part(reference[4:], result[4:]),
    )


def check(stack, params, gpu, i):
    import torch

    seed = 101 + i
    data, upstream = draw(gpu, seed, i + 1)
    ref, states, dispatch = inspected(stack, data, upstream, params, "1", seed)
    require(all(torch.count_nonzero(x) for x in ref[:4]))
    comparisons = {}
    for k in ARMS:
        values, actual, calls = inspected(stack, data, upstream, params, k, seed)
        require(calls == dispatch)
        require(all(torch.equal(x, y) for x, y in zip(states, actual, strict=True)))
        comparisons["repeat" if k == "1" else k] = compare(ref, values)
        del values
    return dict(
        seed=seed,
        valid_tokens=data[0].shape[1] - i - 1,
        rng_equal=True,
        inputs_unchanged=True,
        replay_order_verified=True,
        comparisons=comparisons,
        **dispatch,
    )


def measure(stack, params):
    import torch

    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for event in events:
        event.record()
    rows = []
    for i, order in enumerate(orders()):
        seed = 201 + i
        data, upstream = draw(True, seed, i + 1)
        targets = (*data[:2], *params)
        row = dict(
            seed=seed, valid_tokens=383 - i, order=list(order), warmup=i < WARMUP
        )
        row.update({field: {} for field in MEASURES})
        for k in order:
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = perf_counter()
            events[0].record()
            outputs = forward(stack, data, k)
            submitted = perf_counter()
            events[1].record()
            grads = torch.autograd.grad(outputs, targets, upstream)
            events[2].record()
            torch.cuda.synchronize()
            row["wall_ms"][k] = 1000 * (perf_counter() - start)
            row["forward_host_ms"][k] = 1000 * (submitted - start)
            row["forward_cuda_ms"][k] = events[0].elapsed_time(events[1])
            row["backward_cuda_ms"][k] = events[1].elapsed_time(events[2])
            row["extra_peak_mib"][k] = (
                torch.cuda.max_memory_allocated() - base
            ) / 2**20
            del outputs, grads
        rows.append(row)
    return rows


def run(gpu):
    import torch

    if gpu:
        from openfold3.entry_points.import_utils import _configure_torch_backend

        _configure_torch_backend()
        torch.cuda.set_device(0)
        require(torch.cuda.get_device_capability() == (9, 0))
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(MAX_MIB * 2**20 / total, 0)
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    stack = build(gpu)
    params = tuple(stack.parameters())
    checks = [check(stack, params, gpu, i) for i in range(2)]
    if not gpu:
        return dict(device="cpu", blocks=len(stack.blocks), checks=checks)
    rows = measure(stack, params)
    report = metadata()
    report.update(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        matmul=torch.get_float32_matmul_precision(),
        checks=checks,
        samples=rows,
        **summary(rows),
    )
    return validate(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true")
    parser.add_argument("--tokens", type=int, choices=(384,))
    args = parser.parse_args()
    if not args.hopper and args.tokens:
        parser.error("Use --tokens only with --hopper")
    import torch

    torch.set_num_threads(2)
    print(json.dumps(run(args.hopper), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
