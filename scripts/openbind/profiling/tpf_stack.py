"""Synthetic 768-token PairFormer benchmark against installed TurboPairFormer.

One checkpointed forward and backward through all 48 blocks. Both arms use
installed attention. Only the trial intercepts the two multiplication
projections. Build and import happen before the measurement. No optimizer,
recycling, input pipeline, gradient synchronization or biological inputs.
"""

import json
import math
import signal
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from statistics import median
from time import perf_counter_ns

from scripts.openbind.profiling import check_pair_groups as base
from scripts.openbind.profiling import check_shape_power as power
from scripts.openbind.profiling import tpf_tri_build as build
from scripts.openbind.profiling import tpf_tri_route as route

PINS = dict(
    input="702421ec70ce5674798e28ed4257ca18c549e22851f5acdb36ece24fe5790ce7",
    output="45ceaaf5a1b03b878c4fe7d1c571a45c6600b4484e00e9f855897dd83414dc94",
)
META = dict(
    crop=768,
    blocks=48,
    checkpoint_blocks=1,
    parameter_gradients=2736,
    attention="turbopairformer",
    package="0.1.3.post1",
    build_job=9711,
    text_sha256=PINS,
    matmul="high",
    autocast="bfloat16",
    dropout=0.25,
    gpu=power.GPU,
    torch=power.TORCH,
    warmup_pairs=2,
)
ARMS = ("installed", "projections")
ORDERS = (ARMS, ARMS[::-1]) + (ARMS, ARMS[::-1], ARMS[::-1], ARMS) * 4
TIMES = ("wall_ms", "forward_ms", "backward_ms")
CHECKS = (101, 102)


def require(ok):
    if not ok:
        raise ValueError("Invalid 48-block timing evidence")


def exact(a, b):
    require(
        json.dumps(a, sort_keys=True, allow_nan=False)
        == json.dumps(b, sort_keys=True, allow_nan=False)
    )


def coverage(arm):
    require(arm in ARMS)
    return dict(
        turbo_attention=192,
        turbo_trimul=192,
        projection_calls=192 if arm == ARMS[1] else 0,
    )


def summarize(checks, rows):
    timed = rows[META["warmup_pairs"] :]
    a, b = ARMS
    savings = [r[a]["wall_ms"] - r[b]["wall_ms"] for r in timed]
    by_first = {
        k: median(v for r, v in zip(timed, savings, strict=True) if r["order"][0] == k)
        for k in ARMS
    }
    arms = {}
    for arm in ARMS:
        samples = [r[arm] for r in timed]
        arms[arm] = dict(
            **{k: median(x[k] for x in samples) for k in TIMES},
            peak_mib=max(x["peak_mib"] for x in samples),
            counter_w=sum(x["energy_mj"] for x in samples)
            / sum(x["energy_ms"] for x in samples),
            median_end_activity=median(x["activity_pct"] for x in samples),
            median_end_clock=median(x["sm_mhz"] for x in samples),
        )
    within = all(
        max(c[b][k]["max_relative_l2"] for c in checks)
        <= max(c["repeat"][k]["max_relative_l2"] for c in checks)
        for k in ("inputs", "parameters")
    )
    return dict(
        medians=arms,
        median_saved_ms=median(savings),
        median_saved_ms_by_first=by_first,
        faster_pairs=sum(d > 0 for d in savings),
        less_time_pct=100 * (1 - arms[b]["wall_ms"] / arms[a]["wall_ms"]),
        within_repeat_max=within,
    )


def validate(row):
    require(
        type(row) is dict
        and row.keys() == META.keys() | {"checks", "samples", "summary"}
    )
    exact({k: row[k] for k in META}, META)
    checks, rows = row["checks"], row["samples"]
    require(type(checks) is list and len(checks) == len(CHECKS))
    for i, check in enumerate(checks):
        require(type(check) is dict and {"repeat", ARMS[1]} <= check.keys())
        exact(
            {k: v for k, v in check.items() if k not in ("repeat", ARMS[1])},
            dict(
                seed=CHECKS[i],
                valid_tokens=767 - i,
                rng_equal=True,
                inputs_unchanged=True,
                replay_order=True,
            ),
        )
        for name in ("repeat", ARMS[1]):
            parts = check[name]
            sizes = dict(outputs=0, inputs=2, parameters=2736)
            require(type(parts) is dict and parts.keys() == sizes.keys())
            for key, size in sizes.items():
                part = parts[key]
                require(
                    type(part) is dict
                    and part.keys() == {"different", "max_relative_l2"}
                )
                n, d = part["different"], part["max_relative_l2"]
                require(
                    type(n) is int
                    and 0 <= n <= size
                    and type(d) in (int, float)
                    and math.isfinite(d)
                    and d >= 0
                    and (n or d == 0)
                )
    require(type(rows) is list and len(rows) == len(ORDERS))
    for i, r in enumerate(rows):
        require(
            type(r) is dict and r.keys() == {"seed", "order", "valid_tokens", *ARMS}
        )
        exact(
            [r["order"], r["seed"], r["valid_tokens"]],
            [list(ORDERS[i]), 201 + i, 767 - i],
        )
        for k in ARMS:
            s = r[k]
            keys = {
                *TIMES,
                "peak_mib",
                "energy_ms",
                "energy_mj",
                "sm_mhz",
                "activity_pct",
                "memory_activity_pct",
                "limit_w",
            }
            require(type(s) is dict and s.keys() == keys | {"dispatch"})
            exact(s["dispatch"], coverage(k))
            require(
                all(type(s[m]) in (int, float) and math.isfinite(s[m]) for m in keys)
            )
            require(
                all(0 < s[m] < 900000 for m in TIMES)
                and s["forward_ms"] + s["backward_ms"] <= 1.02 * s["wall_ms"] + 1
                and 0 < s["peak_mib"] <= base.MAX_MIB
                and 0 < s["energy_ms"] - s["wall_ms"] < 125
                and 0 < s["energy_mj"] <= 1.2 * s["energy_ms"] * s["limit_w"]
                and s["limit_w"] == 700
                and 0 < s["sm_mhz"] < 5000
                and 0 <= s["activity_pct"] <= 100
                and 0 <= s["memory_activity_pct"] <= 100
            )
    exact(row["summary"], summarize(checks, rows))
    return row


def draw(torch, seed, pad):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=g, device="cuda", dtype=torch.float32)

    s = rand(1, 768, 384).requires_grad_()
    z = rand(1, 768, 768, 128).requires_grad_()
    mask = torch.ones(1, 768, device="cuda")
    mask[:, -pad:] = 0
    pair = mask[:, :, None] * mask[:, None, :]
    return (s, z, mask, pair), (
        rand(*s.shape) * mask[..., None],
        rand(*z.shape) * pair[..., None],
    )


@contextmanager
def dispatch(stack, calls, modules, arm):
    calls.clear()
    probe = None
    if arm == ARMS[1]:
        probe = route.install(stack, *modules, mode="joint")
    try:
        yield
        if probe:
            probe._active()
            # The training receipt includes other components and recycle passes.
            # This probe covers the 48 checkpointed blocks alone.
            counts = dict.fromkeys(route._counts(0, "joint"), 0)
            counts.update(forward=192, outgoing=96, backward=96, joint_forward=192)
            exact(probe.counts, counts)
            calls["projection_calls"] = probe.counts["joint_forward"]
        else:
            calls["projection_calls"] = 0
        exact(dict(calls), coverage(arm))
    finally:
        if probe:
            probe.remove()


def inspect_pass(torch, stack, params, calls, modules, i):
    seed = CHECKS[i]
    data, upstream = draw(torch, seed, i + 1)
    saved = [t.detach().clone() for t in (*data, *upstream)]
    targets = (*data[:2], *params)
    row = dict(seed=seed, valid_tokens=767 - i)

    def rng():
        return (torch.get_rng_state(), torch.cuda.get_rng_state())

    def same(xs, ys):
        require(all(torch.equal(x, y) for x, y in zip(xs, ys, strict=True)))

    with ExitStack() as cleanup:
        order = []
        for j, block in enumerate(stack.blocks):
            hook = block.register_forward_pre_hook(lambda *_, j=j: order.append(j))
            cleanup.callback(hook.remove)
        for key, arm in zip(("ref", "repeat", ARMS[1]), (ARMS[0], *ARMS), strict=True):
            order.clear()
            with dispatch(stack, calls, modules, arm):
                torch.manual_seed(seed)
                before = rng()
                with torch.autocast("cuda", torch.bfloat16):
                    out = stack(*data)
                after = rng()
                require(not torch.equal(before[1], after[1]))
                grad = torch.autograd.grad(out, targets, upstream)
                require(order == [*range(48), *reversed(range(48))])
                same(after, rng())
                same(saved, (*data, *upstream))
            values = (*[t.detach() for t in out], *grad)
            if key == "ref":
                reference, states = values, after
                require(all(torch.count_nonzero(t) for t in values[:4]))
            else:
                same(states, after)
                row[key] = base.compare(reference, values)
            del values, grad, out
    return dict(row, rng_equal=True, inputs_unchanged=True, replay_order=True)


def timed(torch, stack, params, calls, modules, nv, device):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for event in events:
        event.record()
    rows = []
    for i, order in enumerate(ORDERS):
        seed = 201 + i
        data, upstream = draw(torch, seed, i + 1)
        targets = (*data[:2], *params)
        row = dict(order=list(order), seed=seed, valid_tokens=767 - i)
        for arm in order:
            with dispatch(stack, calls, modules, arm):
                torch.manual_seed(seed)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0, e0 = power.energy(nv, device, perf_counter_ns)
                start = perf_counter_ns()
                events[0].record()
                with torch.autocast("cuda", torch.bfloat16):
                    out = stack(*data)
                events[1].record()
                grad = torch.autograd.grad(out, targets, upstream)
                events[2].record()
                torch.cuda.synchronize()
                end = perf_counter_ns()
                t1, e1 = power.energy(nv, device, perf_counter_ns)
            row[arm] = dict(
                wall_ms=(end - start) / 1e6,
                forward_ms=events[0].elapsed_time(events[1]),
                backward_ms=events[1].elapsed_time(events[2]),
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                energy_ms=(t1 - t0) / 1e6,
                energy_mj=e1 - e0,
                dispatch=dict(calls),
                **power.snapshot(nv, device),
            )
            del out, grad
        rows.append(row)
    return rows


def run():
    import pynvml as nv
    import torch

    from openfold3.entry_points.import_utils import _configure_torch_backend
    from scripts.openbind import turbo

    _configure_torch_backend()
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(
        base.MAX_MIB * 2**20 / props.total_memory, 0
    )
    torch.set_float32_matmul_precision("high")
    modules = build.load(expected=PINS)
    torch.manual_seed(42)
    stack = base.build(True)
    stack.blocks_per_ckpt = 1
    params = tuple(stack.parameters())
    require(len(params) == META["parameter_gradients"])
    calls = Counter()
    turbo.install(stack, "turbo", lambda name: calls.update([name]))
    nv.nvmlInit()
    try:
        device = power.assigned(nv, props.uuid)
        checks = [
            inspect_pass(torch, stack, params, calls, modules, i)
            for i in range(len(CHECKS))
        ]
        samples = timed(torch, stack, params, calls, modules, nv, device)
    finally:
        nv.nvmlShutdown()
    return validate(
        dict(**META, checks=checks, samples=samples, summary=summarize(checks, samples))
    )


if __name__ == "__main__":
    signal.alarm(800)
    try:
        print(json.dumps(run(), allow_nan=False), flush=True)
    except Exception as exc:
        frame, lines = exc.__traceback__, []
        while frame:
            if frame.tb_frame.f_globals.get("__file__") == __file__:
                lines.append(str(frame.tb_lineno))
            frame = frame.tb_next
        print(
            "Stack benchmark failed",
            type(exc).__name__,
            "/".join(lines),
            file=sys.stderr,
        )
        raise SystemExit(1) from None
