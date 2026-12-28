"""Factorial 48-block H100 comparison on synthetic 768-token inputs only.

Reuse the stack timer and dispatch checks. Each timed quartet places every
arm in each slot once. All twelve directed transitions within rounds occur
once per quartet. Charge the routing guards to the arms using them.
"""

import json
import math
import signal
import sys
from collections import Counter
from contextlib import contextmanager
from functools import partial
from statistics import median
from unittest.mock import patch

from scripts.openbind.profiling import tpf_joint_timing as attention
from scripts.openbind.profiling import tpf_stack as base
from scripts.openbind.profiling.tpf_stack import exact, require

ATTENTION_PINS = {
    "forward": "303f7585d66b8cac37f076e978adc3dfec61c4ef3e61a7410e72063489075ff6",
    "backward": "9ddec9c1a5e04feaef85344060de03155969e632e0be06fdae561d405d25cfaa",
}
META = dict(
    base.META,
    attention="installed or width-32 trial",
    attention_text_sha256=ATTENTION_PINS,
    attention_build_job=9556,
    warmup_rounds=2,
)
del META["warmup_pairs"]
ARMS = ("installed", "attention", "projections", "both")
SQUARE = tuple(tuple(ARMS[(i + j) % 4] for j in (0, 1, 3, 2)) for i in range(4))
ORDERS = (ARMS, ARMS[::-1], *SQUARE, *reversed(SQUARE), *SQUARE, *reversed(SQUARE))
COMPARISONS = ((0, 1), (0, 2), (0, 3), (1, 3), (2, 3))
PROJECT = base.dispatch


def coverage(arm):
    require(arm in ARMS)
    attn = arm in ("attention", "both")
    key = "projections" if arm in ("projections", "both") else "installed"
    return dict(
        base.coverage(key),
        attention_forward=192 if attn else 0,
        attention_backward=96 if attn else 0,
    )


@contextmanager
def dispatch(stack, calls, modules, arm, *, check=None):
    """Installed comparisons go through neither of the optional hooks."""
    if check:
        require(check in ARMS[1:] and arm in base.ARMS)
        if arm == base.ARMS[1]:
            arm = check
    key = "projections" if arm in ("projections", "both") else "installed"
    hook = None
    if arm in ("attention", "both"):
        hook = attention.install(stack, joint=True)
    try:
        with PROJECT(stack, calls, modules, key):
            yield
        if hook:
            p = hook.probe
            require(
                not (p.closed or p.failed or p.busy)
                and p._compare_call is hook.dispatch
                and not any(p.counts.values())
                and len(p.hooks) == 3
                and all(getattr(m, k, None) is h for m, k, h in p.hooks)
            )
            exact(
                hook.counts,
                dict(
                    forward=192,
                    backward=96,
                    stock16_forward=0,
                    stock16_backward=0,
                    joint_forward=192,
                    joint_backward=96,
                ),
            )
        calls["attention_forward"] = hook.counts["joint_forward"] if hook else 0
        calls["attention_backward"] = hook.counts["joint_backward"] if hook else 0
        exact(dict(calls), coverage(arm))
    finally:
        if hook:
            hook.remove()


def summarize(checks, samples):
    rows = samples[META["warmup_rounds"] :]
    medians = {}
    for arm in ARMS:
        xs = [r[arm] for r in rows]
        medians[arm] = dict(
            **{k: median(x[k] for x in xs) for k in base.TIMES},
            peak_mib=max(x["peak_mib"] for x in xs),
            counter_w=sum(x["energy_mj"] for x in xs) / sum(x["energy_ms"] for x in xs),
            median_end_activity=median(x["activity_pct"] for x in xs),
        )
    effects = {}
    for i, j in COMPARISONS:
        a, b = ARMS[i], ARMS[j]
        dt = [r[a]["wall_ms"] - r[b]["wall_ms"] for r in rows]
        first = [r["order"].index(a) < r["order"].index(b) for r in rows]
        omit = [median(dt[:k] + dt[k + 4 :]) for k in range(0, len(dt), 4)]
        effects[a + "_to_" + b] = dict(
            median_saved_ms=median(dt),
            less_time_pct=100 * (1 - medians[b]["wall_ms"] / medians[a]["wall_ms"]),
            faster_rounds=sum(x > 0 for x in dt),
            by_first_ms={
                k: median(d for d, f in zip(dt, first, strict=True) if f == (k == a))
                for k in (a, b)
            },
            omit_quartet_ms=[min(omit), max(omit)],
        )
    # Positive interaction means more time saved than the sum of separate changes.
    interaction = [
        r["attention"]["wall_ms"]
        + r["projections"]["wall_ms"]
        - r["installed"]["wall_ms"]
        - r["both"]["wall_ms"]
        for r in rows
    ]
    within = {}
    for arm in ARMS[1:]:
        within[arm] = all(
            max(c[arm][part]["max_relative_l2"] for c in checks[arm])
            <= max(c["repeat"][part]["max_relative_l2"] for c in checks[arm])
            for part in ("inputs", "parameters")
        )
    return dict(
        medians=medians,
        effects=effects,
        median_interaction_ms=median(interaction),
        within_repeat_max=within,
    )


def validate(data):
    require(
        type(data) is dict
        and data.keys() == META.keys() | {"checks", "samples", "summary"}
    )
    exact({k: data[k] for k in META}, META)
    checks, rows = data["checks"], data["samples"]
    require(type(checks) is dict and checks.keys() == set(ARMS[1:]))
    for arm, group in checks.items():
        require(type(group) is list and len(group) == len(base.CHECKS))
        for i, row in enumerate(group):
            require(type(row) is dict and {arm, "repeat"} <= row.keys())
            exact(
                {k: v for k, v in row.items() if k not in (arm, "repeat")},
                dict(
                    seed=base.CHECKS[i],
                    valid_tokens=767 - i,
                    rng_equal=True,
                    inputs_unchanged=True,
                    replay_order=True,
                ),
            )
            for mode in (arm, "repeat"):
                errors = row[mode]
                limits = dict(outputs=0, inputs=2, parameters=2736)
                require(type(errors) is dict and errors.keys() == limits.keys())
                for part, limit in limits.items():
                    e = errors[part]
                    require(
                        type(e) is dict and e.keys() == {"different", "max_relative_l2"}
                    )
                    n, d = e["different"], e["max_relative_l2"]
                    require(
                        type(n) is int
                        and 0 <= n <= limit
                        and type(d) in (int, float)
                        and math.isfinite(d)
                        and d >= 0
                        and (n or d == 0)
                    )
    require(type(rows) is list and len(rows) == len(ORDERS))
    for i, r in enumerate(rows):
        require(
            type(r) is dict and r.keys() == {"order", "seed", "valid_tokens", *ARMS}
        )
        exact(
            [r["order"], r["seed"], r["valid_tokens"]],
            [list(ORDERS[i]), 201 + i, 767 - i],
        )
        for arm in ARMS:
            v = r[arm]
            keys = {
                *base.TIMES,
                "peak_mib",
                "sm_mhz",
                "activity_pct",
                "memory_activity_pct",
                "limit_w",
                "energy_ms",
                "energy_mj",
            }
            require(type(v) is dict and v.keys() == keys | {"dispatch"})
            exact(v["dispatch"], coverage(arm))
            require(
                all(type(v[k]) in (int, float) and math.isfinite(v[k]) for k in keys)
            )
            require(
                all(0 < v[k] < 900000 for k in base.TIMES)
                and v["forward_ms"] + v["backward_ms"] <= v["wall_ms"] * 1.02 + 1
                and 0 < v["peak_mib"] <= base.base.MAX_MIB
                and 0 < v["sm_mhz"] < 5000
                and v["limit_w"] == 700
                and 0 <= v["activity_pct"] <= 100
                and 0 <= v["memory_activity_pct"] <= 100
                and 0 < v["energy_ms"] - v["wall_ms"] < 125
                and 0 < v["energy_mj"] <= 1.2 * v["limit_w"] * v["energy_ms"]
            )
    exact(data["summary"], summarize(checks, rows))
    return data


def run():
    import pynvml as nv
    import torch

    from openfold3.entry_points.import_utils import _configure_torch_backend
    from scripts.openbind import turbo
    from scripts.openbind.profiling import tpf_joint_build as builder

    _configure_torch_backend()
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(
        base.base.MAX_MIB * 2**20 / props.total_memory, 0
    )
    torch.set_float32_matmul_precision("high")
    modules = base.build.load(expected=base.PINS)
    manifest = builder._private(None) / "build.json"
    receipt = json.loads(manifest.read_bytes(), object_pairs_hook=base.build._unique)
    builder.validate(receipt["receipt"], ATTENTION_PINS)
    torch.manual_seed(42)
    stack = base.base.build(True)
    stack.blocks_per_ckpt = 1
    params = tuple(stack.parameters())
    require(len(params) == META["parameter_gradients"])
    calls = Counter()
    turbo.install(stack, "turbo", lambda name: calls.update([name]))
    nv.nvmlInit()
    try:
        device = base.power.assigned(nv, props.uuid)
        checks = {}
        args = (torch, stack, params, calls, modules)
        for arm in ARMS[1:]:
            with patch.object(base, "dispatch", partial(dispatch, check=arm)):
                checks[arm] = [
                    base.inspect_pass(*args, i) for i in range(len(base.CHECKS))
                ]
            for c in checks[arm]:
                c[arm] = c.pop("projections")
        with patch.multiple(base, dispatch=dispatch, ORDERS=ORDERS):
            rows = base.timed(*args, nv, device)
    finally:
        nv.nvmlShutdown()
    return validate(
        dict(**META, checks=checks, samples=rows, summary=summarize(checks, rows))
    )


if __name__ == "__main__":
    signal.alarm(600)
    try:
        print(json.dumps(run(), allow_nan=False), flush=True)
    except Exception as exc:
        frame, lines = exc.__traceback__, []
        while frame:
            if frame.tb_frame.f_globals.get("__file__") == __file__:
                lines.append(str(frame.tb_lineno))
            frame = frame.tb_next
        print(
            "Combined benchmark failed",
            type(exc).__name__,
            "/".join(lines),
            file=sys.stderr,
        )
        raise SystemExit(1) from None
