"""Validate a non-attention hopper_probe.sh result and export its study fields.

From the probe directory, run python3 -B - results-ID < hopper_checks.py.
Only Python's standard library is needed. The manifest binds the output to the
staged sources. Compare its digest with the local dry run for provenance.
"""

import hashlib
import itertools
import json
import math
import re
import sys
from pathlib import Path
from statistics import median

GPU = "NVIDIA H100 80GB HBM3"
TORCH = "2.10.0+cu128"
REPLAY = "check_rollout_bias.py check_rollout_replay.py rollout-graph.patch"
SOURCES = {
    "pair-dispatch": (
        "test_pair_norm_dispatch.py pair-norm.patch pair_norm.py pair_norm_staged.py"
    ),
    "pair-norm": "check_pair_norm.py pair_norm.py",
    "pair-bf16": "check_pair_norm.py pair_norm.py pair_norm_bf16.py",
    "pair-grad": (
        "check_pair_norm.py check_pair_grad.py pair_norm.py "
        "pair_norm_bf16.py pair_norm_grad.py"
    ),
    "group-index": "check_group_index.py group-index.patch",
    "loss-reuse": "check_loss_reuse.py loss-reuse.patch",
    "compile-restart": (
        "check_compile_restart.py check_loss_compile.py "
        "check_loss_reuse.py loss-reuse.patch"
    ),
    "loss-compile": "check_loss_compile.py check_loss_reuse.py loss-reuse.patch",
    "hybrid-attn": "check_hybrid_attn.py hybrid-attn.patch",
    "pair-swiglu": "check_pair_swiglu.py",
    "pair-groups": "check_pair_groups.py",
    "bias-layout": "check_bias_layout.py",
    "bias-out": "check_bias_layout.py check_bias_adds.py check_bias_out.py",
    "bias-adds": "check_bias_layout.py check_bias_adds.py",
    "bias-sdpa": "check_bias_layout.py check_bias_sdpa.py",
    "head-projection": "check_head_projection.py head_projection.py gate_bf16.py",
    "projection-gate": (
        "check_projection_gate.py projection_gate.py gate_bf16.py "
        "check_transition_tiles.py projection_power.py "
        "check_shape_sustain.py check_shape_power.py"
    ),
    "gate-bf16": (
        "gate_bf16.py check_gate_bf16.py residual_bf16.py check_residual_bf16.py"
    ),
    "residual-bf16": "residual_bf16.py check_residual_bf16.py",
    "transition-tiles": "check_transition_tiles.py",
    "transition-sweep": "check_transition_tiles.py",
    "bmm-pack": "check_bmm_pack.py",
    "shape-power": "check_shape_power.py",
    "shape-sustain": "check_shape_power.py check_shape_sustain.py",
    "packed-qkv": "check_packed_qkv.py packed-qkv.patch",
    "rollout-bias": "check_rollout_bias.py rollout-bias.patch",
    "rollout-graph": "check_rollout_bias.py check_rollout_graph.py",
    "rollout-replay": REPLAY,
    "rollout-amp": REPLAY,
    "denoise-graph": REPLAY + " check_denoise_graph.py",
    "denoise-amp": REPLAY + " check_denoise_graph.py",
    "grad-runs": "check_grad_runs.py grad-runs.patch",
    "grad-foreach": "check_grad_foreach.py check_grad_runs.py grad-foreach.patch",
    "ema-foreach": "check_ema.py ema-foreach.patch",
    "shadow-delta": "hopper_attention.py tpf_tune_delta.py",
    "sr-bound": "hopper_attention.py tpf_tune_sr.py",
    "sr-banks": "hopper_attention.py tpf_tune_sr.py tpf_tune_banks.py",
    "sr-stats": (
        "hopper_attention.py tpf_tune_sr.py tpf_tune_banks.py tpf_tune_stats.py"
    ),
    "tpf-replay-cache": (
        "hopper_attention.py tpf_tune_sr.py tpf_replay_cache.py hopper_checks.py"
    ),
    "tpf-pv": (
        "hopper_attention.py tpf_tune_sr.py tpf_replay_cache.py hopper_checks.py "
        "tpf_pv_variant.py tpf_pv.py"
    ),
    "tpf-joint": (
        "hopper_attention.py tpf_tune_sr.py tpf_replay_cache.py hopper_checks.py "
        "tpf_tune_banks.py tpf_tune_stats.py tpf_pv_variant.py tpf_pv.py "
        "tpf_dkv_variant.py tpf_dkv.py tpf_dkv_stats.py tpf_joint.py"
    ),
    "tpf-dkv": (
        "hopper_attention.py tpf_tune_sr.py tpf_replay_cache.py hopper_checks.py "
        "tpf_dkv_variant.py tpf_dkv.py"
    ),
}
SOURCES["tpf-joint-build"] = SOURCES["tpf-joint"] + " tpf_joint_build.py"
# Match each archived attention capture to its independent input receipt.
CAPTURES = {
    8137: (384, "adc9fda1923d140e9b20dcb0cc9e2cc24c8a891e859bbb7203094004984a1be4"),
    8192: (640, "64ca2b759ce8a3bea1e543a7bf616511ebb7e97f3bf145f06fb0cfb7913c330a"),
    8138: (768, "db4f4dd51ee6a700971a9a02d51a229f767140e712bd7c93ff676feb486312b6"),
}
NORM_CAPTURES = {
    8180: (
        384,
        0.0015559237217530608,
        "624003ba1040dd25272403e0af5c96c6ac2e601964ab138e2229858195b07afa",
    ),
    8192: (
        640,
        0.0007172570913098752,
        "6abeebf5d71dcb04cb4f84498f30e2a99230fc61343bbdf11e39ea95efc687ca",
    ),
    8181: (
        768,
        0.0006866632029414177,
        "3b844e68cd8d673d6f5f5b1a9722adb5eda9bac1322a087274d748d9ac28fecc",
    ),
}


def require(ok):
    if not ok:
        raise ValueError("Inconsistent probe evidence")


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def positive(value):
    return finite(value) and value > 0


def count(value):
    return type(value) is int and value > 0


def l2(value):
    return finite(value) and 0 <= value <= 0.01


def expect(value, schema):
    """Reject additional keys, unapproved strings and booleans as numbers."""
    if callable(schema):
        require(schema(value))
    elif isinstance(schema, dict):
        require(type(value) is dict and value.keys() == schema.keys())
        for key, spec in schema.items():
            expect(value[key], spec)
    elif isinstance(schema, list):
        require(type(value) is list and len(value) == len(schema))
        for element, spec in zip(value, schema):
            expect(element, spec)
    else:
        require(type(value) is type(schema) and value == schema)


def packed(rows, crop):
    names = (
        "output input layer_norm.weight layer_norm.bias linear_z.weight "
        "mha.linear_q.weight mha.linear_k.weight mha.linear_v.weight "
        "mha.linear_o.weight mha.linear_g.weight"
    )
    errors = dict.fromkeys(names.split(), lambda v: finite(v) and 0 <= v <= 0.02)
    expect(
        rows,
        [
            dict(tokens=crop, starting=start, bf16=True, relative_l2=errors)
            for start in (True, False)
        ],
    )


def wall(order):
    return dict(
        order=order,
        wall_ms=dict.fromkeys(order, positive),
        extra_peak_mib=dict.fromkeys(order, lambda v: finite(v) and v >= 0),
    )


def wall_medians(rows, arms):
    return {arm: median(r["wall_ms"][arm] for r in rows) for arm in arms}


def savings(rows, a, b):
    return median(r["wall_ms"][a] - r["wall_ms"][b] for r in rows)


def hybrid(rows, crop):
    arms = ["native", "hybrid"]
    components = (
        "bias output layer_norm.weight layer_norm.bias linear_z.weight "
        "mha.linear_q.weight mha.linear_k.weight mha.linear_v.weight "
        "mha.linear_o.weight mha.linear_g.weight"
    )
    names = ["input", "output"] + [
        f"tri_att_{side}.{part}"
        for side in ("start", "end")
        for part in components.split()
    ]
    errors = dict.fromkeys(names, lambda x: finite(x) and 0 <= x <= 0.02)
    errors["full_output"] = lambda x: finite(x) and x >= 0
    expect(
        rows,
        [
            dict(
                scope="checkpointed confidence triangle attention pair",
                tokens=crop,
                device=GPU,
                torch=TORCH,
                matmul="high",
                simulated=False,
                dropout=0.25,
                rng_equal=True,
                dispatch=dict(turbo_attention_fallback=4, cueq=4),
                native_repeat_l2=errors,
                relative_l2=errors,
                samples=[
                    dict(
                        **wall(arms if i % 2 == 0 else arms[::-1]),
                        seed=44 + i,
                        warmup=i < 2,
                    )
                    for i in range(10)
                ],
                median_wall_ms=dict.fromkeys(arms, positive),
                max_extra_peak_mib=dict.fromkeys(arms, positive),
                median_paired_speedup=positive,
            )
        ],
    )
    row = rows[0]
    measured = row["samples"][2:]
    require(row["median_wall_ms"] == wall_medians(measured, arms))
    require(
        row["max_extra_peak_mib"]
        == {arm: max(s["extra_peak_mib"][arm] for s in measured) for arm in arms}
    )
    require(
        row["median_paired_speedup"]
        == median(s["wall_ms"]["native"] / s["wall_ms"]["hybrid"] for s in measured)
    )


def pair_norm(rows, capture, digest, *, bf16=False, grad=False):
    require(capture in NORM_CAPTURES)
    n, norm, expected = NORM_CAPTURES[capture]
    require(digest == expected and type(rows) is list and len(rows) == 3)
    arms = ("cast", "direct") if bf16 else ("native", "fused")
    if grad:
        require(bf16)
        arms = ("direct", "grad")
    metrics = dict.fromkeys(("forward_ms", "backward_ms", "total_ms"), positive)
    errors = dict.fromkeys(
        ("output", "input", "weight", "bias"), lambda v: finite(v) and v >= 0
    )
    extra = {}
    if bf16:
        metrics["no_grad_ms"] = positive
        extra = dict(
            public_bf16=1,
            no_grad_exact=1,
            input_roundtrip=lambda v: type(v) is int and v in (0, 1),
            grad_roundtrip=lambda v: type(v) is int and v in (0, 1),
            bitwise=dict.fromkeys(errors, lambda v: type(v) is int and v in (0, 1)),
        )
    contiguous = [n * n * 128, n * 128, 128, 1]
    if grad:
        extra.update(
            input_roundtrip=1,
            grad_roundtrip=1,
            within_tolerance=lambda x: type(x) is bool,
        )
    for i, row in enumerate(rows):
        swap = int(i > 0)
        stride = contiguous.copy()
        if swap:
            stride[1], stride[2] = stride[2], stride[1]
        expect(
            row,
            dict(
                **extra,
                tokens=n,
                transposed=swap,
                step=236,
                grad_norm=lambda v: positive(v) and math.isclose(v, norm, rel_tol=1e-6),
                eps=1e-5,
                amp=0,
                shape=[1, n, n, 128],
                stride=stride,
                grad_stride=contiguous if i == 2 else stride,
                capture_input_grad=0,
                capture_exact=1,
                inputs_unchanged=1,
                rng_unchanged=1,
                repeat_exact=dict.fromkeys(arms, 1),
                relative_l2=errors,
                max_abs=errors,
                warmup=4,
                pairs=20,
                samples=[
                    dict(first=i % 2, **dict.fromkeys(arms, metrics)) for i in range(20)
                ],
                medians=dict.fromkeys(arms, metrics),
                median_paired_speedup=positive,
            ),
        )
        samples = row["samples"]
        if grad:
            e = row["relative_l2"]
            require(row["bitwise"]["output"] == 1)
            require(
                row["within_tolerance"]
                == (e["input"] <= 1e-4 and max(e["weight"], e["bias"]) <= 1e-5)
            )
        if bf16:
            for key, same in row["bitwise"].items():
                if same:
                    require(row["relative_l2"][key] == row["max_abs"][key] == 0)
        for arm in arms:
            for pair in samples:
                t = pair[arm]
                require(
                    math.isclose(
                        t["total_ms"],
                        t["forward_ms"] + t["backward_ms"],
                        abs_tol=1e-5,
                        rel_tol=1e-5,
                    )
                )
            require(
                row["medians"][arm]
                == {key: median(pair[arm][key] for pair in samples) for key in metrics}
            )
        require(
            row["median_paired_speedup"]
            == median(s[arms[0]]["total_ms"] / s[arms[1]]["total_ms"] for s in samples)
        )
    if bf16:
        require(len({(r["input_roundtrip"], r["grad_roundtrip"]) for r in rows}) == 1)
    return n


def group_index(rows, crop):
    require(crop == 384)
    arms = ["stock", "candidate"]
    expect(
        rows,
        [
            dict(
                scope="synthetic group indexing",
                tokens=crop,
                device=GPU,
                torch=TORCH,
                simulated=False,
                layout=layout,
                rows=4416,
                multiple_choices=96,
                exact=True,
                inputs_unchanged=True,
                rng_equal=True,
                dispatch=dict(helper=2, fallback=0 if layout == "sorted" else 2),
                samples=[
                    dict(
                        warmup=i < 2,
                        order=arms if i % 2 == 0 else arms[::-1],
                        wall_ms=dict.fromkeys(arms, positive),
                    )
                    for i in range(10)
                ],
                median_wall_ms=dict.fromkeys(arms, positive),
                median_paired_speedup=positive,
                median_saved_ms=finite,
            )
            for layout in ("sorted", "unsorted")
        ],
    )
    for record in rows:
        measured = record["samples"][2:]
        require(record["median_wall_ms"] == wall_medians(measured, arms))
        require(record["median_saved_ms"] == savings(measured, *arms))
        require(
            record["median_paired_speedup"]
            == median(
                s["wall_ms"]["stock"] / s["wall_ms"]["candidate"] for s in measured
            )
        )


def pair_swiglu(rows, crop):
    arms = ["native", "fused"]
    names = (
        "output input layer_norm.weight layer_norm.bias "
        "swiglu.linear_a.weight swiglu.linear_b.weight linear_out.weight"
    )
    errors = dict.fromkeys(names.split(), lambda v: finite(v) and v >= 0)
    expect(
        rows,
        [
            dict(
                scope="checkpointed pair SwiGLU",
                tokens=crop,
                device=GPU,
                torch=TORCH,
                matmul="high",
                simulated=False,
                input_dtype=dtype,
                autocast="bfloat16",
                dispatch=dict(native=0, fused=2),
                inputs_unchanged=True,
                masked_zero=True,
                native_repeat_l2=errors,
                relative_l2=errors,
                max_abs=errors,
                exact=lambda x: type(x) is bool,
                within_tolerance=lambda x: type(x) is bool,
                limit=0.02,
                samples=[
                    dict(**wall(arms if i % 2 == 0 else arms[::-1]), warmup=i < 4)
                    for i in range(24)
                ],
                median_wall_ms=dict.fromkeys(arms, positive),
                max_extra_peak_mib=dict.fromkeys(arms, positive),
                median_paired_speedup=positive,
            )
            for dtype in ("float32", "bfloat16")
        ],
    )
    for record in rows:
        measured = record["samples"][4:]
        require(record["median_wall_ms"] == wall_medians(measured, arms))
        require(
            record["max_extra_peak_mib"]
            == {arm: max(s["extra_peak_mib"][arm] for s in measured) for arm in arms}
        )
        require(
            record["median_paired_speedup"]
            == median(s["wall_ms"]["native"] / s["wall_ms"]["fused"] for s in measured)
        )
        require(record["exact"] == (max(record["max_abs"].values()) == 0))
        worst = max(
            *record["native_repeat_l2"].values(), *record["relative_l2"].values()
        )
        require(record["within_tolerance"] == (worst <= record["limit"]))


def loss_timings(trials, arms, parity):
    """Validate both warmups and all six permutations, then drop warmups."""
    orders = list(itertools.permutations(arms))
    require(len(trials) == len(orders) + 2)
    for i, order in enumerate([orders[0], orders[-1], *orders]):
        row = trials[i]
        expect(
            row,
            dict(
                **wall(list(order)),
                warmup=i < 2,
                forward_ms=dict.fromkeys(arms, positive),
                backward_ms=dict.fromkeys(arms, positive),
                **parity,
            ),
        )
        for arm in arms:
            require(
                math.isclose(
                    row["wall_ms"][arm],
                    row["forward_ms"][arm] + row["backward_ms"][arm],
                )
            )
    measured = trials[2:]
    stats = {
        f"median_{field}": {
            arm: median(r[field][arm] for r in measured) for arm in arms
        }
        for field in ("wall_ms", "forward_ms", "backward_ms", "extra_peak_mib")
    }
    return measured, stats


def loss_reuse(rows, atoms):
    require(len(rows) == 10 and atoms in (4401, 14388))
    expect(
        rows[0],
        dict(
            scope="synthetic smooth_lddt_loss forward and backward",
            device=GPU,
            torch=TORCH,
            atoms=atoms,
            samples=32,
            chunk=2,
            fallbacks=True,
        ),
    )
    measured, stats = loss_timings(
        rows[1:-1],
        ("stock2", "stock1", "reuse2"),
        dict(
            exact=True,
            rng_equal=True,
            stock1_max_abs_loss=lambda v: finite(v) and v >= 0,
            stock1_max_abs_grad=lambda v: finite(v) and v >= 0,
        ),
    )
    expect(
        rows[-1],
        dict(
            pairs=6,
            **stats,
            median_saved_ms=savings(measured, "stock2", "reuse2"),
            median_saved_mib=median(
                r["extra_peak_mib"]["stock2"] - r["extra_peak_mib"]["reuse2"]
                for r in measured
            ),
        ),
    )


def loss_compile(rows, atoms):
    require(type(atoms) is int and atoms in (4401, 14388) and len(rows) == 12)
    expect(
        rows[0],
        dict(
            scope="synthetic dynamic chunk",
            device=GPU,
            torch=TORCH,
            atoms=atoms,
            samples=32,
            chunk=2,
            fallbacks=True,
            backend="inductor",
        ),
    )
    errors = ("loss_max_abs", "grad_max_abs", "loss_l2", "grad_l2")
    parity = dict(
        stock_exact=True,
        rng_equal=True,
        calls=32,
        graphs=1,
        within_tolerance=lambda v: type(v) is bool,
        **dict.fromkeys(errors, lambda v: type(v) is float and finite(v) and v >= 0),
    )
    measured, stats = loss_timings(
        rows[1:-3], ("stock2", "reuse2", "compiled2"), parity
    )
    expect(
        rows[-3:-1],
        [
            dict(probe_atoms=atoms - 37, masked=False, **parity),
            dict(probe_atoms=73, masked=True, **parity),
        ],
    )
    require(all(rows[-2][key] == 0 for key in errors))
    # Preserve a valid diagnostic even if compilation misses the numerical limit.
    for row in rows[1:-1]:
        require(row["within_tolerance"] == (max(row[key] for key in errors) <= 1e-5))
    expect(
        rows[-1],
        dict(
            pairs=6,
            **stats,
            median_vs_stock_ms=savings(measured, "stock2", "compiled2"),
            median_vs_reuse_ms=savings(measured, "reuse2", "compiled2"),
            within_tolerance=all(row["within_tolerance"] for row in rows[1:-1]),
        ),
    )


def denoise(rows):
    require(len(rows) == 12)
    arms = ["stock", "token", "token_gather", "denoise"]
    for i, row in enumerate(rows[1:-1]):
        j = ((i - 2) // 2 + 2 * (i % 2)) % 4
        order = ["stock", "repeat", *arms[1:]] if i < 2 else arms[j:] + arms[:j]
        expect(
            row,
            dict(
                **wall(order),
                atoms=count,
                timed=i >= 2,
                seed=42 + i,
                rng_equal=True,
                capture_host_ms=positive,
                relative_l2={k: l2 for k in order if k != "stock"},
            ),
        )
        require(row["atoms"] == rows[1 + i % 2]["atoms"])
    require(rows[1]["atoms"] != rows[2]["atoms"])
    timed = rows[3:-1]

    def wins(arm):
        return sum(r["wall_ms"]["denoise"] < r["wall_ms"][arm] for r in timed)

    expect(
        rows[-1],
        dict(
            median_wall_ms=wall_medians(timed, arms),
            median_capture_host_ms=median(r["capture_host_ms"] for r in timed),
            median_paired_savings_vs_token_ms={
                a: savings(timed, "token", a) for a in arms[2:]
            },
            denoise_wins_vs_token=wins("token"),
            denoise_wins_vs_token_gather=wins("token_gather"),
        ),
    )


def paired(rows, exp):
    arms = {
        "rollout-bias": ["stock", "cached"],
        "rollout-graph": ["eager", "graph"],
        "rollout-replay": ["stock", "graph"],
        "grad-runs": ["stock", "runs"],
        "grad-foreach": ["stock", "foreach"],
        "ema-foreach": ["stock", "foreach"],
    }[exp]
    a, b = arms
    pairs = 6 if exp in ("rollout-bias", "ema-foreach") else 8
    gradients = exp in ("grad-runs", "grad-foreach")
    replay = exp == "rollout-replay"

    def check(row, order, **flags):
        fields = dict(**wall(order), **flags)
        if not gradients:
            fields["speedup"] = positive
        if b in ("cached", "graph"):
            fields["relative_l2"] = l2
        expect(row, fields)
        if not gradients:
            require(row["speedup"] == row["wall_ms"][a] / row["wall_ms"][b])

    if replay:
        require(len(rows) == 22)
        fallback = [
            dict(eager_fallback=True, training=v, gradients=v, rng_equal=True)
            for v in (False, True)
        ]
        expect(rows[1:3], fallback)
        expect(rows[-2:], fallback)
        expect(rows[7], dict(replay_calls=20, in_place_reuse=True, stock_repeat_l2=l2))
        expect(
            rows[19],
            dict(
                storage_change_recaptured=True,
                shape_change_recaptured=True,
                live_graphs=1,
                simulated=False,
            ),
        )
        for i, seed in zip((3, 4, 5, 6, 17, 18), (45, 45, 45, 46, 55, 56)):
            check(
                rows[i],
                arms[::-1] if seed == 46 else arms,
                seed=seed,
                timed=False,
                rng_equal=True,
            )
        samples, summary = rows[8:16], rows[16]
    else:
        require(len(rows) == pairs + 5)
        samples, summary = rows[2:-1], rows[-1]
    for i, row in enumerate(samples):
        reverse = i % 4 in (1, 2) if b == "graph" else i % 2
        flags = dict(warmup=i < 2)
        if replay:
            flags = dict(timed=True, seed=47 + i, rng_equal=True)
        elif b == "graph":
            flags.update(batch=i % 2)
        elif b == "cached":
            flags.update(seed=43 + i, rng_equal=True)
        elif exp == "grad-foreach":
            flags.update(disabled=243 if (i // 2) % 2 else 0)
        elif exp == "ema-foreach":
            flags.update(exact=True)
        check(row, arms[::-1] if reverse else arms, **flags)
    timed = samples[-pairs:]
    stats = dict(pairs=pairs, median_wall_ms=wall_medians(timed, arms))
    if not gradients:
        stats.update(median_paired_speedup=median(r["speedup"] for r in timed))
    if b == "graph" or gradients:
        stats.update(median_saved_ms=savings(timed, a, b))
    if b in ("graph", "cached"):
        stats.update(max_relative_l2=max(r["relative_l2"] for r in timed))
    if exp == "ema-foreach":
        stats.update(exact=True)
    if a == "eager":
        saved = stats["median_saved_ms"]
        setup = rows[1]["setup_including_buffers_warmup_capture_ms"]
        stats.update(
            setup_break_even_rollouts=setup / saved if saved > 0 else None,
            rng_equal=True,
            weights_unchanged=True,
        )
    expect(summary, stats)


def records(rows, exp, crop):
    """Check each complete record against its probe's acquisition protocol."""
    if exp == "shape-sustain":
        require(crop is None and len(rows) == 1)
        from scripts.openbind.profiling.check_shape_sustain import validate

        validate(rows[0])
        return
    if exp == "shape-power":
        require(crop is None and len(rows) == 1)
        from scripts.openbind.profiling.check_shape_power import validate

        validate(rows[0])
        return
    if exp == "pair-dispatch":
        require(crop is None)
        return expect(
            rows,
            [
                dict(
                    tokens=n,
                    transposed=t,
                    dtype=d,
                    relative_l2=[lambda v: finite(v) and 0 <= v < 0.002] * 4,
                    checkpoint_calls=2,
                    recycle_exact=True,
                )
                for n in (384, 640, 768)
                for d in ("torch.float32", "torch.bfloat16")
                for t in (False, True)
            ],
        )
    if exp == "group-index":
        return group_index(rows, crop)
    if exp == "hybrid-attn":
        return hybrid(rows, crop)
    if exp == "pair-swiglu":
        return pair_swiglu(rows, crop)
    if exp == "pair-groups":
        require(crop == 384 and len(rows) == 1)
        from scripts.openbind.profiling.check_pair_groups import validate

        validate(rows[0])
        return
    if exp in ("transition-tiles", "transition-sweep"):
        require(crop == 768 and len(rows) == 1)
        from scripts.openbind.profiling.check_transition_tiles import validate

        validate(rows[0], sweep=exp == "transition-sweep")
        return
    if exp == "bmm-pack":
        require(crop == 768 and len(rows) == 1)
        from scripts.openbind.profiling.check_bmm_pack import validate

        validate(rows[0])
        return
    if exp == "head-projection":
        require(crop == 768 and len(rows) == 1)
        from scripts.openbind.profiling.check_head_projection import validate

        validate(rows[0])
        return
    if exp == "projection-gate":
        require(crop == 768 and len(rows) == 1)
        from scripts.openbind.profiling.check_projection_gate import validate

        validate(rows[0])
        return
    if exp == "gate-bf16":
        require(crop == 768 and len(rows) == 1)
        from scripts.openbind.profiling.check_gate_bf16 import validate

        validate(rows[0])
        return
    if exp == "residual-bf16":
        require(crop == 768 and len(rows) == 1)
        from scripts.openbind.profiling.check_residual_bf16 import validate

        validate(rows[0])
        return
    if exp == "bias-layout":
        require(crop in (384, 640, 768) and len(rows) == 1)
        from scripts.openbind.profiling.check_bias_layout import validate

        validate(rows[0], crop)
        return
    if exp == "bias-out":
        require(crop == 768 and len(rows) == 1)
        from scripts.openbind.profiling.check_bias_out import validate

        validate(rows[0], crop)
        return
    if exp == "bias-adds":
        require(crop == 768 and len(rows) == 1)
        from scripts.openbind.profiling.check_bias_adds import validate

        validate(rows[0], crop)
        return
    if exp == "bias-sdpa":
        require(crop == 768 and len(rows) == 1)
        from scripts.openbind.profiling.check_bias_sdpa import validate

        validate(rows[0], crop)
        return
    require(len(rows) >= 2)
    if exp == "packed-qkv":
        return packed(rows, crop)
    device = dict(device=GPU, torch=TORCH)
    if exp == "grad-runs":
        expect(rows[0], dict(toy_cases=8, optimizer_exact=True))
        expect(
            rows[1],
            dict(
                **device,
                scope="sync_and_average_grads without transport",
                parameters=4147,
                runs=count,
                sparse=count,
                exact=True,
            ),
        )
        require(1 < rows[1]["runs"] <= 4147 and rows[1]["sparse"] < 4147)
    elif exp == "grad-foreach":
        expect(rows[0], dict(toy_cases=8, optimizer_exact=True))
        expect(
            rows[1],
            dict(
                **device,
                scope="clip_and_accumulate plus reset_accumulator",
                parameters=4147,
                elements=368293788,
                sparse=243,
                clip=lambda x: positive(x) and x == 10,
                exact=True,
            ),
        )
    elif exp == "ema-foreach":
        expect(
            rows[0],
            dict(
                scope="EMA parity",
                device="cuda",
                exact=True,
                mixed_buffers=True,
                subsets=True,
                restoration=True,
            ),
        )
        expect(
            rows[1],
            dict(
                **device,
                scope="synthetic OpenFold3 EMA.update",
                state_fields=4890,
                parameters=4147,
                state_bytes=count,
                chunks=count,
                max_chunk_bytes=count,
            ),
        )
        require(39 <= rows[1]["chunks"] <= 4890)
        require(rows[1]["max_chunk_bytes"] <= rows[1]["state_bytes"])
    else:
        header = dict(**device, tokens=crop, blocks=24, matmul="high")
        if exp == "rollout-bias":
            header.update(
                scope="synthetic no-grad SampleDiffusion.forward", atoms=count, steps=20
            )
            expect(
                rows[1],
                dict(
                    stock_repeat_l2=l2,
                    cached_l2=l2,
                    rng_equal=True,
                    dispatch_verified=True,
                ),
            )
        elif exp == "rollout-graph":
            header.update(
                scope="20 token transformer calls on synthetic rollout traces"
            )
            expect(
                rows[1],
                dict(
                    capture_ms=positive,
                    setup_including_buffers_warmup_capture_ms=positive,
                    retained_mib=positive,
                    reserved_delta_mib=finite,
                    setup_peak_extra_mib=positive,
                ),
            )
            require(
                rows[1]["capture_ms"]
                <= rows[1]["setup_including_buffers_warmup_capture_ms"]
            )
            require(rows[1]["retained_mib"] <= rows[1]["setup_peak_extra_mib"])
        else:
            scope = "synthetic SampleDiffusion.forward"
            if exp in ("denoise-graph", "denoise-amp"):
                scope += ", fresh denoiser capture per rollout"
            if exp in ("rollout-amp", "denoise-amp"):
                scope += ", CUDA BF16 then FP32 autocast"
            header.update(scope=scope, steps=20, simulated=False)
        expect(rows[0], header)
    if exp in ("denoise-graph", "denoise-amp"):
        return denoise(rows)
    paired(rows, "rollout-replay" if exp == "rollout-amp" else exp)


def delta(rows, capture, receipt):
    require(capture in CAPTURES)
    crop, digest = CAPTURES[capture]
    require(receipt == digest)
    schema = dict(
        input_sha256=digest,
        crop=crop,
        step=236,
        tpf="0.1.3.post1",
        torch=TORCH,
        triton="3.6.0",
        gpu=GPU,
        exact_numeric_parity=["delta", "output", "dq", "dk", "dv", "dbias"],
        protocol="4 warmup pairs then 20 alternating CUDA event pairs, stock first",
        timings={},
    )
    arms = ("stock", "specialized")
    for kind, columns in (
        ("delta", ["delta"]),
        ("attention", ["forward", "backward", "total"]),
    ):
        shape = [positive] * len(columns)
        schema["timings"][kind] = dict(
            columns_ms=columns,
            samples_ms=dict.fromkeys(arms, [shape] * 20),
            median_ms=dict.fromkeys(arms, shape),
        )
    expect(rows, [schema])
    for timing in rows[0]["timings"].values():
        for arm, samples in timing["samples_ms"].items():
            for row in samples:
                if len(row) == 3:
                    require(math.isclose(row[0] + row[1], row[2], abs_tol=0.002))
            require([median(c) for c in zip(*samples)] == timing["median_ms"][arm])


def sr_bound(rows, capture, receipt, *, banks=False, stats=False):
    require(capture in CAPTURES)
    crop, digest = CAPTURES[capture]
    require(receipt == digest and (not (banks or stats) or capture == 8138))
    require(not (banks and stats))
    arm_name = "banks" if banks else "bounded"
    source = (
        "813e89ea402699ea971c3bb81333bc6eb64edb6c5b4d8e738430acb8e998af39"
        if banks
        else "ec989341ceeee58364a6ea7655ddc847d6f997348244c5e55c80e64b8a1b3245"
    )
    evidence = (
        dict(rng_unchanged=True, scratch_words=[65, 68]) if banks or stats else {}
    )
    if stats:
        arm_name = "stats"
        source = "41ce711b727fdbad2120628c928a1c96a62f488626d1c7686fd0d7156ca126b9"
        evidence.update(
            stats_bytes=2048,
            dynamic_shared_bytes=111616,
            min_ctas_per_sm=2,
            stats_copy_bytes=16,
            leaf_waves=[56, 56, 56, 24],
        )
    arms = ["wheel", "stock", arm_name]
    orders = [
        a[i:] + a[:i] for a in [arms, ["wheel", arm_name, "stock"]] for i in range(3)
    ]

    def rebuilt(s):
        return isinstance(s, str) and bool(re.fullmatch("[a-f0-9]{64}", s))

    build = dict(
        arch="sm_90a",
        nvcc=lambda s: isinstance(s, str) and bool(re.fullmatch(r"\d+\.\d+\.\d+", s)),
        cxx11_abi=True,
        source_sha256=dict(
            stock="94a621875e72833592e2990635725d01ccf334ca766980f4491ef2f759bf6db9",
            **{arm_name: source},
        ),
        binary_sha256=dict(
            wheel="e0d6a608780f013c15ce1e5fb0bba5ffac5a41c780e78c4377cf763b3346a037",
            stock=rebuilt,
            **{arm_name: rebuilt},
        ),
    )
    triplet = [positive] * 3
    timings = dict(
        warmup_trios=4,
        orders=orders * 4,
        columns_ms=["forward", "backward", "total"],
        samples_ms={arm: [triplet] * 24 for arm in arms},
        median_ms={arm: triplet for arm in arms},
        median_paired_speedup={f"{arm_name}_vs_{ref}": triplet for ref in arms[:2]},
    )
    expect(
        rows,
        [
            dict(
                input_sha256=digest,
                crop=crop,
                step=236,
                tpf="0.1.3.post1",
                torch=TORCH,
                gpu=GPU,
                build=build,
                exact_bitwise_parity=["output", "dq", "dk", "dv", "dbias"],
                sr_dispatch_verified=arms,
                timings=timings,
                **evidence,
            )
        ],
    )
    require(len(set(rows[0]["build"]["binary_sha256"].values())) == 3)
    times = rows[0]["timings"]
    samples = times["samples_ms"]
    for arm in arms:
        for f, b, total in samples[arm]:
            require(math.isclose(f + b, total, abs_tol=0.002))
        require(
            [median(column) for column in zip(*samples[arm], strict=True)]
            == times["median_ms"][arm]
        )
    for arm in ("wheel", "stock"):
        ratios = [
            median(
                a[j] / b[j]
                for a, b in zip(samples[arm], samples[arm_name], strict=True)
            )
            for j in range(3)
        ]
        require(ratios == times["median_paired_speedup"][f"{arm_name}_vs_{arm}"])


def manifest(root, exp):
    data = (root / "hopper.sha256").read_bytes()
    seen = set()
    for line in data.decode().splitlines():
        sha, sep, name = line.partition("  ")
        require(sep and name not in seen)
        require(name == "pyproject.toml" or name.startswith(("openfold3/", "scripts/")))
        path = root / name
        require(path.resolve() == path and path.is_file())
        require(hashlib.sha256(path.read_bytes()).hexdigest() == sha)
        seen.add(name)
    needed = {"openfold3/__init__.py", "pyproject.toml", "scripts/openbind/turbo.py"}
    for name in ["hopper.sbatch", *SOURCES[exp].split()]:
        needed.add("scripts/openbind/profiling/" + name)
    require(needed <= seen)
    return hashlib.sha256(data).hexdigest()


def unique(items):
    record = dict(items)
    require(len(record) == len(items))
    return record


def extract(folder):
    require(not folder.is_symlink())
    folder = folder.resolve()
    root = folder.parent
    job = (root / "id").read_text().strip()
    require(re.fullmatch("[1-9][0-9]*", job) and folder.name == "results-" + job)
    require((folder / "verified").is_file() and not (folder / "verified").is_symlink())
    exp, target, worker = (root / "selection").read_text().split()
    require(exp in SOURCES and re.fullmatch("worker-[0-9]+", worker))
    info = re.findall(
        r"(?m)^(NVIDIA [^,\n]*),\s*[0-9.]+,\s*([0-9.]+) W\s*$",
        (root / "job.log").read_text(),
    )
    require(len(info) == 1 and info[0][0] == GPU and positive(float(info[0][1])))
    result = dict(job_id=int(job), manifest_sha256=manifest(root, exp), experiment=exp)
    rows = [
        json.loads(line, object_pairs_hook=unique)
        for line in (folder / "check.log").read_text().splitlines()
        if line.lstrip().startswith("{")
    ]
    if exp in ("pair-norm", "pair-bf16", "pair-grad"):
        require(re.fullmatch("[1-9][0-9]*", target))
        digest = (folder / "input.sha256").read_text().strip()
        crop = pair_norm(
            rows, int(target), digest, bf16=exp != "pair-norm", grad=exp == "pair-grad"
        )
        return dict(
            **result,
            capture_job=int(target),
            input_sha256=digest,
            crop=crop,
            records=rows,
        )
    if exp == "tpf-joint-build":
        from scripts.openbind.profiling import tpf_joint_build

        log = folder / "check.log"
        require(
            target == "768"
            and len(rows) == 1
            and float(info[0][1]) == 700
            and log.is_file()
            and not log.is_symlink()
        )
        tpf_joint_build.validate(rows[0])
        return dict(**result, crop=768, records=rows)
    if exp in ("tpf-pv", "tpf-dkv", "tpf-joint"):
        if exp == "tpf-pv":
            from scripts.openbind.profiling import tpf_pv as replay
        elif exp == "tpf-joint":
            from scripts.openbind.profiling import tpf_joint as replay
        else:
            from scripts.openbind.profiling import tpf_dkv as replay

        require(target == "8138" and len(rows) == 1 and float(info[0][1]) == 700)
        for name in ("check.log", "input.sha256"):
            require((folder / name).is_file() and not (folder / name).is_symlink())
        require((folder / "input.sha256").read_text().strip() == CAPTURES[8138][1])
        return dict(**result, capture_job=8138, **replay.validate(rows[0]))
    if exp in ("shadow-delta", "sr-bound", "sr-banks", "sr-stats"):
        require(re.fullmatch("[1-9][0-9]*", target))
        receipt = (folder / "input.sha256").read_text().strip()
        if exp == "shadow-delta":
            delta(rows, int(target), receipt)
        else:
            sr_bound(
                rows,
                int(target),
                receipt,
                banks=exp == "sr-banks",
                stats=exp == "sr-stats",
            )
        return dict(**result, capture_job=int(target), **rows[0])
    if exp == "compile-restart":
        require(target == "4401" and len(rows) == 1)
        from scripts.openbind.profiling.check_compile_restart import validate

        validate(rows[0])
        return dict(**result, atoms=4401, records=rows)
    if exp in ("loss-reuse", "loss-compile"):
        require(target in ("4401", "14388"))
        verify = loss_reuse if exp == "loss-reuse" else loss_compile
        verify(rows, int(target))
        return dict(**result, atoms=int(target), records=rows)
    if exp in (
        "grad-runs",
        "grad-foreach",
        "ema-foreach",
        "pair-dispatch",
        "shape-power",
        "shape-sustain",
    ):
        require(target == "full")
    else:
        require(target in ("128", "384", "640", "768"))
        result["crop"] = int(target)
    records(rows, exp, result.get("crop"))
    return dict(**result, records=rows)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Pass the results-JOB directory")
    try:
        print(
            json.dumps(
                extract(Path(sys.argv[1])), allow_nan=False, separators=(",", ":")
            )
        )
    except (ValueError, OSError, ArithmeticError, RuntimeError):
        # Avoid echoing paths, job logs or invalid field contents.
        sys.exit("Probe verification failed")
