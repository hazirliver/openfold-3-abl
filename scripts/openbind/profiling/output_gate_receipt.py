"""Offline checks for a four-arm, one-H100 BF16 output-gate screen.

Synthetic paired timings are projected onto 9310 with unchanged clocks,
critical rank and overlap. The checkpoint total already includes replay.
The plain mode is a diagnostic only. Eligibility is a gate for further tests.
"""

import math
from statistics import median, quantiles

ARMS = ("native", "pointwise", "m64n64k128", "m64n128k128")
MODES = ("no_grad", "plain", "checkpoint")
FIELDS = ("y", "dx", "do", "dw")
TIMES = ("forward_ms", "backward_ms", "total_ms")
WARMUP, PAIRS = 4, 24
FINITE = 65280
SITES, RECYCLES, UPDATES = 104, 254, 180
REFERENCE_MS = 10160.810017813412
MIN_SAVING_MS = 50.0


def require(ok):
    if not ok:
        raise ValueError("Invalid output gate evidence")


def metadata():
    return dict(
        version=1,
        scope="synthetic BF16 output gate",
        torch="2.10.0+cu128",
        device="NVIDIA H100 80GB HBM3",
        tokens=768,
        shape=[1, 768, 768, 128],
        seed=42,
        finite_inputs_per_sweep=FINITE,
        use_reentrant=False,
        checkpoint_early_stop=False,
        warmup=WARMUP,
        pairs=PAIRS,
        schedule_job=9310,
        sites=SITES,
        extra_recycles=RECYCLES,
        timed_updates=UPDATES,
        reference_ms_per_update=REFERENCE_MS,
        minimum_saved_ms=MIN_SAVING_MS,
    )


def schedule(i):
    """Williams design. Every arm precedes every other once per four rounds."""
    require(type(i) is int and 0 <= i < WARMUP + PAIRS)
    return [ARMS[(i + j) % 4] for j in (0, 1, 3, 2)]


def _project(savings):
    # A no-grad call on each extra recycle and a single checkpoint forward,
    # replay and backward on the last pass. Pair the two costs before reduction.
    saved = [
        (f * RECYCLES + c * UPDATES) * SITES / UPDATES
        for f, c in zip(savings["no_grad"], savings["checkpoint"], strict=True)
    ]
    p25, middle, p75 = quantiles(saved, n=4, method="inclusive")
    require(math.isfinite(middle) and middle < REFERENCE_MS)
    return dict(
        paired_rounds=len(saved),
        wins=sum(t > 0 for t in saved),
        median_ms_saved=middle,
        p25_ms_saved=p25,
        p75_ms_saved=p75,
        projected_throughput_pct=100 * middle / (REFERENCE_MS - middle),
    )


def summarize(cases, kernels):
    """Retain all timings on numerical failure, excluding them from eligibility."""
    result = {}
    for arm in ARMS[1:]:
        kernel_ok = arm == "pointwise" or all(
            k["ptx_wgmma"] == k["sass_hgmma"] == 8
            and k["spills"] == k["local_ops"] == 0
            for k in kernels[arm].values()
        )
        modes, savings = {}, {}
        exact = peak_ok = True
        for case in cases:
            mode = case["mode"]
            all_rows = [p["measurements"] for p in case["pairs"]]
            timed = all_rows[WARMUP:]
            diff = [r["native"]["total_ms"] - r[arm]["total_ms"] for r in timed]
            savings[mode] = diff
            names = ("native", arm)
            peaks = {a: max(r[a]["extra_peak_mib"] for r in all_rows) for a in names}
            peak_ok &= peaks[arm] <= peaks["native"]
            mismatches = sum(sum(r[arm]["mismatches"].values()) for r in all_rows)
            exact &= mismatches == 0
            modes[mode] = dict(
                median_ms={
                    k: {a: median(r[a][k] for r in timed) for a in names} for k in TIMES
                },
                median_paired_saved_ms=median(diff),
                wins=sum(d > 0 for d in diff),
                max_extra_peak_mib=peaks,
                mismatches=mismatches,
            )
        projected = _project(savings)
        result[arm] = dict(
            exact=exact,
            peak_ok=peak_ok,
            kernel_ok=kernel_ok,
            eligible=exact
            and peak_ok
            and kernel_ok
            and projected["median_ms_saved"] >= MIN_SAVING_MS,
            modes=modes,
            projected=projected,
        )
    return result


def _keys(obj, names):
    require(type(obj) is dict and obj.keys() == set(names))


def _same(actual, expected):
    """Exact JSON types, including boolean versus numeric flags."""
    require(type(actual) is type(expected))
    if type(expected) is dict:
        _keys(actual, expected)
        for k in expected:
            _same(actual[k], expected[k])
    elif type(expected) is list:
        for a, b in zip(actual, expected, strict=True):
            _same(a, b)
    else:
        require(
            actual == expected and (type(actual) is not float or math.isfinite(actual))
        )


def _mismatches(row, fields, size):
    _keys(row, fields)
    for k, count in row.items():
        require(type(count) is int and 0 <= count <= (128**2 if k == "dw" else size))
    return sum(row.values())


def _kernels(kernels):
    _keys(kernels, ARMS[2:])
    for variants in kernels.values():
        _keys(variants, MODES[:2])
        for k in variants.values():
            _keys(
                k,
                (
                    "registers",
                    "spills",
                    "shared_bytes",
                    "ptx_wgmma",
                    "sass_hgmma",
                    "local_ops",
                ),
            )
            require(all(type(n) is int and n >= 0 for n in k.values()))
            require(1 <= k["registers"] <= 255 and 0 < k["shared_bytes"] <= 228 * 1024)


def _case(case, mode):
    _keys(case, ("mode", "pairs"))
    require(case["mode"] == mode and type(case["pairs"]) is list)
    require(len(case["pairs"]) == WARMUP + PAIRS)
    no_grad = mode == "no_grad"
    for i, pair in enumerate(case["pairs"]):
        _keys(
            pair, ("order", "warmup", "rng_equal", "inputs_unchanged", "measurements")
        )
        require(pair["order"] == schedule(i) and pair["warmup"] is (i < WARMUP))
        require(pair["rng_equal"] is True and pair["inputs_unchanged"] is True)
        _keys(pair["measurements"], ARMS)
        for name, row in pair["measurements"].items():
            _keys(row, (*TIMES, "extra_peak_mib", "mismatches"))
            require(
                all(
                    type(row[k]) is float and math.isfinite(row[k])
                    for k in (*TIMES, "extra_peak_mib")
                )
            )
            f, b, t = (row[k] for k in TIMES)
            require(f > 0 and t > 0 and (b == 0 if no_grad else b > 0))
            require(math.isclose(t, f + b, abs_tol=0.002, rel_tol=1e-5))
            require(144 <= row["extra_peak_mib"] < 60 * 1024)
            count = _mismatches(
                row["mismatches"], FIELDS[:1] if no_grad else FIELDS, 768 * 768 * 128
            )
            require(name != "native" or count == 0)


def validate(row):
    """Reject malformed receipts and return valid positive or negative screens."""
    header = metadata()
    _keys(row, (*header, "sweeps", "kernels", "cases", "summary"))
    _same({k: row[k] for k in header}, header)
    _keys(row["sweeps"], ("unit", "varying"))
    failures = sum(
        _mismatches(m, ("y", "da", "do"), FINITE) for m in row["sweeps"].values()
    )
    cases, kernels = row["cases"], row["kernels"]
    if failures:
        require(cases == [] and kernels == {} and row["summary"] is None)
    else:
        _kernels(kernels)
        require(type(cases) is list)
        for case, mode in zip(cases, MODES, strict=True):
            _case(case, mode)
        _same(row["summary"], summarize(cases, kernels))
    return row
