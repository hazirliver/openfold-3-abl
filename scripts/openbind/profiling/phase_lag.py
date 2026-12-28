"""Compare direct NVML power with windowed energy after a verified phase extract.

At each reading t, compare direct watts with mean counter watts over the
interval [t - end_lag - width, t - end_lag]. Positive lag looks backward.
Negative lag permits a counter that appears delayed relative to direct power.
All models use the same readings within each split. Fit minimum squared error
on ranks 0–3 through the step 232 host tick, freeze, then score later ticks,
ranks 4–7, and both. Each half uses only samples from that half.

The read timestamp brackets energy only. Driver smoothing, asynchronous
gauge updates, counter quantization and interpolation can all affect the
fit. Overlapping windows give correlated errors. This descriptive model
does not establish a driver algorithm or recalibrate published phase watts.
"""

import json
import math
from bisect import bisect_left
from itertools import pairwise, product
from pathlib import Path

_LAG_WIDTHS = range(100, 1501, 100)
_LAG_OFFSETS = range(-500, 501, 50)
_LAG_SPLIT = 232


def _lag_check(ok):
    if not ok:
        raise ValueError("Inconsistent phase power evidence")


def _lag_ns(t):
    _lag_check(type(t) is float and 0 < t < 2**63 / 1e9)
    return int(t) * 10**9 + round((t - int(t)) * 1e9)


def _lag_at(times, values, t):
    i = bisect_left(times, t)
    if times[i] == t:
        return values[i]
    a, b = times[i - 1], times[i]
    return values[i - 1] + (values[i] - values[i - 1]) * ((t - a) / (b - a))


def _lag_rank(folder, verified, rank):
    """Reconcile the same calibrated time support and energy as the receipt."""
    gpu, phase = (
        json.loads((folder / f"{kind}-{rank:05d}.json").read_bytes())
        for kind in ("gpu", "phase")
    )
    receipt = verified["ranks"][rank]
    start, end = (sum(phase[k]) // 2 for k in ("start_ns", "end_ns"))
    duration = end - start
    bounds = gpu["bounds"]
    _lag_check(
        gpu["job"] == str(verified["job"])
        and gpu["rank"] == receipt["rank"] == rank
        and (gpu["node"], gpu["local"]) == divmod(rank, verified["per_node"])
        and [s for s, _ in bounds] == list(range(200, 245))
        and all(a[1] < b[1] for a, b in pairwise(bounds))
        and duration == round(receipt["seconds"] * 1e9)
    )
    split = _lag_ns(bounds[_LAG_SPLIT - 200][1]) - start
    rows = gpu["samples"]
    ts = [_lag_ns(s["t"]) - start for s in rows]
    mj = [s["mj"] - rows[0]["mj"] for s in rows]
    watts = [s["watts"] for s in rows]
    _lag_check(
        ts[0] <= 0 < split < duration <= ts[-1]
        and all(a < b for a, b in pairwise(ts))
        and all(a <= b for a, b in pairwise(mj))
        and all(
            type(s["mj"]) is int and s["limit_w"] == verified["limit_w"] for s in rows
        )
        and all(type(v) in (float, int) and 0 < v <= 2000 for v in watts)
    )
    a, b, c = (bisect_left(ts, t) for t in (0, split, duration))
    energy = (_lag_at(ts, mj, duration) - _lag_at(ts, mj, 0)) / 1000
    _lag_check(
        c - a == receipt["samples"]
        and math.isclose(energy, receipt["joules"], abs_tol=1e-6)
    )
    # Independent trapezoid integral with clipped rank endpoints.
    direct = math.fsum(
        (y - x) * (_lag_at(ts, watts, x) + _lag_at(ts, watts, y)) / 2
        for x, y in pairwise([0, *ts[a:c], duration])
    )
    return (ts, mj, watts, (a, b, c)), direct


def _lag_score(records, half, models):
    # Require even the most distant interpolation knots to be in the same
    # rank and half. Holdout scores retain this support after selection.
    history = (_LAG_WIDTHS[-1] + _LAG_OFFSETS[-1]) * 10**6
    future = -_LAG_OFFSETS[0] * 10**6
    errors = {m: [0.0, 0.0] for m in models}
    endpoints = {d for w, lag in errors for d in (lag, lag + w)}
    n = 0
    for ts, mj, watts, bounds in records:
        a, b = bounds[half : half + 2]
        before = n
        for i in range(a, b):
            t = ts[i]
            if t - history < ts[a] or t + future > ts[b - 1]:
                continue
            energy = {d: _lag_at(ts, mj, t - d * 10**6) for d in endpoints}
            for (width, lag), err in errors.items():
                # The difference in mJ divided by duration in ms gives W.
                delta = (energy[lag] - energy[lag + width]) / width - watts[i]
                err[0] += abs(delta)
                err[1] += delta * delta
            n += 1
        _lag_check(n > before)
    return n, {
        m: dict(mae_w=absolute / n, rmse_w=math.sqrt(squared / n))
        for m, (absolute, squared) in errors.items()
    }


def diagnose(folder, verified):
    """Pass observations/candidate-phases and its phase_energy.extract result."""
    _lag_check(
        type(verified["job"]) is int
        and verified["job"] > 0
        and verified["reference_job"] == 9310
        and verified["verified_draws"] == 352
        and verified["compiled_calls"] == 11264
        and (verified["first"], verified["last"], verified["rank_updates"])
        == (221, 244, 192)
        and verified["per_node"] in (4, 8)
        and verified["nodes"] * verified["per_node"] == 8
        and len(verified["ranks"]) == 8
    )
    records, direct = zip(
        *(_lag_rank(Path(folder), verified, r) for r in range(8)), strict=True
    )
    total = verified["total"]
    _lag_check(
        sum(r["samples"] for r in verified["ranks"]) == total["samples"]
        and math.isclose(
            math.fsum(direct) / (total["seconds"] * 1e9),
            total["direct_w"],
            abs_tol=1e-6,
        )
    )
    n, fit = _lag_score(records[:4], 0, product(_LAG_WIDTHS, _LAG_OFFSETS))

    def best(models):
        return min(models, key=lambda m: (fit[m]["rmse_w"], abs(m[1]), m[0]))

    selected = dict(
        trailing_100ms=(100, 0),
        trailing_1s=(1000, 0),
        centered_1s=(1000, -500),
        fit_lag_100ms=best(m for m in fit if m[0] == 100),
        fit_trailing=best(m for m in fit if m[1] == 0),
        fit_both=best(fit),
    )
    scores = dict(fit=(n, fit))
    for key, held, half in (
        ("later", records[:4], 1),
        ("other_ranks", records[4:], 0),
        ("both", records[4:], 1),
    ):
        scores[key] = _lag_score(held, half, selected.values())
    return dict(
        job=verified["job"],
        fit_through=_LAG_SPLIT,
        fit_ranks=4,
        width_ms=list(_LAG_WIDTHS),
        end_lag_ms=list(_LAG_OFFSETS),
        samples={k: count for k, (count, _) in scores.items()},
        models={
            key: dict(
                width_ms=w,
                end_lag_ms=lag,
                midpoint_lag_ms=lag + w // 2,
                **{k: stats[w, lag] for k, (_, stats) in scores.items()},
            )
            for key, (w, lag) in selected.items()
        },
    )
