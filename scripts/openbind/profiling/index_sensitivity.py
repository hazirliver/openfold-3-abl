"""Anonymous sensitivity of gradient arrivals to a nested index call at 768.

Use collect(records) with eight phase clocks from one host in local rank order.
The staged phase_clock must include index_call in AUX_LABELS. For private JSON
on stdin use --collect in the staged package. The anonymous result supports
--check or --report locally. All CLI modes use python3 -BS -m.
"""

import json
import sys

from scripts.openbind.profiling import phase_clock as clock

STEPS = range(221, 245)
RANKS = 8
AXES = ("host", "stream")
OUTER, INNER, SYNC = "post_rollout", "index_call", "_sync_and_average_grads"
REDUCTIONS = (20, 40, 60, 100)
NS_PER_MS = 1_000_000


def _check(condition):
    if not condition:
        raise ValueError("Invalid index timing evidence")


def _rank(record):
    clock.validate(record)
    spans = [s for s in record["spans"] if s["label"] in (OUTER, INNER, SYNC)]
    _check(len(spans) == 3 * len(STEPS))
    rows = []
    for i, step in enumerate(STEPS):
        group = spans[3 * i : 3 * i + 3]
        _check([s["label"] for s in group] == [OUTER, INNER, SYNC])
        _check(all(s["step"] == step for s in group))
        row = {}
        for axis, field in (("host", "host_ns"), ("stream", "cuda_ms")):
            (a, b), (x, y), (start, _) = (s[field] for s in group)
            _check(a <= x < y <= b <= start)
            if axis == "host":
                row[axis] = (start, y - x, b - a)
            else:
                # As in 9575, calibrate arrivals across ranks. Keep elapsed
                # event durations on their own clock, rounded to the nearest ns.
                row[axis] = (
                    clock.host_ns(record, start),
                    round((y - x) * NS_PER_MS),
                    round((b - a) * NS_PER_MS),
                )
        rows.append(row)
    return rows


def collect(records):
    """Drop clock origins before returning any data to the caller."""
    _check(type(records) is list and len(records) == RANKS)
    ranks = [_rank(record) for record in records]
    rows = []
    previous = dict.fromkeys(AXES, 0)
    for step, group in zip(STEPS, zip(*ranks, strict=True), strict=True):
        row = dict(step=step)
        for axis in AXES:
            arrivals, inner, outer = zip(*(item[axis] for item in group), strict=True)
            _check(previous[axis] < min(arrivals))
            latest = previous[axis] = max(arrivals)
            row[axis] = dict(
                offset_ns=[t - latest for t in arrivals],
                index_call_ns=list(inner),
                post_rollout_ns=list(outer),
            )
        rows.append(row)
    return _summary(rows)


def _scenario(rows, span, axis, percent):
    fixed = reselected = changed = 0
    for row in rows:
        offsets = row[axis]["offset_ns"]
        spans = row[axis][span + "_ns"]
        # Distance below the old maximum after shortening each rank's own
        # interval. Use integer hundredths of a ns until the final mean.
        costs = [p * percent - t * 100 for p, t in zip(spans, offsets, strict=True)]
        last = offsets.index(0)
        best = min(costs)
        fixed += costs[last]
        reselected += best
        changed += costs.index(best) != last
    scale = len(rows) * NS_PER_MS * 100
    return dict(
        percent=percent,
        fixed_ms=fixed / scale,
        reselected_ms=reselected / scale,
        changed_last=changed,
    )


def _summary(rows):
    _check(type(rows) is list and len(rows) == len(STEPS))
    for step, row in zip(STEPS, rows, strict=True):
        _check(type(row) is dict and row.keys() == {"step", *AXES})
        _check(type(row["step"]) is int and row["step"] == step)
        for axis in AXES:
            values = row[axis]
            _check(
                type(values) is dict
                and values.keys() == {"offset_ns", "index_call_ns", "post_rollout_ns"}
            )
            for array in values.values():
                _check(type(array) is list and len(array) == RANKS)
                _check(all(type(n) is int and abs(n) < 2**63 for n in array))
            _check(max(values["offset_ns"]) == 0)
            _check(
                all(
                    0 < inner <= outer
                    for inner, outer in zip(
                        values["index_call_ns"], values["post_rollout_ns"], strict=True
                    )
                )
            )
    scenarios = {
        span: {
            axis: [_scenario(rows, span, axis, pct) for pct in REDUCTIONS]
            for axis in AXES
        }
        for span in (INNER, OUTER)
    }
    hold = any(scenarios[INNER][axis][-1]["reselected_ms"] < 100 for axis in AXES)
    return dict(version=1, steps=rows, scenarios=scenarios, hold=int(hold))


def validate(data):
    """Check anonymous arrays and recompute every sensitivity and the gate."""
    _check(type(data) is dict and "steps" in data)
    expected = _summary(data["steps"])
    _check(data == expected)
    # JSON distinguishes booleans, integers and floating-point summaries.
    _check(json.dumps(data, sort_keys=True) == json.dumps(expected, sort_keys=True))
    return data


def report(data):
    """Render the independent host and current-stream sensitivity estimates."""
    scenarios = validate(data)["scenarios"]
    decision = (
        "**Hold.** At least one clock gives a ceiling below 100 ms per update."
        if data["hold"]
        else "**Investigate further.** Both ceilings reach 100 ms per update."
    )
    lines = [
        "# Index call sensitivity at 768 tokens",
        "",
        "Updates 221–244 on eight ranks. " + decision,
        "",
        "Each scenario shortens one span on every rank with all other costs "
        "fixed. Savings are the mean advance in gradient synchronization entry "
        "on the original latest rank and after selecting the latest rank again.",
        "",
        "| Span | Clock | Reduction | Fixed rank ms | Reselected ms | Rank changes |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key, label in ((INNER, "Index call"), (OUTER, "Post-rollout")):
        for axis in AXES:
            for row in scenarios[key][axis]:
                lines.append(
                    f"| {label} | {axis} | {row['percent']}% | {row['fixed_ms']:.2f} "
                    f"| {row['reselected_ms']:.2f} | {row['changed_last']}/24 |"
                )
    lines += [
        "",
        "Only the 100% index-call rows set the screen. The outer span includes "
        "the index call. Both clocks observe the same work. Do not add the "
        "estimates. Stream intervals include queued waits and idle time. "
        "Calibration affects close arrivals, with ties resolved by rank order. "
        "These ceilings establish neither CPU attribution nor training speedup.",
    ]
    return "\n".join(lines)


def _unique(pairs):
    result = dict(pairs)
    _check(len(result) == len(pairs))
    return result


if __name__ == "__main__" and sys.argv[0] != "-":
    try:
        _check(sys.argv[1:] in (["--collect"], ["--check"], ["--report"]))
        obj = json.load(sys.stdin, object_pairs_hook=_unique)
        if sys.argv[1] == "--report":
            print(report(obj))
        else:
            read = collect if sys.argv[1] == "--collect" else validate
            print(json.dumps(read(obj), allow_nan=False))
    except (ArithmeticError, KeyError, TypeError, ValueError):
        sys.exit("Invalid index timing evidence")
