"""Emit an offline reader for the private clocks and check its anonymous output."""

import argparse
import json
import math
import sys
from pathlib import Path

from scripts.openbind.profiling import phase_clock
from scripts.openbind.profiling.hopper_checks import unique

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "docs/research/profiling/hopper-20261225"
CALL = """
import sys
try:
    root = Path.cwd()
    proof = extract(root, int(sys.argv[1]))
    arrivals = skew(root, proof, segments)
    lag = diagnose(root / "observations/candidate-phases", proof)
    print(json.dumps(dict(proof=proof, arrivals=arrivals, lag=lag), allow_nan=False))
except Exception as err:
    tb = err.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    name = tb.tb_frame.f_code.co_name
    sys.exit(f"Phase follow-up failed in {name} at line {tb.tb_lineno}")
"""


def emit():
    energy, marker, _ = (
        (HERE / "phase_energy.py").read_text().partition('if __name__ == "__main__":')
    )
    require(marker)
    return "\n".join(
        [
            energy,
            (HERE / "phase_skew.py").read_text(),
            (HERE / "phase_lag.py").read_text(),
            CALL,
        ]
    )


def require(ok):
    if not ok:
        raise ValueError("Invalid phase follow-up")


def numeric(data):
    if isinstance(data, dict):
        return all(
            k.replace("_", "").isalnum() and len(k) < 48 and numeric(v)
            for k, v in data.items()
        )
    if isinstance(data, list):
        return all(map(numeric, data))
    return data is None or type(data) in (int, float) and math.isfinite(data)


def validate(data, proof):
    require(set(data) == {"proof", "arrivals", "lag"} and data["proof"] == proof)
    a, lag = data["arrivals"], data["lag"]
    require(numeric(a) and numeric(lag) and a["job"] == lag["job"] == proof["job"])
    require(a["nodes"] == proof["nodes"] and a["local_windows"] == 24 * proof["nodes"])
    require(set(a["phases"]) <= phase_clock.LABELS | {"unassigned", "carry"})
    for field, target in [
        ("latest_minus_mean_ms", "latest_minus_mean_ms"),
        ("latest_minus_first_ms", "spread_ms"),
    ]:
        require(
            math.isclose(
                sum(x[field] for x in a["phases"].values()), a[target], abs_tol=1e-6
            )
        )
    require(
        math.isclose(
            a["spread_ms"],
            sum(w["stream"]["arrival_spread_ms"] for w in proof["sync_windows"])
            / a["local_windows"],
        )
    )
    for row in a["phases"].values():
        require(
            0 <= row["cap_to_median_ms"] <= row["removed_ms"] <= row["latest_ms"] + 1e-6
        )
    require(lag["fit_through"] == 232 and lag["fit_ranks"] == 4)
    require(
        set(lag["models"])
        == {
            "trailing_100ms",
            "trailing_1s",
            "centered_1s",
            "fit_lag_100ms",
            "fit_trailing",
            "fit_both",
        }
    )
    require(set(lag["samples"]) == {"fit", "later", "other_ranks", "both"})
    require(min(lag["samples"].values()) > 0)
    for v in lag["models"].values():
        require(
            v["width_ms"] in lag["width_ms"] and v["end_lag_ms"] in lag["end_lag_ms"]
        )
        for k in lag["samples"]:
            require(0 <= v[k]["mae_w"] <= v[k]["rmse_w"] + 1e-6)
    return dict(arrivals=a, lag=lag)


def report(suffix=""):
    def read(name):
        path = ROOT / f"stack-compile-768-{name}{suffix}.json"
        return json.loads(path.read_bytes(), object_pairs_hook=unique)

    q = read("phases")
    require(q["nodes"] == (2 if suffix == "-2x4" else 1))
    require(("receiver" in q) == (suffix == "-receiver"))
    result = validate(dict(proof=q, **read("followup")), q)
    a, lag = result["arrivals"], result["lag"]
    count = a["local_windows"]
    rho = a["centered_height_correlation"]
    corr = f"{rho:.3f}" if rho is not None else "undefined"
    lines = [
        "# Where ranks lose time before gradient synchronization",
        "",
        f"Job {a['job']} on {a['nodes']}×{q['per_node']} H100s. "
        f"The first and last local arrivals were {a['spread_ms']:,.1f} ms "
        "apart on average. The last rank arrived "
        f"{a['latest_minus_mean_ms']:,.1f} ms after the local mean. "
        f"Each of the {count} node-update windows starts at the previous "
        "gradient sync exit, or the opening clock anchor for update 221. "
        "Carry is the starting offset within the host. All times in ms.",
        "",
        "| Phase | Last rank | All ranks | Last − mean | Last − first | Median cap |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in sorted(
        a["phases"].items(), key=lambda item: -item[1]["latest_minus_mean_ms"]
    ):
        lines.append(
            f"| `{name}` | {row['latest_ms']:,.1f} | {row['mean_ms']:,.1f} | "
            f"{row['latest_minus_mean_ms']:+.1f} | "
            f"{row['latest_minus_first_ms']:+.1f} | "
            f"{row['cap_to_median_ms']:.1f} |"
        )
    lines.extend(
        [
            "",
            "The signed columns sum to the measured gaps before rounding. Last "
            "and first refer to sync entry on each update. The median cap is "
            "a sensitivity test. Reduce only above-median costs of that phase "
            "to its local median, hold everything else fixed and recompute the "
            "last arrival. The slowest rank can change. Avoid adding these "
            "scenarios or treating them as measured speedups.",
            "",
            "The last local rank had the greatest compiled input height in "
            f"{a['latest_max_height']}/{count} windows and the greatest input "
            f"wait in {a['latest_max_wait']}/{count}. After subtracting each "
            "host and update mean, the correlation between height and arrival "
            f"time was {corr}. Input size can affect several phases. This "
            "association does not identify a single cause.",
            "",
            "## Why energy and direct power can disagree",
            "",
            "Estimate direct power from energy counter differences over candidate "
            "windows. Fit on ranks 0–3 at updates 221–232. Test on later updates, "
            "the other ranks, and both. Every model uses the same eligible "
            "timestamps within a split. Positive end lag places the end of "
            "the window before the reading. Negative lag uses future counter "
            "values. Errors are root mean square in watts.",
            "",
            "| Window | Width ms | End lag ms | Fit | Later | Other ranks | Both |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    splits = ("fit", "later", "other_ranks", "both")
    for name, r in lag["models"].items():
        lines.append(
            f"| {name.replace('_', ' ')} | {r['width_ms']} | {r['end_lag_ms']} | "
            + " | ".join(f"{r[s]['rmse_w']:.1f}" for s in splits)
            + " |"
        )
    lines.extend(
        [
            "",
            "Sample counts in table order are "
            + ", ".join(f"{lag['samples'][s]:,}" for s in splits)
            + ". Readings overlap in time. Quantized counters complicate the "
            "shortest windows. Treat the fit as an empirical check on lag. "
            "It does not establish a sensor specification. The original "
            "phase estimates remain unchanged.",
            "",
            f"[Phase totals](stack-compile-768-phases{suffix}.md) · "
            f"[Anonymous aggregates](stack-compile-768-followup{suffix}.json)",
        ]
    )
    return "\n".join(lines)


def status(result):
    data = result["arrivals"]
    print(
        {
            k: round(v, 4) if v is not None else v
            for k, v in data.items()
            if k != "phases"
        }
    )
    top = sorted(
        data["phases"].items(), key=lambda x: -abs(x[1]["latest_minus_mean_ms"])
    )
    for k, row in top[:10]:
        print(k, [round(v, 2) for v in row.values()])
    for k, v in result["lag"]["models"].items():
        print(
            k,
            v["width_ms"],
            v["end_lag_ms"],
            [round(v[s]["rmse_w"], 1) for s in result["lag"]["samples"]],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit", action="store_true")
    parser.add_argument("--report", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--two-nodes", action="store_true")
    mode.add_argument("--receiver", action="store_true")
    args = parser.parse_args()
    suffix = "-2x4" if args.two_nodes else "-receiver" if args.receiver else ""
    if args.emit:
        print(emit())
    elif args.report:
        print(report(suffix))
    else:
        path = ROOT / f"stack-compile-768-phases{suffix}.json"
        verified = json.loads(path.read_bytes(), object_pairs_hook=unique)
        require(verified["nodes"] == 1 + args.two_nodes)
        require(("receiver" in verified) == args.receiver)
        result = validate(json.load(sys.stdin, object_pairs_hook=unique), verified)
        path = ROOT / f"stack-compile-768-followup{suffix}.json"
        if path.exists():
            require(json.loads(path.read_bytes(), object_pairs_hook=unique) == result)
        else:
            with path.open("x") as output:
                output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
        status(result)
