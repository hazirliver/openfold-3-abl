"""Print the archived short and sustained H100 BF16 calibrations as Markdown."""

import json
import math
import re
from collections import Counter

from scripts.openbind.profiling import check_shape_power as power
from scripts.openbind.profiling import check_shape_sustain as sustain
from scripts.openbind.profiling import shape_census as census
from scripts.openbind.profiling.hopper_checks import unique

ROOT = census.ROOT / "hopper-20261225"


def require(ok):
    if not ok:
        raise ValueError("Mismatched shape report evidence")


def receipt(data, job, experiment, validate):
    require(data.keys() == {"job_id", "experiment", "manifest_sha256", "records"})
    require(type(data["job_id"]) is int and data["job_id"] == job)
    require(
        data["experiment"] == experiment
        and re.fullmatch("[0-9a-f]{64}", data["manifest_sha256"])
    )
    (row,) = data["records"]
    validate(row)
    return row


def trace_times(data):
    """Reconcile the scope totals with the inferred product counts."""
    require(data["scope"] == "archived_cueq_forward_including_replay")
    require(data["attribution"] == "inferred_from_scopes_and_symbols")
    require(data["steps"] == list(census.STEPS) and data["blocks"] == census.BLOCKS)
    require(data["profiles"].keys() == census.CROPS.keys())
    passes = [1 + int(census.SCHEDULES[42][s - 201]) for s in census.STEPS]
    blocks = (sum(passes) + len(passes)) * sum(census.BLOCKS.values())
    result = {}
    for case, n in census.CROPS.items():
        profile = data["profiles"][case]
        require(profile["crop"] == n and profile["observed_forward_passes"] == passes)
        require(
            profile["inferred_replays"] == len(passes)
            and profile["unassigned"] == [f"add_{n}"]
        )
        factors = Counter()
        for leaves in census.mapping(n).values():
            for _, name, count in leaves:
                factors[name] += count
        require(profile["shapes"].keys() == factors.keys())
        for name, factor in factors.items():
            row = profile["shapes"][name]
            count = factor * blocks
            require(
                row["estimated_products"] == count
                and row["products_per_block"] == factor
            )
            low, high = row["step_mean_us_range"]
            us = row["estimated_us_per_product"]
            require(0 < low <= us <= high and math.isfinite(high))
            require(math.isclose(us * count, row["observed_scoped_us"]))
            require(
                math.isclose(
                    us * count / (len(passes) * 1000),
                    row["observed_scoped_ms_per_update"],
                )
            )
            result[name] = us
    return result


def span(values, digits=0):
    lo, hi = f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"
    return lo if lo == hi else f"{lo}–{hi}"


def label(name):
    op, n, *widths = name.split("_")
    operation = "→".join(widths) if op == "mm" else op.upper()
    return f"{n} · {operation}"


def rate(window):
    if window["tflops"] is None:
        return window["minimum_gb_s"] / 1000
    return window["tflops"]


def pairs(row):
    # Each schedule runs once in table order and once in reverse.
    for i in range(len(row["cases"])):
        first = row["windows"][i]
        yield first["case"], [first, row["windows"][-1 - i]]


def spread(row):
    return max(
        100 * (max(map(rate, pair)) / min(map(rate, pair)) - 1)
        for _, pair in pairs(row)
    )


def render(short, long, counts):
    short = receipt(short, 9331, "shape-power", power.validate)
    long = receipt(long, 9332, "shape-sustain", sustain.validate)
    estimates = trace_times(counts)
    require(long["cases"] == {k: short["cases"][k] for k in sustain.NAMES})
    require(
        estimates.keys() == {k for k, v in short["cases"].items() if v["op"] != "add"}
    )
    cap = short["windows"][0]["limit_w"]
    require(cap == long["windows"][0]["samples"][0]["limit_w"])
    samples = [s for w in long["windows"] for s in w["samples"]]
    full = sum(s["activity_pct"] == 100 for s in samples)
    flags = sum(w["clock_event_counts"]["sw_power_cap"] for w in long["windows"])
    matrix_w = [w["trapezoid_w"] for w in long["windows"] if w["tflops"] is not None]
    add_w = [w["trapezoid_w"] for w in long["windows"] if w["tflops"] is None]
    threshold = 0.9 * cap
    direct = sum(w["trapezoid_w"] >= threshold for w in long["windows"])
    energy = sum(w["watts"] >= threshold for w in long["windows"])
    above = sum(w["watts"] > cap for w in short["windows"])
    gap = max(abs(w["trapezoid_minus_energy_w"]) for w in long["windows"])
    lines = [
        "# BF16 throughput and board power on one H100",
        "",
        f"GPU activity reached 100% in **{full}/{len(samples)}** sustained samples. "
        f"Direct readings averaged **{span(matrix_w, 1)} W** across individual "
        f"matrix windows and **{span(add_w, 1)} W** during addition. "
        f"The software power cap flag appeared in **{flags}/{len(samples)}**. "
        f"The enforced limit was {cap:g} W. "
        "Activity alone cannot establish Tensor Core use.",
        "",
        "Each CUDA Graph repeated one operation on preallocated buffers. "
        "Each job ran the shapes in table order and then in reverse. "
        "Rates are TFLOP/s for matrix products and logical TB/s for ADD. "
        "A multiply-add counts twice. ADD counts two reads and one write. "
        "Physical HBM traffic may differ.",
        "",
        "## Short windows and training traces",
        "",
        "[Job 9331](shape-power.json) used ≥0.5 s warmup and ≥1.25 s timing. "
        "Ranges span two windows per shape. GPU activity and SM clock come "
        "from one midpoint reading per window.",
        "",
        "| N · operation | Trace µs | Graph µs | Rate | GPU % | SM MHz | Energy W |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, pair in pairs(short):
        trace = f"{estimates[name]:.2f}" if name in estimates else "—"
        lines.append(
            f"| {label(name)} | {trace} "
            f"| {span([w['ms_per_call'] * 1000 for w in pair], 2)} "
            f"| {span([rate(w) for w in pair], 2)} "
            f"| {span([w['activity_pct'] for w in pair])} "
            f"| {span([w['sm_mhz'] for w in pair])} "
            f"| {span([w['watts'] for w in pair], 1)} |"
        )
    lines.extend(
        [
            "",
            "Arrows give input and output widths for N² rows. BMM multiplies "
            "128 pairs of N × N matrices. ADD uses N² × 128 dense inputs.",
            "",
            "The [training census](shape-census.json) estimates µs per product "
            "from rank 0 cuEq scopes on updates 233–237 including checkpoint "
            "replay. Those scopes do not isolate ADD. BMM layouts, clocks and "
            "cache reuse can differ. These comparisons cannot predict training "
            "speedup.",
            "",
            f"Energy deltas implied more than {cap:g} W in {above}/20 short windows. "
            "Short counter intervals can disagree with the enforced power limit.",
            "",
            "## Sustained repeats at 768",
            "",
            "[Job 9332](shape-sustain.json) used ≥2 s warmup and ≥6 s timing. "
            "A and B identify the two orders. Each window includes 25 "
            "readings about 250 ms apart.",
            "",
            "| N · operation | Order | Graph µs | Rate | GPU % | SM MHz "
            "| Direct W | Energy W | Cap flags |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, pair in pairs(long):
        for order, w in zip("AB", pair, strict=True):
            readings = w["samples"]
            lines.append(
                f"| {label(name)} | {order} | {1000 * w['ms_per_call']:.2f} "
                f"| {rate(w):.2f} | {span([s['activity_pct'] for s in readings])} "
                f"| {span([s['sm_mhz'] for s in readings])} "
                f"| {w['trapezoid_w']:.1f} | {w['watts']:.1f} "
                f"| {w['clock_event_counts']['sw_power_cap']}/{len(readings)} |"
            )
    lines.extend(
        [
            "",
            "Direct W averages NVML power readings by trapezoidal integration. "
            "Energy W divides the energy change by its own elapsed time. "
            f"The largest absolute difference was {gap:.1f} W. "
            "The driver can smooth power readings. Flags count samples "
            "and give no duration.",
            "",
            f"At 90% of the limit ({threshold:g} W), {direct}/8 windows met "
            f"the threshold by direct power and {energy}/8 by energy.",
            "",
            f"The largest rate spread between orders was {spread(short):.2f}% "
            f"for short windows and {spread(long):.2f}% for sustained windows, "
            "relative to the lower rate for each shape.",
        ]
    )
    return "\n".join(lines)


def report(folder=ROOT):
    def read(name):
        return json.loads(
            (folder / f"shape-{name}.json").read_text(), object_pairs_hook=unique
        )

    return render(read("power"), read("sustain"), read("census"))


if __name__ == "__main__":
    print(report())
