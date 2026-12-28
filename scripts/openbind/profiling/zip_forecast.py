"""Forecast 384-token decoder trials from CPU parity and a fixed training trace.

Run with a Hopper evidence directory and optionally --window prefix|full.
The intervals describe sensitivity to model assumptions. They have no
assigned confidence level and assume service gains persist on later draws.
Hold GPU work, handoff, residual gaps and pre-window work fixed. The CPU
replay measures rank totals, so per-draw savings are necessarily modeled.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median

EVIDENCE = (
    Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
)
DEPTHS = (8, 12)
ARMS = ("baseline", "candidate")
ZERO = (0.0,) * 8


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def service(data, updates):
    """Extract timed wall and process CPU reductions, excluding 20 warmups."""
    stop = updates + 200
    require(
        updates in (44, 200)
        and data["ranks"] == 8
        and data["updates"] == updates
        and data["matched_batches"] == data["audited_batches_per_arm"] == 8 * updates
        and data["different_batches"] == 0
        and data["baseline"]["depth"] == data["candidate"]["depth"] == 8
        and data["baseline"]["tensors"] == data["candidate"]["tensors"] > 0,
        "Need matched depth-8 CPU replay",
    )
    stream = data["stream"]
    rates = {}
    previous = {}
    for window in dict.fromkeys(("221_244", f"221_{stop}", f"201_{stop}")):
        pair = stream[window]
        for side in ARMS:
            t = pair[side]["total"]
            require(
                all(type(v) is int and v >= 0 for v in t.values()),
                "Invalid CPU replay counts",
            )
            require(
                all(
                    positive(t["native_" + key])
                    for key in ("members", "ns", "input_bytes", "output_bytes")
                )
                if side == "candidate"
                else t["native_members"] == t["native_ns"] == 0,
                "Unexpected decoder dispatch",
            )
            require(
                0 <= t["fallback_ns"] <= t["elapsed_ns"] - t["native_ns"],
                "Invalid ZIP time",
            )
        rates[window] = {}
        for clock in ("elapsed", "cpu"):
            a, b = (pair[side][clock + "_s_by_rank"] for side in ARMS)
            for side, values in zip(ARMS, (a, b), strict=True):
                require(
                    len(values) == 8
                    and all(map(positive, values))
                    and all(
                        x > y
                        for x, y in zip(
                            values, previous.get((side, clock), ZERO), strict=True
                        )
                    )
                    and round(sum(values) * 1e9) == pair[side]["total"][clock + "_ns"],
                    "Missing or inconsistent rank times",
                )
                previous[side, clock] = values
            rates[window][clock] = [1 - y / x for x, y in zip(a, b, strict=True)]
            rates[window][clock + "_pooled"] = 1 - sum(b) / sum(a)
    return rates[f"221_{stop}"]


def replay(timeline, depth, rates=ZERO, last=400, *, before_ms=0):
    """Signed per-rank extension of hopper_queue.simulate in milliseconds.

    Each order-preserving worker starts after both its previous collation
    and the refill from depth draws ago. Compare new vs old earliest starts.
    Keep the measured residuals, including post-collation handoff. Advance
    the next trainer request by the change in the final collective arrival.
    """
    require(
        depth in DEPTHS
        and type(before_ms) in (int, float)
        and math.isfinite(before_ms)
        and before_ms >= 0
        and len(rates) == 8
        and all(math.isfinite(r) and r < 1 for r in rates),
        "Invalid depth or service reductions",
    )
    require(
        list(timeline) == list(map(str, range(221, 401))), "Expected 180 timed updates"
    )
    origin = shift = 0.0
    releases, previous = [], []
    for i, entry in enumerate(timeline.values()):
        rows = entry["ranks"]
        require([r["rank"] for r in rows] == list(range(8)), "Unexpected rank order")
        ready, received, arrivals = [], [], []
        for rank, row in enumerate(rows):
            work = row["worker"]
            start = origin + work["create_all_features"][0]
            end = origin + work["collate"][1]
            a, b = (origin + x for x in work["create_msa_features"])
            request, acquired = (origin + x for x in row["wait"])
            require(
                start <= a <= b <= end
                and request <= acquired
                and row["wait"][1] <= row["arrival"] - before_ms
                and positive(row["end"])
                and positive(row["arrival"]),
                "Bad worker timeline",
            )
            advance = 0.0
            if i:
                old, new = previous[rank]
                if i >= 8:
                    old = max(old, releases[i - 8][rank][0])
                if i >= depth:
                    new = max(new, releases[i - depth][rank][1])
                require(old <= start + 250, "Inconsistent queue order")
                if start > 0:
                    advance = min(start, old - new)
            if 221 + i <= last:
                advance += rates[rank] * max(0, b - max(a, 0))
            ready.append((end, end - advance))
            earlier = max(request, end) - max(request - shift, end - advance)
            received.append((acquired, acquired - earlier))
            arrivals.append(row["arrival"] - earlier - before_ms)
        releases.append(received)
        previous = ready
        shift = max(r["arrival"] for r in rows) - max(arrivals)
        origin += min(r["end"] for r in rows)
    require(math.isfinite(shift) and shift < origin, "Invalid replay result")
    return shift / len(timeline)


def forecast(data, marker, clean, updates):
    rates = service(data, updates)
    summary = marker["summary"]
    require(
        summary["depth"] == 8
        and summary["crop"] == 384
        and summary["world_size"] == 8
        and summary["timed_updates"] == 180
        and summary["matched_samples"] == 1600
        and summary["finite"] is True,
        "Expected the audited 384 graph-loop worker trace",
    )
    require(
        clean["provisional"] is False
        and clean["shared_graph_loop"] is True
        and (clean["baseline_depth_verified"], clean["candidate_depth_verified"])
        == DEPTHS
        and len(clean["pairs"]) == 3,
        "Expected three completed depth pairs",
    )
    times = [[p[s]["seconds_per_update"] for p in clean["pairs"]] for s in ARMS]
    require(all(positive(v) for vs in times for v in vs), "Invalid clean times")
    timeline = marker["timeline"]
    base = [replay(timeline, d) for d in DEPTHS]
    service_ms = []
    for rank, factor in enumerate(rates["elapsed"]):
        work = [entry["ranks"][rank]["worker"] for entry in timeline.values()]
        total = sum(w["collate"][1] - w["create_all_features"][0] for w in work)
        msa = sum(
            w["create_msa_features"][1] - w["create_msa_features"][0] for w in work
        )
        service_ms.append(
            dict(
                rank=rank,
                recorded=total / len(work),
                msa=msa / len(work),
                projected=(total - factor * msa) / len(work),
            )
        )
    observed = [(a - b) * 1000 for a, b in zip(*times, strict=True)]
    depth_effect = base[1] - base[0]
    require(depth_effect > 0 and min(observed) > 0, "Cannot compare depth sensitivity")
    # A different intervention, same queue. Stress-test transfer of the model's
    # depth error to decoder savings. The primary estimate is never adjusted.
    scales = [1.0, *(v / depth_effect for v in observed)]
    results = {}
    for depth, controls, queue in zip(DEPTHS, times, base, strict=True):
        scenarios = {
            name: replay(timeline, depth, f if isinstance(f, list) else [f] * 8) - queue
            for name, f in rates.items()
        }
        sensitivity = [ms * factor for ms in scenarios.values() for factor in scales]
        lo, hi = min(sensitivity), max(sensitivity)
        point = scenarios["elapsed"]
        control = median(controls)
        require(hi < min(controls) * 1000, "Impossible timing projection")

        def throughput(seconds, ms):
            return 100 * ms / (seconds * 1000 - ms)

        percent = [throughput(c, s) for c in controls for s in (lo, hi)]
        results[str(depth)] = dict(
            clean_median_s=control,
            clean_range_s=[min(controls), max(controls)],
            scenarios_ms=scenarios,
            saved_ms=point,
            projected_s=control - point / 1000,
            throughput_pct=throughput(control, point),
            sensitivity_ms=[lo, hi],
            sensitivity_s=[min(controls) - hi / 1000, max(controls) - lo / 1000],
            sensitivity_pct=[min(percent), max(percent)],
        )
        # An earlier GPU finish can remove time the CPU previously had for
        # preparing the next batch. Propagate that change through every draw.
        gpu = []
        for ms in (100, 300, 500, 800):
            alone = replay(timeline, depth, before_ms=ms) - queue
            combined = replay(timeline, depth, rates["elapsed"], before_ms=ms) - queue
            gpu.append(
                dict(
                    before_reduction_ms=ms,
                    gpu_alone_ms=alone,
                    gpu_after_decoder_ms=combined - point,
                    combined_ms=combined,
                    combined_s=control - combined / 1000,
                )
            )
        results[str(depth)]["gpu_sensitivity"] = gpu
        if updates == 44:
            results[str(depth)]["no_gain_after_244_ms"] = (
                replay(timeline, depth, rates["elapsed"], last=244) - queue
            )
    return dict(
        cpu_window=[221, 200 + updates],
        training_window=[221, 400],
        extrapolated=updates == 44,
        service_reduction=rates,
        worker_service_ms=service_ms,
        depth_only=dict(model_ms=depth_effect, measured_ms=observed),
        depths=results,
        assumptions=[
            "Scale MSA time by rank wall ratios. Hold GPU work and handoff fixed.",
            "GPU scenarios remove equal time before the first gradient reduction.",
            "Worker times span feature work through collation, excluding handoff.",
            "Ranges assume the measured fractions persist through update 400.",
            "Stress rank or pooled wall/CPU results with measured/model depth ratios.",
            "Use three clean runs per depth. No confidence or cold-start estimate.",
        ],
    )


def check_wide(reference, candidate, updates):
    """Compare CPU budgets only when both consumed the same archived work."""
    for result in (reference, candidate):
        service(result, updates)
    require(
        reference["baseline"]["tensors"] == candidate["baseline"]["tensors"]
        and reference["stream"].keys() == candidate["stream"].keys(),
        "Archive populations differ",
    )
    for key in reference["stream"]:
        small, large = (
            result["stream"][key]["candidate"]["total"]
            for result in (reference, candidate)
        )
        for field in ("members", "input_bytes", "output_bytes"):
            native, fallback = "native_" + field, "fallback_" + field
            require(
                small[native] + small[fallback] == large[native] + large[fallback]
                and small[native] <= large[native],
                "Inconsistent ZIP dispatch or byte volume",
            )
    require(
        candidate["stream"]["221_244"]["candidate"]["total"]["native_members"]
        > reference["stream"]["221_244"]["candidate"]["total"]["native_members"],
        "No additional members used the larger allowance",
    )


def load(folder, window="auto", *, wide=False):
    folder = Path(folder)
    stem = "zip-wide" if wide else "zip"
    if window == "auto":
        window = "full" if (folder / f"{stem}-full-parity.json").exists() else "prefix"

    def read(name):
        return json.loads((folder / name).read_bytes())

    receipt = read(f"{stem}-{window}-parity.json")
    updates = {"full": 200, "prefix": 44}[window]
    if wide:
        check_wide(read(f"zip-{window}-parity.json"), receipt, updates)
    return forecast(
        receipt,
        read("graph-loop-prefetch-8-gc.json"),
        read("graph-loop-prefetch-8-vs-12.json"),
        updates,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=EVIDENCE)
    parser.add_argument("--window", choices=["auto", "prefix", "full"], default="auto")
    parser.add_argument(
        "--wide", action="store_true", help="Use the larger CPU buffer replay"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            load(args.folder, args.window, wide=args.wide), indent=2, allow_nan=False
        )
    )
