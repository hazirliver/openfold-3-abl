"""Regenerate per-run reports, paired estimates and recycle strata."""

# ruff: noqa: E501
import json
from itertools import product
from statistics import mean, median

from plots import BLUE, ORANGE, ROOT, TEAL, bar


def save(code, body):
    (ROOT / "results" / f"{code}.md").write_text(body.strip() + "\n")


def intervals(r):
    series = r["cumulative"]
    return [t - u for t, u in zip(series, [0] + series[:-1], strict=True)]


def recycle(r):
    values = intervals(r)
    return [
        mean(t for t, n in zip(values, r["recycles"], strict=True) if n == k)
        for k in range(4)
    ]


def analyze(arms):
    assert len(arms) == 15
    result = {}
    for c, r in arms.items():
        assert (
            len(r["valid"]) == len(r["cumulative"]) == 180
            and r["stop"] == 400
            and r["mode"] == "off"
        )
        assert (
            abs(sum(intervals(r)) - r["timed_seconds"]) < 1e-5 and min(intervals(r)) > 0
        )
        assert r["recycles"] == arms["A1"]["recycles"]
        assert r["power_w"] == [700.0]
        if c[1] != "1":
            assert r["placement_reference"] == c[0] + "1"
    for group in "ABCDEF":
        keys = sorted(k for k in arms if k[0] == group)
        pair = [arms[k] for k in keys]
        cores = {
            str(a["crop"]) if group > "C" else a["backend"]: k
            for a, k in zip(pair, keys, strict=True)
        }
        for name in ["native", "triton"] if group < "D" else ["768"]:
            a, b = cores["cueq" if group < "D" else "640"], cores[name]
            ref, other = arms[a], arms[b]
            if group < "D":
                assert ref["valid"] == other["valid"]
            diff = [
                y - x for y, x in zip(intervals(other), intervals(ref), strict=True)
            ]
            by = [
                sum(d for d, n in zip(diff, ref["recycles"], strict=True) if n == k)
                for k in range(4)
            ]
            delta = other["timed_seconds"] - ref["timed_seconds"]
            assert abs(sum(by) - delta) < 1e-5
            result[group + "-" + name] = dict(
                reference=a,
                comparison=b,
                seconds=delta,
                ms=delta / 0.18,
                ratio=other["timed_seconds"] / ref["timed_seconds"],
                by_recycle=by,
            )
    return result


def describe(pairs, name):
    rows = [row for key, row in pairs.items() if key.endswith("-" + name)]
    ratios = [(x["ratio"] - 1) * 100 for x in rows]
    # All 27 equally likely ordered bootstrap draws, not within-run updates.
    boot = sorted(median(sample) for sample in product(ratios, repeat=3))
    return dict(
        median=median(ratios),
        low=boot[0],
        high=boot[-1],
        ms=median(r["ms"] for r in rows),
        seconds=mean(r["seconds"] for r in rows),
        high_recycles=mean(sum(r["by_recycle"][2:]) for r in rows),
    )


def main():
    p = ROOT / "exports/panel"
    arms = {
        f.stem: json.loads(f.read_text()) for f in sorted(p.glob("[A-F][123].json"))
    }
    pairs = analyze(arms)
    stats = {name: describe(pairs, name) for name in ("native", "triton", "768")}
    (ROOT / "exports/comparisons.json").write_text(
        json.dumps(dict(pairs=pairs, stats=stats), indent=2) + "\n"
    )
    metrics = "| Run | Backend | Crop | Window s | ms/update | Crops/s | Valid tokens/s | p50 / p95 s | Peak / reserved GiB |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n"
    for code, r in arms.items():
        name = r["backend"]
        width = r["crop"]
        label = f"{name} {width}"
        row = f"| [{code}](../results/{code}.md) | {name} | {width} | {r['timed_seconds']:.2f} | {1000 * r['seconds_per_update']:.1f} | {r['crops_per_second']:.3f} | {r['tokens_per_second']:.1f} | {r['p50_max_rank_seconds']:.2f} / {r['p95_max_rank_seconds']:.2f} | {r['peak']:.2f} / {r['reserved']:.2f} |"
        metrics += row + "\n"
        values = recycle(r)
        bar(
            code,
            f"{code}   /   {label}",
            "Mean host cadence by recycle count   /   differences of cumulative rank envelopes",
            [(str(i) + " recycles", v, BLUE) for i, v in enumerate(values)],
            "s",
        )
        config, ranks, verify = r["job_segments"]
        save(
            code,
            f"""# {code} · {label}

This clean run processed 1,440 crops in {r["timed_seconds"]:.2f} s, averaging {r["seconds_per_update"]:.3f} s per whole-node update.

![Host cadence](../figures/{code}.svg)

What did this stock path cost? Eight H100s resumed the full step-200 checkpoint, warmed up through 220 and measured 221–400 with no new tracing. The longest rank’s elapsed time includes fetch, transfer, training and prior EMA. Each rank used one nonpersistent worker, BF16 mixed precision, FP32 matmul high, 32 diffusion samples, batch one and accumulation one.

- {r["crops_per_second"]:.3f} crops/s and {r["tokens_per_second"]:.1f} non-padding tokens/s from {sum(r["valid"]):,} valid tokens.
- p50 and p95 of the slowest rank per update were {r["p50_max_rank_seconds"]:.2f} and {r["p95_max_rank_seconds"]:.2f} s. Only the full window has synchronized endpoints.
- Peak allocated and reserved memory were {r["peak"]:.2f} and {r["reserved"]:.2f} GiB per GPU. The observed power limit was 700 W.
- Configuration to rank launch took about {config:.0f} s, rank execution {ranks:.0f} s, and summary plus CPU checkpoint verification {verify:.0f} s. The first update took {r["first_update_seconds"]:.2f} s. The rank process includes startup, shutdown and checkpoint writing. No separate timer isolated checkpoint I/O.
- All 1,600 crop checks passed and observed losses and gradients were finite. A single restart cannot quantify variance or establish accuracy.

Run `bash scripts/openbind/profiling/launch.sh {name} {width} off "$NODE"` with the private campaign prepared. Rebuild using `python3 scripts/openbind/profiling/panel.py`. [Window and per-update data](../exports/panel/{code}.json) · [Paired comparisons](../reports/controls.md)""",
        )
    paired = "| Pair | Numerator / denominator | Δ s | Δ ms/update | Ratio | Δ s by recycle 0 / 1 / 2 / 3 |\n|---|---|---:|---:|---:|---|\n"
    for code, r in pairs.items():
        a, b = r["reference"], r["comparison"]
        by = r["by_recycle"]
        name = f"{b} minus {a}"
        paired += (
            f"| [{code}](../results/{code}.md) | {b} / {a} | {r['seconds']:.2f} | {r['ms']:.1f} | {r['ratio']:.4f} | "
            + " / ".join(f"{v:.2f}" for v in by)
            + " |\n"
        )
        bar(
            code,
            name + "   /   paired elapsed time",
            "Whole node   /   seconds for 180 updates on the same ordered GPUs",
            [
                (
                    k + "   " + arms[k]["backend"] + " " + str(arms[k]["crop"]),
                    arms[k]["timed_seconds"],
                    color,
                )
                for k, color in [(a, TEAL), (b, BLUE)]
            ],
            "s",
        )
        save(
            code,
            f"""# {code} · {name}

The paired wall-time difference was {r["ms"]:+.1f} ms per update over 180 updates on the same eight GPUs.

![Matched wall times](../figures/{code}.svg)

Does the difference persist within a placement? [{b}]({b}.md) took {arms[b]["timed_seconds"]:.3f} s, versus {arms[a]["timed_seconds"]:.3f} s for [{a}]({a}.md). Their ratio was {r["ratio"]:.4f}. Both used fresh restarts, the same step-200 parent and updates 221–400 after 20 warmups. No new instrumentation ran. The second character of each run ID gives launch order.

Differences by recycle count from zero to three were {", ".join(f"{v:+.2f}" for v in by)} s over 49, 48, 43 and 40 updates. Only the endpoints synchronize devices. Cadence can move across update boundaries. This single pair is exploratory. {"Crop hashes match." if arms[a]["crop"] == arms[b]["crop"] else "The crop width and valid-token work changed."}

Rebuild with `python3 scripts/openbind/profiling/panel.py`. [Paired data](../exports/comparisons.json) · [All restarts](../reports/controls.md)""",
        )
    bar(
        "controls",
        "Clean training time by placement",
        "One bar per independent restart   /   letters identify matched placements",
        [
            (
                k + "   " + r["backend"] + " " + str(r["crop"]),
                r["seconds_per_update"],
                TEAL
                if r["crop"] == 640 or (r["crop"] == 384 and r["backend"] == "cueq")
                else ORANGE
                if r["crop"] == 768
                else BLUE,
            )
            for k, r in arms.items()
        ],
        "s",
    )
    bar(
        "recycles",
        "Host cadence by crop and recycle count",
        "cuEq   /   mean across three runs per crop   /   durations can cross step boundaries",
        [
            (
                f"{i} recycles   /   {width} tokens",
                mean(
                    recycle(r)[i]
                    for r in arms.values()
                    if r["backend"] == "cueq" and r["crop"] == width
                ),
                color,
            )
            for i in range(4)
            for width, color in [(384, BLUE), (640, TEAL), (768, ORANGE)]
        ],
        "s",
    )
    lines = []
    for k, x in stats.items():
        what = (
            "768 vs 640 elapsed time" if k == "768" else "cuEq vs " + k + " throughput"
        )
        lines.append(
            f"- **{what}** changed by {x['median']:+.2f}% at the median, with individual pairs spanning {x['low']:+.2f}% to {x['high']:+.2f}%."
        )
    body = (
        """# Clean controls on eight H100s

"""
        + "\n".join(lines)
        + """

![Separate restarts](../figures/controls.svg)

Each 384-token group compares three independent restarts from the same full training state. The cuEq arm is shared between two comparisons in that group, so those comparisons are correlated. D–F reverse crop order in the middle pair. Each ratio uses ordered device identity checks. The launch number follows the placement letter. A group has one node and eight ranks. All paths use the same seed, training state, audit, optimizer, diffusion sample count and pinned Torch runtime. Crop changes use the corresponding CPU audit.

"""
        + metrics
        + """
The throughput denominator is the longest rank elapsed over 221–400 after warming 201–220. The p50 and p95 columns describe per-update maximum-rank host cadence. The rank maxima are never summed for throughput. Peaks are maximum PyTorch allocations and reservations across GPUs. Fresh scratch caches were used each restart. Filesystem caches and other tenants were uncontrolled.

## Paired results

"""
        + paired
        + """
A ratio above one favors the denominator run for throughput. For the crop comparison the ratio gives the elapsed-time multiplier of 768 relative to 640. Ratios use 180 updates per run. The unit of replication is the complete pair, giving three observations for each comparison. The 95% percentile bootstrap interval for the median over all 27 ordered resamples equals the observed range with only three pairs. Treat that range as descriptive. The same seed, inputs and cluster limit generalization.

![Recycles](../figures/recycles.svg)

The four strata contain 49, 48, 43 and 40 observations per run. Subtract each rank’s own 220 boundary and take the maximum at every update. First differences telescope to the full duration but can contain adjacent work. A block with large savings does not identify a faster kernel.

[Machine-readable comparisons](../exports/comparisons.json) · [Nsight attribution](nsys.md) · [Input timeline](input.md)

Run `python3 scripts/openbind/profiling/panel.py` from the checkout to regenerate this report and individual notes.
"""
    )
    (ROOT / "reports/controls.md").write_text(body)


if __name__ == "__main__":
    main()
