"""Join replay metrics to symbol plus launch geometry, preserving unmatched work."""

# ruff: noqa: E501
import csv
import json

from ncu_report import BYTES, HBM, L2, OCC, REG, SCORE, SM, TENSOR
from plots import BLUE, ROOT, TEAL, bar

EXPORT = ROOT / "exports"
CASES = {
    "S01": ["N01", "N03", "N04"],
    "S02": ["N07"],
    "S03": ["N08"],
    "S04": ["N06"],
    "S05": ["N02", "N05"],
    "S06": ["N01", "N03", "N04"],
    "S07": ["N01", "N03", "N04"],
}
NAMES = {
    "N01": "cuEq 384",
    "N02": "cuEq 768",
    "N03": "cuEq 384, small norm",
    "N04": "cuEq 384, pair norm",
    "N05": "cuEq 768, pair norm",
    "N06": "cuEq 640",
    "N07": "Native 384",
    "N08": "Triton 384",
}
CAPTURES = {
    "N01": "K01",
    "N02": "K02",
    "N03": "K03",
    "N04": "K04",
    "N05": "K05",
    "N06": "K06",
    "N07": "K07",
    "N08": "K08",
}


def read(path):
    return json.loads(path.read_text())


def summary(m):
    h, s = m[HBM], m[SM]
    if h is None or s is None:
        return "Unavailable"
    if h >= 70 and s >= 70:
        return "Both high"
    if h >= 70:
        return "High HBM"
    if s >= 70:
        return "High SM"
    return "Unresolved"


def output(k, d):
    top = []
    for op, r in d.items():
        for direction in ("forward", "backward"):
            x = max(
                (x for x in r["entries"] if x["phase"] == direction),
                key=lambda x: x["us"],
            )
            m = x["metrics"]
            top.append((op, direction, x, m))
    title = NAMES[k]
    chart = "util-" + k
    bar(
        chart,
        title + "   /   HBM throughput",
        "Longest ordinary launch per operation and direction   /   counter percentages from replay",
        [
            (op + " " + direction, m[HBM], TEAL if direction == "forward" else BLUE)
            for op, direction, x, m in top
        ],
        "%",
    )
    rows = "\n".join(
        f"| {op} {direction} | {x['ordinal']} | {x['us']:.2f} | {m[SM]:.1f} | {m[TENSOR]:.1f} | {m[HBM]:.1f} | {m[OCC]:.1f} | {summary(m)} |"
        for op, direction, x, m in top
    )
    label = (
        "The native and Triton multiplication case isolates the projection combination, excluding projection and gating. It has a narrower scope than cuEq multiplication."
        if k in ["N07", "N08"]
        else "The operation is the stock cuEq adapter or PyTorch layer normalization."
    )
    if k in ("N06", "N07", "N08"):
        (ROOT / "results" / f"{k}.md").write_text(f"""# {k} · {title} utilization

The busiest HBM reading among the longest launches below was {max(m[HBM] for _, _, _, m in top):.1f}% of sustained peak.

![Selected HBM throughput](../figures/{chart}.svg)

We saved rank 0 inputs, output and incoming gradient on update 236 in {CAPTURES[k]}. A separate GPU reproduced the forward result exactly before collecting counters. Each row selects one kernel by ordinary isolated time, with replay counters on the same ordinal and geometry. {label}

| Call | ID | µs | SM % | Tensor % | HBM % | Occupancy % | Signal |
|---|---:|---:|---:|---:|---:|---:|---|
{rows}

This is a one-call diagnostic. Capture, CUDA fences and kernel replay distort elapsed time. The 70% flag is a screening convention. A faster matched implementation must still reduce end-to-end time. See [counter scope](../reports/utilization.md) and [all launches](../exports/details/{k}.json).

Run `sbatch scripts/openbind/profiling/replay.sbatch "$ATTEMPT" attention multiply norm` after the corresponding capture. Rebuild the note with `python3 scripts/openbind/profiling/utilization.py`.
""")
    return top


def main():
    cases = {
        k: read(EXPORT / "details" / f"{k}.json")
        for k in NAMES
        if (EXPORT / "details" / f"{k}.json").exists()
    }
    records = []
    with (EXPORT / "counters.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "case",
                "path",
                "operation",
                "direction",
                "ordinal",
                "symbol",
                "geometry",
                "ordinary_us",
                "SM_pct",
                "tensor_pct",
                "HBM_pct",
                "occupancy_pct",
                "long_scoreboard_pct",
                "registers",
                "HBM_bytes",
                "L2_bytes",
                "signal",
                "live_shape",
            ]
        )
        for k, d in cases.items():
            top = output(k, d)
            for op, r in d.items():
                for x in r["entries"]:
                    m = x["metrics"]
                    writer.writerow(
                        [
                            k,
                            NAMES[k],
                            op,
                            x["phase"],
                            x["ordinal"],
                            x["name"],
                            "x".join(map(str, x["geometry"])),
                            x["us"],
                            *[
                                m[z]
                                for z in (SM, TENSOR, HBM, OCC, SCORE, REG, BYTES, L2)
                            ],
                            summary(m),
                            x["live"],
                        ]
                    )
            if k in ("N03", "N04", "N05"):
                continue
            for op, direction, x, m in top:
                if op != "attention":
                    continue
                records.append(
                    f"| [{k}](../results/{k}.md) {NAMES[k]} | {direction} #{x['ordinal']} | {x['us']:,.1f} | {m[SM]:.1f} | {m[TENSOR]:.1f} | {m[HBM]:.1f} | {m[OCC]:.1f} | {summary(m)} |"
                )
    rows = []
    chart = []
    result = {}
    for s, ids in CASES.items():
        windows = list(read(EXPORT / (s + ".json"))["windows"].values())
        elapsed = sum(w["wall_ms"] for w in windows)
        busy = 100 * sum(w["gpu_busy_ms"] for w in windows) / elapsed
        solo = 100 * sum(w["nccl_without_other_activity_ms"] for w in windows) / elapsed
        keys = {
            (x["id"], *x["geometry"])
            for c in ids
            if c in cases
            for r in cases[c].values()
            for x in r["entries"]
        }
        allrows = read(EXPORT / "coverage" / (s + ".json"))
        total = sum(x[-1] for x in allrows)
        matched = sum(x[-1] for x in allrows if tuple(x[:7]) in keys)
        share = 100 * matched / total
        name = NAMES[ids[0]]
        chart.append((s + "   " + name, busy, TEAL if busy > 60 else BLUE))
        result[s] = dict(
            busy_pct=busy,
            nccl_only_pct=solo,
            non_nccl_work_ms=total / 1e6,
            compatible_ms=matched / 1e6,
            compatible_pct=share,
        )
        rows.append(
            f"| [{s}](../results/{s}.md) {name} | {busy:.1f}% | {solo:.1f}% | {total / 1e9:.2f} | {share:.1f}% | {100 - share:.1f}% |"
        )
    bar(
        "utilization",
        "Recorded GPU activity across seven captures",
        "Percent of wall time, including communication and transfers   /   one rank in each run",
        chart,
        "%",
        1,
    )
    (EXPORT / "utilization.json").write_text(json.dumps(result, indent=2) + "\n")
    text = (
        """# GPU activity and HBM utilization

The 768-token cuEq trace leaves less GPU idle time than 384. At 768, the selected attention backward kernel reaches just 3.8% of sustained peak HBM throughput, while a forward gated multiplication launch reaches 75.8%.

![Activity by capture](../figures/utilization.svg)

## What fraction of each trace did we examine?

| Trace | GPU busy | NCCL alone | Non-NCCL work s | Compatible | Unmatched |
|---|---:|---:|---:|---:|---:|
"""
        + "\n".join(rows)
        + """

GPU busy uses the interval union of kernels, CUDA copies and memsets on the traced device divided by the elapsed EMA-to-EMA window. It includes collective waiting. S01–S05 cover rank 0 at 233–237. S06 covers rank 0 at 320–323. S07 covers rank 1 at 233–237. The runs were separate. A shorter idle interval can mean a slower kernel, more communication or less time waiting for data. It is not a measure of achieved FLOP/s.

Non-NCCL work adds clipped kernel durations and excludes explicit copies and memsets. Compatible means an exact demangled symbol hash and all six grid and block dimensions also occurred in an isolated replay of that path. The denominator is kernel work in seconds. This is an **upper bound on comparable work**. The same launch can see different strides, values, cache conditions or dependencies. HBM counters were measured only on isolated calls, so no fraction of the live distributed run has direct per-kernel HBM counters.

## Compute and memory signals

The following table picks the longest ordinary isolated launch inside each attention direction. The selected kernel need not be the same operation across paths. The full per-launch CSV also covers multiplication and normalization.

| Replay | Launch | µs | SM % | Tensor % | HBM % | Occupancy % | Signal |
|---|---|---:|---:|---:|---:|---:|---|
"""
        + "\n".join(records)
        + """

SM is throughput as a percentage of sustained peak, tensor is active tensor-pipeline cycles relative to sustained peak and HBM is DRAM throughput relative to sustained peak. Occupancy describes resident warps. These are different denominators. HBM throughput is independent of the number of GiB allocated. No HBM percentage is inferred from memory footprint, GPU busy or byte counts alone.

The CSV flags readings of at least 70% as high to screen for further tests. A flag cannot prove a bottleneck. High SM throughput can reflect instructions other than tensor operations. Low SM and HBM can reflect dependency chains, limited occupancy, cache traffic or launch latency. For the low-occupancy attention backward kernel, compare equal-work scheduling variants at fixed precision, tracking eligible warps, register use, occupancy and ordinary latency. For high-HBM multiplication, test reduced traffic at unchanged arithmetic and compare both bytes and time. Require a reduction on the critical path before claiming recovered training time.

[All launch counters](../exports/counters.csv) · [Coverage](../exports/utilization.json) · [Replay study](ncu.md) · [Timeline methodology](nsys.md) · [NVIDIA profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

Run `python3 scripts/openbind/profiling/coverage_sql.py "$RANK_DIR"` on the worker for each SQLite window. Rebuild with `python3 scripts/openbind/profiling/utilization.py`. Each saved coverage row contains the symbol hash, six dimensions, launch count and summed nanoseconds.
"""
    )
    (ROOT / "reports/utilization.md").write_text(text)


if __name__ == "__main__":
    main()
