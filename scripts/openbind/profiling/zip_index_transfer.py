"""Cross-check a capped call-cost projection at 768, then screen it at 384."""

from statistics import fmean

from scripts.openbind.profiling import index_batch_compare as compare
from scripts.openbind.profiling import zip_index_prefix as prefix
from scripts.openbind.profiling import zip_index_refill as queue
from scripts.openbind.profiling.hopper_checks import require

TRACE = "2993c1ec14c291af319d3177c8ded1b239de8f7f7bce76a785dea3d546c6adc8"


def read(name, pin):
    return queue.budget.phase.load(prefix.RESULTS / (name + ".json"), pin)


def unit(crop):
    pin = {384: prefix.SYNTHETIC, 768: prefix.live.RECEIPT}[crop]
    record = read(f"group-index-batch-{crop}", pin)["records"][0]
    require(record["layout"] == "sorted" and record["tokens"] == crop)
    return record["median_saved_ms"] * 1e3 / crop


def estimate(post_ns, mean_ns, tables, crop, us, *, fixed=False):
    """Model in ns. Bound by actual duration and cost of a full synthetic crop."""
    require(post_ns >= 0 and mean_ns > 0 and 0 < tables <= crop and us >= 0)
    count = tables if fixed else tables * post_ns / mean_ns
    return min(post_ns, min(count, crop) * us * 1e3)


def calibration():
    """Changes per rank. Keep the original arrival offsets in every scenario."""
    live = read("group-index-batch-768-live", compare.batch.RECEIPT)
    tables = live["index"]["batch_tables"] / live["matches"]
    old, new, effects, ok = compare.compare(
        read("group-index-batch-768-clock", TRACE), 9723
    )
    require(ok)
    a, b = (arm["sensitivity"]["steps"] for arm in (old, new))
    mean_ns = fmean(t for step in a for t in step["stream"]["post_rollout_ns"])
    us = unit(768)
    steps = []
    for i, (before, after) in enumerate(zip(a, b, strict=True)):
        x, y = before["stream"], after["stream"]
        batch = []
        for rank, post in enumerate(x["post_rollout_ns"]):
            count = new["coverage"]["per_rank"][rank][i]
            require(count["rank"] == rank and before["step"] == count["step"])
            actual = x["index_call_ns"][rank] - y["index_call_ns"][rank]
            direct = count["batch_tables"] * us * 1e3
            proxy = estimate(post, mean_ns, tables, 768, us)
            batch.append((x["offset_ns"][rank], actual, direct, proxy))
        steps.append(batch)
    require(len(steps) == 24 and all(len(s) == 8 for s in steps))
    metrics = []
    for k in (1, 2, 3):
        draws = [r for step in steps for r in step]
        metrics.append(
            (
                fmean(r[k] for r in draws) / 1e6,
                fmean(abs(r[k] - r[1]) for r in draws) / 1e6,
                fmean(min(r[k] - r[0] for r in step) for step in steps) / 1e6,
            )
        )
    require(abs(metrics[0][2] - effects["index_call", "stream"]["mean"]) < 1e-6)
    return metrics


def projection(us=None):
    window = read("zip-index-384-window", queue.WINDOW)
    target = queue.budget.analyze(window)["both_ms"]
    rows = window["rows"]
    ranges = queue.gaps(read("zip-index-384-refill", queue.REFILL), rows)
    mean_ns = fmean(post for batch in rows for _, post, _ in batch)
    tables = fmean(c["groups"] / 2 for c in prefix.reference()["checks"])
    if us is None:
        us = unit(384)

    def rate(us, delay=0, fixed=False):
        adjusted = [
            [
                (entry, estimate(post, mean_ns, tables, 384, us, fixed=fixed), lag)
                for entry, post, lag in batch
            ]
            for batch in rows
        ]
        return queue.rate(adjusted, ranges, 100, delay_ms=delay)

    def crossing(maximum, test):
        low, high = 0.0, maximum
        require(not test(low) and test(high))
        for _ in range(20):
            mid = (low + high) / 2
            if test(mid):
                high = mid
            else:
                low = mid
        return high

    delays = (0, 10, 20)
    sensitivities = [
        (scale * us, [rate(scale * us, d) for d in delays]) for scale in (0.8, 1, 1.2)
    ]
    required = [crossing(2 * us, lambda u, d=d: rate(u, d) >= target) for d in delays]
    delay = crossing(20, lambda d: rate(us, d) < target)
    return tables, target, sensitivities, required, delay, rate(us, fixed=True)


def report():
    tables, target, cases, needed, delay, fixed = projection()
    lines = [
        "# Will batched indexing pay off at 384 tokens?",
        "",
        "**Synthetic estimate.** The central case saves "
        f"{cases[1][1][0]:.2f} ms/update. "
        f"The [1% requirement](zip-index-384-refill.md) is {target:.2f} ms/update "
        f"including startup. An extra {delay:.2f} ms of service per delivery after "
        "the initial queue fills would erase that margin. "
        "[Measurements on real draws](#recheck-with-the-40-real-draws) "
        "support testing the change on the retained training configuration.",
        "",
        "## Check against the 768-token clocks",
        "",
        f"The [sorted microbenchmark](group-index-batch-768.json) saved "
        f"{unit(768):.2f} µs/table. Compare that estimate with the observed change "
        "in call duration on the stream in [9718](stack-compile-768-index-clock.json) "
        "and [9723](group-index-batch-768-clock.json). The proxy multiplies the "
        "[earlier mean table count](group-index-batch-768-live.json) by the ratio "
        "of this rank’s post-rollout time to the overall mean. Cap the count at "
        "the crop size and the saving at that rank’s post-rollout time.",
        "",
        "| Input | Mean saved, ms | Mean absolute error, ms | New last rank, ms |",
        "|---|---:|---:|---:|",
    ]
    for label, (avg, error, selected) in zip(
        ("Observed durations", "Recorded table counts", "Capped proxy"),
        calibration(),
        strict=True,
    ):
        lines.append(f"| {label} | {avg:.2f} | {error:.2f} | {selected:.2f} |")
    lines.extend(
        [
            "",
            "The first two columns cover 192 rank updates. The last applies each "
            "change to the original arrival times and reselects the slowest rank on "
            "each of 24 updates. All three last-rank numbers are projections. "
            "Both [clean runs](zip-index-384-budget.md) saved 169–227 ms/update.",
            "",
            "## Project onto the 384-token queue",
            "",
            f"Assume {tables:.3f} tables per call, half the mean group count in "
            "[9157](group-index-smoke.json) if both sides had equal groups. "
            "Apply the same capped proxy to [9595](zip-index-384-window.json) and "
            "replay 180 updates at depth 12. Vary the "
            "[synthetic saving](group-index-batch-384.json) "
            "by ±20%. Columns give ms saved per update for three added service costs.",
            "",
            "| µs saved/table | Unchanged | +10 ms | +20 ms |",
            "|---:|---:|---:|---:|",
        ]
    )
    for us, rates in cases:
        lines.append("| " + " | ".join(f"{n:.2f}" for n in (us, *rates)) + " |")
    lines.extend(
        [
            "",
            f"With no rank dependence and unchanged service, the estimate drops to "
            f"{fixed:.2f} ms/update. The capped proxy needs {needed[0]:.2f}, "
            f"{needed[1]:.2f} or {needed[2]:.2f} µs/table at those costs. "
            "Compare both timing orders on real draws with these values. "
            "The synchronized prefix can screen the idea. Only clean training "
            "can establish throughput and queue behavior.",
        ]
    )
    observed = prefix.qualified()
    require(fmean(r["batch_tables"] for r in observed["checks"]) == tables)
    _, rates = prefix.per_table(observed)
    lines += [
        "",
        "## Recheck with the 40 real draws",
        "",
        f"[10056](zip-index-384-prefix.md) confirmed {tables:.3f} tables per draw. "
        "Use the measured savings per table from each timing order in the same "
        "model. The first numeric column is measured. Other values are estimates "
        "in ms/update except the last column, which gives extra service time in "
        "ms/delivery at the 1% crossing.",
        "",
        "| First | µs/table | Unchanged | +10 ms | +20 ms | Fixed count | Crossing |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, us in zip(("Stock", "Batched"), rates, strict=True):
        _, _, rows, _, slack, fixed = projection(us)
        values = [us, *rows[1][1], fixed, slack]
        lines.append(f"| {name} | " + " | ".join(f"{n:.2f}" for n in values) + " |")
    lines += [
        "",
        "Both orders justify a clean test. At +20 ms both miss the target. "
        "With the same table count on every rank the estimates straddle the "
        "threshold even at unchanged service. The prefix used a different reader, "
        "synchronized repeated calls and no retained blocks. Measure the real "
        "training difference before adopting this change.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
