"""Price four observed reduction symbols on the full recorded height schedule.

The max-rank estimate assumes the largest shape always limits the group.
It is an exposure scenario, with no change to work, placement or order.
The 16-rank reader returns only the original receipt and distribution moments.
"""

import inspect
import json
import sys
from pathlib import Path
from statistics import fmean, median

if __package__:
    from scripts.openbind.profiling import compile_chunk
    from scripts.openbind.profiling import stack_step_cost as cost
else:
    import compile_chunk
    import stack_step_cost as cost

FILES = Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
STACK = "stack-compile-768-"
PIN = "77d5d1f88cd6926f9a25efa9bfd8af9fc6e6978ce8396d732ebefba1da660e96"
IDS = ("0cfc7feb039d642e", "43c1ea26cb74c215", "3638c2c2171e27ff", "a5c6bd88e2d0bda4")


def moments(by_rank, ranks):
    """Use complete schedules to select only the 180 timed steps."""
    if len(by_rank) != ranks or any(
        len(rank) != 200
        or any(type(h) is not int or h <= 0 or h >= 2**31 for h in rank)
        for rank in by_rank
    ):
        raise ValueError("Incomplete schedule")
    timed = list(zip(*(r[20:] for r in by_rank), strict=True))
    maxima = sorted(max(row) for row in timed)
    return dict(
        ranks=ranks,
        timed_updates=len(timed),
        sum_sq=sum(h * h for row in timed for h in row),
        sum_max_sq=sum(h * h for h in maxima),
        p95_max=maxima[170],
        peak_max=maxima[-1],
        outside=sum(h > 10887 or h < 2484 for h in maxima),
        above=sum(h > 10887 for h in maxima),
    )


def emit():
    # The verified 9368 snapshot includes the original implementation helpers.
    header, guard, _ = (
        Path(__file__)
        .with_name("stack16.py")
        .read_text()
        .partition('if __name__ == "__main__":')
    )
    cost.check(guard)
    return (
        header
        + inspect.getsource(moments)
        + """
try:
    root=Path.cwd()
    receipt=extract(root,9368)
    values=campaign(root,9368,False)[-1]
    print(json.dumps(dict(receipt=receipt, moments=moments(values,16)),allow_nan=False))
except Exception:
    sys.exit("Invalid 9368 schedule")
"""
    )


def schedule8():
    root = (
        FILES / "stack-compile-prefetch-8-1x8-768/candidate/runs/compare-turbo-768-9310"
    )
    chunks = [
        json.loads(p.read_bytes(), object_pairs_hook=cost.unique)
        for p in sorted(root.glob("chunk-*.json"))
    ]
    cost.check(cost.fingerprint(chunks) == PIN)
    rows = [compile_chunk.validate(c, r, smoke=False) for r, c in enumerate(chunks)]
    return dict(moments=moments(rows, 8), sample=cost.heights(chunks[0][:44]))


def estimate(m, coeff, ranks, seconds):
    cost.check(
        set(m)
        == {
            "timed_updates",
            "ranks",
            "sum_sq",
            "sum_max_sq",
            "peak_max",
            "p95_max",
            "outside",
            "above",
        }
    )
    cost.check(
        all(type(v) is int for v in m.values())
        and m["ranks"] == ranks
        and m["timed_updates"] == 180
        and 0 <= m["above"] <= m["outside"] <= 180
        and 0 < m["p95_max"] <= m["peak_max"] <= (14388 if ranks == 8 else 16290)
        and m["peak_max"] ** 2 <= m["sum_max_sq"] <= 180 * m["peak_max"] ** 2
        and m["sum_max_sq"] <= m["sum_sq"] <= ranks * m["sum_max_sq"]
    )
    scale = median(coeff) / 1e6
    maximum = scale * m["sum_max_sq"] / 180
    return dict(
        **m,
        rank_mean_ms=scale * m["sum_sq"] / (180 * ranks),
        mean_max_ms=maximum,
        p95_max_ms=scale * m["p95_max"] ** 2,
        mean_max_range_ms=[
            k / 1e6 * m["sum_max_sq"] / 180 for k in (min(coeff), max(coeff))
        ],
        half_max_ms=maximum / 2,
        half_max_pct_time=maximum / 2 / (seconds * 10),
    )


def budget(one, two, files=FILES):
    def read(name):
        return json.loads(
            (files / (STACK + name + ".json")).read_bytes(),
            object_pairs_hook=cost.unique,
        )

    data, ref = read("step-cost"), read("kernels")
    cost.check(cost.fingerprint(ref) == cost.PIN)
    cost.validate(data, ref)
    previous = read("2x8-clean")
    cost.check(two["receipt"] == previous and previous["job"] == 9368)
    sizes = one["sample"]
    times = cost.weights(ref)[0]
    cost.check(sizes == [2484, 3053, 5886, 10887, 4244])
    cost.check(cost.regression(sizes, times) == data["height_fit"])
    group = [s for s in data["top"] if s["step_calls"] == [16] * 5]
    cost.check(tuple(s["symbol"] for s in group) == IDS)
    work = [sum(r["step_ms"][i] for r in group) for i in range(5)]
    coeff = [t / (h / 1000) ** 2 for t, h in zip(work, sizes, strict=True)]
    return dict(
        trace=9359,
        rank=0,
        steps=list(range(233, 238)),
        symbols=list(IDS),
        mean_work_ms=fmean(work),
        observed_ms=work,
        variance_pct=sum(s["variance_pct"] for s in group),
        ms_per_million=coeff,
        median_ms_per_million=median(coeff),
        jobs={
            "9310": estimate(one["moments"], coeff, 8, 10.16081),
            "9368": estimate(two["moments"], coeff, 16, previous["seconds_per_update"]),
        },
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--emit"]:
        print(emit())
    elif len(sys.argv) == 1:
        print(
            json.dumps(
                budget(
                    schedule8(), json.load(sys.stdin, object_pairs_hook=cost.unique)
                ),
                indent=2,
                allow_nan=False,
            )
        )
    else:
        sys.exit("Use --emit for the private 9368 reader, or pass its result on stdin")
