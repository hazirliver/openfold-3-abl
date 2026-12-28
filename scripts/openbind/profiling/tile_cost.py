"""Estimate the exposed cost of occupied square tiles on archived arrival clocks.

Pass report() eight lists in rank order, each with tile_coverage rows 201–244.
Only the 24 timed updates enter the area and timing calculations.
"""

from statistics import fmean

from scripts.openbind.profiling import stack_power_sync as sync
from scripts.openbind.profiling import tile_coverage as tiles
from scripts.openbind.profiling.hopper_checks import require

ROOT = sync.shape.prior.ROOT


def check_coverage(coverage, root=ROOT):
    receipt = sync.safe_read(root / sync.height.FILE)
    require(sync.height.digest(receipt) == sync.height.PIN)
    require(type(coverage) is list and len(coverage) == 8)
    for rows, heights in zip(coverage, receipt["heights"], strict=True):
        require(type(rows) is list and len(rows) == 44)
        for row, n in zip(rows, heights[:44], strict=True):
            tiles.validate(row, n)


def _area(row, side):
    return row[f"tiles_{side}"] * side**2


def project(windows, coverage, cost, side, retained):
    """Use validated inputs. Retain padding penalties even at zero savings."""
    require(side in tiles.TILES and 0 <= retained <= 1 and cost > 0)
    savings, switches = [], 0
    for step, _, ranks in windows:
        old, new = [], []
        for row, history in zip(ranks, coverage, strict=True):
            n, ns = row[:2]
            counts = history[step - 201]
            require(counts["height"] == n)
            skipped = n**2 - _area(counts, side)
            delta = cost * skipped / 1e6
            old.append(ns / 1e6)
            new.append(old[-1] - (retained * delta if delta > 0 else delta))
        require(min(new) >= 0)
        switches += int(new.index(max(new)) != old.index(max(old)))
        savings.append(max(old) - max(new))
    return dict(ms=fmean(savings), switches=switches)


def analyze(coverage, root=ROOT):
    """Reconcile both sets of clocks, the original kernel fit and all heights."""
    check_coverage(coverage, root)
    scale = sync.coefficient(root)
    timed = [row for rank in coverage for row in rank[20:]]
    dense = sum(row["height"] ** 2 for row in timed)
    rows = []
    for job in sync.JOBS:
        source = sync.safe_read(root / f"stack-power-768-sync-{job}.json")
        windows = sync.validate(source, job, root)["windows"]
        for side in tiles.TILES:
            rows.append(
                dict(
                    job=job,
                    side=side,
                    padded_fraction=sum(_area(r, side) for r in timed) / dense,
                    ideal=project(windows, coverage, scale, side, 1),
                    half=project(windows, coverage, scale, side, 0.5),
                    zero=project(windows, coverage, scale, side, 0),
                )
            )
    return dict(
        ms_per_million=scale,
        timed_rank_updates=len(timed),
        density=sum(r["active"] for r in timed) / dense,
        rows=rows,
    )


def render(result):
    lines = [
        "## Projected time saved before gradient synchronization",
        "",
        f"Active entries across either sample cover {result['density']:.2%} "
        f"of the dense area over {result['timed_rank_updates']} rank updates "
        "(221–244). Area charges a full square for each occupied tile, including "
        "boundary padding, relative to the original unpadded squares.",
        "",
        "| Job | Tile side | Area | Ideal ms/update | Last rank changed | "
        "Half ms/update | Zero ms/update |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["rows"]:
        lines.append(
            f"| {row['job']} | {row['side']} | {row['padded_fraction']:.1%} | "
            f"{row['ideal']['ms']:.2f} | {row['ideal']['switches']}/24 | "
            f"{row['half']['ms']:.2f} | {row['zero']['ms']:.2f} |"
        )
    return "\n".join(
        lines
        + [
            "",
            f"The [four kernels](stack-compile-768-shape-budget.json) cost a median "
            f"{result['ms_per_million']:.3f} ms per million entries on one GPU "
            "over five updates. Assume proportional cost and unchanged overlap. "
            "Apply 100%, 50% or 0% of each rank’s positive saving, keep any "
            "padding penalty and find the last arrival again for each update "
            "on [9333](stack-power-768-sync-9333.json) (synchronous) and "
            "[9349](stack-power-768-sync-9349.json) (background delivery). "
            "Rank changes refer to the ideal case.",
            "",
            "These projections extrapolate beyond some observed sizes. "
            "Tile discovery, indexing and lower device throughput could consume "
            "all projected gains or cause a slowdown. Verify with matched training.",
        ]
    )


def report(coverage, root=ROOT):
    return render(analyze(coverage, root))
