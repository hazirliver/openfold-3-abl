"""Compare fast and slow updates at a fixed distribution of recycle counts."""

import argparse
import math
import sys
from pathlib import Path
from statistics import fmean

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.openbind.profiling import hopper_compare, hopper_flops, observations
from scripts.openbind.summarize import require


def quarters(draws, durations):
    """Assign exactly 25% of each recycle stratum, splitting boundary ties."""
    require(set(draws) == set(range(4)), "Expected all four recycle counts")
    require(
        len(draws) == len(durations)
        and all(math.isfinite(t) and t > 0 for t in durations),
        "Bad update durations",
    )
    fast = [0.0] * len(draws)
    slow = fast.copy()
    for count in range(4):
        group = [i for i, r in enumerate(draws) if r == count]
        for reverse, weights in ((False, fast), (True, slow)):
            remaining = len(group) / 4
            for value in sorted({durations[i] for i in group}, reverse=reverse):
                tied = [i for i in group if durations[i] == value]
                weight = min(1.0, remaining / len(tied))
                for i in tied:
                    weights[i] = weight
                remaining -= weight * len(tied)
                if remaining < 1e-10:
                    break
    return {"fast": fast, "all": [1.0] * len(draws), "slow": slow}


def intervals(timelines):
    """Measure progress from the start of the timed window on each rank."""
    require(
        timelines and all(len(t) == 180 for t in timelines),
        "Expected 180 timed updates on every rank",
    )
    elapsed = [0.0] * len(timelines)
    rows = []
    for gauges in zip(*timelines, strict=True):
        previous = max(elapsed)
        elapsed = [t + g["seconds"] for t, g in zip(elapsed, gauges, strict=True)]
        row = {
            key: sum(g[key] * g["seconds"] for g in gauges)
            for key in ("watts", "gpu", "memory")
        }
        row.update(
            duration=max(elapsed) - previous,
            device_seconds=sum(g["seconds"] for g in gauges),
        )
        rows.append(row)
    return rows


def stats(rows, weights):
    def total(key):
        return sum(w * r[key] for r, w in zip(rows, weights, strict=True))

    device_seconds = total("device_seconds")
    return dict(
        seconds=total("duration") / sum(weights),
        share=total("duration") / sum(row["duration"] for row in rows),
        **{k: total(k) / device_seconds for k in ("watts", "gpu", "memory")},
    )


def profile(root):
    report = hopper_compare.load(root)
    require(report["plan"].get("observe"), "Missing observations")
    per = report["plan"]["per_node"]
    loaded = hopper_flops.load(root)
    require(
        loaded.keys() == report["observations"]["runs"].keys(),
        "Incomplete schedule verification",
    )
    for key, run in loaded.items():
        path = root / "observations" / key
        data = [
            hopper_flops.read(path / f"gpu-{rank:05d}.json")
            for rank in range(run["world_size"])
        ]
        rows = intervals([observations.device(r, per)[1][20:] for r in data])
        times = [row["duration"] for row in rows]
        require(
            math.isclose(fmean(times), run["seconds_per_update"], abs_tol=1e-6),
            "Progress disagrees with verified elapsed time",
        )
        # hopper_flops.load verified the entire schedule fingerprint for each arm.
        draws = list(map(int, hopper_flops.SCHEDULES[run["seed"]][20:]))
        bins = quarters(draws, times)
        yield key, {name: stats(rows, weights) for name, weights in bins.items()}


def render(roots):
    lines = [
        "# H100 activity at fixed recycle mix",
        "",
        "Each arm has its own fast and slow quarters. Both contain exactly a "
        "quarter of each recycle count, with fractional weight at the boundary. "
        "This keeps nominal pair-block work per update constant within an arm.",
        "",
        "| Suite | Arm | s/update fast · all · slow | W/GPU fast · all · slow "
        "| Activity % fast · all · slow | Memory activity % fast · all · slow "
        "| Slow quarter share of time |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for root in roots:
        for key, bins in profile(root):
            cells = [root.name, key]
            for metric, precision in (
                ("seconds", 3),
                ("watts", 1),
                ("gpu", 1),
                ("memory", 1),
            ):
                cells.append(
                    " · ".join(
                        f"{bins[k][metric]:.{precision}f}"
                        for k in ("fast", "all", "slow")
                    )
                )
            cells.append(f"{bins['slow']['share']:.1%}")
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(
        [
            *lines,
            "",
            "Duration measures the increase in maximum cumulative rank time "
            "since step 220. The 180 durations reconcile to verified training time. "
            "Power and activity integrate each rank's own step intervals and "
            "weight by device time. Activity includes collective waits. Memory "
            "activity reports the share of time with active memory traffic. Short "
            "steps can straddle sensor windows. Sample complexity and other work "
            "still vary within a recycle group. The fast quarter is an observed "
            "reference. It cannot establish a compute ceiling or a causal gain.",
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", nargs="+", type=Path)
    print(render(parser.parse_args().suites))
