"""Compare two verified 9799 shadow starts on the same worker.

Pass the serial and concurrent --collect outputs, in that order. Check
Slurm completion and placement separately before running this reader.
"""

import argparse
import json
from pathlib import Path

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import tpf_concurrent_prefix as prefix
from scripts.openbind.profiling import tpf_dual_clock as clocks
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.tpf_build_overlap import CASES

DERIVED = {"steps", "world_size", "matched_draws", "crop", "totals", "timing"}


def checked(row, mode):
    """Recompute both the original shadow proof and all derived clocks."""
    raw = {k: v for k, v in row.items() if k not in DERIVED}
    verified = prefix.collect(raw, row["job"], mode)
    require(json.dumps(row, sort_keys=True) == json.dumps(verified, sort_keys=True))
    return verified["timing"]


def charges(serial, concurrent):
    # Labels refer to the latest rank at each boundary, not necessarily the
    # same one. The cold trial already included an ordinary first installation.
    dispatch = concurrent["wrapper_s"] + concurrent["srun_start_s"]
    setup = concurrent["rank_setup_s"] - serial["rank_setup_s"]
    exposed = concurrent["exposed_build_s"]
    gate = concurrent["gate_s"]
    main = concurrent["cold_to_release_s"] - serial["rank_setup_s"]
    require(abs(main - (dispatch + setup + exposed + gate)) < 1e-9)
    delta = (concurrent["installed_s"] - concurrent["release_s"]) - (
        serial["installed_s"] - serial["release_s"]
    )
    return main, main + delta


def budgets(root):
    for seed, (spec, campaign) in CASES.items():
        rows = card.read(root / f"{spec.panel}-clock.json")
        a, b = clocks.validate(
            rows, campaign, list(spec.jobs), root=root, seed43=seed == 43
        )
        require(a["build_s"] == 0 < b["build_s"] < b["allocation_s"])
        control = a["allocation_s"]
        base = b["allocation_s"] - b["build_s"]
        yield seed, control, base, control / 1.01 - base


def headroom(cost, limits):
    passed = [str(seed) for seed, _, _, limit in limits if max(0, cost) <= limit]
    if len(passed) == len(limits):
        return "**within** budget for both seeds"
    if not passed:
        return "**over** budget for both seeds"
    return f"**within** budget only for seed {passed[0]}"


def report(serial, concurrent, root=card.ROOT):
    a, b = (
        checked(row, mode)
        for row, mode in zip((serial, concurrent), prefix.gate.MODES, strict=True)
    )
    require(serial["job"] < concurrent["job"])
    charge, install = charges(a, b)
    limits = list(budgets(root))
    lines = [
        "# Starting TurboPairFormer compilation alongside training",
        "",
        "Each five-update shadow kept the original outputs and checked 40 draws "
        "on eight H100s at 768 tokens. Times are seconds. Offsets start at "
        "coordinator entry after the wrapper. Each boundary uses its last rank.",
        "",
        "| Job | Mode | Wrapper | srun | Ready | Epoch arrival | Exposed wait | "
        "Verified | Released | First install complete | Step exit |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row, t in ((serial, a), (concurrent, b)):
        start = row["startup"]
        arrival, verified = [
            max(r[k] for r in start["ranks"]) / 1e9 for k in ("arrival", "verified")
        ]
        lines.append(
            f"| {row['job']} | {start['master']['mode']} | {t['wrapper_s']:.3f} "
            f"| {t['srun_start_s']:.3f} | {t['builder_ready_s']:.3f} "
            f"| {arrival:.3f} | {t['exposed_build_s']:.3f} | {verified:.3f} "
            f"| {t['release_s']:.3f} | {t['installed_s']:.3f} "
            f"| {t['step_exit_s']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Incremental cost",
            "",
            f"Through release, **{charge:+.3f} s** equals the concurrent cold start "
            f"({b['cold_to_release_s']:.3f} s) less the serial setup "
            f"({a['rank_setup_s']:.3f} s). This includes "
            f"{b['wrapper_s'] + b['srun_start_s']:.3f} s to launch ranks, "
            f"{b['rank_setup_s'] - a['rank_setup_s']:+.3f} s of setup variation, "
            f"{b['exposed_build_s']:.3f} s of remaining build and {b['gate_s']:.3f} s "
            "for detection, verification and release.",
            "",
            f"Through installation the estimate is **{install:+.3f} s**. "
            "This adds only the change in time from release to the last completed "
            "first installation. This interval includes first-batch preparation. "
            "Both trials already included installation.",
            "",
            "## Projection for 200 updates",
            "",
            "Replace the historical trial build with the estimated charge, "
            "holding other costs fixed. Credit no negative charge. The budget "
            "is the largest delay consistent with a 1% gain over installed kernels.",
            "",
            "| Seed | Budget s | Release margin s | Release gain "
            "| Install margin s | Install gain |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for seed, control, base, limit in limits:
        release_gain, install_gain = [
            control / (base + max(0, cost)) - 1 for cost in (charge, install)
        ]
        lines.append(
            f"| [{seed}]({CASES[seed][0].panel}-clock.json) | {limit:.3f} "
            f"| {limit - max(0, charge):+.3f} | {release_gain:+.2%} "
            f"| {limit - max(0, install):+.3f} | {install_gain:+.2%} |"
        )
    lines += [
        "",
        f"The release estimate is {headroom(charge, limits)}. "
        f"The estimate through installation is {headroom(install, limits)}. "
        "Setup variability and whole-second allocation clocks limit precision. "
        "Only a matched full training run can establish allocation throughput.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for mode in prefix.gate.MODES:
        cli.add_argument(mode, type=Path)
    args = cli.parse_args()
    print(report(card.read(args.serial), card.read(args.concurrent)))
