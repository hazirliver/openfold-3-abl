"""Project 200-update allocation time from a billed parallel compilation probe."""

import hashlib
import json
from pathlib import Path

from scripts.openbind.profiling import rank_clock
from scripts.openbind.profiling import tpf_dual_clock as clocks
from scripts.openbind.profiling import tpf_parallel_setup as setup
from scripts.openbind.profiling.hopper_checks import finite, positive, require, unique
from scripts.openbind.profiling.tpf_build_overlap import CASES

RANK_PINS = {
    9477: "92cdfe784f46fd22c1dfd075796d3898a3cf5204b7b150938c41abeea91d9c84",
    9492: "2754c86f3306b40400edc53f937e1d8fb7e3b45e1b50d66ade8dff209f997210",
}


def setup_seconds(ranks):
    """Sum nonoverlapping phases on each rank, including preparation for epoch."""
    before = rank_clock.PHASES[: rank_clock.PHASES.index("epoch")]
    require(len(ranks) == 8)
    values = []
    for i, rank in enumerate(ranks):
        phases = rank_clock.validate(rank, i, stop=10)["phases_ns"]
        values.append(sum(phases[k] for k in before) / 1e9)
    require(min(values) > 0)
    return min(values), max(values)


def window(root, job):
    path = root / f"rank-clock-{job}.json"
    require(path.resolve(strict=True) == path)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RANK_PINS[job])
    data = json.loads(raw, object_pairs_hook=unique)
    require(
        data["job"] == job
        and data["parent_job"] == 8034
        and data["runtime_job"] == 8399
        and data["world"] == 8
        and data["matched_draws"] == 40
        and data["finite"] is data["matching_provenance"] is True
        and data["same_rank_placement"] is data["matching_lr"] is True
    )
    return setup_seconds(data["clock"]["ranks"])


def project(control, trial, serial, elapsed_s, overlap_s):
    """Use the original allocation except for the observed serial build."""
    require(
        all(positive(v) for v in (control, trial, serial, elapsed_s))
        and serial < trial
        and finite(overlap_s)
        and overlap_s >= 0
    )
    exposed = max(0.0, elapsed_s - overlap_s)
    allocation = trial - serial + exposed
    require(positive(allocation))
    return allocation, control / allocation - 1, control / 1.01 - allocation


def report(root, elapsed_s):
    """Return Markdown for a probe whose enclosing reader verifies elapsed_s."""
    require(positive(elapsed_s))
    root = Path(root).resolve(strict=True)
    windows = {job: window(root, job) for job in RANK_PINS}
    shortest = min(lo for lo, _ in windows.values())
    observed = " and ".join(
        f"[{job}](rank-clock-{job}.json) {lo:.2f}–{hi:.2f} s"
        for job, (lo, hi) in windows.items()
    )
    lines = [
        "## Budget for a 200-update allocation",
        "",
        f"The probe charged **{elapsed_s:.2f} s** for the parallel build "
        "(four sources, two copies each). Two separate five-update replays "
        f"measured time from rank entry to the epoch across eight ranks. {observed}.",
        "",
        "The estimates replace only the serial build in each 768-token trial. "
        "The first scenario charges the whole build. The second assumes compilation "
        f"starts at rank entry and can use {shortest:.2f} s of setup, the shortest "
        "observed interval. Unfinished work delays the first update.",
        "",
        "| Seed | Installed / trial jobs | Installed s | Trial s | Serial build s "
        "| Assumed overlap s | Exposed build s | Estimated trial s | Gain "
        "| Margin for +1% s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    budgets = []
    for seed, (spec, campaign) in CASES.items():
        name = f"{spec.panel}-clock.json"
        path = root / name
        require(path.resolve(strict=True) == path)
        a, b = clocks.validate(
            json.loads(path.read_bytes(), object_pairs_hook=unique),
            campaign,
            list(spec.jobs),
            root=root,
            seed43=seed == 43,
        )
        require(a["build_s"] == 0 and b["build_s"] > 0)
        control, trial, serial = a["allocation_s"], b["allocation_s"], b["build_s"]
        budgets.append(control / 1.01 - (trial - serial))
        for overlap in (0.0, min(shortest, elapsed_s)):
            total, gain, margin = project(control, trial, serial, elapsed_s, overlap)
            lines.append(
                f"| {seed} | [{a['job']} / {b['job']}]({name}) | {control} | "
                f"{trial} | {serial:.2f} | {overlap:.2f} | {elapsed_s - overlap:.2f} "
                f"| {total:.2f} | {gain:+.2%} | {margin:+.2f} |"
            )
    lines.extend(
        [
            "",
            "To gain at least 1% throughput on both seeds, the build can add "
            f"at most {min(budgets):.2f} s without overlap or "
            f"{min(budgets) + shortest:.2f} s with the assumed setup window. "
            "A negative margin misses that target. These projections "
            "hold all other costs fixed. The current launcher verifies builds "
            "before training starts. Actual setup overlap, CPU contention and "
            "rank synchronization costs remain unmeasured on this workload.",
        ]
    )
    return "\n".join([*lines, "", *setup.table(root)]) + "\n"
