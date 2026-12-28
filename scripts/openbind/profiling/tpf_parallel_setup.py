"""Locate the setup window inside the four historical dual-kernel job steps.

Use --emit 42 or --emit 43 in the checkout. Pipe the result through
python3 -BS - in the private profiling archive. No training data is exported.
"""

import inspect
import json
import math
import sys
from pathlib import Path

from scripts.openbind.profiling import job_overhead as jobs
from scripts.openbind.profiling import tpf_dual_clock as clocks
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.tpf_build_overlap import CASES

ROOT = clocks.clock.ROOT
steps, read, observation = clocks.steps, clocks.read, jobs.observation
PIN = "1c39c4d3ddd11363a5d42c7245de2d00e29e1dce1540bcd3e821b0aee2f4c03a"


def collect(root, rows):
    times = steps([r["job"] for r in rows])
    result = []
    for key, row in zip(
        ("candidate-joint-original", "candidate-joint-tiles"), rows, strict=True
    ):
        folder = Path(read(root / "candidate" / "plan" / key).strip())
        run = Path(read(folder / "run").strip())
        start, end = times[row["job"]]
        require((end - start).total_seconds() == row["step_s"])
        specs = dict(row, nodes=1, per_node=8, rank_s=row["step_s"])
        obs = observation(root, run, "candidate", key, specs, start)
        result.append(dict(clock=row, setup=obs))
    return result


def emit(seed):
    spec, campaign = CASES[seed]
    source = clocks.emit(campaign, list(spec.jobs), seed43=seed == 43)
    marker = "    print(json.dumps(rows, allow_nan=False))"
    require(source.count(marker) == 1)
    prelude = "import calendar, stat\n"
    prelude += "\n".join(
        inspect.getsource(fn)
        for fn in (jobs.span, jobs.checkpoint_mtime, jobs.observation, collect)
    )
    script = prelude + source.replace(
        marker,
        f"    print(json.dumps(collect(Path.cwd()/{campaign!r},rows),allow_nan=False))",
    )
    compile(script, "before-epoch", "exec")
    return script


def verify(obs, clock):
    require(
        type(obs) is dict
        and obs.keys()
        == {
            "ranks",
            "bounds_per_rank",
            "approx_before_updates_s",
            "approx_after_updates_s",
            "approx_finish_skew_s",
            "mtime_skew_s",
            "max_sample_lag_s",
            "marker_resolution_s",
            "clock_flush_bound_known",
            "max_within_node_anchor_skew_s",
            "max_within_node_finish_skew_s",
            "approx_finish_to_checkpoint_s",
            "approx_checkpoint_to_rank_end_s",
        }
    )
    for name, val in (
        ("ranks", 8),
        ("bounds_per_rank", 201),
        ("marker_resolution_s", 1),
        ("clock_flush_bound_known", 0),
    ):
        require(type(obs[name]) is int and obs[name] == val)
    require(
        all(
            type(v) in (float, int) and math.isfinite(v) and 0 <= v <= clock["step_s"]
            for v in obs.values()
        )
    )
    require(
        math.isclose(
            obs["approx_before_updates_s"]
            + clock["all_updates_s"]
            + obs["approx_after_updates_s"],
            clock["step_s"],
            abs_tol=1e-6,
            rel_tol=0,
        )
    )
    require(
        math.isclose(
            obs["approx_finish_to_checkpoint_s"]
            + obs["approx_checkpoint_to_rank_end_s"],
            obs["approx_after_updates_s"],
            abs_tol=1e-6,
            rel_tol=0,
        )
    )
    return obs


def validate(data, root=ROOT, *, check_clocks=True):
    require(type(data) is list and len(data) == 4)
    for i, (seed, (spec, campaign)) in enumerate(CASES.items()):
        pair = data[i * 2 : i * 2 + 2]
        require(all(type(r) is dict and r.keys() == {"clock", "setup"} for r in pair))
        clock = [r["clock"] for r in pair]
        original = json.loads(
            (root / (spec.panel + "-clock.json")).read_bytes(), object_pairs_hook=unique
        )
        require(clocks.digest(clock) == clocks.digest(original))
        if check_clocks:
            clocks.validate(
                clock, campaign, list(spec.jobs), root=root, seed43=seed == 43
            )
        for r in pair:
            verify(r["setup"], r["clock"])
    return data


def table(root):
    """The budget reader independently checks both full timing pairs."""
    path = root / "tpf-parallel-setup.json"
    require(path.resolve(strict=True) == path)
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(clocks.digest(data) == PIN)
    lines = [
        "### How long was setup in the dual-kernel trials?",
        "",
        "The [job step estimates](tpf-parallel-setup.json) use the rank with "
        "the longest cumulative update time in each run. The serial build "
        "finished before the step began. Seconds below exclude that build.",
        "",
        "| Job | Step | Before updates | 200 updates | After updates | "
        "Sensor anchor spread |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in validate(data, root, check_clocks=False):
        c, s = row["clock"], row["setup"]
        lines.append(
            f"| {c['job']} | {c['step_s']} | {s['approx_before_updates_s']:.2f} | "
            f"{c['all_updates_s']:.2f} | {s['approx_after_updates_s']:.2f} | "
            f"{s['max_within_node_anchor_skew_s']:.3f} |"
        )
    lines.extend(
        [
            "",
            "The final monitor file timestamp anchors each rank's monotonic clock. "
            "Subtract the last sample lag and the duration of the 200 updates to "
            "estimate time from step start to epoch start. Slurm resolves whole "
            "seconds. The spread measures differences between the eight anchors. "
            "It cannot bound shared clock offsets or file write delays. Step startup "
            "includes rank launch, so only part of it may be available to a compiler.",
        ]
    )
    return lines


if __name__ == "__main__":
    if sys.argv[1:] in (["--emit", "42"], ["--emit", "43"]):
        print(emit(int(sys.argv[2])))
    elif sys.argv[1:] in (["--check"], ["--digest"]):
        data = validate(json.load(sys.stdin, object_pairs_hook=unique))
        if sys.argv[1] == "--digest":
            print(clocks.digest(data))
        else:
            require(clocks.digest(data) == PIN)
            print(json.dumps(data, indent=2, allow_nan=False))
    else:
        sys.exit("Select --emit SEED, --check or --digest")
