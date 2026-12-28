"""Project 8138 replays onto the 9310 schedule after checking 9359 launches.

Times are paired by replay round. Assume unchanged packing, clocks, stream
overlap and critical rank. Report projected savings per update for one rank.
The template's narrower heads are ineligible and keep the stock implementation.
"""

import json
import math
from collections import Counter
from pathlib import Path
from statistics import median, quantiles

from scripts.openbind.profiling import hopper_checks, hopper_flops, tpf_joint

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
RUN = "compare-turbo-768-9310"
SUMMARY = f"stack-compile-prefetch-8-1x8-768/candidate/runs/{RUN}/summary.json"
FWD = "613f534927740d9d"
LEAF = "d7fc3fc0ed3ea54e"


def exposure(summary, trace):
    seed, draws = hopper_flops.timed_recycles(summary)
    if (
        (seed, summary["run"], summary["world_size"], summary["timed_updates"])
        != (42, RUN, 8, len(draws))
        or (trace["job"], trace["rank"]) != (9359, 0)
        or [(r["step"], r["cycles"]) for r in trace["steps"]]
        != [(s, draws[s - 221] + 1) for s in range(233, 238)]
    ):
        raise ValueError("Expected the verified 768-token schedule and trace")

    def check(phase, symbol, direction, count):
        (r,) = [r for r in trace["phases"][phase]["top"] if r["symbol"] == symbol]
        grids = tpf_joint.PROTOCOL["grid"][direction]
        grids = [grids] if direction == "forward" else grids
        expected = Counter(tuple(grid) for grid in grids)
        if (
            r["family"] != "attention"
            or r["calls"] != count * len(grids)
            or len(r["geometry"]) != len(expected)
            or {tuple(s["grid"]): s["calls"] for s in r["geometry"]}
            != {g: count * n for g, n in expected.items()}
            or any(
                s["block"] != [tpf_joint.PROTOCOL["threads"][direction], 1, 1]
                for s in r["geometry"]
            )
            or not math.isclose(r["solo_ms"], r["work_ms"])
            or not math.isclose(sum(s["solo_ms"] for s in r["geometry"]), r["solo_ms"])
        ):
            raise ValueError("Unexpected launch coverage or overlap")
        return r["solo_ms"]

    passes = sum(r["cycles"] for r in trace["steps"])
    # Two orientations each in 48 trunk and 4 MSA blocks.
    sites = 96 + 8
    backwards = sites * len(trace["steps"])
    fwd = (
        check("pairformer_stack", FWD, "forward", passes * 96)
        + check("msa_module", FWD, "forward", passes * 8)
        + check("backward", FWD, "forward", backwards)
    )
    bwd = check("backward", LEAF, "backward", backwards)
    return dict(
        updates=len(draws),
        extra_recycles=sum(draws),
        forwards=sites * (sum(draws) + 2 * len(draws)),
        backwards=sites * len(draws),
        trace_forward_ms_per_call=fwd / (passes * sites + backwards),
        trace_leaf_ms_per_backward=bwd / backwards,
        reference_ms_per_update=1000 * summary["timed_seconds"] / len(draws),
    )


def project(samples, counts, control, trial):
    saved = [
        ((f - g) * counts["forwards"] + (b - c) * counts["backwards"])
        / counts["updates"]
        for (f, b, _), (g, c, _) in zip(samples[control], samples[trial], strict=True)
    ]
    middle = median(saved)
    p25, _, p75 = quantiles(saved, n=4, method="inclusive")
    return dict(
        paired_rounds=len(saved),
        wins=sum(s > 0 for s in saved),
        median_ms_saved=middle,
        p25_ms_saved=p25,
        p75_ms_saved=p75,
        projected_throughput_pct=100
        * middle
        / (counts["reference_ms_per_update"] - middle),
    )


def archived(root=ROOT):
    def read(name):
        return json.loads(
            (root / name).read_text(), object_pairs_hook=hopper_checks.unique
        )

    counts = exposure(read(SUMMARY), read("stack-compile-768-kernels.json"))
    raw = read("tpf-joint-768.json")
    job = raw.pop("job_id")
    if raw.pop("experiment") != "tpf-joint" or raw.pop("capture_job") != 8138:
        raise ValueError("Unexpected replay")
    raw.pop("manifest_sha256")
    samples = tpf_joint.validate(raw)["samples_ms"]
    pairs = [
        ("wheel", "pv_dkv"),
        ("wheel", "joint"),
        ("stock", "joint"),
        ("pv_dkv", "joint"),
    ]
    return dict(
        replay_job=job,
        schedule_job=9310,
        trace_job=9359,
        **counts,
        projected={f"{a}_to_{b}": project(samples, counts, a, b) for a, b in pairs},
    )


if __name__ == "__main__":
    print(json.dumps(archived(), indent=2, allow_nan=False))
