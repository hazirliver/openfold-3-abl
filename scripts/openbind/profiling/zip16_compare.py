"""Read one 2×8 synchronous, depth-12 ZIP comparison after both jobs finish.

From its private root use PYTHONPATH=candidate/src python3 -B - CONTROL DECODER
with this file on stdin. Always give the control job first, including when the
decoder was scheduled first. Report a single paired observation. Worker clocks sum
over concurrent ranks and may overlap training. Clipping diagnostics include
all 3,200 rank draws, while timing and hardware use steps 221 through 400.
"""

import json
import math
import re
import sys
from pathlib import Path
from statistics import fmean, median

from scripts.openbind.profiling import (
    compare_runs,
    graph_depth,
    hopper_tails,
    stack_placement,
    suite,
    zip_compare,
)
from scripts.openbind.summarize import read_rank, require

WORLD = 16
KEY = "clean-1"
SIDES = zip_compare.SIDES
WINDOWS = ("201_400", "221_244", "221_400")
number = stack_placement.number
read = graph_depth.read


def worker_costs(side, proof, measurements, peaks):
    """A pooled byte match alone can hide a swapped or shifted rank."""
    require(
        set(measurements) == set(WINDOWS)
        and len(peaks) == WORLD
        and all(type(k) is int and k > 0 for k in peaks),
        "Incomplete worker coverage",
    )
    totals = {}
    for window in WINDOWS:
        row = measurements[window][side]
        expected = proof["stream"][window][side]
        total = row["total"]
        require(
            len(row["volume_by_rank"]) == WORLD
            and row["volume_by_rank"] == expected["volume_by_rank"]
            and total.keys() == expected["total"].keys()
            and all(type(v) is int and v >= 0 for v in total.values())
            and all(total[k] == expected["total"][k] for k in zip_compare.VOLUME)
            and total["fallback_ns"] == 0
            and (total["native_ns"] > 0) == (side == "candidate")
            and total["native_ns"] <= total["elapsed_ns"],
            "Decoder traffic differs from CPU replay",
        )
        for clock in ("cpu", "elapsed"):
            times = row[clock + "_s_by_rank"]
            require(
                len(times) == WORLD
                and all(number(v) > 0 for v in times)
                and sum(round(v * 1e9) for v in times) == total[clock + "_ns"],
                "Unreconciled worker time",
            )
        totals[window] = total
    elapsed = measurements["221_400"][side]["elapsed_s_by_rank"]
    return dict(
        stream=totals,
        worker_peak_kib=max(peaks),
        archive_elapsed_s=totals["221_400"]["elapsed_ns"] / 1e9,
        archive_cpu_s=totals["221_400"]["cpu_ns"] / 1e9,
        median_worker_elapsed_s=median(elapsed),
        max_worker_elapsed_s=max(elapsed),
    )


def metrics(root, plan, name, run, data):
    summary, draws, losses, timed, _ = data
    require(
        summary["world_size"] == WORLD
        and summary["torch_version"] == "2.10.0+cu128"
        and summary["provenance"]["dispatch_observed"] is True
        and all(graph_depth.digest(v) for v in summary["input_hashes"].values())
        and timed == stack_placement.TIMED
        and all(number(summary[k]) > 0 for k in stack_placement.CADENCE),
        "Wrong continuation",
    )
    hw = zip_compare.hardware(root, plan, name, run, world=WORLD)
    require(hw["limit_w"] == 700 and len(hw["nodes"]) == 2, "Wrong H100 layout")
    for rank in range(WORLD):
        filename = f"{rank:05d}"
        source = run / "metrics" / f"rank-{filename}.jsonl"
        path = root / "observations" / name / f"gpu-{filename}.json"
        start, rows, epochs, _ = read_rank(source, rank, WORLD)
        sensor = read(path)
        bounds = dict(sensor["bounds"])
        require(
            not source.is_symlink()
            and not path.is_symlink()
            and start["epoch"] == 1
            and graph_depth.digest(start["device_assignment"])
            and start["device_assignment"] == sensor["device"]
            and (sensor["node"], sensor["local"]) == divmod(rank, 8)
            and len(epochs) == 1
            and math.isclose(
                sum(rows[s]["seconds"] for s in timed), epochs[0][1], abs_tol=1e-5
            ),
            "Unverified device assignment or rank clock",
        )
        for step, row in rows.items():
            (m,) = row["microbatches"]
            require(
                row["finite"] is True
                and number(row["seconds"]) > 0
                and math.isclose(
                    row["seconds"], bounds[step] - bounds[step - 1], abs_tol=1e-6
                )
                and 0
                < number(row["peak_allocated_bytes"])
                <= number(row["peak_reserved_bytes"])
                and number(row["lr"]) > 0
                and number(row["grad_norm"]) == number(m["grad_norm"]) >= 0
                and number(row["loss"]) == number(m["components"]["loss"])
                and all(math.isfinite(number(v)) for v in m["components"].values())
                and m["batch_idx"] == step - 201
                and type(m["valid_tokens"]) is int
                and 0 < m["valid_tokens"] <= 384
                and graph_depth.digest(m["crop_sha256"])
                and type(m["recycles"]) is int
                and m["recycles"] in range(4),
                "Invalid step or observer clock",
            )
    return dict(
        **{k: summary[k] for k in stack_placement.CADENCE},
        timed_valid_tokens=sum(m["valid_tokens"] for s in timed for m in draws[s]),
        valid_tokens_per_second=hw.pop("tokens_s"),
        telemetry=hw.pop("timed"),
        node_telemetry=hw.pop("nodes"),
        power=hw,
        loss=dict(
            mean=fmean(losses.values()),
            first20=summary["mean_loss_first"],
            last20=summary["mean_loss_last"],
            maximum=max(losses.values()),
        ),
    )


def arm(root, plan, side, job, proof, workers):
    attempt, run = graph_depth.receipt(root, side, KEY, str(job))
    nodes = (attempt / "node").read_text().strip().split(",")
    require(
        re.fullmatch(r"cueq-384-off\.[A-Za-z0-9]{8}", attempt.name)
        and run.resolve() == run
        and attempt.resolve() == attempt
        and compare_runs.attempt(root, side, KEY) == attempt
        and compare_runs.run_path(attempt) == run
        and not (attempt / "verified").is_symlink()
        and len(nodes) == len(set(nodes)) == 2
        and all(n and n != "auto" for n in nodes)
        and not any(
            any(attempt.glob(f"rank-*/{k}.json"))
            for k in ("receiver", "resource-check", "update-checks", "pair-layout")
        ),
        "Unexpected attempt or placement",
    )
    calls = read(run / "dispatch.json")
    require(
        all(type(v) is int and v >= 0 for v in calls.values())
        and calls.keys()
        <= {
            graph_depth.GRAPH,
            graph_depth.CLIP,
            "_cueq_triangle_attn",
            "_cueq_triangle_mult",
            "_attention",
            "_combine_projections",
        },
        "Unexpected first-batch dispatch",
    )
    suite.check_prefetch((attempt / "job.log").read_text(errors="replace"), 12, WORLD)
    suite.compiler_stats(run, WORLD, False)
    costs = worker_costs(side, proof, *workers(attempt, side, proof))
    data = compare_runs.load_run(run)
    audit, hashes = graph_depth.audit(attempt, run, data, world=WORLD)
    require(audit == "audit-8431", "Wrong CPU audit")
    config = stack_placement.runner(root, plan, run, data[0]["provenance"], world=WORLD)
    results = metrics(root, plan, f"{side}-{KEY}", run, data)
    return dict(job=job, **costs, **results), data, (nodes, calls, config, hashes)


def extract(root, control_job, decoder_job):
    from scripts.openbind.profiling import zip16_stage

    root = Path(root).resolve()
    plan = read(root / "plan.json")
    zip16_stage.validate_plan(plan)
    proof = zip16_stage.stage(root, plan)
    jobs = (control_job, decoder_job)
    first = plan.get("decoder_first") is True
    order = tuple(zip(SIDES, jobs, strict=True))
    if first:
        order = order[::-1]
    stage = root.parents[1]
    runtime = "runtime-8399.sha256"
    require(
        all(type(j) is int and j > 0 for j in jobs)
        and order[0][1] < order[1][1]
        and (root / "submission/ids").read_text().splitlines()
        == [f"{s} {KEY} {j}" for s, j in order]
        and not (root / "submission/profiles").exists()
        and (stage / "runs/parent-native-384-8433" / runtime).read_bytes()
        == (stage / "env" / runtime).read_bytes(),
        "Unexpected paired jobs or runtime",
    )
    (control, a, identity), (decoder, b, other) = (
        arm(root, plan, side, job, proof, zip16_stage.workers)
        for side, job in zip(SIDES, jobs, strict=True)
    )
    require(identity == other, "Placement, dispatch, runner or audit changed")
    paired = compare_runs.clean_pair(a, b, WORLD)
    tails = hopper_tails.compare_verified(jobs, (a, b))
    control["preclip"] = tails["control"]
    decoder["preclip"] = tails["candidate"]
    paired.update(
        seconds_saved_per_update=paired["baseline"] - paired["candidate"],
        p95_saved_s=control["p95_max_rank_seconds"] - decoder["p95_max_rank_seconds"],
        all_updates_saved_s=control["all_updates_seconds"]
        - decoder["all_updates_seconds"],
        mean_abs_mean_loss_delta=tails["mean_absolute_loss_delta"],
        worst_update=tails["worst_update"],
        largest_changes=tails["largest_changes"],
        mean_capped_norm_delta=decoder["preclip"]["mean_capped"]
        - control["preclip"]["mean_capped"],
    )
    return dict(
        crop=384,
        depth=12,
        world_size=WORLD,
        nodes=2,
        per_node=8,
        updates=200,
        timed_updates=180,
        matched_samples=3200,
        cpu_job=proof["job"],
        baseline=control,
        candidate=decoder,
        comparison=paired,
        **({"decoder_first": True} if first else {}),
    )


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 3, "Expected control and decoder jobs")
        print(json.dumps(extract(Path.cwd(), *map(int, sys.argv[1:])), allow_nan=False))
    except Exception as err:
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"ZIP comparison failed in {name} at line {tb.tb_lineno}")
