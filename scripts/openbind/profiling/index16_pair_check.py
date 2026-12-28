"""Validate the two-node timing export and its block receipt before publication.

Pass the campaign's 9888/9889 result on stdin. Use --blocks TIMING.json for
the corresponding 12-block export. Checkpoint validation runs in the campaign.
"""

import argparse
import json
import math
import sys

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_pair_quality, paired_blocks, rerun
from scripts.openbind.profiling.hopper_checks import expect, finite, require, unique

JOBS = (9888, 9889)
ROLES = ("control", "indexed")
SHAPE = "5565e717725d9b13af243423487f42fd073a9d7d1ccaf5962dbe71d005e20b9c"


def _layout(row):
    """Use the archived two-host field names and dimensions, never its timings."""
    if type(row) is dict:
        return {k: _layout(v) for k, v in row.items()}
    if type(row) is list:
        return [_layout(v) for v in row]
    require(finite(row))
    return finite


def schema():
    path = card.ROOT / "stack16-optimizer-768.json"
    require(rerun.sha(path) == SHAPE)
    source = card.read(path)
    del source["optimizer_smoke_job"]
    source.update(
        index_smoke_job=9887, same_reference_placement=lambda x: type(x) is bool
    )
    source["comparison"] = _layout(source["comparison"])
    for index, (old, role) in enumerate(
        zip(("compiled", "batched"), ROLES, strict=True)
    ):
        arm = source.pop(old)
        del arm["first_clip_calls"]
        source[role] = _layout(arm)
        source[role].update(
            job=JOBS[index],
            first_index_calls=20 * index,
            checkpoint_step=400,
            timed_updates=180,
            timed_crops=2880,
            timed_valid_tokens=1611690,
        )
    return source


def arm(row, job):
    card.arm(row, job, 16, 768)
    seconds = row["seconds_per_update"]
    require(
        0 < row["first_update_seconds"] <= row["warmup_seconds"]
        and 0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"]
        and max(row["warmup_seconds"], row["timed_seconds"])
        < row["all_updates_seconds"]
        <= row["warmup_seconds"] + row["timed_seconds"] + 0.001
        and 0 < row["p50_max_rank_seconds"] <= row["p95_max_rank_seconds"]
        and row["lr"] == 0.0003
    )
    card.close(row["crops_per_second"], 16 / seconds)
    card.close(
        row["valid_tokens_per_second_per_gpu"], row["valid_tokens_per_second"] / 16
    )
    card.close(row["loss"]["mean"], row["mean_loss"])
    norm = row["preclip"]
    require(
        type(norm["count"]) is int
        and norm["count"] == 3200
        and type(norm["above_threshold"]) is int
        and 0 <= norm["above_threshold"] <= 3200
        and 0 <= norm["mean_capped"] <= min(10, norm["mean"])
        and 0 <= norm["median"] <= norm["p95"] <= norm["maximum"]
    )
    card.close(row["mean_preclip_grad_norm"], norm["mean"])
    card.close(row["max_preclip_grad_norm"], norm["maximum"])
    for window, count in (("timed", 2880), ("warmup", 320)):
        data = row["receiver"][window]
        require(
            type(data["deliveries"]) is int
            and data["deliveries"] == count
            and type(data["ready"]) is int
            and 0 <= data["ready"] <= count
            and 0
            <= data["median_wait_ms"]
            <= data["p95_wait_ms"]
            <= data["max_wait_ms"]
        )
    power = row["power"]
    require(
        type(power["updates"]) is int
        and power["updates"] == 2880
        and type(power["updates_near"]) is int
        and 0 <= power["updates_near"] <= 2880
        and 0 < power["mean_counter_w"] <= power["max_update_w"]
    )
    telemetry = row["telemetry"]
    nodes = row["node_telemetry"]
    for key in ("gpu", "watts"):
        card.close(telemetry[key], sum(n[key] for n in nodes) / 2)
    card.close(telemetry["joules"], sum(n["joules"] for n in nodes))
    card.close(telemetry["j_update"], telemetry["joules"] / 180)
    for node in nodes:
        require(0 <= node["gpu"] <= 100 and 0 < node["watts"] <= 700)
        card.close(node["j_update"], node["joules"] / 180)


def validate(record):
    expect(record, schema())
    require(index16_pair_quality.qualification(record) == JOBS)
    return measurements(record, JOBS)


def measurements(record, jobs, *, roles=ROLES):
    """Check metrics shared by the two schedules after validating their routes."""
    for role, job in zip(roles, jobs, strict=True):
        arm(record[role], job)
    a, b = (record[k] for k in roles)
    cmp = record["comparison"]
    require(
        type(cmp["matched_replay_ranks"]) is type(cmp["lr_updates"]) is int
        and 0 <= cmp["mean_abs_mean_loss_delta"] <= cmp["max_loss_delta"] + 1e-10
    )
    x, y = a["seconds_per_update"], b["seconds_per_update"]
    for k, v in dict(
        baseline=x,
        candidate=y,
        speedup=x / y,
        throughput_pct=100 * (x / y - 1),
        seconds_saved_per_update=x - y,
        p95_saved_s=a["p95_max_rank_seconds"] - b["p95_max_rank_seconds"],
        all_updates_saved_s=a["all_updates_seconds"] - b["all_updates_seconds"],
        mean_capped_norm_delta=b["preclip"]["mean_capped"]
        - a["preclip"]["mean_capped"],
    ).items():
        card.close(cmp[k], v)
    worst = cmp["worst_update"]
    require(
        math.isclose(abs(worst["loss_delta"]), cmp["max_loss_delta"], abs_tol=1e-10)
        and type(worst["step"]) is int
        and 201 <= worst["step"] <= 400
        and type(worst["largest_rank"]) is int
        and 0 <= worst["largest_rank"] < 16
    )
    seen = set()
    for delta in cmp["largest_changes"]:
        step, rank = delta["step"], delta["rank"]
        require(
            type(step) is type(rank) is int
            and 201 <= step <= 400
            and 0 <= rank < 16
            and (step, rank) not in seen
        )
        seen.add((step, rank))
        card.close(
            delta["mean_contribution"], (delta["candidate"] - delta["control"]) / 3200
        )
    return record


def main():
    from pathlib import Path

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--blocks", type=Path, metavar="TIMING")
    args = cli.parse_args()
    row = json.load(sys.stdin, object_pairs_hook=unique)
    if args.blocks:
        paired_blocks.verify(row, validate(card.read(args.blocks)))
    else:
        validate(row)
    print(json.dumps(row, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
