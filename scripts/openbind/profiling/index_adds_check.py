"""Validate the 1×8 indexed additions timing export in original, fused order.

Read the pair on stdin with ORIGINAL_JOB FUSED_JOB. Pass --blocks TIMING.json
to verify the corresponding twelve timing blocks on stdin instead.
"""

import argparse
import json
import sys
from pathlib import Path

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_adds_pair as pair
from scripts.openbind.profiling import paired_blocks, rerun
from scripts.openbind.profiling.hopper_checks import expect, finite, require, unique

ROLES = ("original", "fused")
REFERENCE = card.ROOT / "stack-adds-768-pair.json"
SHAPE = "7b8b490988b64eff871fe6afc4af59fc3e8bceb217bf406294b8019ccbb00deb"


def _measurements(value):
    if isinstance(value, dict):
        return {k: _measurements(v) for k, v in value.items()}
    require(finite(value))
    if type(value) is int:
        return lambda x: type(x) is int
    return finite


def schema(jobs):
    """Keep the 9518/9519 workload and coverage, leaving measurements variable."""
    require(
        len(jobs) == 2
        and all(type(job) is int for job in jobs)
        and type(pair.SMOKE_JOB) is int
        and 9956 < pair.SMOKE_JOB < jobs[0] < jobs[1] < 10**9
        and rerun.sha(REFERENCE) == SHAPE
    )
    record = card.read(REFERENCE)
    record.update(index_smoke_job=9721, combined_smoke_job=pair.SMOKE_JOB)
    for role, job in zip(ROLES, jobs, strict=True):
        old = record[role]
        arm = record[role] = _measurements(old)
        arm.update(
            job=job,
            first_index_calls=8,
            first_batch_checks=4,
            timed_valid_tokens=810930,
            coverage=old["coverage"],
        )
        for key in ("step", "lr", "model_entries", "adam_slots"):
            arm["checkpoint"][key] = old["checkpoint"][key]
        arm["power"].update(limit_w=700, updates=1440)
        arm["preclip"].update(count=1600, threshold=10)
        for phase, count in (("warmup", 160), ("timed", 1440)):
            arm["receiver"][phase]["deliveries"] = count
    record["comparison"] = {
        k: v if type(v) is int and k != "worst_step" else _measurements(v)
        for k, v in record["comparison"].items()
    }
    return record


def _arm(row, job):
    card.arm(row, job, 8, 768)
    timed = row["timed_seconds"]
    warmup = row["warmup_seconds"]
    require(
        0 < row["first_update_seconds"] <= warmup
        and max(timed, warmup) < row["all_updates_seconds"] <= timed + warmup + 1e-8
        and 0 < row["p50_max_rank_seconds"] <= row["p95_max_rank_seconds"]
        and 0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"]
        and row["checkpoint"]["online_trunk_max_abs"] > 0
        and row["checkpoint"]["ema_trunk_max_abs"] > 0
    )
    card.close(row["crops_per_second"], 1440 / timed)
    t, p = row["telemetry"], row["power"]
    require(
        t["joules"] > 0
        and 0 < p["mean_counter_w"] <= min(p["limit_w"], p["max_update_w"])
        and 0 < p["p95_w"] <= p["peak_w"]
        and 0 <= p["power_cap_samples"] <= p["limited_samples"] <= p["samples"]
        and 0 <= p["intervals_near"] <= p["intervals"]
        and 0 <= p["updates_near"] <= p["updates"]
        and (p["updates_near"] > 0) == (p["max_update_w"] >= 630)
    )
    card.close(t["j_update"], t["joules"] / 180)
    card.close(t["tokens_j"], row["timed_valid_tokens"] / t["joules"])
    for window in row["receiver"].values():
        require(
            0 <= window["ready"] <= window["deliveries"]
            and 0
            <= window["median_wait_ms"]
            <= window["p95_wait_ms"]
            <= window["max_wait_ms"]
            and 0 <= window["wait_ms"] <= window["max_wait_ms"]
        )
    loss, norm = row["loss"], row["preclip"]
    require(
        all(0 <= v <= loss["maximum"] for v in loss.values())
        and 0 <= norm["median"] <= norm["p95"] <= norm["maximum"]
        and 0 <= norm["mean_capped"] <= min(norm["threshold"], norm["mean"])
        and norm["mean"] <= norm["maximum"]
        and (norm["above_threshold"] > 0) == (norm["maximum"] > norm["threshold"])
    )


def validate(record, jobs):
    expect(record, schema(jobs))
    return validate_metrics(record, jobs, ROLES)


def validate_metrics(record, jobs, roles):
    """Check both eight-rank arms and paired statistics after validating the route."""
    for role, job in zip(roles, jobs, strict=True):
        _arm(record[role], job)
    a, b = (record[k] for k in roles)
    c = record["comparison"]
    x, y = a["seconds_per_update"], b["seconds_per_update"]
    card.close(c["speedup"], x / y)
    card.close(c["throughput_pct"], 100 * (x / y - 1))
    card.close(c["seconds_saved_per_update"], x - y)
    card.close(c["p95_saved_s"], a["p95_max_rank_seconds"] - b["p95_max_rank_seconds"])
    card.close(
        c["all_updates_saved_s"], a["all_updates_seconds"] - b["all_updates_seconds"]
    )
    card.close(
        c["mean_capped_norm_delta"],
        b["preclip"]["mean_capped"] - a["preclip"]["mean_capped"],
    )
    worst = c["max_abs_mean_loss_delta"]
    loss = c["mean_abs_mean_loss_delta"]
    norm = c["mean_abs_rank_preclip_delta"]
    max_norm = c["max_abs_rank_preclip_delta"]
    card.close(worst, abs(c["worst_mean_loss_delta"]))
    # The largest paired difference bounds each mean and order statistic.
    require(
        201 <= c["worst_step"] <= 400
        and worst / 200 <= loss <= worst
        and abs(b["loss"]["mean"] - a["loss"]["mean"]) <= loss + 1e-12
        and all(abs(b["loss"][k] - v) <= worst + 1e-12 for k, v in a["loss"].items())
        and worst <= abs(c["worst_step_largest_rank_delta"]) + 1e-12
        and 0 <= norm <= max_norm <= norm * 1600 + 1e-12
        and max_norm <= max(a["preclip"]["maximum"], b["preclip"]["maximum"])
        and all(
            abs(b["preclip"][k] - a["preclip"][k]) <= max_norm + 1e-12
            for k in ("median", "p95", "maximum")
        )
        and abs(c["mean_capped_norm_delta"]) <= norm + 1e-12
        and abs(b["preclip"]["mean"] - a["preclip"]["mean"]) <= norm + 1e-12
    )
    return record


def main():
    read_cli(validate, __doc__)


def read_cli(check, description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("jobs", nargs=2, type=int, metavar="JOB")
    cli.add_argument("--blocks", type=Path, metavar="TIMING")
    args = cli.parse_args()
    row = json.load(sys.stdin, object_pairs_hook=unique)
    if args.blocks:
        timing = check(card.read(args.blocks), args.jobs)
        require(type(row) is dict and "rank_seconds" in row)
        paired_blocks.verify(row, timing)
        expect(row["jobs"], args.jobs)
        require(type(row["crop"]) is type(row["faster_blocks"]) is int)
    else:
        check(row, args.jobs)
    print(json.dumps(row, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
