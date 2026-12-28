"""Rebuild six public 768-token receiver power windows from private monitors.

From the stage root, stream this file to
PYTHONPATH=profiling/repeat-YYSOKNYM/candidate/src python3 -BS -
Check the output locally with
python3 -BS -m scripts.openbind.profiling.stack_power_repeat --validate
on stdin. Only fixed numeric aggregates are emitted. Board order follows the
first job in each placement group. It has no meaning across groups.

GPU and memory gauges report activity, not SM occupancy or bandwidth. Full
and near represent the same NVML reading, not a simultaneous node snapshot.
Quantiles use unweighted readings. Counter intervals use non-overlapping
adjacent readings wholly inside each timed pool. They share the underlying
power sensor and do not resolve short peaks. Repeated placement is evidence
of association only. There is no contemporaneous randomized host crossover.
"""

import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import fmean, median, quantiles
from typing import NamedTuple

from scripts.openbind.profiling import compare_runs, observations, queue_thread, rerun
from scripts.openbind.profiling import stack_placement as stack
from scripts.openbind.profiling.graph_depth import digest, read, sources
from scripts.openbind.summarize import compare, require


class Run(NamedTuple):
    job: int
    campaign: str
    group: int
    source: str
    role: str
    case: str

    @property
    def side(self):
        # Optimizer 9490 used the baseline tree with a candidate-prefixed key.
        return "baseline" if self.job == 9490 else "candidate"

    @property
    def key(self):
        prefix = "candidate-adds-" if self.case == "stack-adds-pair" else "candidate-"
        return prefix + self.role


RUNS = (
    Run(9358, "hPOFAmYe", 1, "stack-compile-768-receiver", "receive", "receiver-pair"),
    Run(9390, "ryuFWOkn", 1, "stack-loop-768-receiver", "receive", "receiver-pair"),
    Run(9490, "0RKtUDZe", 2, "stack-optimizer-768", "compiled", "stack-optimizer-pair"),
    Run(9491, "0RKtUDZe", 2, "stack-optimizer-768", "batched", "stack-optimizer-pair"),
    Run(9518, "YYSOKNYM", 1, "stack-adds-768", "original", "stack-adds-pair"),
    Run(9519, "YYSOKNYM", 1, "stack-adds-768", "fused", "stack-adds-pair"),
)
HEADER = dict(version=1, matched_samples=1600, lr_updates=200, timed_updates=180)
COUNTS = (
    "samples",
    "full_gpu",
    "near_limit",
    "full_near_limit",
    "limited_samples",
    "power_cap_samples",
    "intervals",
    "intervals_near",
    "updates",
    "updates_near",
)
GAUGES = ("watts", "gpu", "memory", "temp", "sm_mhz", "mem_mhz")
ARM = ("seconds_per_update", "timed_valid_tokens", "valid_tokens_per_second")


def _p95(values):
    return quantiles(values, n=20, method="inclusive")[-1]


def board(record):
    """Reproduce stack_placement.telemetry's half-open pool and time integrals."""
    (_, timed), steps = observations.device(record, 8)
    bounds = dict(record["bounds"])
    rows = [s for s in record["samples"] if bounds[220] <= s["t"] < bounds[400]]
    full = [s for s in rows if s["gpu"] == 100]
    require(
        len(rows) > 2
        and len(full) > 1
        and all(
            s["limit_w"] == 700 and type(s["reasons"]) is int and s["reasons"] >= 0
            for s in record["samples"]
        ),
        "Missing 700 W samples or full-activity support",
    )
    watts = [s["watts"] for s in rows]
    intervals = [
        (b["mj"] - a["mj"]) / (1000 * (b["t"] - a["t"]))
        for a, b in zip(rows, rows[1:], strict=False)
    ]
    updates = [s["joules"] / s["seconds"] for s in steps[20:]]
    return dict(
        **{k: timed[k] for k in GAUGES},
        counter_w=timed["joules"] / timed["seconds"],
        samples=len(rows),
        full_gpu=len(full),
        near_limit=sum(w >= 630 for w in watts),
        full_near_limit=sum(s["watts"] >= 630 for s in full),
        full_600=sum(s["watts"] >= 600 for s in full),
        full_660=sum(s["watts"] >= 660 for s in full),
        full_w=fmean(s["watts"] for s in full),
        full_memory=fmean(s["memory"] for s in full),
        full_sm_mhz=fmean(s["sm_mhz"] for s in full),
        median_w=median(watts),
        p95_w=_p95(watts),
        peak_w=max(watts),
        limited_samples=sum(bool(s["reasons"] & ~1) for s in rows),
        power_cap_samples=sum(bool(s["reasons"] & 4) for s in rows),
        intervals=len(intervals),
        intervals_near=sum(w >= 630 for w in intervals),
        interval_median_w=median(intervals),
        interval_p95_w=_p95(intervals),
        updates=len(updates),
        updates_near=sum(w >= 630 for w in updates),
        max_update_w=max(updates),
    )


def spread(boards):
    """Median exposure and sensitivity to excluding the two highest shares."""

    def rates(key, total):
        return sorted(100 * row[key] / row[total] for row in boards)

    both = rates("full_near_limit", "samples")
    return dict(
        median_full_near_pct=median(both),
        lowest_six_mean_full_near_pct=fmean(both[:6]),
        median_intervals_near_pct=median(rates("intervals_near", "intervals")),
        median_counter_w=median(b["counter_w"] for b in boards),
        median_p95_w=median(b["p95_w"] for b in boards),
    )


def _placement(groups, group, host, devices):
    """Resolve board order from sensor identities verified by observations.training."""
    require(
        len(devices) == len(set(devices)) == 8
        and all(map(digest, devices))
        and host
        and host != "auto"
        and "," not in host,
        "Incomplete physical assignment",
    )
    for other, (name, ids) in groups.items():
        require(
            (name == host and set(ids) == set(devices))
            if group == other
            else (name != host and set(ids).isdisjoint(devices)),
            "Unexpected device overlap",
        )
    return groups.setdefault(group, (host, devices))[1]


def _run(root, spec, groups):
    plan = read(root / "plan.json")
    batched = spec.job in (9390, 9491)
    submission = (root / "submission/ids").read_text().splitlines()
    role = [spec.side, spec.key, "off"]
    expected = dict(
        case=spec.case,
        experiment="stack-compile",
        nodes=1,
        per_node=8,
        train_seed=42,
        crop=768,
        shared_prefetch=8,
        turbo_runtime=8399,
        stop=400,
    )
    require(
        all(plan.get(k) == v for k, v in expected.items())
        and plan["manifests"][spec.side + "/core"]
        == (rerun.STACK_LOOP_CORE if batched else rerun.PHASE_CORE)
        and len(plan["jobs"]) == len(submission) == 2
        and plan["jobs"].count(role) == 1
        and submission[plan["jobs"].index(role)] == f"{spec.side} {spec.key} {spec.job}"
        and not (root / "submission/profiles").exists(),
        "Unexpected campaign or job",
    )
    sources(root, plan)
    folder = compare_runs.attempt(root, spec.side, spec.key)
    run = compare_runs.run_path(folder)
    require(
        folder.resolve() == folder
        and folder.parent == root / spec.side
        and run.resolve()
        == run
        == folder.parent / "runs" / f"compare-turbo-768-{spec.job}"
        and (folder / "id").read_text().strip() == str(spec.job)
        and (folder / "verified").is_file()
        and (folder / "config").read_text().split()
        == ["turbo", "768", "off", "232", "238", "400", "0"],
        "Unverified clean receiver run",
    )
    receipts = queue_thread.prefix_stats(folder, count=200)
    calls = read(run / "dispatch.json")
    require(
        receipts["warmup"]["deliveries"] == 160
        and receipts["timed"]["deliveries"] == 1440
        and all(type(v) is int and v >= 0 for v in calls.values())
        and calls.pop(rerun.CLIP_CALL, 0) == int(batched)
        and calls[rerun.PREP_CALL] == 1
        and calls[rerun.CHUNK_CALL] == 32,
        "Unmatched delivery or optimizer dispatch",
    )
    data = compare_runs.load_run(run)
    summary, draws, _, timed, _ = data
    config = stack.runner(root, plan, run, summary["provenance"])
    valid, seconds, _ = stack.training(run, folder, data)
    count = sum(m["valid_tokens"] for step in timed for m in draws[step])
    rate = count / summary["timed_seconds"]
    directory = root / "observations" / spec.key
    files = [directory / f"gpu-{i:05d}.json" for i in range(8)]
    require(
        directory.resolve() == directory and all(not f.is_symlink() for f in files),
        "Linked observations",
    )
    totals = stack.telemetry(root, plan, spec.key, summary, rate, seconds)
    records = [read(path) for path in files]
    devices = tuple(r["device"] for r in records)
    require(
        hashlib.sha256(json.dumps(devices).encode()).hexdigest()
        == summary["provenance"]["placement"]
        and all(
            r["rank"] == i and r["job"] == str(spec.job) for i, r in enumerate(records)
        ),
        "Unmatched sensor assignments",
    )
    order = _placement(
        groups, spec.group, (folder / "node").read_text().strip(), devices
    )
    boards = [board(records[devices.index(d)]) for d in order]
    result = dict(
        job=spec.job,
        group=spec.group,
        seconds_per_update=summary["seconds_per_update"],
        timed_valid_tokens=count,
        valid_tokens_per_second=rate,
        power=totals["power"],
        telemetry=totals["telemetry"],
        boards=boards,
        spread=spread(boards),
    )
    return result, data, (config, valid, calls)


def extract(stage):
    groups, runs = {}, []
    for spec in RUNS:
        root = Path(stage).resolve() / "profiling" / ("repeat-" + spec.campaign)
        result, data, identity = _run(root, spec, groups)
        if not runs:
            ref, original = data, identity
        else:
            pair = compare(data, ref)
            require(
                identity == original
                and all(pair["input_matches"].values())
                and all(pair["provenance_matches"].values())
                and pair["lr_matches"]
                and (pair["speedup"] or pair["cross_node_ratio"]),
                "Unmatched workload or provenance",
            )
        _check(result, spec)
        runs.append(result)
    return dict(**HEADER, runs=runs)


def _close(a, b):
    require(
        math.isclose(stack.number(a), stack.number(b), rel_tol=1e-10, abs_tol=1e-9),
        "Measurement mismatch",
    )


def _check(run, spec):
    p, gauges, rows = run["power"], run["telemetry"], run["boards"]
    require(
        run.keys() == {"job", "group", *ARM, "power", "telemetry", "boards", "spread"}
        and type(run["group"]) is type(run["job"]) is int
        and (run["job"], run["group"]) == (spec.job, spec.group)
        and len(rows) == 8
        and p["limit_w"] == 700,
        "Wrong job, group or sample coverage",
    )
    integer = {*COUNTS, "full_600", "full_660"}
    keys = {
        *integer,
        *GAUGES,
        "counter_w",
        "full_w",
        "full_memory",
        "full_sm_mhz",
        "median_w",
        "p95_w",
        "peak_w",
        "interval_median_w",
        "interval_p95_w",
        "max_update_w",
    }
    for b in rows:
        require(
            b.keys() == keys
            and all(type(b[k]) is int for k in integer)
            and all(stack.number(v) >= 0 for v in b.values())
            and b["samples"] == b["intervals"] + 1
            and b["updates"] == 180
            and b["full_660"]
            <= b["full_near_limit"]
            <= b["full_600"]
            <= b["full_gpu"]
            <= b["samples"]
            and b["full_near_limit"]
            <= b["near_limit"]
            <= b["samples"] - b["full_gpu"] + b["full_near_limit"]
            and b["power_cap_samples"] <= b["limited_samples"] <= b["samples"]
            and b["intervals_near"] <= b["intervals"]
            and b["updates_near"] <= b["updates"]
            and max(b["gpu"], b["memory"], b["full_memory"]) <= 100
            and b["median_w"] <= b["p95_w"] <= b["peak_w"]
            and b["interval_median_w"] <= b["interval_p95_w"]
            and b["counter_w"] > 0
            and b["full_gpu"] >= 2,
            "Inconsistent board aggregates",
        )
    require(
        all(sum(b[k] for b in rows) == p[k] for k in COUNTS)
        and all(max(b[k] for b in rows) == p[k] for k in ("peak_w", "max_update_w")),
        "Power totals disagree",
    )
    for k in GAUGES:
        _close(gauges[k], fmean(b[k] for b in rows))
    _close(p["mean_counter_w"], fmean(b["counter_w"] for b in rows))
    expected = spread(rows)
    require(run["spread"].keys() == expected.keys(), "Wrong spread keys")
    for k, v in expected.items():
        _close(run["spread"][k], v)


def validate(result, root=None):
    """Reconcile the entire published power and telemetry fields on the local host."""
    if root is None:
        root = (
            Path(__file__).resolve().parents[3]
            / "docs/research/profiling/hopper-20261225"
        )
    require(
        result.keys() == {*HEADER, "runs"}
        and all(type(result[k]) is int and result[k] == v for k, v in HEADER.items()),
        "Unexpected comparison header",
    )
    for run, spec in zip(result["runs"], RUNS, strict=True):
        _check(run, spec)
        receipt = read(Path(root) / f"{spec.source}-pair.json")
        arm = receipt[spec.role]
        require(
            receipt["reference_job"] == 9310 and arm["job"] == spec.job,
            "Unmatched archived job",
        )
        for k in ARM:
            _close(run[k], arm[k])
        for k in ("power", "telemetry"):
            require(run[k].keys() == arm[k].keys(), "Unexpected sensor fields")
            for name, value in arm[k].items():
                if type(value) is int:
                    require(
                        type(run[k][name]) is int and run[k][name] == value,
                        "Incorrect archived count",
                    )
                else:
                    _close(run[k][name], value)
    return result


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--validate"]:
            report = validate(json.load(sys.stdin))
        else:
            require(len(sys.argv) == 1, "Unexpected arguments")
            report = extract(Path.cwd())
        print(json.dumps(report, allow_nan=False, separators=(",", ":")))
    except Exception as error:
        tb = error.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(f"Failed in {tb.tb_frame.f_code.co_name} at line {tb.tb_lineno}")
