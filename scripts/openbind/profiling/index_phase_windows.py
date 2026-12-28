"""Revisit three completed 768 profiles without launching another worker.

Pipe --emit JOB to PYTHONPATH=candidate/src python3 -BS - JOB inside the
original campaign. Check two independent exports using --candidate-digest
JOB, pin them and save --check JOB. No launch, training or profiling.
"""

import argparse
import inspect
import json
import sys
from collections import Counter

from scripts.openbind.profiling import index_adds_clock as latest
from scripts.openbind.profiling import index_sync_budget as budget
from scripts.openbind.profiling import phase_clock, phase_skew
from scripts.openbind.profiling.hopper_checks import finite, require, unique
from scripts.openbind.profiling.phase_skew import SYNC, intervals
from scripts.openbind.profiling.tpf_dual_power import digest

ROOT = budget.card.ROOT
STEM = "index-phase-windows"
JOBS = {9718: "repeat-6ZMkrb83", 9723: "repeat-TtRPBYOP", 10007: "repeat-sYBxo1eF"}
PINS = {
    9718: "c42027c33a82d4e65ae44d7873863f3dde59ae343df6084f9c628dbb8aa657a4",
    9723: "9d6639b0434abf61af71d668cbf03c0e3b31bcb16a63b32726f231635f957835",
    10007: "0ad13fdce0160be957ceda46dfc8cc2c9b68a6b2fbe86821287a96cadafc350e",
}
FIELDS = (*budget.METRICS, "segments", "joules", "full_activity", "alignment_seconds")
NAMES = phase_clock.LABELS | phase_clock.AUX_LABELS | {"index_call", "unassigned"}


def windows(folder, records, proof):
    """Resolve the old Other bucket while retaining the original phase clocks."""
    from scripts.openbind.profiling import graph_depth, phase_energy

    # One column per rank. The first row starts at the clock origin and the
    # last row accounts for the tail after the final synchronization.
    stats = proof["phases"]
    labels = sorted(set(stats) - {SYNC})
    matrix = {k: [[0] * 8 for _ in range(25)] for k in labels}
    shifted = {k: [0.0, 0.0, 0.0] for k in stats}
    periods = []
    for rank, record in enumerate(records):
        gpu = graph_depth.read(folder / f"gpu-{rank:05d}.json")
        meter = phase_energy.Telemetry(gpu, record)
        p = meter.period
        periods.append(p)
        costs = intervals(record, phase_energy.segments)
        for i, (_, _, parts) in enumerate(costs.values()):
            for k, ns in parts.items():
                matrix[k][i][rank] = ns
        index = 0
        for name, a, b in phase_energy.segments(record, meter.start, meter.end):
            if name == SYNC:
                index += 1
            elif index == 24:
                matrix[name][24][rank] += b - a
            # Compare the same amount of covered time for all three offsets.
            lo, hi = max(p, a), min(meter.end - p, b)
            if lo < hi:
                for j, delta in enumerate((-p, 0, p)):
                    values = Counter()
                    meter.integrate(values, lo + delta, hi + delta)
                    shifted[name][j] += values["gpu"] / 1e11
        require(index == 24)
    return dict(
        phases={k: {f: s[f] for f in FIELDS} for k, s in stats.items()},
        period_ns=periods,
        active_s=shifted,
        intervals_ns=matrix,
    )


def emit(job):
    require(type(job) is int and job in (*JOBS, 100))
    code = budget.emit(job) if job in budget.SOURCES else latest.emit(job)
    anchor = "        sensitivity=result,"
    require(code.count(anchor) == code.count("def extract(") == 1)
    support = "\n".join(
        [
            "from collections import Counter",
            "phase=clock",
            f"FIELDS={FIELDS!r}",
            inspect.getsource(phase_skew.check_skew),
            inspect.getsource(phase_skew.intervals),
            inspect.getsource(windows),
        ]
    )
    code = code.replace("def extract(", support + "\ndef extract(")
    code = code.replace(
        anchor, anchor + "\n        windows=windows(folder, records, proof),"
    )
    compile(code, "phase_windows", "exec")
    return code


def reference(job):
    require(type(job) is int and job in JOBS)
    if job == 10007:
        return latest.validate(
            budget.card.read(ROOT / "index-adds-768-clock.json"), job
        )
    ref = budget.reference(job)
    data = budget.card.read(ROOT / f"{budget.STEM}-{job}.json")
    budget.check(data, job)
    return dict(**ref, partition={k: data[k] for k in ("steps", "groups")})


def reconcile(data, ref):
    """Bind every complete interval to adjacent arrivals and sync exits."""
    require(
        type(data) is dict
        and data.keys() == {"phases", "period_ns", "active_s", "intervals_ns"}
    )
    durations = data["intervals_ns"]
    periods = data["period_ns"]
    phases = data["phases"]
    require(
        type(periods) is list
        and len(periods) == 8
        and all(type(v) in (float, int) and 80e6 <= v <= 150e6 for v in periods)
    )
    require(
        type(phases) is type(durations) is type(data["active_s"]) is dict
        and phases.keys() <= NAMES
        and phases.keys() == data["active_s"].keys()
        and {budget.SYNC, "backward", "index_call"} <= phases.keys()
        and durations.keys() == phases.keys() - {budget.SYNC}
    )
    groups = ref["partition"]["groups"]
    samples = ("full_activity", "full_and_90pct", "samples")
    close = budget.card.close
    for name, row in phases.items():
        require(
            type(row) is dict
            and row.keys() == set(FIELDS)
            and all(type(row[k]) is int for k in (*samples, "segments"))
            and row["segments"] > 0
            and 0 <= row["full_and_90pct"] <= row["full_activity"] <= row["samples"]
            and all(finite(v) and v >= 0 for v in row.values())
            and row["seconds"] > 0
            and row["alignment_seconds"] <= row["seconds"]
            and row["activity_pct"] <= 100 + 1e-9
        )
        close(row["joules"] / row["seconds"], row["watts"])
        shifted = data["active_s"][name]
        require(
            type(shifted) is list
            and len(shifted) == 3
            and all(
                finite(v) and 0 <= v <= row["alignment_seconds"] + 1e-9 for v in shifted
            )
        )
        gap = row["seconds"] * row["activity_pct"] / 100 - shifted[1]
        require(-1e-8 <= gap <= row["seconds"] - row["alignment_seconds"] + 1e-8)
        if name == budget.SYNC:
            continue
        matrix = durations[name]
        require(
            type(matrix) is list
            and len(matrix) == 25
            and all(
                type(vec) is list
                and len(vec) == 8
                and all(type(ns) is int and ns >= 0 for ns in vec)
                for vec in matrix
            )
        )
        require(sum(map(sum, matrix)) == round(row["seconds"] * 1e9))
    require(all(phases["index_call"][k] == v for k, v in ref["index_call"].items()))
    for keys, targets in [
        (["backward"], ["backward"]),
        ([budget.SYNC], ["early", "late"]),
        (set(durations) - {"backward"}, ["other"]),
    ]:
        for k in ("seconds", "joules", *samples):
            close(sum(phases[n][k] for n in keys), sum(groups[n][k] for n in targets))
        for k in ("activity_pct", "watts", "direct_w"):
            close(
                sum(phases[n][k] * phases[n]["seconds"] for n in keys),
                sum(groups[n][k] * groups[n]["seconds"] for n in targets),
            )
    steps = ref["partition"]["steps"]
    arrivals = [r["stream"] for r in ref["sensitivity"]["steps"]]
    for i, step in enumerate(steps):
        require(
            step["step"] == 221 + i and step["backward_ns"] == durations["backward"][i]
        )
        if i == 0:
            continue
        # For one host all eight reconstructions of the wall time between
        # consecutive last arrivals must be exactly the same integer ns.
        delta = [
            arrivals[i - 1]["offset_ns"][r]
            + steps[i - 1]["sync_ns"][r]
            + sum(m[i][r] for m in durations.values())
            - arrivals[i]["offset_ns"][r]
            for r in range(8)
        ]
        require(len(set(delta)) == 1 and delta[0] > 0)
    close(
        sum(row["seconds"] - row["alignment_seconds"] for row in phases.values()),
        2 * sum(periods) / 1e9,
    )
    return data


def check(data, job, *, candidate=False):
    ref = reference(job)
    require(
        type(data) is dict
        and set(data) == {"job", "source", "windows"}
        and type(data["job"]) is int
        and data["job"] == job
        and data["source"] == digest(ref)
    )
    reconcile(data["windows"], ref)
    require(digest(data) == PINS[job] or (candidate is True and not PINS[job]))
    return data


def extract(raw, job, *, candidate=False):
    ref = {k: v for k, v in raw.items() if k != "windows"}
    record = dict(job=job, source=digest(ref), windows=raw["windows"])
    return check(record, job, candidate=candidate)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    for name in ("emit", "check", "candidate-digest"):
        group.add_argument("--" + name, type=int, choices=JOBS)
    args = cli.parse_args()
    if args.emit:
        print(emit(args.emit))
        return
    data = json.load(sys.stdin, object_pairs_hook=unique)
    if args.check:
        print(
            json.dumps(
                extract(data, args.check), allow_nan=False, separators=(",", ":")
            )
        )
    else:
        print(digest(extract(data, args.candidate_digest, candidate=True)))


if __name__ == "__main__":
    main()
