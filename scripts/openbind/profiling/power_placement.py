"""Check the physical placement and timed power of eight archived jobs.

Stream --emit to python3 -BS - in the private profiling directory. Only
aggregate counters, ordinal positions and overlap counts leave the stage.
Use --check on that output. Use --report on the checked receipt.
"""

import argparse
import hashlib
import inspect
import json
import re
import sys
from statistics import correlation, fmean

from scripts.openbind.profiling import adds16_pair_quality as quality
from scripts.openbind.profiling import index16_variation as history
from scripts.openbind.profiling import observations, power_slots
from scripts.openbind.profiling.hopper_checks import finite, require, unique
from scripts.openbind.profiling.hopper_scorecard import close

PIN = "e5d485426db8a41852db9faa460a6c95f103ced4904261598be8149a592a4aa5"
FIELDS = ("seconds", "joules", "gpu", "temp", "sm_mhz", "limited")
JOBS = (9552, 9627, 9888, 9889, 9955, 9954, 9893, 9892)


def campaigns():
    for (name, _, pin, jobs), role in zip(
        history.PINS[:2], ("receive", "compiled"), strict=True
    ):
        yield name, pin, [(jobs[0][0], role)]
    for spec, reader, jobs, _ in power_slots.CASES:
        name = quality.CAMPAIGN if reader is power_slots.additions else reader.CAMPAIGN
        yield name, reader.PLAN, list(zip(jobs, spec.roles, strict=True))


def placement(ids):
    """A partial overlap occurs on the second worker of 9627 and 9893."""
    require(
        tuple(ids) == JOBS and all(len(set(x)) == len(x) == 16 for x in ids.values())
    )
    base, other = ids[9888], ids[9893]
    require(all(ids[j] == base for j in (9889, 9955, 9954)) and ids[9892] == other)
    require(
        len(set(ids[9552] + ids[9627] + base)) == 48
        and set(other).isdisjoint(ids[9552] + base)
        and ids[9627][8:] == other[8:]
        and set(ids[9627][:8]).isdisjoint(other)
    )
    return [
        [j, k, sum(x == y for x, y in zip(ids[j], ids[k], strict=True))]
        for j, k in (
            (9888, 9552),
            (9888, 9627),
            (9888, 9889),
            (9888, 9955),
            (9888, 9954),
            (9888, 9893),
            (9893, 9892),
            (9627, 9893),
        )
    ]


def export(root, plans, measure):
    def read(path):
        require(path.resolve(strict=True) == path and path.is_file())
        return path.read_bytes()

    ids, stats = {}, {}
    for name, pin, runs in plans:
        folder = root / name
        require(hashlib.sha256(read(folder / "plan.json")).hexdigest() == pin)
        for job, role in runs:
            rows = stats[str(job)] = []
            ids[job] = []
            for rank in range(16):
                path = folder / "observations" / ("candidate-scale-" + role)
                row = json.loads(
                    read(path / f"gpu-{rank:05d}.json"), object_pairs_hook=unique
                )
                require(
                    row["job"] == str(job)
                    and type(row["rank"]) is int
                    and row["rank"] == rank
                    and re.fullmatch("[0-9a-f]{64}", row["device"])
                    and all(s["limit_w"] == 700 for s in row["samples"])
                )
                ids[job].append(row["device"])
                phase = measure(row, 8)[0][1]
                lo, hi = (row["bounds"][i][1] for i in (20, 200))
                samples = [s for s in row["samples"] if lo <= s["t"] < hi]
                full = [s for s in samples if s["gpu"] == 100]
                rows.append(
                    dict(
                        **{k: phase[k] for k in FIELDS},
                        samples=len(samples),
                        full_gpu=len(full),
                        full_near_limit=sum(s["watts"] >= 630 for s in full),
                    )
                )
    return dict(same_rank=placement(ids), stats=stats)


def emit():
    return f"""import bisect, hashlib, json, math, re
from collections import Counter
from pathlib import Path
GAUGES = {observations.GAUGES!r}
HOST = {observations.HOST!r}
def require(ok, message="Invalid placement"):
    if not ok:
        raise ValueError(message)
{inspect.getsource(observations.average)}
{inspect.getsource(observations.device)}
FIELDS = {FIELDS!r}
JOBS = {JOBS!r}
{inspect.getsource(unique)}
{inspect.getsource(placement)}
{inspect.getsource(export)}
print(json.dumps(export(Path.cwd(), {list(campaigns())!r}, device),allow_nan=False))
"""


def check(data):
    stats = data["stats"]
    require(
        set(data) == {"stats", "same_rank"} and tuple(stats) == tuple(map(str, JOBS))
    )
    records = history.records(history=True) + [
        (spec, power_slots.card.read(power_slots.card.ROOT / (spec.timing + ".json")))
        for spec, _, _, _ in power_slots.CASES
    ]
    arms = {pair[key]["job"]: pair[key] for spec, pair in records for key in spec.roles}
    matrices = power_slots.load()
    counts = ("samples", "full_gpu", "full_near_limit")
    for key, rows in stats.items():
        job = int(key)
        arm = arms[job]
        require(len(rows) == 16)
        for rank, row in enumerate(rows):
            require(
                row.keys() == set(FIELDS + counts)
                and all(finite(row[k]) and row[k] >= 0 for k in FIELDS)
                and all(type(row[k]) is int for k in counts)
                and row["seconds"] > 0
                and row["joules"] > 0
                and 0 <= row["full_near_limit"] <= row["full_gpu"] <= row["samples"]
                and max(row["gpu"], row["limited"]) <= 100
            )
            if job in matrices:
                totals = power_slots.index.power._totals(matrices[job][rank])
                for k in (*counts, "seconds", "joules", "gpu"):
                    close(row[k], totals[k])
        for k in counts:
            require(sum(r[k] for r in rows) == arm["power"][k])
        for k in FIELDS[2:]:
            close(fmean(r[k] for r in rows), arm["telemetry"][k])
        joules = sum(r["joules"] for r in rows)
        close(joules, arm["telemetry"]["joules"])
        close(
            fmean(r["joules"] / r["seconds"] for r in rows),
            arm["power"]["mean_counter_w"],
        )
        close(max(r["seconds"] for r in rows), arm["timed_seconds"])
    digest = power_slots.index.boards.digest(data)
    require(not PIN or digest == PIN)
    return digest


def report(data):
    require(PIN and check(data) == PIN)
    slots = power_slots.analyze(power_slots.load())[0]
    stats = data["stats"]
    watts = {
        job: [r["joules"] / r["seconds"] for r in rows] for job, rows in stats.items()
    }
    out = [
        "# Do the same ranks draw more power when the GPUs change?",
        "",
        "The four controls used the same 3,200 draws, 16 ranks, depth eight and "
        "standard optimizer. The [numerical comparison](stack16-adds-768-variation.md) "
        "checks the workload. The [five ranks](power-slots-768.md) with highest "
        "mean counter watts in 9888 remain fixed. ρ measures Spearman correlation "
        "of watts by rank against 9888.",
        "",
        "| Control | Same GPUs by rank | ρ | Five vs rest, W | Five vs rest, active pp "
        "| Joint readings on five |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    overlaps = {str(k): n for j, k, n in data["same_rank"] if j == 9888}
    for job in ("9888", "9955", "9552", "9627"):
        w, rows = watts[job], stats[job]
        a, b = slots, [i for i in range(16) if i not in slots]
        diff = fmean(w[i] for i in a) - fmean(w[i] for i in b)
        active = fmean(rows[i]["gpu"] for i in a) - fmean(rows[i]["gpu"] for i in b)
        rho = correlation(watts["9888"], w, method="ranked")
        joint = [r["full_near_limit"] for r in rows]
        out.append(
            f"| {job} | {overlaps.get(job, 16)}/16 | {rho:.3f} | {diff:+.1f} | "
            f"{active:+.2f} | {sum(joint[i] for i in a)}/{sum(joint)} |"
        )
    out.extend(["", "## Changing the schedule", ""])
    for start in (0, 8):
        x, y = (watts[j][start : start + 8] for j in ("9627", "9893"))
        rho = correlation(x, y, method="ranked")
        group = "the same" if start else "different"
        out.append(
            f"- Ranks {start}–{start + 7} on {group} GPUs had ρ = {rho:.3f} "
            "between 9627 and 9893."
        )
    out.extend(
        [
            "",
            "This comparison changes the parent checkpoint and training seed. "
            "Each correlation uses only eight ranks. The runs did not randomize "
            "devices. Board, cooling, host and time effects can be confounded.",
            "",
            "## Temperature, clocks and activity",
            "",
            "Each correlation below compares time averages across 16 GPUs within "
            "one job. The last column counts time with any non-idle clock event "
            "on the most affected GPU. The sensors cannot establish whether "
            "temperature differences cause power differences or vice versa.",
            "",
            "| Job | ρ watts vs °C | ρ watts vs activity | Mean °C range "
            "| Lowest mean SM MHz | Max event % |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for job, rows in stats.items():
        temp = [r["temp"] for r in rows]
        activity = [r["gpu"] for r in rows]
        heat = correlation(watts[job], temp, method="ranked")
        busy = correlation(watts[job], activity, method="ranked")
        out.append(
            f"| {job} | {heat:.3f} | {busy:.3f} | {min(temp):.1f}–{max(temp):.1f} "
            f"| {min(r['sm_mhz'] for r in rows):.2f} "
            f"| {max(r['limited'] for r in rows):.3f} |"
        )
    out.extend(
        [
            "",
            "The [placement receipt](power-placement-768.json) has rank averages for "
            "updates 221–400. Counts use the same 100% activity and ≥630 W threshold. "
            "The reader compares devices privately and exports no identifiers.",
        ]
    )
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("emit", "candidate-digest", "check", "report"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.emit:
        print(emit())
        return
    data = json.load(sys.stdin, object_pairs_hook=unique)
    if args.candidate_digest:
        print(check(data))
    elif args.check:
        require(PIN and check(data) == PIN)
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        print(report(data))


if __name__ == "__main__":
    main()
