"""Compare matched attention and backward phases before gradient sync.

Stream --emit into the archived candidate environment for one verified prefix.
Pipe the JSON to --validate JOB locally. Save each result in the report folder
as tpf-slot-arrival-JOB.json, then use --report. Rows follow rank order and
contain only relative nanoseconds (carry, arrival, wait, Pairformer, backward,
sync). Each step starts at the earliest previous sync exit on that host.
"""

import argparse
import inspect
import json
import sys
from collections import Counter
from statistics import fmean
from typing import NamedTuple

from scripts.openbind.profiling import phase_followup as prior
from scripts.openbind.profiling import stack_power_sync as sync
from scripts.openbind.profiling import tpf_slot_decision as decision
from scripts.openbind.profiling.hopper_checks import require, unique

JOBS = (9333, 9349, 9672)
STEPS = range(221, 245)
SYNC = "_sync_and_average_grads"


def collect(root, job, intervals, segments, host_ns):
    """Only this function and the two existing clock readers run in the archive."""
    folder = root / "observations/candidate-phases"
    run = root / "candidate/runs" / f"compare-turbo-768-{job}"
    windows, exits, tails, cycles = [], [], [], []
    for r in range(8):
        record = json.loads((folder / f"phase-{r:05d}.json").read_bytes())
        windows.append(intervals(record, segments))
        exits.append(
            {
                s["step"]: host_ns(record, s["cuda_ms"][1])
                for s in record["spans"]
                if s["label"] == SYNC
            }
        )
        tails.append(host_ns(record, record["elapsed_ms"]) - exits[-1][244])
        counts = Counter(
            s["step"] for s in record["spans"] if s["label"] == "pairformer_stack"
        )
        path = run / "metrics" / f"rank-{r:05d}.jsonl.partial"
        updates = [json.loads(line) for line in path.read_bytes().splitlines()]
        steps = [u for u in updates if u["event"] == "update" and u["step"] >= 221]
        if [u["step"] for u in steps] != list(range(221, 245)):
            raise ValueError("Missing timed updates")
        recycles = []
        for u in steps:
            (batch,) = u["microbatches"]
            n = batch["recycles"]
            if type(n) is not int or not 0 <= n <= 3 or n + 1 != counts[u["step"]]:
                raise ValueError("Recycle count mismatch")
            recycles.append(n)
        if cycles and recycles != cycles:
            raise ValueError("Recycle schedule mismatch")
        cycles = recycles
    steps = []
    for step, n in enumerate(cycles, 221):
        start = min(w[step][0] for w in windows)
        rows = []
        for w, end in zip(windows, exits, strict=True):
            prev, enter, cost = w[step]
            rows.append(
                [
                    prev - start,
                    enter - start,
                    cost["wait"],
                    cost["pairformer_stack"],
                    cost["backward"],
                    end[step] - enter,
                ]
            )
        steps.append([step, n, rows])
    return dict(steps=steps, tails=tails)


CALL = """
import sys
try:
    job, = map(int, sys.argv[1:])
    if job not in JOBS:
        raise ValueError("Unknown job")
    root = Path.cwd()
    proof = extract(root, job)
    rows = collect(root, job, intervals, segments, clock.host_ns)
    print(json.dumps(dict(proof=proof, rows=rows), allow_nan=False))
except Exception as error:
    tb = error.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    name = tb.tb_frame.f_code.co_name
    sys.exit("Arrival check failed in %s at %d" % (name,tb.tb_lineno))
"""


def emit(jobs=JOBS):
    require(
        type(jobs) is tuple and jobs and all(type(j) is int and j > 0 for j in jobs)
    )
    energy, marker, _ = (
        (prior.HERE / "phase_energy.py")
        .read_text()
        .partition('if __name__ == "__main__":')
    )
    require(marker)
    return "\n".join(
        [
            energy,
            (prior.HERE / "phase_skew.py").read_text(),
            f"JOBS={jobs!r}",
            inspect.getsource(collect),
            CALL,
        ]
    )


def _published(root, job):
    require(type(job) is int and job in JOBS)
    if job == 9672:
        data = sync.safe_read(root / decision.SKIP)
        decision.economics(data, root)
        return data["proof"], None
    data = sync.safe_read(root / f"stack-power-768-sync-{job}.json")
    sync.validate(data, job, root)
    return data["proof"], data


def _reconcile(rows, proof, archived):
    require(
        type(rows) is dict
        and rows.keys() == {"steps", "tails"}
        and type(rows["steps"]) is list
        and len(rows["steps"]) == len(STEPS)
        and type(rows["tails"]) is list
        and len(rows["tails"]) == 8
        and all(type(t) is int and t >= 0 for t in rows["tails"])
    )
    totals = rows["tails"].copy()
    previous = None
    phases = Counter()
    count = 0
    for i, item in enumerate(rows["steps"]):
        require(type(item) is list and len(item) == 3)
        step, cycles, ranks = item
        require(
            type(step) is int
            and step == i + 221
            and type(cycles) is int
            and 0 <= cycles <= 3
            and type(ranks) is list
            and len(ranks) == 8
        )
        count += 8 * (cycles + 1)
        require(
            all(
                type(row) is list
                and len(row) == 6
                and all(type(n) is int and 0 <= n < 10**12 for n in row)
                for row in ranks
            )
        )
        carry, entries, _, _, _, times = zip(*ranks, strict=True)
        require(min(carry) == 0)
        if previous is not None:
            require(carry == tuple(t - min(previous) for t in previous))
        ends = [a + b for a, b in zip(entries, times, strict=True)]
        summary = proof["sync_windows"][i]
        require(summary["step"] == step and summary["node"] == 0)
        require(
            summary["stream"]
            == dict(
                arrival_spread_ms=(max(entries) - min(entries)) / 1e6,
                exit_spread_ms=(max(ends) - min(ends)) / 1e6,
                common_ms=max(0, min(ends) - max(entries)) / 1e6,
                late_to_last_exit_ms=(max(ends) - max(entries)) / 1e6,
                shortest_ms=min(times) / 1e6,
                mean_ms=sum(times) / 8e6,
            )
        )
        previous = ends
        for r, (offset, arrival, wait, forward, backward, duration) in enumerate(ranks):
            require(min(duration, forward, backward) > 0)
            require(wait + forward + backward <= arrival - offset)
            totals[r] += arrival - offset + duration
            phases.update(wait=wait, pairformer_stack=forward, backward=backward)
            phases[SYNC] += duration
            if archived:
                old = archived["windows"][i][2][r]
                before, reduction = archived["clocks"][r]["steps"][i]
                require(
                    (arrival, wait, forward, backward)
                    == (old[1], old[9], old[6], old[2])
                )
                require((arrival - offset, duration) == (before[0], reduction[0]))
    require(count == proof["phases"]["pairformer_stack"]["segments"])
    for name, ns in phases.items():
        require(ns == round(proof["phases"][name]["seconds"] * 1e9))
    for total, rank in zip(totals, proof["ranks"], strict=True):
        require(total == round(rank["seconds"] * 1e9))
    return rows


def validate(data, job, root=prior.ROOT):
    proof, archived = _published(root, job)
    require(type(data) is dict and data.keys() == {"proof", "rows"})
    require(sync.height.digest(data["proof"]) == sync.height.digest(proof))
    return _reconcile(data["rows"], proof, archived)


class Estimate(NamedTuple):
    forward: float
    backward: float
    exposed: float
    switched: bool

    @property
    def combined(self):
        return self.forward + self.backward


def estimate(control, trial, delivery):
    """Apply only matched phase deltas to the eight original 9349 arrivals."""
    forward = [a[3] - b[3] for a, b in zip(control, trial, strict=True)]
    backward = [a[4] - b[4] for a, b in zip(control, trial, strict=True)]
    entries = [row[1] for row in delivery]
    adjusted = [t - f - b for t, f, b in zip(entries, forward, backward, strict=True)]
    require(min(adjusted) >= 0)
    return Estimate(
        fmean(forward) / 1e6,
        fmean(backward) / 1e6,
        (max(entries) - max(adjusted)) / 1e6,
        adjusted[entries.index(max(entries))] < max(adjusted),
    )


def _render(inputs):
    steps = []
    for synchronous, delivery, trial in zip(*inputs, strict=True):
        require(synchronous[:2] == delivery[:2] == trial[:2])
        s, d, t = synchronous[2], delivery[2], trial[2]
        steps.append((trial[0], trial[1], estimate(s, t, d), estimate(d, t, d)))
    lines = [
        "# Attention replay and the last rank to reach gradient sync",
        "",
        "All figures are ms per update on eight H100s. Positive values mean time "
        "saved by 9672. The measured phase savings average all ranks. The last "
        "arrival is a projection from the background delivery run.",
        "",
        "| Job | Input wait | Arrival spread | Pairformer | Backward |",
        "|---|---:|---:|---:|---:|",
    ]
    for job, items, label in zip(
        JOBS, inputs, ("sync input", "delivery", "60 restores"), strict=True
    ):
        ranks = [row for _, _, rows in items for row in rows]
        times = [fmean(r[i] for r in ranks) / 1e6 for i in (2, 3, 4)]
        entries = [[r[1] for r in rows] for _, _, rows in items]
        spread = fmean(max(x) - min(x) for x in entries) / 1e6
        lines.append(
            f"| [{job}](tpf-slot-arrival-{job}.json) {label} | {times[0]:.2f} | "
            f"{spread:.1f} | {times[1]:.2f} | {times[2]:.2f} |"
        )
    lines.extend(
        [
            "",
            "The 9333 comparison holds synchronous input constant. The 9349 "
            "comparison also changes delivery. For each comparison, subtract each "
            "rank’s observed Pairformer and backward savings from its 9349 arrival. "
            "Reselect the last rank on every update. Switches count updates where "
            "the original last rank is no longer last.",
            "",
            "| Control | Recycles | Steps | Pairformer | Backward | Combined | "
            "Last arrival | Range | Earlier | Switches |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for index, job in enumerate(JOBS[:2], 2):
        for cycle in ("All", *sorted({row[1] for row in steps})):
            sample = [s[index] for s in steps if cycle in ("All", s[1])]
            last = [p.exposed for p in sample]
            lines.append(
                f"| {job} | {cycle} | {len(sample)} | "
                f"{fmean(p.forward for p in sample):+.1f} | "
                f"{fmean(p.backward for p in sample):+.1f} | "
                f"{fmean(p.combined for p in sample):+.1f} | "
                f"{fmean(last):+.1f} | {min(last):+.1f} to {max(last):+.1f} | "
                f"{sum(x > 0 for x in last)} | {sum(p.switched for p in sample)} |"
            )
    lines.extend(
        [
            "",
            "Arrival times include the offset from the earliest prior sync exit "
            "(the opening anchor on step 221). Each projection keeps this offset, "
            "input wait and all other phase times fixed. It excludes feedback into "
            "later steps and changes in collective duration. Separate runs can "
            "differ in instrumentation and placement. These 24 matched updates "
            "cannot establish an end-to-end gain.",
            "",
            "## Matched step savings",
            "",
            "| Step | Recycles | Pairformer vs 9333 | Backward vs 9333 | "
            "Last vs 9333 | Pairformer vs 9349 | Backward vs 9349 | Last vs 9349 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for step, cycles, a, b in steps:
        lines.append(
            f"| {step} | {cycles} | {a.forward:+.1f} | {a.backward:+.1f} | "
            f"{a.exposed:+.1f} | {b.forward:+.1f} | {b.backward:+.1f} | "
            f"{b.exposed:+.1f} |"
        )
    return "\n".join(lines)


def report(root=prior.ROOT):
    inputs = []
    for job in JOBS:
        proof, archived = _published(root, job)
        rows = sync.safe_read(root / f"tpf-slot-arrival-{job}.json")
        inputs.append(_reconcile(rows, proof, archived)["steps"])
    return _render(inputs)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--emit", action="store_true")
    group.add_argument("--validate", choices=JOBS, type=int)
    group.add_argument("--report", action="store_true")
    args = cli.parse_args()
    if args.emit:
        print(emit())
    elif args.validate:
        data = json.load(sys.stdin, object_pairs_hook=unique)
        print(json.dumps(validate(data, args.validate), separators=(",", ":")))
    else:
        print(report())


if __name__ == "__main__":
    main()
