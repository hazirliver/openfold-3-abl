"""Partition existing 768-token H100 clocks at the latest gradient arrival.

Use --emit JOB in place of the index clock reader, then --check JOB on
the aggregate. The no-argument report reads the two checked files locally.
"""

import argparse
import inspect
import json
import sys
from statistics import fmean

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_batch_clock as batch
from scripts.openbind.profiling import index_clock_probe as original
from scripts.openbind.profiling.hopper_checks import finite, require, unique
from scripts.openbind.profiling.tpf_dual_power import digest

SOURCES = {
    9718: (original, "stack-compile-768-index-clock.json"),
    9723: (batch, "group-index-batch-768-clock.json"),
}
PINS = {
    9718: "d645665020739a69319bd114688920de69a4a36724dd43d5bd1c0c65c9073e7c",
    9723: "82ef3ea54127f285f99cfc90b7098724e68af085cc81cad8fb279e16c01a62e8",
}
STEM = "group-index-batch-768-sync"
GROUPS = ("backward", "early", "late", "other")
SYNC = "_sync_and_average_grads"
METRICS = original.METRICS


def advance(offsets, backward, fraction):
    """Shift each rank separately, then select the latest arrival again."""
    require(
        type(offsets) is list
        and type(backward) is list
        and len(offsets) == len(backward) == 8
        and all(type(x) is int for x in offsets + backward)
        and max(offsets) == 0
        and min(backward) > 0
        and finite(fraction)
        and 0 <= fraction <= 1
    )
    return min(b * fraction - o for o, b in zip(offsets, backward, strict=True)) / 1e6


def split_sync(start, stop, latest):
    require(
        all(type(t) is int for t in (start, stop, latest))
        and 0 <= start < stop
        and start <= latest
    )
    before = min(stop, latest) - start
    return before, stop - start - before


def partition(folder, records, arrivals):
    """Operate on calibrated stream times. No raw clock origins are exported."""
    from collections import Counter

    from scripts.openbind.profiling import graph_depth
    from scripts.openbind.profiling import phase_clock as clock
    from scripts.openbind.profiling import phase_energy as energy

    groups = {k: Counter() for k in GROUPS}
    steps = [
        dict(step=row["step"], backward_ns=[], sync_ns=[]) for row in arrivals["steps"]
    ]
    for rank, record in enumerate(records):
        gpu = graph_depth.read(folder / f"gpu-{rank:05d}.json")
        meter = energy.Telemetry(gpu, record)
        total = Counter()
        meter.integrate(total, 0, meter.end)
        parts = {k: Counter() for k in GROUPS}
        phases = energy.segments(record, meter.start, meter.end)
        for key in ("backward", SYNC):
            spans = [s for s in record["spans"] if s["label"] == key]
            require([s["step"] for s in spans] == list(range(221, 245)))
            bounds = [
                tuple(clock.host_ns(record, t) - meter.start for t in s["cuda_ms"])
                for s in spans
            ]
            require(bounds == [(a, b) for name, a, b in phases if name == key])
        i = 0
        for name, start, end in phases:
            if name == "backward":
                steps[i]["backward_ns"].append(end - start)
                meter.integrate(parts["backward"], start, end)
            elif name == SYNC:
                require(len(steps[i]["backward_ns"]) == rank + 1)
                offset = arrivals["steps"][i]["stream"]["offset_ns"][rank]
                early, late = split_sync(start, end, start - offset)
                if early:
                    meter.integrate(parts["early"], start, start + early)
                if late:
                    meter.integrate(parts["late"], end - late, end)
                steps[i]["sync_ns"].append(end - start)
                i += 1
            else:
                meter.integrate(parts["other"], start, end)
        require(i == 24)
        energy.reconcile(total, parts.values())
        for name, part in parts.items():
            groups[name].update(part)
    keys = (*METRICS, "alignment_w", "joules", "full_activity")
    return dict(
        groups={
            k: {key: val for key, val in energy.report(c).items() if key in keys}
            for k, c in groups.items()
        },
        steps=steps,
    )


def emit(job):
    require(type(job) is int and job in SOURCES)
    return instrument(SOURCES[job][0].emit(), job)


def instrument(code, job):
    require(type(job) is int and job > 0)
    anchor = "        sensitivity=result,"
    require(
        code.count(anchor) == 1
        and code.count("def extract(") == 1
        and code.count("require(len(sys.argv) == 2)") == 1
    )
    extra = (
        f"GROUPS={GROUPS!r}\n"
        + inspect.getsource(split_sync)
        + inspect.getsource(partition)
    )
    code = code.replace("def extract(", extra + "\ndef extract(").replace(
        anchor, anchor + "\n        partition=partition(folder, records, result),"
    )
    code = code.replace(
        "require(len(sys.argv) == 2)", f"require(sys.argv[1:] == ['{job}'])"
    )
    compile(code, "sync_budget", "exec")
    return code


def reference(job):
    reader, name = SOURCES[job]
    return reader.validate(card.read(card.ROOT / name), job)


def breakdown(row, previous):
    require(
        row.keys() == {"step", "sync_ns", "backward_ns"}
        and type(row["step"]) is int
        and row["step"] == previous["step"]
        and type(row["sync_ns"]) is list
        and len(row["sync_ns"]) == 8
        and all(type(x) is int and x > 0 for x in row["sync_ns"])
    )
    offsets = previous["stream"]["offset_ns"]
    bw = row["backward_ns"]
    saving = [advance(offsets, bw, p) for p in (0.01, 0.02, 0.05)]
    exits = [x + y for x, y in zip(offsets, row["sync_ns"], strict=True)]
    return dict(
        backward=fmean(bw) / 1e6,
        early=fmean(min(-o, d) for o, d in zip(offsets, row["sync_ns"], strict=True))
        / 1e6,
        late=fmean(max(0, x) for x in exits) / 1e6,
        tail=max(exits) / 1e6,
        common=max(0, min(exits)) / 1e6,
        one=saving[0],
        two=saving[1],
        five=saving[2],
    )


def check(data, job, candidate=False):
    ref = reference(job)
    rows = reconcile(data, job, ref)
    require(digest(data) == PINS[job] or (candidate and not PINS[job]))
    return rows


def reconcile(data, job, ref):
    require(
        data.keys() == {"groups", "steps", "source", "job"}
        and type(data["job"]) is int
        and data["job"] == job
        and data["source"] == digest(ref)
    )
    rows = [
        breakdown(s, p)
        for s, p in zip(data["steps"], ref["sensitivity"]["steps"], strict=True)
    ]
    groups = data["groups"]
    require(groups.keys() == set(GROUPS) and len(rows) == 24)
    for name, g in groups.items():
        require(
            g.keys() == {*original.METRICS, "alignment_w", "joules", "full_activity"}
            and all(
                type(g[k]) is int
                for k in ("samples", "full_activity", "full_and_90pct")
            )
            and 0 <= g["full_and_90pct"] <= g["full_activity"] <= g["samples"]
            and finite(g["activity_pct"])
            and 0 <= g["activity_pct"] <= 100
            and type(g["alignment_w"]) is list
            and len(g["alignment_w"]) == 3
            and all(
                finite(v) and v > 0
                for v in (
                    g["seconds"],
                    g["joules"],
                    g["watts"],
                    g["direct_w"],
                    *g["alignment_w"],
                )
            )
        )
        card.close(g["joules"] / g["seconds"], g["watts"])
        if name != "other":
            card.close(fmean(r[name] for r in rows), g["seconds"] * 1000 / 192)
    total = ref["total"]
    for k in ("samples", "full_and_90pct", "seconds"):
        card.close(sum(g[k] for g in groups.values()), total[k])
    for k in ("activity_pct", "direct_w", "watts"):
        card.close(
            sum(g[k] * g["seconds"] for g in groups.values()) / total["seconds"],
            total[k],
        )
    return rows


def report():
    rows, sensors = {}, {}
    for job in SOURCES:
        data = card.read(card.ROOT / f"{STEM}-{job}.json")
        rows[job] = check(data, job)
        sensors[job] = data["groups"]

    def mean(job, key):
        return fmean(r[key] for r in rows[job])

    job = 9723
    tail = mean(job, "tail")
    out = [
        "# Where does the gradient synchronization interval go?",
        "",
        "With batched indexing, the average GPU spent "
        f"**{mean(job, 'early') + mean(job, 'late'):.0f} ms** "
        f"in the sync wrapper. **{mean(job, 'early'):.0f} ms** of that preceded the "
        f"latest rank’s entry. Across all eight GPUs, **{tail:.0f} ms** elapsed "
        "between the latest entry and the last exit. Early entrants can do useful "
        "work or wait. Event timing alone cannot distinguish the two.",
        "",
        "## Measured stream time in ms per update",
        "",
        "| Job | Backward | Sync before last entry | Sync after last entry "
        "| All ranks in sync | Last entry to last exit |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for j in SOURCES:
        keys = ("backward", "early", "late", "common", "tail")
        out.append(
            f"| [{j}]({STEM}-{j}.json) | "
            + " | ".join(f"{mean(j, k):.2f}" for k in keys)
            + " |"
        )
    out.extend(
        [
            "",
            "The first three durations average ranks. The last two use a single "
            "wall interval per update. All ranks in sync measures the intersection of "
            "all wrappers. It is part of the last column. Both include local work "
            "and can include waiting on other streams.",
            "",
            "## Power during these intervals",
            "",
            "| Job | Interval | Active | Counter W | Gauge W | Shifted counter W "
            "| Full and ≥630 W |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for j, groups in sensors.items():
        for key, label in zip(
            GROUPS, ("Backward", "Sync before", "Sync after", "Other"), strict=True
        ):
            g = groups[key]
            lo, hi = min(g["alignment_w"]), max(g["alignment_w"])
            out.append(
                f"| {j} | {label} | {g['activity_pct']:.2f}% | {g['watts']:.1f} "
                f"| {g['direct_w']:.1f} | {lo:.1f}–{hi:.1f} | "
                f"{g['full_and_90pct']:,}/{g['samples']:,} |"
            )
    out.extend(
        [
            "",
            "The four intervals partition the calibrated current stream. Totals match "
            "the [original clock](stack-compile-768-index-clock.json) and "
            "[batched clock](group-index-batch-768-clock.json). Each covers updates "
            "221–244 on eight GPUs with instrumentation. Other includes gaps. "
            "Activity can include collective waits. Joint counts use the power gauge. "
            "The direct gauge and energy counter disagree most during short intervals. "
            "The shifted range moves energy boundaries by one sample in either "
            "direction and includes the centered estimate on the same interior window. "
            "It cannot correct sensor lag.",
            "",
            "## Projected savings in ms per update",
            "",
            "| Job | Backward −1% | −2% | −5% | Sync tail −25% | −50% |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for j in SOURCES:
        out.append(
            f"| {j} | {mean(j, 'one'):.1f} | {mean(j, 'two'):.1f} | "
            f"{mean(j, 'five'):.1f} | {mean(j, 'tail') / 4:.1f} | "
            f"{mean(j, 'tail') / 2:.1f} |"
        )
    out.extend(
        [
            "",
            "The backward model shortens each measured backward interval by the "
            "given fraction and reselects the latest arrival on each update. The sync "
            "model shortens the last entry to last exit interval directly. Both assume "
            "full exposure and unchanged work elsewhere. Evaluate them separately.",
            "",
            f"Saving 100 ms after batching would require cutting {10000 / tail:.1f}% "
            "of the sync tail or about 2% of backward. A backward change must also "
            "cover any new overhead. Confirm the ranking after fusion and check speed "
            "on a clean pair before attributing a gain.",
        ]
    )
    return "\n".join(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for arg in ("emit", "candidate-digest", "check"):
        mode.add_argument("--" + arg, type=int, choices=SOURCES)
    args = cli.parse_args()
    if args.emit:
        print(emit(args.emit))
    elif args.check or args.candidate_digest:
        job = args.check or args.candidate_digest
        data = json.load(sys.stdin, object_pairs_hook=unique)
        if "partition" in data:
            out = data.pop("partition")
            data = dict(job=job, source=digest(data), **out)
        check(data, job, bool(args.candidate_digest))
        print(
            digest(data)
            if args.candidate_digest
            else json.dumps(data, indent=2, allow_nan=False)
        )
    else:
        print(report())


if __name__ == "__main__":
    main()
