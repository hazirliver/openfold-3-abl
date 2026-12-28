"""Audit the December Hopper archive offline. Run from the repository root.

python3 -BS -m scripts.openbind.profiling.hopper_headroom [--raw]

--raw adds launch attribution from all six private 384-token SQLite exports.
Only aggregate counts and timings are printed. No CUDA or cluster access.
"""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from statistics import fmean, median

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_backward_size as sizes
from scripts.openbind.profiling import index_phase_report as phases
from scripts.openbind.profiling import nsys_extract as ns
from scripts.openbind.profiling import zip_phase_size as short
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.hopper_flops import SCHEDULES

ROOT = card.ROOT
OBS = ROOT.parent / "observability-20261225"


def comparisons():
    """Only the published matched subset. Ignore unpaired or pending jobs."""
    require(card.report().strip() == (ROOT / "scorecard.html").read_text().strip())
    rows = []
    for crop, specs in card.groups(ROOT).items():
        for spec in specs:
            path = ROOT / (spec.timing + ".json")
            if spec.optional and not path.exists():
                continue
            data = card.read(path)
            a, b = card.timing(spec, crop, data)
            arms = []
            for role, arm in zip(spec.roles, (a, b), strict=True):
                entry = data[role]
                power = entry.get("hardware", entry.get("power"))
                arms.append(
                    dict(
                        job=entry["job"],
                        seconds=arm.seconds,
                        tokens_s=arm.rate,
                        active_pct=arm.gpu,
                        gauge_w=arm.watts,
                        samples=arm.samples,
                        full=power["full_activity" if crop == 384 else "full_gpu"],
                        full_ge630=arm.hits,
                        max_rank_update_w=power[
                            "max_rank_update_w" if crop == 384 else "max_update_w"
                        ],
                        counter_w=power.get("mean_counter_w"),
                    )
                )
            rows.append(
                dict(
                    crop=crop,
                    ranks=spec.ranks,
                    name=spec.name,
                    receipt=path.name,
                    gain_pct=100 * (a.seconds / b.seconds - 1),
                    control=arms[0],
                    trial=arms[1],
                )
            )
    require(len(rows) == 43)
    return rows


def summarize(rows):
    arms = [r[k] for r in rows for k in ("control", "trial")]
    require(len(arms) == len({a["job"] for a in arms}))
    faster = [r for r in rows if r["gain_pct"] > 0]
    return dict(
        pairs=len(rows),
        rank_updates=sum(2 * 180 * r["ranks"] for r in rows),
        faster=len(faster),
        faster_lower_active=sum(
            r["trial"]["active_pct"] < r["control"]["active_pct"] for r in faster
        ),
        faster_lower_gauge=sum(
            r["trial"]["gauge_w"] < r["control"]["gauge_w"] for r in faster
        ),
        faster_lower_both=sum(
            all(r["trial"][k] < r["control"][k] for k in ("active_pct", "gauge_w"))
            for r in faster
        ),
        faster_lower_joint_rate=sum(
            r["trial"]["full_ge630"] * r["control"]["samples"]
            < r["control"]["full_ge630"] * r["trial"]["samples"]
            for r in faster
        ),
        samples=sum(a["samples"] for a in arms),
        full=sum(a["full"] for a in arms),
        full_ge630=sum(a["full_ge630"] for a in arms),
        max_rank_update_w=max(a["max_rank_update_w"] for a in arms),
    )


def barrier(lengths, arrivals_ns, crop):
    """Advance only ranks shorter than the crop. Hold all other entries fixed."""
    require(len(lengths) == len(arrivals_ns) == 8 and max(lengths) == crop)
    require(all(0 < n <= crop for n in lengths))
    fixed = max(t for n, t in zip(lengths, arrivals_ns, strict=True) if n == crop)
    gap = max(arrivals_ns) - fixed

    # Best-case fixed reduction for a subset. No change to prior sync or later work.
    def advance(full):
        return (
            max(arrivals_ns)
            - max(
                t - (100_000_000 if (n == crop) == full else 0)
                for n, t in zip(lengths, arrivals_ns, strict=True)
            )
        ) / 1e6

    return dict(
        valid=lengths,
        offsets_ms=[(t - max(arrivals_ns)) / 1e6 for t in arrivals_ns],
        full_length_last=gap == 0,
        partial_only_ceiling_ms=gap / 1e6,
        partial_100_ms=advance(False),
        full_100_ms=advance(True),
        last_minus_mean_ms=(max(arrivals_ns) - fmean(arrivals_ns)) / 1e6,
    )


def windows():
    """Match 384 by token count, 768 by atom count. Neither is an identity proof."""
    profiles = {}
    raw = card.read(ROOT / "zip-wide-12-suffix-phase-size.json")
    short.validate(raw, *short.inputs(ROOT.parent))
    for side in short.SIDES:
        arm = raw[side]
        profiles[arm["job"]] = (
            384,
            [
                barrier([r[0] for r in step], [r[1] for r in step], 384)
                for step in arm["matrix"]
            ],
        )
    dims = short.load(ROOT.parent / "h100-20261223/exports/dims.json", short.DIMS)[
        "S05"
    ]
    height = card.read(ROOT / sizes.height.FILE)
    require(sizes.height.digest(height) == sizes.height.PIN)
    batches = []
    for s in range(221, 245):
        batch = [d[str(s)]["counts"] for d in dims]
        require(
            [d["atom_mask"] for d in batch] == [r[s - 201] for r in height["heights"]]
        )
        batches.append([d["token_mask"] for d in batch])
    for job in phases.audit.JOBS:
        _, offsets = phases.read(job)
        profiles[job] = (
            768,
            [
                barrier(lens, times, 768)
                for lens, times in zip(batches, offsets, strict=True)
            ],
        )
    for job, (crop, steps) in profiles.items():
        lengths = [n for s in steps for n in s["valid"]]
        gaps = [s["partial_only_ceiling_ms"] for s in steps]
        yield dict(
            job=job,
            crop=crop,
            first=221,
            last=220 + len(steps),
            full_draws=lengths.count(crop),
            draws=len(lengths),
            full_length_last=sum(s["full_length_last"] for s in steps),
            partial_100_ms=fmean(s["partial_100_ms"] for s in steps),
            full_100_ms=fmean(s["full_100_ms"] for s in steps),
            quadratic_slack_pct=100 * (1 - fmean((n / crop) ** 2 for n in lengths)),
            cubic_slack_pct=100 * (1 - fmean((n / crop) ** 3 for n in lengths)),
            last_minus_mean_ms=fmean(s["last_minus_mean_ms"] for s in steps),
            partial_only_ceiling_ms=fmean(gaps),
            median_ceiling_ms=median(gaps),
            omit_largest_ceiling_ms=(sum(gaps) - max(gaps)) / (len(gaps) - 1),
            steps=steps,
        )


def regroup_costs(heights, cycles, width, cost):
    """Rearrange only the height-dependent cost within rank and recycle class.

    This changes optimizer batches. It is a scheduling sensitivity, never a
    matched-run speed estimate. Column order within each group is arbitrary.
    """
    require(width > 0 and all(len(row) == len(cycles) for row in heights))
    groups = defaultdict(list)
    for i, n in enumerate(cycles):
        groups[i // width, n].append(i)
    maxima = []
    for indices in groups.values():
        aligned = [sorted(row[i] for i in indices) for row in heights]
        maxima.extend(cost(max(column)) for column in zip(*aligned, strict=True))
    return fmean(maxima)


def scheduling():
    q, slopes = sizes.calibrate(*sizes.inputs())
    linear = sum(slopes.values())
    heights = card.read(ROOT / sizes.height.FILE)["heights"]
    require(sizes.height.digest(heights) == sizes.HEIGHTS)
    cycles = SCHEDULES[42][20:]
    require(len(cycles) == 180)

    def cost(n):
        h = n / 1000
        return h * linear + h * h * q

    return dict(
        linear=linear,
        quadratic=q,
        mean_max_size_component_ms={
            width: regroup_costs([r[20:] for r in heights], cycles, width, cost)
            for width in (1, 8, 16, 32, 64, 180)
        },
    )


def trace(path, db, rank, ref):
    """Classify by API thread. Keep process-wide backward overlap separate."""
    strings = dict(db.execute("SELECT id,value FROM StringIds"))
    ranges = defaultdict(list)
    ema = {}
    backward = []
    for a, b, tid, txt, idx in db.execute(
        "SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS"
    ):
        m = ns.TAG.fullmatch(txt or strings.get(idx) or "")
        if not m or int(m[2]) != rank:
            continue
        require(a < b)
        step, direction, label = int(m[1]), m[4], m[5]
        ranges[tid].append((a, b, direction))
        if label == "ema":
            require(step not in ema)
            ema[step] = a
        if label == "backward" and 233 <= step <= 237:
            backward.append((a, b, tid))
    require(len(backward) == 5 and all(ema[s] < ema[s + 1] for s in range(233, 238)))
    start, stop = ema[233], ema[238]
    (pid,) = {t & ns.MASK for t in ranges}
    scopes = {t: ns.Ranges(rows) for t, rows in ranges.items()}
    span = ns.Ranges(backward)
    launches = {}
    api = """SELECT start, globalTid, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME
             WHERE start>=? AND start<?"""
    for a, tid, cid in db.execute(api, (start, stop)):
        if tid & ns.MASK != pid:
            continue
        tag = scopes[tid].at(a) if tid in scopes else None
        if not tag:
            owner = span.at(a)
            tag = (
                "untagged_other_thread_in_backward"
                if owner is not None and owner != tid
                else "untagged_other"
            )
        require(cid not in launches)
        launches[cid] = tag
    counts, work = Counter(), Counter()
    kernels = """SELECT start,end,correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL
                 WHERE start<? AND end>? AND globalPid=?"""
    for a, b, cid in db.execute(kernels, (stop, start, pid)):
        tag = launches[cid]
        counts[tag] += 1
        work[tag] += min(b, stop) - max(a, start)
    all_kernels = ref["all_kernels"].values()
    require(counts.total() == sum(v["calls"] for v in all_kernels))
    require(work.total() == round(sum(v["ms"] for v in all_kernels) * 1e6))
    require(
        sum(n for tag, n in counts.items() if not tag.startswith("untagged"))
        == sum(v["calls"] for v in ref["kernels"].values())
    )
    return dict(
        trace=path.stem,
        layout=path.parents[1].name,
        kernels=counts.total(),
        kernel_ms=work.total() / 1e6,
        counts=counts,
        by_tag_ms={k: v / 1e6 for k, v in work.items()},
    )


def traces():
    for layout, ranks in (("1x8", [0]), ("2x8", [0, 8])):
        for arm in ("native", "candidate"):
            source = card.read(OBS / layout / "observations" / f"{arm}-profile.json")
            for rank in ranks:
                path = OBS / layout / "raw" / f"{arm}-rank-{rank}.sqlite"
                with path.open("rb") as f:
                    require(
                        hashlib.file_digest(f, "sha256").hexdigest()
                        == path.with_suffix(".sqlite.sha256").read_text().split()[0]
                    )
                (ref,) = [r for r in source["traces"] if r["rank"] == rank]
                require(ref["requested_steps"] == [233, 237] and not ref["warnings"])
                with closing(
                    sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
                ) as db:
                    yield trace(path, db, rank, ref)


def coverage(rows):
    result = {}
    for key in ("counts", "by_tag_ms"):
        untagged = sum(
            v for r in rows for k, v in r[key].items() if k.startswith("untagged")
        )
        total = sum(sum(r[key].values()) for r in rows)
        other_thread = sum(r[key]["untagged_other_thread_in_backward"] for r in rows)
        result[key] = dict(
            total=total,
            untagged=untagged,
            untagged_pct=100 * untagged / total,
            other_thread_in_backward=other_thread,
            pct_of_untagged=100 * other_thread / untagged,
        )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", action="store_true")
    args = cli.parse_args()
    pairs = comparisons()
    audit = dict(
        summary={
            crop: summarize([p for p in pairs if p["crop"] == crop])
            for crop in (384, 768)
        },
        pairs=pairs,
        profiles=list(windows()),
        scheduling=scheduling(),
    )
    if args.raw:
        audit["traces"] = list(traces())
        audit["coverage"] = coverage(audit["traces"])
    print(json.dumps(audit, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
