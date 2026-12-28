"""Separate width-16 and width-32 attention kernels in complete EMA windows.

Read with --extract DIRECTORY [--shaped] on the staged job. Aggregate
locally with --report PRIVATE_DIRECTORY after validating the training runs.
The device sums exclude inter-kernel gaps, caller work and non-TPF kernels.
"""

import argparse
import bisect
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median

STAGES = {
    "pack_qkv_kernel": "pack",
    "triangle_forward_tma_kernel": "forward",
    "triangle_delta_shadow_kernel": "delta",
    "sr_leaf_kernel": "leaf",
    "sr_leaf_kernel_stats": "leaf",
    "dq_dbias_finalize_kernel": "bias",
    "sr_dq_reduce_kernel": "dq",
}
WIDTH = re.compile(r"(?:forward_tma_kernel|sr_leaf_kernel(?:_stats)?)<\(int\)(16|32),")
FWD = ["pack", "forward"]
BWD = ["delta", *(["leaf", "bias"] * 4), "dq"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def calls(launches):
    """Assign non-templated stages only within a checked stream-local call."""
    pending = []
    prior = 0
    for a, b, name, full, x, z in launches:
        require(prior <= a < b and name in STAGES, "Unexpected stream or kernel")
        prior = b
        phase = STAGES[name]
        if not pending:
            expected = FWD if phase == "pack" else BWD
        require(phase == expected[len(pending)], "Missing or reordered stage")
        pending.append((phase, full, x, z, b - a))
        if len(pending) < len(expected):
            continue
        dims = []
        for stage, symbol, *_ in pending:
            if stage in ("forward", "leaf"):
                match = WIDTH.search(symbol)
                require(match, "Missing template width")
                dims.append(int(match[1]))
        require(len(set(dims)) == 1, "Mixed widths")
        width = dims[0]
        if expected == FWD:
            require(pending[0][2] == 2304 * width and (x, z) == (12, 768), "Wrong pack")
        else:
            require(
                pending[0][2] == 294912
                and x == 1152 * width
                and [(tx, tz) for p, _, tx, tz, _ in pending if p == "leaf"]
                == [(12, 56)] * 3 + [(12, 24)]
                and all(tx == 1152 for p, _, tx, _, _ in pending if p == "bias"),
                "Wrong backward grid",
            )
        cost = Counter()
        for p, _, _, _, ns in pending:
            cost[p] += ns
        yield width, cost
        pending = []
    require(not pending, "Truncated call")


def interval(db, rank, first, last):
    anchors = {}
    owners = set()
    for t, tid, text in db.execute("""
        SELECT e.start,e.globalTid,COALESCE(NULLIF(e.text,''),s.value)
        FROM NVTX_EVENTS e LEFT JOIN StringIds s ON s.id=e.textId
        WHERE e.end>e.start AND COALESCE(NULLIF(e.text,''),s.value) LIKE '%/ema'
    """):
        m = re.fullmatch(rf"u(\d+)/r{rank}/ema", text)
        if m:
            i = int(m[1])
            require(i not in anchors, "Duplicate EMA")
            owners.add(tid & ~((1 << 24) - 1))
            anchors[i] = t
    (owner,) = owners
    times = [anchors[i] for i in range(first, last + 2)]
    require(times == sorted(set(times)), "Out-of-order anchors")
    ids = dict(
        db.execute(
            "SELECT id,value FROM StringIds WHERE instr(value,'turbopairformer_')>0"
        )
    )
    seqs = defaultdict(list)
    for a, b, stream, short, full, x, z in db.execute(
        """
        SELECT start,end,streamId,shortName,demangledName,gridX,gridZ
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE globalPid=? AND end>? AND start<? ORDER BY start
    """,
        (owner, times[0], times[-1]),
    ):
        if short not in ids:
            continue
        name = ids[short].removeprefix("turbopairformer_")
        i = bisect.bisect_right(times, a) - 1
        require(i >= 0 and b <= times[i + 1], "Censored kernel")
        seqs[first + i, stream].append((a, b, name, ids[full], x, z))
    result = []
    for step in range(first, last + 1):
        rows = {width: Counter() for width in (16, 32)}
        for (i, _), seq in seqs.items():
            if i != step:
                continue
            for width, costs in calls(seq):
                rows[width].update(costs)
                rows[width]["forwards" if "pack" in costs else "backwards"] += 1
        result.append(dict(step=step, rank=rank, widths=rows))
    return result


def read(folder, shaped):
    rows = []
    for rank in range(8):
        path = folder.absolute() / f"timeline-{rank}.sqlite"
        require(path.resolve(strict=True) == path, "Linked timeline")
        first, last = (304, 307) if shaped else (232, {0: 237, 3: 244}.get(rank, 233))
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            rows.extend(interval(db, rank, first, last))
    return rows


def summarize(rows, arm, windows):
    """Match the independently read device sums and the training call counts."""
    by_step = {(x["rank"], x["step"]): x["widths"] for x in rows}
    expected = {
        (w["rank"], i) for w in windows for i in range(w["first"], w["last"] + 1)
    }
    require(
        len(rows) == len(by_step) == len(expected) and set(by_step) == expected,
        "Missing or duplicate step",
    )
    require(
        arm["job"] in (10324, 10325, 10412, 10716)
        and {r for r, _ in by_step} == set(range(8)),
        "Wrong training run",
    )
    for w in windows:
        folded = Counter()
        for step in range(w["first"], w["last"] + 1):
            rank = w["rank"]
            draw = arm["ranks"][rank][step - 201]
            widths = by_step[rank, step]
            require(set(widths) == {"16", "32"} and draw["step"] == step, "Wrong draw")
            for width, n in (("16", 16), ("32", 104)):
                stats = widths[width]
                require(
                    stats["backwards"] == n
                    and stats["forwards"] == n * (2 + draw["recycles"])
                    and set(stats) == set(FWD + BWD) | {"backwards", "forwards"}
                    and all(type(v) is int and v > 0 for v in stats.values()),
                    "Schedule or kernel mismatch",
                )
                folded.update(stats)
        trace = Counter()
        for name, ns in w["top_kernel_ns"].items():
            if name.startswith("turbopairformer_"):
                trace[STAGES[name.removeprefix("turbopairformer_")]] += ns
        require(
            trace == Counter({k: folded[k] for k in set(FWD + BWD)}),
            "Stage timings disagree with the CUPTI total",
        )
    scales = Counter()
    for draws in arm["ranks"]:
        require(len(draws) == 200, "Incomplete rank")
        scales.update(row["recycles"] for row in draws[20:])
    require(set(scales) == {0, 1, 2, 3} and scales.total() == 1440, "Invalid schedule")
    result = {}
    for width, n in (("16", 16), ("32", 104)):
        stages = {}
        for phase in sorted(set(FWD + BWD)):
            denominator = "forwards" if phase in FWD else "backwards"
            rates = [
                t[width][phase] / t[width][denominator] / 1e3 for t in by_step.values()
            ]
            duration = sum(t[width][phase] for t in by_step.values())
            count = sum(t[width][denominator] for t in by_step.values())
            per_call = duration / count / 1e3
            projected_calls = (
                n * (2 + sum(k * v for k, v in scales.items()) / scales.total())
                if phase in FWD
                else n
            )
            stages[phase] = dict(
                observed_ms=duration / 1e6,
                calls=count,
                us_per_call=per_call,
                median_rank_update_us=median(rates),
                min_rank_update_us=min(rates),
                max_rank_update_us=max(rates),
                modeled_ms_per_update=per_call * projected_calls / 1e3,
            )
        result[width] = dict(
            stages=stages,
            forward_ms=sum(stages[k]["modeled_ms_per_update"] for k in FWD),
            backward_ms=sum(
                stages[k]["modeled_ms_per_update"] for k in sorted(set(BWD))
            ),
        )
    return dict(
        job=arm["job"], rank_updates=len(rows), steady_recycles=scales, widths=result
    )


def report(root, shaped, integrated=False):
    from scripts.openbind.profiling.campaign_summary import read as load
    from scripts.openbind.profiling.hopper_checks import unique

    arms = load(root / "pairClock.json")["arms"]
    roles = dict(zip(("original", "tiles"), arms, strict=True))
    if shaped:
        roles["shaped"] = load(root / "allarm.json")["arm"]
    if integrated:
        roles["integrated"] = load(root / "profilearm.json")["arm"]
    results = {}
    for role, arm in roles.items():
        require(
            arm["job"]
            == {
                "original": 10325,
                "tiles": 10324,
                "shaped": 10412,
                "integrated": 10716,
            }[role],
            "Wrong role",
        )
        windows = root / ("shapes.jsonl" if role == "shaped" else f"all-{role}.jsonl")
        results[role] = summarize(
            load(root / f"census-{role}.json"),
            arm,
            [
                json.loads(line, object_pairs_hook=unique)
                for line in windows.read_bytes().splitlines()
            ],
        )
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--extract", type=Path)
    group.add_argument("--report", type=Path)
    cli.add_argument("--shaped", action="store_true")
    cli.add_argument("--integrated", action="store_true")
    args = cli.parse_args()
    if args.integrated and not (args.report and args.shaped):
        cli.error("--integrated requires --report and --shaped")
    data = (
        read(args.extract, args.shaped)
        if args.extract
        else report(args.report, args.shaped, args.integrated)
    )
    print(json.dumps(data, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
