"""Join trainer collections with gradient arrivals on the 768-token prefix.

Stream --emit to PYTHONPATH=candidate/src python3 -BS - JOB in the private
campaign. Use --validate JOB or --report JOB locally on its JSON output.
No new device synchronization is needed to collect this evidence.
"""

import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

from scripts.openbind.profiling import phase_clock as clock
from scripts.openbind.profiling import phase_energy as energy
from scripts.openbind.profiling import trainer_gc

STEPS = range(221, 245)
SYNC = "_sync_and_average_grads"
MS = 10**6
FIXED = dict(
    reference_job=9310,
    verified_draws=352,
    compiled_calls=11264,
    rank_updates=192,
    nodes=1,
    per_node=8,
)
COLUMNS = (
    "host_lag_ns",
    "stream_lag_ns",
    "pre_ns",
    "uncovered_ns",
    "idle_ns",
    "early_ns",
    "late_ns",
    "inside_sync_ns",
)


def require(ok):
    if not ok:
        raise ValueError("Inconsistent trainer collection evidence")


def unique(items):
    data = dict(items)
    require(len(data) == len(items))
    return data


def _measure(board, start, end, shifts=False):
    """Intersect a host interval with the calibrated, sampled device window."""
    lo, hi = max(0, start - board.start), min(board.end, end - board.start)
    if lo >= hi:
        return (0, 0, 0, 0, 0.0)
    totals = Counter()
    board.integrate(totals, lo, hi)
    idle = round(hi - lo - totals["gpu"] / 100)
    shifted = []
    if shifts:
        for delta in (-board.period, board.period):
            a = min(max(lo + delta, board.times[0]), board.times[-1])
            b = min(max(hi + delta, board.times[0]), board.times[-1])
            series = Counter()
            if b > a:
                board.integrate(series, a, b)
            shifted.append(round(b - a - series["gpu"] / 100))
    else:
        shifted = [0, 0]
    return hi - lo, idle, *shifted, float(totals["mj"])


def _rank(record, gpu, payload, rank):
    events = trainer_gc.validate(payload, rank, first=201, last=244)
    board = energy.Telemetry(gpu, record)
    ticks = [energy.timestamp(t) for _, t in gpu["bounds"]]
    # The GC boundary is taken after the trainer callback. It follows the
    # corresponding GPU observation tick, including final clock calibration.
    require(
        gpu["rank"] == rank
        and board.limit == 700
        and payload["start"] < ticks[1]
        and all(
            tick - 2000 <= value < end
            for tick, value, end in zip(
                ticks[1:],
                payload["boundaries"],
                ticks[2:] + [ticks[-1] + 10**10],
                strict=True,
            )
        )
        and payload["end"] >= record["end_ns"][0]
    )
    start, end = board.start, board.start + board.end
    full = [
        e
        for e in events
        if e["generation"] == 2 and e["end"] > start and e["start"] < end
    ]
    syncs = [s for s in record["spans"] if s["label"] == SYNC]
    require([s["step"] for s in syncs] == list(STEPS))
    prior_host = prior_stream = start
    rows = []
    for sync in syncs:
        host, host_out = sync["host_ns"]
        stream, stream_out = (clock.host_ns(record, t) for t in sync["cuda_ms"])
        require(prior_host <= host <= host_out and prior_stream <= stream <= stream_out)
        pre = inside = uncov = idle = early = late = 0
        for event in full:
            a, b = event["start"], event["end"]
            pre += max(0, min(b, host) - max(a, prior_host))
            inside += max(0, min(b, host_out) - max(a, host))
            # Exclude any overlap with the preceding sync on either timeline.
            # This can still contain queued GPU work unrelated to that sync.
            duration, gap, left, right, _ = _measure(
                board, max(a, prior_host, prior_stream), min(b, host, stream), True
            )
            uncov += duration
            idle += gap
            early += left
            late += right
        rows.append((host, stream, pre, uncov, idle, early, late, inside))
        prior_host, prior_stream = host_out, stream_out

    labels = Counter()
    totals = Counter()
    for e in full:
        a, b = max(start, e["start"]), min(end, e["end"])
        label = "unassigned"
        for span in record["spans"]:
            if span["host_ns"][0] <= a < span["host_ns"][1]:
                label = span["label"]
        labels[label] += 1
        length, idle, _, _, mj = _measure(board, a, b)
        totals.update(ns=length, idle_ns=idle, mj=mj)
    tails = sum(max(0, min(end, e["end"]) - max(prior_host, e["start"])) for e in full)
    return rows, dict(
        timed_counts=[
            sum(
                e["generation"] == i and e["end"] > start and e["start"] < end
                for e in events
            )
            for i in range(3)
        ],
        origins=dict(sorted(labels.items())),
        ns=totals["ns"],
        idle_ns=totals["idle_ns"],
        mj=float(totals["mj"]),
        tail_ns=tails,
        cadence_ns=board.period,
        clock_bound_ns=2 * record["uncertainty_ns"] + abs(record["drift_ns"]),
    )


def collect(records, boards, payloads):
    require(len(records) == len(boards) == len(payloads) == 8)
    ranks, counts = zip(
        *(
            _rank(*group, i)
            for i, group in enumerate(zip(records, boards, payloads, strict=True))
        ),
        strict=True,
    )
    steps = []
    for step, group in zip(STEPS, zip(*ranks, strict=True), strict=True):
        latest_host = max(row[0] for row in group)
        latest_stream = max(row[1] for row in group)
        cells = [[latest_host - a, latest_stream - b, *rest] for a, b, *rest in group]
        steps.append(dict(step=step, ranks=cells))
    return dict(columns=list(COLUMNS), steps=steps, ranks=list(counts))


def extract(root, job, helpers, launcher):
    from scripts.openbind.profiling import aux_queue_clock, graph_depth, rerun

    def read(path):
        require(path == path.resolve(strict=True))
        return json.loads(path.read_bytes(), object_pairs_hook=unique)

    root = Path(root).resolve()
    plan = read(root / "plan.json")
    tools = root / "candidate/src/scripts/openbind/profiling"
    require(
        plan["manifests"]["candidate/helpers"]
        == plan["manifests"]["baseline/helpers"]
        == helpers
        and plan["launcher_sha256"] == launcher
        and rerun.sha(tools / "trainer_gc.py") == rerun.TRAINER_GC_SHA256
        and plan["aux_queue_sha256"] == rerun.sha(tools / "aux_queue_clock.py")
        and all(
            Path(m.__file__).resolve().parent == tools
            for m in (aux_queue_clock, graph_depth, rerun, energy, clock, trainer_gc)
        )
    )
    proof = energy.extract(root, job)
    require("receiver" in proof and proof["limit_w"] == 700)
    folder = root / "observations/candidate-phases"
    records = [read(folder / f"phase-{r:05d}.json") for r in range(8)]
    boards = [read(folder / f"gpu-{r:05d}.json") for r in range(8)]
    aux_queue_clock.summarize(records)
    attempt = Path((root / "candidate/plan/candidate-phases").read_text().strip())
    files = [attempt / f"rank-{r}/gc.json" for r in range(8)]
    require(set(attempt.glob("rank-*/gc.json")) == set(files))
    payloads = []
    for path in files:
        require(
            path == path.resolve(strict=True)
            and path.stat().st_nlink == 1
            and path.stat().st_size < 32 * 2**20
        )
        payloads.append(read(path))
    result = collect(records, boards, payloads)
    for row, window in zip(result["steps"], proof["sync_windows"], strict=True):
        require(row["step"] == window["step"])
        for i, axis in enumerate(("host", "stream")):
            require(
                max(rank[i] for rank in row["ranks"]) / MS
                == window[axis]["arrival_spread_ms"]
            )
    return dict(job=job, **{k: proof[k] for k in FIXED}, **result)


# LOCAL
def emit():
    from textwrap import indent

    from scripts.openbind.profiling import gc768_launch as launch

    head = Path(__file__).read_text().split("\n# LOCAL\n")[0]
    script = (
        "import sys\ntry:\n"
        + indent(head, "    ")
        + f"""
    data = extract(Path.cwd(), int(sys.argv[1]), {launch.HELPERS!r}, {launch.LAUNCH!r})
    print(json.dumps(data,allow_nan=False))
except Exception as exc:
    tb = exc.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    sys.exit("GC clock failed in %s at %s" % (tb.tb_frame.f_code.co_name,tb.tb_lineno))
"""
    )
    compile(script, "gc768", "exec")
    return script


def _count(value):
    return type(value) is int and value >= 0


def validate(data, job, *, allow_dry=False):
    require(type(job) is int and (job > 9955 or (allow_dry and job == 100)))
    require(
        type(data) is dict
        and data.keys() == FIXED.keys() | {"job", "ranks", "columns", "steps"}
        and all(
            type(data[k]) is int and data[k] == v
            for k, v in dict(FIXED, job=job).items()
        )
        and data["columns"] == list(COLUMNS)
        and type(data["ranks"]) is list
        and len(data["ranks"]) == 8
        and type(data["steps"]) is list
        and len(data["steps"]) == 24
    )
    for step, row in zip(STEPS, data["steps"], strict=True):
        require(
            type(row) is dict
            and row.keys() == {"step", "ranks"}
            and type(row["step"]) is int
            and row["step"] == step
            and type(row["ranks"]) is list
            and len(row["ranks"]) == 8
        )
        for cell in row["ranks"]:
            require(
                type(cell) is list
                and len(cell) == len(COLUMNS)
                and all(_count(n) and n < 1200 * 10**9 for n in cell)
                and max(cell[4:7]) <= cell[3] <= cell[2]
            )
        for axis in (0, 1):
            require(min(c[axis] for c in row["ranks"]) == 0)
    fields = {"ns", "idle_ns", "tail_ns", "cadence_ns", "clock_bound_ns"}
    for rank, item in enumerate(data["ranks"]):
        require(
            type(item) is dict
            and item.keys() == fields | {"timed_counts", "origins", "mj"}
            and all(_count(item[k]) for k in fields)
            and item["idle_ns"] <= item["ns"]
            and 80 * MS <= item["cadence_ns"] <= 150 * MS
            and item["clock_bound_ns"] <= item["cadence_ns"]
            and type(item["mj"]) is float
            and math.isfinite(item["mj"])
            and item["mj"] >= 0
            and type(item["timed_counts"]) is list
            and len(item["timed_counts"]) == 3
            and all(_count(n) for n in item["timed_counts"])
            and sum(item["timed_counts"]) <= 65536
            and type(item["origins"]) is dict
            and item["origins"].keys()
            <= clock.LABELS | clock.AUX_LABELS | {"unassigned"}
            and all(_count(v) and v > 0 for v in item["origins"].values())
            and sum(item["origins"].values()) == item["timed_counts"][2]
            and (item["timed_counts"][2] > 0 or item["ns"] == item["mj"] == 0)
        )
        cells = [row["ranks"][rank] for row in data["steps"]]
        require(sum(c[2] + c[7] for c in cells) + item["tail_ns"] == item["ns"])
    return data


def savings(cells, axis, measure, fraction=1.0):
    """Move each arrival earlier, then take the latest across the eight ranks."""
    return min(c[axis] + fraction * c[measure] for c in cells) / MS


def report(data, *, allow_dry=False):
    validate(data, data["job"], allow_dry=allow_dry)
    ranks = data["ranks"]
    rows = [r["ranks"] for r in data["steps"]]
    total = sum(r["ns"] for r in ranks)
    grouped = [sum(n) for n in zip(*(r["timed_counts"] for r in ranks), strict=True)]
    labels = sum((Counter(r["origins"]) for r in ranks), Counter())
    pre, sync = [sum(c[k] for row in rows for c in row) for k in (2, 7)]
    tail = total - pre - sync
    lines = [
        "# Trainer collections and the last GPU to reach gradient synchronization",
        "",
        f"Job {data['job']}, one host with eight H100s, 768 tokens and depth-eight "
        "background delivery. Verified all 352 prefix draws and 11,264 compiled "
        "calls against 9310. Timed steps 221–244 only. No forced collection.",
        "",
        f"Across the eight ranks the observer counted {grouped[0]:,}, {grouped[1]:,} "
        f"and **{grouped[2]}** collections in generations 0, 1 and 2 respectively. "
        f"Generation 2 occupied **{total / 1e9:.3f} rank-seconds**. "
        f"Of these, {pre / 1e9:.3f} fell before synchronization, {sync / 1e9:.3f} "
        f"inside it and {tail / 1e9:.3f} after the last one.",
    ]
    if total:
        idle = sum(r["idle_ns"] for r in ranks)
        watts = math.fsum(r["mj"] for r in ranks) * MS / total
        lines += [
            "",
            f"The mean observed overlap per full collection was "
            f"{total / MS / grouped[2]:.1f} ms, clipped at the window edges. "
            f"During those intervals the corresponding GPUs averaged "
            f"{100 * (1 - idle / total):.1f}% activity and {watts:.0f} W "
            "on the counters. "
            "Counts by innermost host phase at collection start were "
            + ", ".join(f"`{k}` {v}" for k, v in labels.most_common())
            + ".",
        ]
    lines += [
        "",
        "## How much earlier could the last rank arrive?",
        "",
        "Each estimate subtracts a fraction of the measured interval from each "
        "rank's arrival time and reselects the latest rank. Steps with no "
        "collections count as zero. These are screening estimates over a short "
        "instrumented window. They assume all other work stays in place.",
        "",
        "| Interval removed | Arrival clock | Half removed, ms/update | "
        "All removed, ms/update | Updates gaining ≥100 ms | "
        "Omit largest, ms/update |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, axis, measure in (
        ("Pre-sync collection", 0, 2),
        ("After prior stream exit", 1, 3),
        ("Estimated idle during that overlap", 1, 4),
        ("Activity one sample earlier", 1, 5),
        ("Activity one sample later", 1, 6),
    ):
        half = fmean(savings(c, axis, measure, 0.5) for c in rows)
        saved = [savings(c, axis, measure) for c in rows]
        lines.append(
            f"| {name} | {('Host', 'Stream')[axis]} | {half:.1f} | "
            f"{fmean(saved):.1f} | {sum(t >= 100 for t in saved)}/24 | "
            f"{(math.fsum(saved) - max(saved)) / (len(saved) - 1):.1f} |"
        )
    gross = fmean(savings(c, 1, 3) for c in rows)
    idle_only = fmean(savings(c, 1, 4) for c in rows)
    lines += [
        "",
        "A pre-sync window starts at the previous host sync exit, or at the "
        "initial clock calibration on step 221. The stream estimate also excludes "
        "time before the previous calibrated stream exit. It can include queued "
        "work. Idle uses the sampled activity complement integrated over that "
        "overlap. Each shifted estimate moves the activity window by one median "
        "sampling interval on that GPU.",
        "",
        f"Median sample periods spanned {min(r['cadence_ns'] for r in ranks) / MS:.1f} "
        f"to {max(r['cadence_ns'] for r in ranks) / MS:.1f} ms. The largest absolute "
        f"clock drift plus twice the calibration uncertainty was "
        f"{max(r['clock_bound_ns'] for r in ranks) / MS:.2f} ms. Other CPU threads "
        "may trigger collections. Their overlap with inactive GPU intervals "
        "cannot establish the cause of a stall.",
        "",
        "## How much could a replacement schedule cost?",
        "",
        "The [384-token schedule](zip-gc-schedule.json) added 14 common "
        "collection points per 180 timed updates, with the same warmup and final "
        "drains in both arms. If those costs and all other effects were confined "
        "to the 14 points, break-even added wall time per point would be "
        f"**{gross * 180 / 14:.1f} ms** at the full stream estimate or "
        f"**{idle_only * 180 / 14:.1f} ms** using only estimated idle overlap. "
        "This assumes the 24-step average persists for 180 updates and every "
        "modeled delay disappears. The estimates are alternatives. Neither "
        "predicts net throughput.",
        "",
        "## Steps overlapping full collections",
        "",
        "| Step | Ranks before sync | In sync | Latest host rank | Latest stream "
        "rank | Host estimate, ms | Stream estimate, ms | Idle estimate, ms |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for step, cells in zip(STEPS, rows, strict=True):
        if any(c[2] or c[7] for c in cells):
            host, stream = [
                next(i for i, c in enumerate(cells) if not c[k]) for k in (0, 1)
            ]
            lines.append(
                f"| {step} | {sum(c[2] > 0 for c in cells)} | "
                f"{sum(c[7] > 0 for c in cells)} | {host} | {stream} | "
                f"{savings(cells, 0, 2):.1f} | {savings(cells, 1, 3):.1f} | "
                f"{savings(cells, 1, 4):.1f} |"
            )
    lines += [
        "",
        "Rank IDs start at zero. Ties show the lowest ID. "
        "A collection crossing sync exit can appear on consecutive rows. "
        "The underlying time is partitioned across windows.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--emit", action="store_true")
    cmd.add_argument("--validate", type=int, metavar="JOB")
    cmd.add_argument("--report", type=int, metavar="JOB")
    args = cli.parse_args()
    if args.emit:
        print(emit())
    else:
        job = args.report if args.report is not None else args.validate
        data = validate(json.load(sys.stdin, object_pairs_hook=unique), job)
        print(
            report(data)
            if args.report is not None
            else json.dumps(data, indent=2, allow_nan=False)
        )
