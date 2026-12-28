"""Check rank-zero graph coverage before publishing Nsight Systems intervals.

PYTHONPATH="$C/src" python3 -B - "$attempt/rank-0/window.sqlite" < graph_trace.py

Only the five interior EMA-start windows are measured. Graph GPU time counts
the union of observed nodes, excluding the eager copies around replay. Host
phase gaps are intersections with the complement of all GPU activity. A gap
is not proof of idle hardware. Matching node signatures test consistency
across replays and cannot rule out an omission common to every launch.
"""

import json
import re
import sqlite3
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

try:
    from scripts.openbind.profiling import nsys_extract as ns
except ModuleNotFoundError:
    import nsys_extract as ns


STEPS = range(233, 238)
REPLAYS = 20
TOKEN_BLOCKS = 24
REPLAY = "_TokenReplay.run"
PHASES = (
    "ema",
    "wait",
    "run_trunk",
    "_rollout",
    "_train_diffusion",
    "backward",
    "adam",
)
GRAPH_API = re.compile(r"cu(?:da)?GraphLaunch(?:_ptsz)?(?:_v[0-9]+)?$")


class Incomplete(ValueError):
    """Only fixed messages from this module may reach stderr."""


def require(ok, message):
    if not ok:
        raise Incomplete(message)


def capture(db):
    modes = [
        value
        for name, value in ns.select(db, "META_DATA_CAPTURE", ["name", "value"])
        if name == "PROCESS_0:CUDA_GRAPH_TRACE_OPTIONS:MODE"
    ]
    require(
        len(modes) == 1 and str(modes[0]).lower() in ("node", "nodes"),
        "Expected node-level CUDA graph tracing",
    )
    for severity, text in ns.select(db, "DIAGNOSTIC_EVENT", ["severity", "text"]):
        require(
            severity != 3
            and not (
                severity == 2 and re.search(r"drop|lost|overflow", text or "", re.I)
            ),
            "Trace reports errors or data loss",
        )


def markers(db, names, rank):
    phases = {s: {} for s in range(232, 239)}
    replay = defaultdict(list)
    threads = set()
    cols = ["start", "end", "globalTid", "text", "textId"]
    for a, b, tid, text, key in ns.select(db, "NVTX_EVENTS", cols):
        tag = ns.TAG.fullmatch(text or names.get(key) or "")
        if not tag:
            continue
        step, phase = int(tag[1]), tag[5]
        require(int(tag[2]) == rank, "Wrong NVTX rank")
        if phase != "ema" and (
            step not in STEPS or phase not in (*PHASES, "sample_diffusion", REPLAY)
        ):
            continue
        require(
            step in phases and all(type(v) is int for v in (a, b, tid)) and a < b,
            "Incomplete NVTX range",
        )
        threads.add(tid)
        if phase == REPLAY:
            require(tag[4] == "no_grad", "Unexpected replay mode")
            replay[step].append((a, b))
        else:
            require(phase not in phases[step], "Duplicate NVTX phase")
            phases[step][phase] = (a, b)
    require(len(threads) == 1, "Expected one trainer thread")
    require(all("ema" in p for p in phases.values()), "Missing capture boundaries")
    edges = [phases[s]["ema"][0] for s in range(233, 239)]
    require(phases[232]["ema"][1] <= edges[0], "Invalid leading guard")
    for s in STEPS:
        p = phases[s]
        require(p.keys() == {*PHASES, "sample_diffusion"}, "Missing NVTX phase")
        times = [t for phase in PHASES for t in p[phase]]
        require(
            times == sorted(times) and times[-1] <= phases[s + 1]["ema"][0],
            "Unordered trainer phases",
        )
        left, right = p["_rollout"]
        a, b = p["sample_diffusion"]
        require(left <= a < b <= right, "Misplaced diffusion sampler")
        calls = sorted(replay[s])
        require(len(calls) == REPLAYS, "Expected twenty replay markers")
        for start, end in calls:
            require(a <= start < end <= b, "Misplaced replay marker")
            a = end
        replay[s] = calls
    return threads.pop(), phases, replay, edges


def launches(db, names, tid, replay, edges):
    """Keep runtime and driver aliases for a single nested launch together."""
    ids = [
        str(k) for k, v in names.items() if type(k) is int and GRAPH_API.fullmatch(v)
    ]
    require(ids, "No CUDA graph launch API")
    ranges = ns.Ranges(
        [(a, b, (s, i)) for s in STEPS for i, (a, b) in enumerate(replay[s])]
    )
    calls = defaultdict(dict)
    links = {}
    fields = ["start", "end", "globalTid", "correlationId", "returnValue"]
    where = (
        f"WHERE nameId IN ({','.join(ids)}) "
        f"AND start >= {edges[0]} AND start < {edges[-1]}"
    )
    for api in ("RUNTIME", "DRIVER"):
        for a, b, thread, cid, status in ns.select(db, ns.KIND + api, fields, where):
            call = ranges.at(a)
            require(
                thread == tid
                and type(cid) is int
                and cid > 0
                and status == 0
                and call is not None
                and a < b <= replay[call[0]][call[1]][1]
                and api not in calls[call]
                and links.get(cid, call) == call,
                "Missing or ambiguous graph launch",
            )
            links[cid] = call
            calls[call][api] = (a, b)
    require(len(calls) == len(STEPS) * REPLAYS, "Missing graph launch")
    spans = {}
    for call, apis in calls.items():
        if len(apis) == 2:
            a, b = apis["RUNTIME"]
            c, d = apis["DRIVER"]
            require(a <= c < d <= b, "Unrelated graph launch APIs")
        spans[call] = apis.get("RUNTIME") or apis["DRIVER"]
    return links, spans


def activity(db, names, pid, edges, links, spans):
    """Count each graph node once per launch and clip activity to EMA windows."""
    devices = set()
    guards = set()
    nodes = {key: {} for key in spans}
    windows = {s: defaultdict(list) for s in STEPS}
    counts = {s: Counter() for s in STEPS}
    columns = [
        "start",
        "end",
        "globalPid",
        "deviceId",
        "contextId",
        "correlationId",
        "graphNodeId",
        "demangledName",
        "bytes",
        "copyKind",
    ]
    for table, kind in ns.TYPES.items():
        for a, b, process, device, context, cid, node, symbol, size, copy in ns.select(
            db, ns.KIND + table, columns
        ):
            require(
                process == pid
                and type(device) is int
                and type(context) is int
                and type(a) is int
                and type(b) is int
                and a < b,
                "Invalid GPU activity",
            )
            devices.add((device, context))
            if kind == "kernel":
                if b <= edges[0]:
                    guards.add("before")
                if a >= edges[-1]:
                    guards.add("after")
            call = links.get(cid)
            if not call and (a >= edges[-1] or b <= edges[0]):
                continue
            if node or call:
                require(
                    call
                    and type(node) is int
                    and node != 0
                    and node not in nodes[call]
                    and spans[call][0] <= a < b <= edges[call[0] - STEPS.start + 1],
                    "Unlinked, duplicated or truncated graph node",
                )
                nodes[call][node] = (kind, symbol, size, copy)
                group = "graph"
            elif kind == "kernel" and "nccl" in names.get(symbol, "").lower():
                group = "nccl"
            else:
                group = "other"
            # An asynchronous non-graph operation may straddle an EMA.
            i = max(0, bisect_right(edges, a) - 1)
            while i < len(STEPS) and edges[i] < b:
                s = STEPS[i]
                windows[s][group].append((max(edges[i], a), min(edges[i + 1], b)))
                counts[s][kind] += 1
                i += 1
    require(
        len(devices) == 1 and len(guards) == 2,
        "Missing GPU guard activity or mixed devices",
    )
    signature = nodes[(STEPS.start, 0)]
    kinds = Counter(item[0] for item in signature.values())
    require(
        kinds["kernel"] >= TOKEN_BLOCKS
        and all(row == signature for row in nodes.values()),
        "Incomplete or inconsistent replay node signatures",
    )
    return windows, counts, kinds


def summarize(s, phases, intervals, counts, spans, replay):
    start, end = phases[s]["ema"][0], phases[s + 1]["ema"][0]
    elapsed = end - start
    graph = ns.union(intervals["graph"])
    other = ns.union(intervals["other"])
    nccl = ns.union(intervals["nccl"])
    require(
        other
        and other[0][0] < graph[0][0]
        and other[-1][1] > graph[-1][1]
        and all(counts[k] for k in ns.TYPES.values()),
        "Incomplete eager activity around replay",
    )
    eager = ns.union(other + nccl)
    busy = ns.union(eager + graph)
    active = ns.duration(busy)
    p = phases[s]
    phases_of_interest = {k: p[k] for k in PHASES}
    phases_of_interest["post_rollout"] = (p["_rollout"][1], p["_train_diffusion"][0])
    return dict(
        step=s,
        offset_ms=ns.ms(start - phases[STEPS.start]["ema"][0]),
        wall_ms=ns.ms(elapsed),
        gpu_busy_ms=ns.ms(active),
        no_recorded_activity_ms=ns.ms(elapsed - active),
        nccl_only_ms=ns.ms(active - ns.duration(graph + other)),
        graph_busy_ms=ns.ms(ns.duration(graph)),
        graph_only_ms=ns.ms(active - ns.duration(eager)),
        graph_after_rollout_ms=ns.ms(ns.intersection(graph, [(p["_rollout"][1], end)])),
        launches=len(replay),
        replay_host_ms=ns.ms(ns.duration(replay)),
        graph_api_ms=ns.ms(ns.duration([spans[s, i] for i in range(REPLAYS)])),
        intersections=dict(counts),
        phases={
            name: dict(
                wall_ms=ns.ms(b - a),
                no_recorded_activity_ms=ns.ms(b - a - ns.intersection([(a, b)], busy)),
            )
            for name, (a, b) in phases_of_interest.items()
        },
    )


def extract(db, rank=0):
    require(type(rank) is int and rank == 0, "Expected rank zero")
    capture(db)
    names = dict(ns.select(db, "StringIds", ["id", "value"]))
    tid, phases, replay, edges = markers(db, names, rank)
    links, spans = launches(db, names, tid, replay, edges)
    windows, counts, kinds = activity(db, names, tid & ns.MASK, edges, links, spans)
    steps = [
        summarize(s, phases, windows[s], counts[s], spans, replay[s]) for s in STEPS
    ]
    return dict(
        rank=rank,
        graph_node_mode=True,
        graph_launches=len(spans),
        nodes_per_launch={k: kinds[k] for k in ns.TYPES.values()},
        totals={
            k: round(sum(row[k] for row in steps), 6)
            for k in steps[0]
            if k.endswith("_ms") and k != "offset_ms"
        },
        steps=steps,
    )


def read(path):
    uri = Path(path).resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        return extract(db)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Pass the rank-zero window.sqlite file")
    try:
        print(json.dumps(read(sys.argv[1]), allow_nan=False, separators=(",", ":")))
    except Incomplete as exc:
        sys.exit(str(exc))
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, ArithmeticError):
        sys.exit("Graph trace verification failed")
