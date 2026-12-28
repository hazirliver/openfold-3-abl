"""Read one private Nsight Systems export produced by training_timeline.

Use PYTHONPATH=candidate/src python3 -BS - FILE RANK FIRST LAST with this
file on stdin. FIRST and LAST are the interior steps. The range is from
FIRST's EMA entry to the EMA entry after LAST. Kernel sums and wall-time
partitions are separate. A GPU gap alone does not establish CPU starvation.

Use --panel DIRECTORY [--ranks RANK ...] for newline-delimited summaries
of all captured intervals. No samples outside consecutive EMA anchors enter
the analysis. The outermost two capture edges remain censored.
"""

import argparse
import heapq
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from scripts.openbind.profiling import nsys_extract as ns

TAG = re.compile(r"u(\d+)/r(\d+)/([\w./-]+)")
FORWARD = re.compile(r"(aten::[\w.]+).*?, seq = (\d+)")
BACKWARD = re.compile(r"stashed seq = (\d+)")
ENGINE = re.compile(r"autograd::engine::evaluate_function: ([\w.:]+)(?=,|$)")
NODE = re.compile(r"([\w.:]*Backward[\w.:]*), (?:stashed )?seq = (\d+)")
COPY = re.compile(r"aten::(copy_|clone|contiguous|_to_copy|to)(?=,|$)")
OPERATOR = re.compile(r"(aten::[\w.]+|(?:torch::autograd::)?AccumulateGrad)(?=,|$)")
CHECKPOINT = re.compile(r"checkpoint/(\d+)/(forward|recompute)")
SIZES = re.compile(r"sizes = (\[[][0-9, ]*\])")
KINDS = ("no_activity", "nccl_only", "other_only", "overlap")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def partition(start, end, comm, other):
    """Partition a device window, clipping spans and merging all streams."""
    require(start < end, "Empty device window")

    def covered(spans):
        return ns.union(
            (max(start, a), min(end, b)) for a, b in spans if b > start and a < end
        )

    comm, other = covered(comm), covered(other)
    both = ns.intersection(comm, other)
    a, b = ns.duration(comm), ns.duration(other)
    values = end - start - a - b + both, a - both, b - both, both
    require(min(values) >= 0 and sum(values) == end - start, "Invalid device partition")
    return dict(zip(KINDS, values, strict=True))


def _index(rows):
    return {thread: ns.Ranges(spans) for thread, spans in rows.items()}


def _at(table, thread, instant):
    return table[thread].at(instant) if thread in table else None


class Markers:
    def __init__(self, db, strings, rank):
        phases, copies, backward = (
            defaultdict(list),
            defaultdict(list),
            defaultdict(list),
        )
        self.ema = {}
        self.host_thread = None
        nodes, engines = defaultdict(list), defaultdict(list)
        operators, checkpoints = defaultdict(list), defaultdict(list)
        pending = []
        sequences = defaultdict(set)
        sql = "SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS"
        for a, b, tid, txt, key in db.execute(sql):
            if b is None or a is None or b <= a or tid is None:
                continue
            text = txt or strings.get(key, "")
            marker = TAG.fullmatch(text)
            if marker and int(marker[2]) == rank:
                step, name = int(marker[1]), marker[3]
                # Older exports use cycle/direction prefixes on the same label.
                if name.startswith("c") and re.match(r"c-?\d+/", name):
                    name = name.split("/", 2)[-1]
                if name == "ema":
                    require(step not in self.ema, "Duplicate EMA marker")
                    require(self.host_thread in (None, tid), "EMA thread changed")
                    self.host_thread = tid
                    self.ema[step] = a
                if name.startswith("checkpoint/"):
                    if ckpt := CHECKPOINT.fullmatch(name):
                        checkpoints[tid].append((a, b, (step, int(ckpt[1]), ckpt[2])))
                    name = "checkpoint/" + name.rsplit("/", 1)[-1]
                phases[tid].append((a, b, name))
            if m := ENGINE.match(text):
                engines[tid].append((a, b, m[1]))
            if m := OPERATOR.match(text):
                operators[tid].append((a, b, m[1]))
            if m := FORWARD.match(text):
                sequences[(tid & ns.MASK, int(m[2]))].add(m[1])
            if m := NODE.match(text):
                pending.append((a, b, tid, m[1], int(m[2]), "stashed" in text))
            elif m := BACKWARD.search(text):
                backward[tid].append((a, b, int(m[1])))
            if m := COPY.match(text):
                shapes = SIZES.search(text)
                copies[tid].append((a, b, m[1] + (shapes[1][:180] if shapes else "")))
        pids = {tid & ns.MASK for tid in phases}
        require(len(pids) == 1 and self.ema, "Expected one marked training process")
        (self.pid,) = pids
        self.phases = _index(phases)
        self.operators = _index(operators)
        self.checkpoints = _index(checkpoints)
        # Newer PyTorch emits "seq" for both passes. Some custom operators
        # also contain "Backward" in forward. Require host backward enclosure.
        for a, b, tid, name, seq, stashed in pending:
            if stashed or _at(self.phases, self.host_thread, a) == "backward":
                backward[tid].append((a, b, seq))
                nodes[tid].append((a, b, name))
        self.nodes = _index(nodes)
        self.engines = _index(engines)
        self.copies = _index(copies)
        self.backward = _index(backward)
        self.sequences = sequences

    def classify(self, thread, instant):
        phase = _at(self.phases, thread, instant)
        copy = _at(self.copies, thread, instant)
        seq = _at(self.backward, thread, instant)
        source = None
        if seq is not None:
            names = self.sequences.get((self.pid, seq), set())
            if len(names) == 1:
                source = next(iter(names))
            else:
                source = "ambiguous" if names else "missing"
        return phase, source, copy


def launches(db, markers, start, end):
    columns = {
        r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_RUNTIME)")
    }
    name = "nameId" if "nameId" in columns else "NULL"
    sql = f"""SELECT start,end,globalTid,correlationId,{name}
              FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start>=? AND start<?"""
    calls, duplicates = {}, set()
    for a, b, tid, cid, api in db.execute(sql, (start, end)):
        if tid & ns.MASK != markers.pid or cid is None:
            continue
        if cid in calls:
            duplicates.add(cid)
        else:
            calls[cid] = a, b, tid, api
    for cid in duplicates:
        del calls[cid]
    return calls, len(duplicates)


def activities(db, pid, strings, start, end):
    def rows(table, kind):
        columns = [
            "start",
            "end",
            "globalPid",
            "correlationId",
            "deviceId",
            "shortName",
            "demangledName",
            "copyKind",
            "bytes",
        ]
        for a, b, owner, cid, device, short, full, copy, size in ns.select(
            db, ns.KIND + table, columns, 'ORDER BY "start"'
        ):
            if owner is not None and owner != pid:
                continue
            if a is None or b is None or a >= end or b <= start or b <= a:
                continue
            label = kind
            if kind == "kernel":
                label = strings.get(short) or strings.get(full) or "unknown"
            elif kind == "copy":
                label = ns.COPY.get(copy, "copy")
            yield a, b, cid, device, kind, label[:180], size or 0

    return heapq.merge(*(rows(k, v) for k, v in ns.TYPES.items()), key=lambda r: r[0])


def extract(db, rank, first, last):
    strings = dict(db.execute("SELECT id,value FROM StringIds"))
    marks = Markers(db, strings, rank)
    return _window(db, rank, first, last, strings, marks)


def _window(db, rank, first, last, strings, marks):
    require(
        type(rank) is int and rank >= 0 and 0 < first <= last, "Invalid rank or window"
    )
    bounds = [marks.ema[i] for i in range(first, last + 2)]
    require(all(a < b for a, b in zip(bounds, bounds[1:])), "Nonmonotone EMA anchors")
    start, end = bounds[0], bounds[-1]
    calls, ambiguous = launches(db, marks, start, end)
    devices, categories = set(), Counter()
    counts, totals, phases, sources, copies, symbols = (Counter() for _ in range(6))
    enclosed, unassigned, gap_phase = Counter(), Counter(), Counter()
    node_times, copy_node, exclusive = Counter(), Counter(), Counter()
    compute_coverage = Counter()
    unmarked_kernels = Counter()
    engine_only = Counter()
    replay_pairs, named_ops = defaultdict(Counter), Counter()
    api_gaps = defaultdict(Counter)
    nccl = Counter()
    comm, other = [], []
    gap_samples = []
    large_gaps = []
    nested_replay = Counter()
    previous, prior = start, "boundary"
    for row in activities(db, marks.pid, strings, start, end):
        raw_a, raw_b, cid, device, kind, symbol, size = row
        devices.add(device)
        a, b = max(raw_a, start), min(raw_b, end)
        is_comm = kind == "kernel" and "nccl" in symbol.lower()
        (comm if is_comm else other).append((a, b))
        call = calls.get(cid)
        phase, source, copy = (
            marks.classify(call[2], call[0]) if call else (None, None, None)
        )
        # Engine-thread launches may fall inside the caller's backward span.
        # Keep this weaker evidence separate from launch-thread attribution.
        outer = _at(marks.phases, marks.host_thread, call[0]) if call else None
        node = _at(marks.nodes, call[2], call[0]) if call else None
        # Worker-thread engine ranges cover gradient accumulation before or
        # after the node's narrower seq-tagged range. Never infer a forward ID.
        engine = _at(marks.engines, call[2], call[0]) if call and not node else None
        node = node or engine
        if a > previous:
            gap = a - previous
            if not call:
                status = "no_api"
            elif call[0] > previous:
                status = "api_entered_in_gap"
            elif call[1] is not None and call[1] <= previous:
                status = "api_returned_before_gap"
            else:
                status = "api_in_flight"
            categories[status] += gap
            gap_phase[phase or outer or "unmarked"] += gap
            target = phase or outer or "unmarked"
            api = strings.get(call[3], "unknown") if call else "no_api"
            item = api_gaps[target, api]
            item["count"] += 1
            item["ns"] += gap
            if call:
                item["before_api_ns"] += max(0, min(call[0], a) - previous)
            sample = (
                gap,
                a - start,
                prior,
                symbol,
                phase or "",
                status,
                api,
                max(0, min(call[0], a) - previous) if call else 0,
                outer or "",
            )
            if len(gap_samples) < 12:
                heapq.heappush(gap_samples, sample)
            else:
                heapq.heappushpop(gap_samples, sample)
            if gap >= 100_000_000:
                large_gaps.append(sample)
        if b > previous:
            previous, prior = b, symbol
        counts[kind] += 1
        totals[kind] += b - a
        if kind == "kernel":
            slot = _at(marks.checkpoints, call[2], call[0]) if call else None
            if is_comm:
                nccl[symbol] += b - a
            else:
                if slot:
                    step, seq, direction = slot
                    replay_pairs[step, seq][direction] += b - a
                # A matched sequence alone may be ambiguous. Keep named
                # engine nodes, module ranges and host enclosure distinct.
                if phase:
                    provenance = "launch_thread"
                elif node:
                    provenance = "autograd_node"
                    if engine:
                        engine_only[engine] += b - a
                elif outer == "backward" and (
                    op := _at(marks.operators, call[2], call[0])
                ):
                    provenance = "named_op_with_backward_enclosure"
                    named_ops[op] += b - a
                elif outer:
                    provenance = "host_enclosure"
                else:
                    provenance = "unmarked"
                    unmarked_kernels[symbol] += b - a
                compute_coverage[provenance] += b - a
            symbols[symbol] += b - a
            key = phase or (
                "autograd" if source or node else "untagged" if call else "no_api"
            )
            phases[key] += b - a
            if key in ("untagged", "no_api"):
                enclosing = outer or "unmarked"
                enclosed[enclosing] += b - a
                unassigned[(enclosing, symbol)] += b - a
            if source:
                sources[source] += b - a
            if node:
                node_times[node] += b - a
                if slot is None or slot[2] != "recompute":
                    exclusive[node] += b - a
                elif phase != "checkpoint/recompute":
                    nested_replay[node] += b - a
        if copy:
            copies[copy] += b - a
            copy_node[(phase or outer or "unmarked", node or "none", copy)] += b - a
    categories["end_boundary"] += end - previous
    gap_phase["end_boundary"] += end - previous
    require(
        len(devices) == 1 and counts["kernel"] > 0,
        "Expected single device with kernels",
    )
    wall = partition(start, end, comm, other)
    require(
        wall["no_activity"] == categories.total() == gap_phase.total(),
        "GPU gap accounting mismatch",
    )
    require(
        sum(r["ns"] for r in api_gaps.values())
        == categories.total() - categories["end_boundary"]
        and all(0 <= r["before_api_ns"] <= r["ns"] for r in api_gaps.values()),
        "Launch gap drift",
    )
    require(
        enclosed.total() == phases["untagged"] + phases["no_api"],
        "Unassigned kernel time mismatch",
    )
    require(
        totals["kernel"] == phases.total() == symbols.total(), "Unaccounted kernels"
    )
    require(
        compute_coverage.total() + nccl.total() == totals["kernel"],
        "Unaccounted non-collective kernels",
    )
    steps = [partition(a, b, comm, other) for a, b in zip(bounds, bounds[1:])]
    require(
        all(sum(s[k] for s in steps) == wall[k] for k in KINDS), "Step partition drift"
    )
    return dict(
        rank=rank,
        first=first,
        last=last,
        wall_ns=wall,
        step_ns=steps,
        calls=counts,
        duration_ns=totals,
        kernel_phase_ns=phases,
        compute_coverage_ns=compute_coverage,
        unmarked_compute_ns=unmarked_kernels,
        extra_ops_ns=named_ops,
        engine_only_ns=engine_only,
        checkpoint_pairs_ns=[
            [s, seq, v["forward"], v["recompute"]]
            for (s, seq), v in sorted(replay_pairs.items())
        ],
        untagged_host_phase_ns=enclosed,
        top_untagged_ns=unassigned.most_common(30),
        autograd_sources_ns=sources,
        backward_nodes_ns=node_times,
        backward_outside_replay_ns=exclusive,
        nested_replay_ns=nested_replay,
        copy_context_ns=copy_node.most_common(50),
        copy_scopes_ns=dict(copies.most_common(40)),
        top_kernel_ns=dict(symbols.most_common(40)),
        gap_ns=categories,
        next_launch_phase_gap_ns=gap_phase,
        launch_gaps=[
            [phase, api, row] for (phase, api), row in sorted(api_gaps.items())
        ],
        nccl_kernel_ns=nccl,
        longest_gaps=sorted(gap_samples, reverse=True),
        gaps_at_least_100ms=sorted(large_gaps, reverse=True),
        ambiguous_correlations=ambiguous,
    )


def windows(rank):
    """Return contiguous, nonoverlapping EMA-to-EMA intervals."""
    require(rank in range(8), "Unexpected rank")
    yield 232, 232
    yield 233, 233
    if rank in (0, 3):
        yield 234, 237 if rank == 0 else 244


def read(path, rank, intervals):
    path = path.absolute()
    require(path.resolve(strict=True) == path, "Linked trace")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        # Reuse the thread and sequence indexes for consecutive shape windows.
        strings = dict(db.execute("SELECT id,value FROM StringIds"))
        marks = Markers(db, strings, rank)
        for first, last in intervals:
            yield _window(db, rank, first, last, strings, marks)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--panel", action="store_true")
    mode.add_argument("--shapes", action="store_true")
    cli.add_argument("--ranks", type=int, nargs="+")
    for key in ("rank", "first", "last"):
        cli.add_argument(key, type=int, nargs="?")
    args = cli.parse_args()
    if args.panel or args.shapes:
        if args.rank is not None:
            cli.error("Use --panel DIRECTORY [--ranks RANK ...]")
        for rank in args.ranks or range(8):
            path = args.file / f"timeline-{rank}.sqlite"
            spans = [(n, n) for n in range(304, 308)] if args.shapes else windows(rank)
            for row in read(path, rank, spans):
                print(json.dumps(row, allow_nan=False), flush=True)
    else:
        if args.last is None or args.ranks:
            cli.error("Use FILE RANK FIRST LAST")
        (row,) = read(args.file, args.rank, [(args.first, args.last)])
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
