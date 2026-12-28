"""Read one completed rank-0 Nsight Systems SQLite export via stdin.

python3 -B - window.sqlite JOB_ID < stack_kernels.py

Window counters intersect GPU activity with a partition of the five interior
EMA-start windows, taking the innermost host span. Gaps mean no *recorded*
activity. Excess overlap is summed duration minus union. Issued counters use
the CUDA API entry time in that same partition, including the autograd thread
in the trainer process. Off-thread assignment is temporal and separately
counted. Work includes the whole operation, even when queued past its phase.
Solo time counts only the part in the measured windows without other recorded
GPU activity. Neither solo time nor gaps establish potential speedup.

Kernel families are symbol heuristics. Top lists combine the largest solo-time
and highest-count symbols. Launch shapes are ranked within each symbol.
Gaps and queued tails split at every exclusive phase boundary. Fields ending
in _ms are durations. API time is a sum over issuing threads.
"""

import hashlib
import heapq
import json
import re
import sqlite3
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

STEPS = range(233, 238)
# Job 9333, rank zero. Count the initial cycle as well as each recycle.
CYCLES = {233: 1, 234: 4, 235: 2, 236: 3, 237: 3}
TOP = (
    "ema",
    "wait",
    "transfer",
    "run_trunk",
    "_rollout",
    "_train_diffusion",
    "loss",
    "backward",
    "clip_and_accumulate",
    "_sync_and_average_grads",
    "adam",
    "reset_accumulator",
)
TRUNK = ("template", "msa_module", "pairformer_stack")
ROLLOUT = ("sample_diffusion", "aux_heads")
LABELS = frozenset(TOP + TRUNK + ROLLOUT)
TAG = re.compile(r"u(23[2-8])/r0/c-1/(grad|no_grad|backward)/([_a-z]+)")
MASK = ~((1 << 24) - 1)
KIND = "CUPTI_ACTIVITY_KIND_"
GEOMETRY = ("gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ")
COPY = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}
SYNC = re.compile("StreamSynchronize|DeviceSynchronize|CtxSynchronize|EventSynchronize")


class Incomplete(ValueError):
    """Only fixed diagnostics can leave this reader."""


def require(ok, message):
    if not ok:
        raise Incomplete(message)


def tables(db):
    return {
        r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }


def capture(db):
    require(
        {
            "NVTX_EVENTS",
            "DIAGNOSTIC_EVENT",
            "StringIds",
            KIND + "RUNTIME",
            KIND + "KERNEL",
            KIND + "MEMCPY",
            KIND + "MEMSET",
        }
        <= tables(db),
        "Missing trace tables",
    )
    for severity, text in db.execute("SELECT severity,text FROM DIAGNOSTIC_EVENT"):
        require(
            severity in (0, 1, 2, 4)
            and not (
                severity == 2
                and re.search("drop|lost|loss|overflow|truncat", text or "", re.I)
            ),
            "Trace reports errors or data loss",
        )
    n, size = db.execute(
        "SELECT COUNT(*), SUM(length(value)) FROM StringIds"
    ).fetchone()
    require(0 < n <= 100000 and 0 < size <= 64 * 2**20, "Unexpected string table")
    return dict(db.execute("SELECT id,value FROM StringIds"))


def markers(db, names):
    """Validate nesting before flattening the host timeline to disjoint spans."""
    rows = defaultdict(list)
    tids = set()
    for a, b, tid, text, key in db.execute(
        "SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS"
    ):
        text = text or names.get(key) or ""
        if not re.match(r"u\d+/", text):
            continue
        tag = TAG.fullmatch(text)
        require(
            tag
            and tag[3] in LABELS
            and (tag[2] == "backward") == (tag[3] == "backward")
            and all(type(x) is int for x in (tid, a, b))
            and a < b,
            "Invalid rank, tag or range",
        )
        tids.add(tid)
        spans = rows[int(tag[1])]
        require(len(spans) < 30, "Excess phase markers")
        spans.append((a, b, tag[3]))
    require(len(tids) == 1, "Expected one trainer thread")
    boundaries = {}
    for step in range(232, 239):
        rows[step].sort(key=lambda i: (i[0], -i[1]))
        ema = [r for r in rows[step] if r[2] == "ema"]
        require(len(ema) == 1 and rows[step][0] == ema[0], "Missing or misplaced EMA")
        boundaries[step] = ema[0][0]
        if step > 232:
            require(
                max(r[1] for r in rows[step - 1]) <= boundaries[step],
                "Crossing updates",
            )
    parts, cycles = [], {}
    for step in STEPS:
        spans = rows[step]
        top = [r for r in spans if r[2] in TOP]
        require(tuple(r[2] for r in top) == TOP, "Missing or reordered trainer phase")
        cursor = boundaries[step]
        for a, b, name in top:
            require(cursor <= a, "Crossing outer phases")
            if a > cursor:
                parts.append((cursor, a, step, "unassigned"))
            cursor = a
            children = [r for r in spans if r[2] not in TOP and a <= r[0] < b]
            sequence = tuple(r[2] for r in children)
            if name == "run_trunk":
                require(
                    sequence == TRUNK * CYCLES[step],
                    "Trunk rounds differ from rank zero in job 9333",
                )
                cycles[step] = sequence.count("template")
            else:
                require(
                    sequence == (ROLLOUT if name == "_rollout" else ()),
                    "Incorrect nested phase",
                )
            for x, y, child in children:
                require(cursor <= x and y <= b, "Crossing nested phases")
                if x > cursor:
                    parts.append((cursor, x, step, name))
                parts.append((x, y, step, child))
                cursor = y
            if cursor < b:
                parts.append((cursor, b, step, name))
            cursor = b
        require(
            len(spans) == len(TOP) + len(ROLLOUT) + len(TRUNK) * cycles[step],
            "Orphaned phase marker",
        )
        if cursor < boundaries[step + 1]:
            parts.append((cursor, boundaries[step + 1], step, "unassigned"))
    # Only kernels issued inside the bounding EMA ranges prove that device
    # tracing covered both sides. An earlier asynchronous tail is insufficient.
    return tids.pop(), parts, cycles, rows[232][0][:2], rows[238][0][1]


# The first matching family owns the whole kernel. A fused name need not
# indicate which suboperation dominates, so keep the hashed symbol too.
FAMILIES = [
    ("nccl", "nccl"),
    ("attention", "attention|attn|fmha|sdpa|flash_fwd|flash_bwd"),
    ("triangle_multiplication", "tri(?:angle)?_?mul"),
    ("softmax", "softmax"),
    ("layer_norm", "layer_?norm|gammabeta|rowwisemoments"),
    ("split_k_reduce", "splitk_?reduce"),
    ("gemm", "gemm|nvjet_|cublas|cutlass::kernel"),
    ("dropout", "dropout|bernoulli"),
    ("activation", "silu|sigmoid|gelu|relu"),
    ("index", "scatter|gather|index_elementwise|indexselect"),
    ("reduce", "reduce|reduction|triton_(red|per)_"),
    ("copy_cast", "direct_copy|_to_copy|copy_kernel|batchedcopy|transpose_kernel"),
    ("multi_tensor", "multi_tensor"),
    ("pointwise", "elementwise|triton_poi"),
    ("triton", "triton_"),
]

# Demangled IDs and complete launch geometries from the isolated 768-token
# attention capture (8943). Include packing and finalization in attention.
# The generic Triton names are ambiguous outside the normalization launches
# checked by norm_extract.roles, so require their exact geometry as well.
ATTENTION_768 = {
    "56904261e9dd65e0": {(73728, 1, 1, 128, 1, 1)},
    "613f534927740d9d": {(12, 4, 768, 128, 1, 1)},
    "679caf579b62bdec": {(294912, 1, 1, 256, 1, 1)},
    "d7fc3fc0ed3ea54e": {(12, 4, z, 256, 1, 1) for z in (56, 24)},
    "6a2aee601981841c": {(1152, 1, 1, 256, 1, 1)},
    "9b58bf4ac7cf8c30": {(36864, 1, 1, 256, 1, 1)},
    "fb2ddbac60de5db5": {(4, 768, 48, 128, 1, 1)},
    "76778640d8008b9b": {(4, 768, 24, 128, 1, 1)},
}
NORM_768 = {
    "_forward": (147456, 1, 1, 128, 1, 1),
    "_backward": (2048, 1, 1, 128, 1, 1),
    "_affine": (32, 1, 1, 256, 1, 1),
}


def symbol(raw, geometry):
    lower = raw.lower()
    digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
    if geometry in ATTENTION_768.get(digest, ()):
        family = "attention"
    elif raw in NORM_768 and geometry == NORM_768[raw]:
        family = "layer_norm"
    else:
        family = next((k for k, r in FAMILIES if re.search(r, lower)), "other")
    return family, digest


def host_calls(db, names):
    kinds = {}
    for i, name in names.items():
        if "Launch" in name:
            kinds[i] = "graph" if "GraphLaunch" in name else "kernel"
        elif "Memcpy" in name:
            kinds[i] = "copy"
        elif "Memset" in name:
            kinds[i] = "memset"
        elif SYNC.search(name):
            kinds[i] = "sync"
    ids = ",".join(str(i) for i in kinds if type(i) is int)
    require(ids, "No CUDA APIs")

    def stream(source):
        if KIND + source not in tables(db):
            return
        sql = (
            "SELECT start,end,globalTid,correlationId,nameId,returnValue "
            f"FROM {KIND}{source} "
            f"WHERE nameId IN ({ids}) ORDER BY start"
        )
        for a, b, tid, cid, n, status in db.execute(sql):
            yield a, b, tid, cid, kinds[n], status, source

    yield from heapq.merge(stream("RUNTIME"), stream("DRIVER"), key=lambda r: r[0])


def activities(db):
    """Let SQLite sort each table, keeping only a cursor per kind in Python."""

    def stream(kind):
        table = KIND + kind.upper().replace("COPY", "MEMCPY")
        cols = {r[1] for r in db.execute(f'PRAGMA table_info("{table}")')}
        if not cols:
            return
        node = "graphNodeId" if "graphNodeId" in cols else "NULL"
        detail = (
            "demangledName," + ",".join(GEOMETRY)
            if kind == "kernel"
            else "bytes,copyKind"
            if kind == "copy"
            else "bytes,NULL"
        )
        sql = (
            "SELECT start,end,globalPid,deviceId,contextId,correlationId,"
            f"{node},{detail} FROM {table} ORDER BY start"
        )
        for row in db.execute(sql):
            yield row[0], kind, row

    yield from heapq.merge(
        *(stream(k) for k in ("kernel", "copy", "memset")), key=lambda r: r[0]
    )


def summarize(c):
    return {
        k[:-3] + "_ms" if k.endswith("_ns") else k: v / 1e6 if k.endswith("_ns") else v
        for k, v in sorted(c.items())
    }


def phase_counts():
    return Counter(
        dict.fromkeys(
            (
                "host_ns",
                "busy_ns",
                "gap_ns",
                "gaps",
                "max_gap_ns",
                "overlap_ns",
                "calls",
                "kernels",
                "work_ns",
                "solo_ns",
                "past_phase_ns",
                "off_thread_calls",
                "off_thread_work_ns",
                "sync_calls",
                "sync_api_ns",
                "kernel_api_ns",
            ),
            0,
        )
    )


def ranked(groups, n):
    selected = {}
    for metric in ("solo_ns", "calls"):
        for key, c in sorted(groups.items(), key=lambda r: (-r[1][metric], r[0]))[:n]:
            selected[key] = c
    return selected.items()


def top_symbols(groups, name):
    symbols = defaultdict(Counter)
    layouts = defaultdict(dict)
    for (label, family, sha, geometry), counts in groups.items():
        if label == name:
            symbols[family, sha].update(counts)
            layouts[family, sha][geometry] = counts
    top = []
    for key, stats in ranked(symbols, 16 if name == "backward" else 4):
        geometries = [
            dict(grid=list(geo[:3]), block=list(geo[3:]), **summarize(c))
            for geo, c in ranked(layouts[key], 2)
        ]
        top.append(
            dict(
                family=key[0],
                symbol=key[1],
                **summarize(stats),
                shapes=len(layouts[key]),
                geometry=geometries,
            )
        )
    return top


class Timeline:
    """Sweep activity endpoints against the exclusive host partitions once."""

    def __init__(self, parts):
        self.parts = parts
        self.index = 0
        self.t = parts[0][0]
        self.stop = parts[-1][1]
        self.active = []
        self.serial = 0
        self.steps = defaultdict(phase_counts)
        self.families = defaultdict(Counter)
        self.groups = defaultdict(Counter)
        self.gap = 0

    def segment(self, end):
        while self.t < end:
            _, b, s, name = self.parts[self.index]
            stats = self.steps[s, name]
            dt = min(end, b) - self.t
            stats["host_ns"] += dt
            stats["busy_ns"] += dt * bool(self.active)
            stats["gap_ns"] += dt * (not self.active)
            stats["overlap_ns"] += dt * max(0, len(self.active) - 1)
            if not self.active:
                if not self.gap:
                    stats["gaps"] += 1
                self.gap += dt
                stats["max_gap_ns"] = max(stats["max_gap_ns"], self.gap)
            if len(self.active) == 1:
                for counter in self.active[0][2]:
                    counter["solo_ns"] += dt
            self.t += dt
            if self.t == b:
                self.index += 1
                self.gap = 0

    def advance(self, t):
        t = min(self.stop, t)
        while self.active and self.active[0][0] <= t:
            self.segment(self.active[0][0])
            heapq.heappop(self.active)
            self.gap = 0
        self.segment(t)

    def record(self, a, b, key, other, family, sha, geometry, size):
        self.advance(a)
        counters = ()
        if key:
            _, phase_end, s, name = key
            stats = self.steps[s, name]
            family_stats = self.families[name, family]
            counters = (stats, family_stats)
            if sha:
                stats["kernels"] += 1
                counters += (self.groups[name, family, sha, geometry],)
                require(len(self.groups) <= 100000, "Too many distinct launches")
            for c in counters:
                c["calls"] += 1
                c["work_ns"] += b - a
                c["solo_ns"] += 0
            stats["off_thread_calls"] += int(other)
            stats["off_thread_work_ns"] += (b - a) * other
            stats["past_phase_ns"] += max(0, b - max(a, phase_end))
            if size:
                family_stats["bytes"] += size
        if a < self.stop:
            self.serial += 1
            heapq.heappush(self.active, (b, self.serial, counters))
            require(len(self.active) < 4096, "Unexpected concurrency")

    def finish(self, cycles):
        self.advance(self.stop)
        phases = defaultdict(Counter)
        steps = defaultdict(Counter)
        total = Counter()
        for (step, name), stats in self.steps.items():
            for c in (phases[name], steps[step], total):
                peak = max(stats["max_gap_ns"], c["max_gap_ns"])
                c.update(stats)
                c["max_gap_ns"] = peak
        details = {}
        for name, stats in sorted(phases.items()):
            families = {
                k: summarize(c)
                for (label, k), c in sorted(self.families.items())
                if label == name
            }
            details[name] = dict(
                **summarize(stats),
                families=families,
                top=top_symbols(self.groups, name),
            )
        rows = []
        for s in STEPS:
            bw = self.steps[s, "backward"]
            require(
                bw["kernels"]
                and bw["busy_ns"]
                and self.steps[s, "pairformer_stack"]["kernels"],
                "Missing backward or trunk GPU coverage",
            )
            rows.append(
                dict(
                    step=s,
                    cycles=cycles[s],
                    totals=summarize(steps[s]),
                    backward=summarize(bw),
                )
            )
        return dict(totals=summarize(total), steps=rows, phases=details)


def extract(db, job):
    require(type(job) is int and 0 < job < 2**63, "Invalid numeric job")
    names = capture(db)
    tid, parts, cycles, leading_ema, trailing_end = markers(db, names)
    pid = tid & MASK
    starts = [r[0] for r in parts]
    lo, hi = starts[0], parts[-1][1]
    trace = Timeline(parts)
    pending = {}
    seen = {}
    devices = set()
    guard = set()
    evidence = {step: set() for step in STEPS}
    symbols = {}
    coverage = Counter(
        runtime=0,
        driver=0,
        from_leading_guard=0,
        unmatched_copy_apis=0,
        unmatched_memset_apis=0,
    )

    def observe(api):
        a, b, thread, cid, kind, status, source = api
        require(
            thread & MASK == pid and a < b and type(cid) is int and cid > 0,
            "Unexpected API record",
        )
        key = parts[bisect_right(starts, a) - 1] if lo <= a < hi else None
        if key:
            require(status == 0 and kind != "graph", "Errored API or graph replay")
            if kind == "sync":
                c = trace.steps[key[2], key[3]]
                c["sync_calls"] += 1
                c["sync_api_ns"] += b - a
        if kind == "sync":
            return
        previous = pending.get(cid)
        if previous:
            x, y, t, _, k, _, src = previous
            require(
                t == thread
                and k == kind
                and src != source
                and ((x <= a and b <= y) or (a <= x and y <= b)),
                "Ambiguous launch correlation",
            )
            if src == "RUNTIME":
                return
        else:
            # A sparse byte map rejects ID reuse even after a launch is drained.
            block, index = divmod(cid, 65536)
            if block not in seen:
                require(len(seen) < 1024, "Excessive correlation range")
                seen[block] = bytearray(65536)
            require(not seen[block][index], "Reused launch correlation")
            seen[block][index] = 1
        pending[cid] = api
        require(len(pending) < 150000, "Unbounded launch queue")

    host = iter(host_calls(db, names))
    api = next(host, None)
    for a, kind, row in activities(db):
        _, b, process, device, context, cid, node, *detail = row
        require(
            process == pid
            and all(type(x) is int for x in (a, b, device, context, cid))
            and a < b
            and not node,
            "Invalid GPU activity or graph node",
        )
        devices.add((device, context))
        require(len(devices) == 1, "Mixed devices or contexts")
        while api and api[0] <= a and api[0] < trailing_end:
            observe(api)
            api = next(host, None)
        launch = pending.pop(cid, None)
        if b <= lo or (a >= hi and (not launch or launch[0] >= hi)):
            if kind == "kernel" and launch and launch[4:6] == ("kernel", 0):
                if leading_ema[0] <= launch[0] < leading_ema[1]:
                    guard.add("before")
                elif hi <= launch[0] < trailing_end:
                    guard.add("after")
            continue
        require(
            launch and launch[4] == kind and launch[5] == 0, "Unjoined GPU activity"
        )
        entry, exit_, thread, _, _, _, source = launch
        key = parts[bisect_right(starts, entry) - 1] if entry >= lo else None
        if key:
            coverage["runtime" if source == "RUNTIME" else "driver"] += 1
            if kind == "kernel":
                trace.steps[key[2], key[3]]["kernel_api_ns"] += exit_ - entry
        else:
            coverage["from_leading_guard"] += 1
        if kind == "kernel":
            ident, *geo = detail
            require(
                all(type(x) is int and x > 0 for x in geo), "Invalid launch geometry"
            )
            signature = ident, tuple(geo)
            if signature not in symbols:
                raw = names.get(ident)
                require(type(raw) is str and raw, "Unknown kernel symbol")
                symbols[signature] = symbol(raw, signature[1])
            family, sha = symbols[signature]
            size = 0
        else:
            size, copy = detail
            require(type(size) is int and size >= 0, "Invalid transfer size")
            family = COPY.get(copy, "other_copy") if kind == "copy" else "memset"
            sha = geo = None
        if key:
            if size:
                evidence[key[2]].add(kind)
            elif family == "nccl" and key[3] == "_sync_and_average_grads":
                evidence[key[2]].add("nccl")
        trace.record(
            a, b, key, thread != tid, family, sha, tuple(geo) if geo else None, size
        )
    while api and api[0] < hi:
        observe(api)
        api = next(host, None)
    for a, _, _, _, kind, _, _ in pending.values():
        if lo <= a < hi:
            require(kind in ("copy", "memset"), "Missing GPU kernel for launch")
            # CUDA permits zero-byte operations with no recorded device work.
            coverage["unmatched_" + kind + "_apis"] += 1
    require(len(guard) == 2, "Missing guard activity")
    # Some zero-byte APIs have no activity. This workload still performs
    # nonzero transfers, memory fills and gradient collectives on every update.
    require(
        all(items == {"copy", "memset", "nccl"} for items in evidence.values()),
        "Missing transfer, fill or gradient collective activity",
    )
    result = trace.finish(cycles)
    require(
        coverage["driver"] + coverage["runtime"] == result["totals"]["calls"],
        "Incomplete correlation coverage",
    )
    return dict(job=job, rank=0, coverage=dict(coverage), **result)


def read(path, job):
    uri = Path(path).resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA cache_size=-8192")
        return extract(db, job)


if __name__ == "__main__":
    try:
        require(
            len(sys.argv) == 3 and re.fullmatch(r"[1-9][0-9]*", sys.argv[2]),
            "Pass completed SQLite export and numeric job",
        )
        print(
            json.dumps(
                read(sys.argv[1], int(sys.argv[2])),
                allow_nan=False,
                separators=(",", ":"),
            )
        )
    except Incomplete as error:
        sys.exit(str(error))
    except Exception:
        sys.exit("Stack trace verification failed")
