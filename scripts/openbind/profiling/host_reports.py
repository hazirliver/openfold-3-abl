"""Build the U01/T01/H01/P01 reports offline from allowlisted campaign exports."""

# Markdown paragraphs and SVG elements use one source line each.
# ruff: noqa: E501
import json
import re
from collections import Counter
from html import escape
from pathlib import Path
from xml.etree import ElementTree

root = Path(__file__).resolve().parents[3] / "docs/research/profiling/h100-20261223"


def load(name):
    return json.loads((root / "exports" / (name + ".json")).read_text())


def save(name, content):
    path = root / name
    path.parent.mkdir(exist_ok=True)
    if path.suffix == ".svg":
        ElementTree.fromstring(content)
    path.write_text(content.strip() + "\n")


def svg(title, height, body):
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" viewBox="0 0 960 {height}" role="img">
<title>{escape(title)}</title>
<rect width="960" height="{height}" fill="#f7fafb"/>
<g font-family="DejaVu Sans,sans-serif" fill="#152f43">
<text x="20" y="33" font-size="19" font-weight="bold">{escape(title)}</text>
{body}
</g></svg>"""


def bars(code, title, rows):
    maxval = max(v for _, v, _ in rows)
    body = []
    for i, (name, value, label) in enumerate(rows):
        y = 52 + i * 40
        colour = ("#137a77", "#43659b")[i % 2]
        body.append(
            f'<text x="20" y="{y + 18}" font-size="15">{escape(name)}</text>'
            f'<rect x="253" y="{y}" width="{535 * value / maxval:.2f}" height="24" rx="2" fill="{colour}"/>'
            f'<text x="935" y="{y + 18}" text-anchor="end" font-size="15">{escape(label)}</text>'
        )
    save(f"figures/{code}.svg", svg(title, y + 44, "\n".join(body)))


def flame(role, d):
    # Frame-pointer unwinding sometimes repeats a frame many times. Consecutive
    # repeats are folded for display only. Widths always use the original n.
    count = Counter()
    tree = {}
    leaves = Counter()
    for frames, n in d["stacks"]:
        leaves[frames[-1]] += n
        path = ()
        node = tree
        for name in frames:
            if path and path[-1] == name:
                continue
            path = (*path, name)
            count[path] += n
            node = node.setdefault(name, {})
    total = sum(leaves.values())
    assert total == d["samples"]
    width = 920 / total
    depth = 14
    body = [
        '<text x="20" y="59" font-size="14">Roots below · Width counts samples · Consecutive repeats folded · First 14 frames</text>'
    ]

    def visit(node, path, x):
        for name in sorted(node, key=lambda k: -count[(*path, k)]):
            key = (*path, name)
            n = count[key]
            w = n * width
            y = 80 + (depth - len(key)) * 21
            color = (
                "#d4dce1"
                if name == "unresolved"
                else ("#fac16c", "#f2a371", "#f6d599")[len(key) % 3]
            )
            if w >= 1:
                body.append(
                    f'<rect x="{x:.2f}" y="{y}" width="{w - 0.3:.2f}" height="20" fill="{color}"><title>{escape(name)} · {n} samples</title></rect>'
                )
                limit = int((w - 7) / 7.4)
                if limit >= 4:
                    text = name if len(name) <= limit else name[: limit - 1] + "…"
                    body.append(
                        f'<text x="{x + 3:.2f}" y="{y + 15}" font-family="monospace" font-size="12">{escape(text)}</text>'
                    )
                if len(key) < depth:
                    visit(node[name], key, x)
            x += w

    visit(tree, (), 20)
    body.append(
        '<text x="20" y="403" font-size="14">Gray marks unresolved symbols. Frames narrower than 1 pixel are hidden. Open the SVG for tooltips.</text>'
    )
    save(
        f"figures/P01-{role}.svg",
        svg(f"P01 · Rank 0 {role} · {total:,} sampled stacks", 425, "\n".join(body)),
    )
    return leaves


def read_arm(code):
    d = load("first/" + code)
    assert d["crop"] == 384 and d["backend"] == "cueq" and d["rank"] == 0
    assert d["recycles"][12:17] == [0, 3, 1, 2, 2]
    return d


def span(pair):
    return pair[1] - pair[0]


def rank(code, step):
    t = load(f"first/{code}-timeline")[str(step)]["ranks"]
    assert [r["rank"] for r in t] == list(range(8))
    return t[0]


def setup(code, question):
    d = read_arm(code)
    assert d["stop"] == 244
    ctrl = read_arm("A1")
    mark = read_arm("M01")
    for x in (ctrl, mark):
        assert d["valid"] == x["valid"][:24] and d["recycles"] == x["recycles"][:24]
    assert d["dispatch"]["236"] == mark["dispatch"]["236"]
    w = "233-237"
    a, m, t = [x["windows"][w] for x in (ctrl, mark, d)]
    lo, hi = d["first"], d["last"]
    window = str(lo) if lo == hi else f"{lo}–{hi}"
    return f"""{question} The team resumed the full step-200 state on eight H100s with stock cuEq, crop 384, BF16 mixed precision and one loader worker per rank. {code} covers rank 0 in update window **{window}**. All eight ranks passed the prefix check through update 244. The reference runs A1 and M01 continued through 400.

Over 233–237, the longest rank took **{t:.3f} s** in {code}, {a:.3f} s in [A1](../exports/first/A1.json) without instrumentation and {m:.3f} s in [M01](../exports/first/M01.json) with markers. That gives {t - a:+.3f} s ({t / a - 1:+.1%}) versus A1 and {t / m - 1:+.2%} versus M01. These single comparisons across placements include run variance. They cannot isolate collector cost. These are host callback intervals, with no per-update GPU barrier.

Peak allocation per GPU was {d["peak"]:.3f} GiB versus {ctrl["peak"]:.3f} GiB in A1. Peak reservation was {d["reserved"]:.3f} versus {ctrl["reserved"]:.3f} GiB. These peaks cover different run lengths and exclude profiler host memory. Rank 0 logged the same {d["dispatch"]["236"]["_cueq_triangle_attn"]} cuEq attention and {d["dispatch"]["236"]["_cueq_triangle_mult"]} multiplication wrapper calls as M01 on 236. Wrapper counts alone cannot identify device dispatch."""


def sources(code):
    data = [
        ("window and dispatch", f"first/{code}"),
        ("rank timeline", f"first/{code}-timeline"),
    ]
    if code != "H01":
        data.append(("collector export", f"details/{code}"))
    refs = " · ".join(f"[{title}](../exports/{key}.json)" for title, key in data)
    return f"Evidence **{code}** · {refs}"


def cup():
    u = load("details/U01")
    s = load("S01")
    assert u["complete"] and s["rank"] == 0
    total = sum(u["counts"][k] for k in "KCM")
    assert u["joined"] == total and u["footer"]["dropped"] == 0
    rows = []
    for step in (236, 237):
        counts = s["issued_counts"][str(step)]
        phases = [p for p in s["issued_phases"] if p["step"] == step]
        expected = dict(
            K=counts["kernel"] + counts["nccl"],
            C=sum(counts[k] for k in ("DtoD", "DtoH", "HtoD")),
            M=counts["memset"],
            C_bytes=sum(
                p["bytes"] for p in phases if p["kind"] in ("DtoD", "DtoH", "HtoD")
            ),
            M_bytes=sum(p["bytes"] for p in phases if p["kind"] == "memset"),
        )
        assert expected == u["steps"]["u" + str(step)]
        assert counts["nccl"] == s["issued_counts"]["236"]["nccl"]
        rows.append(
            f"| {step} | {expected['K']:,} | {expected['C']:,} | {expected['C_bytes']:,} | {expected['M']:,} | {expected['M_bytes']:,} |"
        )
    assert u["tagged"] == sum(v[k] for v in u["steps"].values() for k in "KCM")
    tagged_bytes = sum(v["C_bytes"] for v in u["steps"].values())
    copy = u["bytes"]["C"]
    bars(
        "U01",
        "U01 · Phase coverage by activity type, updates 236–237",
        [
            (name, a / b, f"{a / b:.1%}")
            for name, a, b in [
                (
                    "Kernel launches",
                    sum(v["K"] for v in u["steps"].values()),
                    u["counts"]["K"],
                ),
                (
                    "Copy operations",
                    sum(v["C"] for v in u["steps"].values()),
                    u["counts"]["C"],
                ),
                ("Bytes copied", tagged_bytes, copy),
                ("Memsets", sum(v["M"] for v in u["steps"].values()), u["counts"]["M"]),
            ]
        ],
    )
    whole = []
    windows = [s["windows"][str(i)]["activity"] for i in (236, 237)]

    def aggregate(kinds, field):
        return sum(w[k][field] for k in kinds for w in windows)

    for code, label, kinds in [
        ("K", "Kernels including NCCL", ["kernel", "nccl"]),
        ("C", "Copies", ["HtoD", "DtoH", "DtoD"]),
        ("M", "Memsets", ["memset"]),
    ]:
        n = aggregate(kinds, "intersections")
        amount = aggregate(kinds, "bytes_started")
        assert n == u["counts"][code]
        assert amount == u["bytes"].get(code, 0)
        size = f"{amount:,}" if code != "K" else "—"
        whole.append(f"| {label} | {n:,} | {size} |")
    for key, kind in [(1, "HtoD"), (2, "DtoH"), (8, "DtoD")]:
        assert aggregate([kind], "bytes_started") == u["bytes"][f"copyKind{key}"]
    delays = []
    for k, name in (
        ("RK", "Runtime → kernel"),
        ("DK", "Driver → kernel"),
        ("RC", "Runtime → copy"),
        ("RM", "Runtime → memset"),
    ):
        v = u["api_entry_to_device_start_ns"][k]
        delays.append(
            f"| {name} | {v['n']:,} | {v['p50'] / 1000:,.3f} | {v['p95'] / 1000:,.3f} |"
        )
    return f"""Standalone CUPTI and Nsight Systems matched on **all kernel, copy and memset totals** across updates 236–237, but markers explained only {tagged_bytes / copy:.1%} of copied bytes.

{setup("U01", "Can separate captures reconcile GPU work at 236 and 237?")}

## Whole capture

Both exports give these totals for rank 0, including work outside phase tags.

| Activity | Records in each export | Bytes in each export |
|---|---:|---:|
{chr(10).join(whole)}

The copy totals also match by direction. Host to device accounted for {u["bytes"]["copyKind1"]:,} bytes, device to host for {u["bytes"]["copyKind2"]:,} and device to device for {u["bytes"]["copyKind8"]:,}. These are CUDA copy payloads, only one component of total memory traffic.

S01 counts activities intersecting each EMA-to-EMA window and bytes from operations that began within it. U01 counts records in its callback-bounded capture. An operation crossing a boundary could contribute two intersections. The observed agreement checks totals, without proving a one-to-one correspondence of individual events.

## Which launches have matching phase tags?

![Fraction covered by phase tags](../figures/U01.svg)

Each row shows matching values from [U01](../exports/details/U01.json) and [S01](../exports/S01.json). The join uses U01 external IDs and S01 innermost same-thread NVTX ranges at API entry. Kernel counts include {s["issued_counts"]["236"]["nccl"]} NCCL launches per update. Copy directions are combined. Untagged activity stays outside the comparison.

| Update | Kernels | Copies | Bytes copied | Memsets | Bytes set |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

There were only {u["steps"]["u237"]["K"] - u["steps"]["u236"]["K"]} more tagged launches at 237 even though rank 0 waited {span(rank("U01", 236)["wait"]) / 1000:.3f} s for input at 236 and {span(rank("U01", 237)["wait"]) / 1000:.3f} s at 237. Tagged copy volume fell by {u["steps"]["u236"]["C_bytes"] - u["steps"]["u237"]["C_bytes"]:,} bytes. Counts alone do not measure kernel duration. [S01](../results/S01.md) shows how much of the gap coincided with device activity.

## Coverage and latency

The standalone Activity API collector used CUDA 13.0 headers and CUPTI API version {u["version"][0]}. The initial Python binding was unavailable. The native collector flushed {u["footer"]["buffers"]} buffers with {u["footer"]["saved"]:,} payload bytes, zero drops, truncations or parse errors. S01 has no exported drop count. Both collectors depend on NVIDIA activity tracing.

Across U01, {u["counts"]["R"]:,} runtime and {u["counts"]["D"]:,} driver records were available. API correlation IDs linked all {total:,} GPU records ({u["counts"]["K"]:,} kernels, {u["counts"]["C"]:,} copies, {u["counts"]["M"]:,} memsets). The private stream index separates device, context and stream. Only {u["tagged"]:,} ({u["tagged"] / total:.1%}) GPU records had a phase. {copy - tagged_bytes:,} of {copy:,} copy bytes lacked a tag. Calls outside ranges and other issuing threads can escape phase attribution. Do not assign those bytes to triangles.

| API entry to device start | Records | p50 µs | p95 µs |
|---|---:|---:|---:|
{chr(10).join(delays)}

These delays include API execution and queued work. They overlap and cannot be summed into a time saving. To narrow the remaining gap, propagate phase context to autograd threads and repeat the byte reconciliation before testing a copy reduction.

{sources("U01")} · [Collector schema](../../../../../scripts/openbind/profiling/cupti.md)"""


def process():
    rows = read_arm("H01")["scheduler"]
    wall = {(x["step"], x["phase"]): x["wall_ms"] for x in rows}
    capture = load("first/H01-timeline")
    assert len(wall) == 8
    bars(
        "H01",
        "H01 · Rank 0 feature production and trainer wait, ms",
        [
            (f"{step} · {name}", wall[step, k], f"{wall[step, k]:,.1f}")
            for k, name in (
                ("create_all_features", "Loader features"),
                ("wait", "Trainer wait"),
            )
            for step in (236, 237)
        ],
    )
    table = []
    for x in rows:
        phase = {
            "create_all_features": "features",
            "_sync_and_average_grads": "sync and average",
        }.get(x["phase"], x["phase"])
        table.append(
            f"| {x['step']} | {x['role']} · {phase} | {x['wall_ms']:,.3f} | {x['cpu_ms']:,.3f} | {x['sched_wait_ms']:.3f} | {x['read_chars']:,} |"
        )
    a, b = rank("H01", 236), rank("H01", 237)
    assert all(
        abs(wall[s, "wait"] - span(r["wait"])) < 0.002 for s, r in [(236, a), (237, b)]
    )
    assert all(not x["read_bytes"] for x in rows)
    times = {r["phase"]: r for r in rows if r["step"] == 236}
    loader, trainer = times["create_all_features"], times["wait"]
    return f"""The rank 0 loader used {loader["cpu_ms"] / 1000:.3f} CPU seconds during {loader["wall_ms"] / 1000:.3f} seconds of feature work at 236 while the trainer waited {trainer["wall_ms"] / 1000:.3f} seconds and used only {trainer["cpu_ms"]:.0f} ms of CPU.

{setup("H01", "Was the trainer busy, blocked or waiting to be scheduled?")}

![Rank 0 producer and consumer wall times](../figures/H01.svg)

| Update | Rank 0 process and phase | Wall ms | CPU ms | Run queue ms | Read chars |
|---|---|---:|---:|---:|---:|
{chr(10).join(table)}

The figures come from process CPU clocks, monotonic wall time, Linux scheduler statistics and I/O counters sampled around phase boundaries. CPU time includes process threads and can exceed wall time. Run queue delay covers only the process leader. The trainer spent very little time runnable but unscheduled. Its long wait fits blocking on the next batch. All eight measured phases recorded zero storage read bytes. Read characters include buffered reads and probe traffic. Neither counter rules out filesystem or cache effects.

## Timing of the handoff

Relative to the earliest preceding batch-end callback, rank 0 started producing 236 at {a["worker"]["create_all_features"][0] / 1000:.3f} s. The multiple sequence alignment (MSA) stage took {span(a["worker"]["create_msa_features"]) / 1000:.3f} s and collation ended at {a["worker"]["collate"][1] / 1000:.3f} s. The trainer received input at {a["wait"][1] / 1000:.3f} s. Prefetch overlapped earlier updates, so the full loader duration cannot be recovered from 236.

Rank {capture["236"]["late"]} reached the first gradient reduction last at 236, {capture["236"]["skew"] / 1000:.3f} s after the earliest peer. At 237 rank 0 had finished collation {-b["worker"]["collate"][1] / 1000:.3f} s before the boundary. Rank {capture["237"]["late"]} was last and the spread was {capture["237"]["skew"] / 1000:.3f} s. A matched replay that supplies the same features on time should cut the 236 wait and narrow this spread. If the spread persists, look for later compute skew.

{sources("H01")} · [Separate on-CPU samples](../results/P01.md)"""


def perf():
    d = load("details/P01")
    stats = []
    leaf = []
    for role in ("trainer", "worker"):
        data = d[role]
        l = flame(role, data)
        n = data["samples"]
        top = ", ".join(
            f"`{k}` ({v:,})" for k, v in l.most_common(4) if k != "unresolved"
        )
        leaf.append(
            f"**{role.capitalize()}** had {l['unresolved']:,} unresolved leaves ({l['unresolved'] / n:.1%}). The leading named leaves were {top}."
        )
    for key, title in (
        ("task-clock", "Task clock (ms)"),
        ("context-switches", "Context switches"),
        ("cpu-migrations", "CPU migrations"),
        ("page-faults", "Page faults"),
        ("cycles", "Cycles"),
        ("instructions", "Instructions"),
        ("cache-misses", "Cache misses"),
    ):
        values = [d[r]["stats"][key] for r in ("trainer", "worker")]
        assert all(p == 100 for _, p in values)
        stats.append(
            f"| {title} | "
            + " | ".join(
                f"{v:,.2f}" if key == "task-clock" else f"{v:,.0f}" for v, _ in values
            )
            + " |"
        )
    for key, title in (("samples", "Parsed stacks"), ("lost", "Lost samples")):
        stats.append(f"| {title} | {d['trainer'][key]:,} | {d['worker'][key]:,} |")
    return f"""The rank 0 loader incurred {d["worker"]["stats"]["page-faults"][0]:,.0f} page faults. Samples frequently landed in memory movement and page clearing during updates 232–238.

{setup("P01", "Which code was on CPU while the loader and trainer worked?")}

## Process counters and samples

Linux perf attached separately to the rank 0 trainer and loader with inheritance disabled. The trainer capture began after update 231 and ended after 238. The worker capture spanned fetches 232 through 238, including collation. Prefetch makes these different wall intervals. The initial worker PATH lacked perf. A private binary passed the smoke check before collection.

| Event | Trainer | Loader |
|---|---:|---:|
{chr(10).join(stats)}

All exported counters reported 100% running time. The 49 Hz CPU clock samples used frame-pointer call graphs. Counts include only stacks parsed from the saved report. Symbol sanitization and incomplete unwinding reduce attribution. Open each figure for tooltips. Width counts samples and horizontal position groups callers.

![Trainer flame graph](../figures/P01-trainer.svg)

{leaf[0]}

![Loader flame graph](../figures/P01-worker.svg)

{leaf[1]}

The worker took {span(rank("P01", 236)["worker"]["create_msa_features"]) / 1000:.3f} s to prepare multiple sequence alignment (MSA) features on 236. The trainer waited {span(rank("P01", 236)["wait"]) / 1000:.3f} s for that batch. Whole-window samples cannot assign the faults to one step or distinguish major from minor faults. Page faults and cache misses alone do not establish storage stalls. [H01](../results/H01.md) measures CPU time and scheduler waits separately. Test the memory-traffic explanation by replaying the same feature draw and comparing per-stage faults, bytes and CPU time.

{sources("P01")}"""


def torch_ops():
    ops = load("details/T01")
    top = sorted(
        (k for k in ops if k.startswith("aten::")), key=lambda k: -ops[k]["self_cuda"]
    )[:6]
    assert top[0] == "aten::copy_"
    dist = [
        (name, ops[name]["self_cuda"], f"{ops[name]['self_cuda']:.3f}") for name in top
    ]
    bars("T01", "T01 · Rank 0 self CUDA time by ATen operator, ms", dist)
    table = []
    for k in top + [
        "aten::native_layer_norm_backward",
        "aten::item",
        "aten::_local_scalar_dense",
        "cudaLaunchKernel",
        "cudaStreamSynchronize",
        "u236/r0/c-1/grad/wait",
    ]:
        row = ops[k]
        table.append(
            f"| `{k}` | {row['calls']:,} | "
            + " | ".join(
                f"{row[x]:,.3f}" for x in ("self_cpu", "cpu", "self_cuda", "cuda")
            )
            + " |"
        )
    first = read_arm("T01")
    ctrl = read_arm("A1")
    small = load("S01")["issued_counts"]["236"]["small_DtoH_in_averaging"]
    delta = first["cumulative"][16] - first["cumulative"][15]
    return f"""The rank 0 trainer spent {ops["u236/r0/c-1/grad/wait"]["cpu"] / 1000:.3f} s in the input wait at 236, and synchronous trace export and table rendering disrupted 237.

{setup("T01", "Which operators generated the device work?")}

The profiler ran in training mode for update 236 only. The 236 host window was {first["windows"]["236-236"]:.3f} s versus {ctrl["windows"]["236-236"]:.3f} s in A1. The callback then stopped the profiler, exported the Chrome trace and rendered four tables before the trainer could proceed. The cumulative longest-rank clock jumped {delta:.3f} s at 237. That increment includes normal work and cannot isolate rendering. Use 233–237 above to see the disruption. Exclude this run from speed estimates.

## Selected operators at 236

![ATen operators by self CUDA time](../figures/T01.svg)

| Operator or range | Calls | Self CPU ms | Inclusive CPU ms | Self CUDA ms | Inclusive CUDA ms |
|---|---:|---:|---:|---:|---:|
{chr(10).join(table)}

The table converts rounded profiler output to milliseconds. CPU ranges include waiting. CUDA entries describe attributed device work and can overlap. Nested operators such as `item` and `_local_scalar_dense` share work. The chart excludes nested phase ranges. No separate event-loss count, per-operator shape grouping or stack collection is available in this pass.

Copies lead among the exported ATen self CUDA entries. A copy operator can issue a conversion kernel, and its call count does not equal the number of CUDA memcpy records. The scalar reads are consistent with several callers, including the parameter participation check in `grad_manager.py`. [S01](../results/S01.md) narrows the scope to {small:,} small device-to-host copies during averaging at 236. Test the branch by matching each scalar launch to its source and measuring only time exposed on the last rank. Use a shorter capture or defer rendering before repeating this comparison.

{sources("T01")} · [Activity record comparison](../results/U01.md)"""


def build():
    notes = {"U01": cup(), "T01": torch_ops(), "H01": process(), "P01": perf()}
    titles = {
        "U01": "CUPTI launch reconciliation",
        "T01": "PyTorch operator attribution",
        "H01": "Loader CPU and scheduling",
        "P01": "Linux perf process samples",
    }
    rebuild = "\n\n## Rebuild from saved exports\n\nRun `python3 scripts/openbind/profiling/host_reports.py` at the repository root. The generator reads the linked JSON exports and requires only Python’s standard library."
    for code, body in notes.items():
        save(f"results/{code}.md", f"# {code} · {titles[code]}\n\n{body}" + rebuild)
    for name, title, codes in [
        ("cupti", "CUPTI and Nsight Systems on H100", ["U01"]),
        ("perf", "CPU work and blocking on H100", ["H01", "P01"]),
        ("torch", "PyTorch profiler on H100", ["T01"]),
    ]:
        index = " · ".join(f"[{c} · {titles[c]}](../results/{c}.md)" for c in codes)
        body = "\n\n".join(
            f"## {c} · {titles[c]}\n\n" + notes[c].replace("\n## ", "\n### ")
            for c in codes
        )
        save(f"reports/{name}.md", f"# {title}\n\n{index}\n\n{body}" + rebuild)
    for page in list((root / "results").glob("[UTHP]01.md")) + [
        root / "reports" / f"{n}.md" for n in ("perf", "torch", "cupti")
    ]:
        for url in re.findall(r"\]\(([^)]+)\)", page.read_text()):
            if not (page.parent / url).is_file():
                raise ValueError(f"Missing {url}")


if __name__ == "__main__":
    build()
