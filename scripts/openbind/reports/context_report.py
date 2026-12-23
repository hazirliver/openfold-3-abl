"""Cross-check capture dimensions, activity sampling and stream dependencies."""

# ruff: noqa: E501
import json
from statistics import mean, median

from plots import BLUE, ORANGE, ROOT, TEAL, bar


def load(name):
    return json.loads((ROOT / "exports" / (name + ".json")).read_text())


def write(path, body):
    (ROOT / (path + ".md")).write_text(body.strip() + "\n")


def dimensions():
    s = load("dims")
    t = load("panel/M01-timeline")
    assert all(a.items() <= b.items() for a, b in zip(s["S01"], s["S06"], strict=True))
    for code, rs in s.items():
        valid = load("panel/" + code)["valid"]
        for u in rs[0]:
            assert sum(r[u]["counts"]["token_mask"] for r in rs) == valid[int(u) - 221]
    rows = []
    graph = []
    for full in [True, False]:
        d = [
            (u, t[u]["ranks"][i])
            for i, vals in enumerate(s["S06"])
            for u, x in vals.items()
            if (x["dims"]["msa"][0] == 16384) == full
        ]
        ms = mean(
            r["worker"]["create_msa_features"][1]
            - r["worker"]["create_msa_features"][0]
            for u, r in d
        )
        last = sum(t[u]["late"] == r["rank"] for u, r in d)
        name = "16,384" if full else "Below 16,384"
        rows.append(
            f"| {name} | {len(d)} | {ms:,.1f} | {last} | {100 * last / len(d):.1f}% |"
        )
        graph.append((name + " rows", ms, ORANGE if full else BLUE))
    bar(
        "depth",
        "Larger alignment tensors often preceded late arrivals",
        "Mean MSA service per loader draw   /   872 rank observations in 109 updates",
        graph,
        "ms",
        1,
    )
    draws = []
    for code, u, i in [
        ("S01", 236, 0),
        ("S01", 237, 0),
        ("S01", 242, 2),
        ("S06", 329, 7),
        ("S04", 244, 2),
        ("S05", 244, 2),
    ]:
        r = s[code][i][str(u)]
        draws.append(
            f"| {code} | {u} | {i} | {r['counts']['token_mask']} | {r['counts']['atom_mask']:,} | {r['chains']} | {r['dims']['msa'][0]:,} |"
        )
    write(
        "reports/draws",
        f"""# How input dimensions changed the work

The largest alignment tensors accounted for 197 of 872 draws and 61 of 109 last arrivals at the first gradient reduction.

![Service time by alignment size](../figures/depth.svg)

| Alignment rows | Draws | Mean MSA ms | Last arrivals | Last per draw |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

We joined the [S06 loader dimensions](../exports/dims.json) to [M01 timing](../exports/panel/M01-timeline.json) by step and rank across 221–329. Both runs used the same audited 384-token replay on eight ranks. S01 reproduced the same exported dimensions and counts on all 192 overlapping draws through 244. M01 lacks its own shape log. We assume the replay preserved these dimensions. Worker service includes prefetched work, so it can exceed exposed wait. Variation in chain count, template content, cache state and preprocessing also matters. Observations within each update compete for last place and share resources.

| Capture | Step | Rank | Valid tokens | Atoms | Chain IDs | MSA rows |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(draws)}

MSA rows are the pre-collation tensor dimension. Source depth before selection and the number of distinct sequences are unknown. Counts of distinct chain IDs can include padding. All observed template tensors have four slots. The masks needed to distinguish filled slots were absent from this export. At 244 the atom count on rank 2 more than doubled from 640 to 768. The atom-pair grid would grow by {(14388 / 6826) ** 2:.2f}× if dense. This helps explain [L03](../results/L03.md) and [L04](../results/L04.md), although the two crops reach their run maxima at different times.

Run `samples.py` with S01, S04, S05 and S06 attempt directories on a worker. Rebuild with `python3 scripts/openbind/reports/context_report.py`. [Input study](input.md) · [Memory](memory.md)""",
    )


def torch_detail(context):
    d = load("details/T02")
    rows = []
    times = []
    for k, r in d.items():
        ordinary = median(r["ordinary"])
        times.extend(
            [
                (k + " ordinary", ordinary, TEAL),
                (k + " profiled", r["instrumented"], BLUE),
            ]
        )
        for op, shapes, count, own, total in r["operators"][:4]:
            shape = next((x for x in shapes if x), [])
            rows.append(
                f"| {k} | {op} | {' × '.join(map(str, shape)) or 'list or scalar'} | {count} | {own:.1f} | {total:.1f} |"
            )
    bar(
        "T02",
        "Profiled calls can take longer",
        "768 tokens   /   one H100   /   forward and backward with a final fence",
        times,
        "ms",
    )
    stacks = context["stacks"]
    write(
        "results/T02",
        f"""# T02 · Shapes and Python stacks at 768 tokens

Seven attention copies accounted for 1.493 ms of device time in the isolated cuEq call.

![Shape instrumentation](../figures/T02.svg)

Which tensors moved? [K02](K02.md) supplied rank 0 arguments and incoming gradients at update 236. A single H100 reran the stock forward and backward, checked forward equality and repeated gradients, and collected PyTorch input shapes and stacks on one call after warmup. The chart compares the median of five ordinary synchronized calls with one profiled invocation. It excludes profiler setup and export. A noisy single observation cannot estimate distributed overhead.

| Call | ATen operator | First nonempty shape | Calls | Self CUDA µs | Inclusive CUDA µs |
|---|---|---|---:|---:|---:|
{chr(10).join(rows)}

Contiguous, clone and copy are nested. Adding their inclusive times would triple count the copy. The table selects ATen groups by inclusive device time and omits custom kernels. [N02](N02.md) covers the much larger attention backward kernel.

PyTorch reported no populated key-average stacks. The Chrome trace recorded {stacks["attention"]["python"]:,} attention and {stacks["multiply"]["python"]:,} multiplication Python events. Representative frames include `isolate.py → call → _cueq_triangle_attn → triangle_attention` and the `_cueq_triangle_mult` adapter. Frame presence does not assign each copy to a Python line.

The original K02 capture used the private campaign checkout with REPLAY_TOOLS set to its staged profiling directory. The command was `sbatch scripts/openbind/profiling/torch_detail.sbatch "$CASE"` for that capture. Rebuild with `python3 scripts/openbind/reports/context_report.py`. [Operators and timings](../exports/details/T02.json) · [Frames](../exports/context.json) · [Full-step trace](T01.md)""",
    )


def telemetry(context):
    rows = []
    for k, d in sorted(context["telemetry"].items()):
        sm, mem, temp, power, limit, used, util = d["means"]
        rows.append(
            f"| {k} | {d['devices']} | {d['samples']:,} | {util:.1f} | {sm:.0f} | {mem:.0f} | {temp:.1f} | {power:.1f} | {used / 1024:.1f} |"
        )
    return """## Activity samples across diagnostics

Rank 0 sampled visible devices every two seconds from process launch, including startup and export. Each row averages valid device observations across the whole diagnostic. GPU % is the NVIDIA sampled utilization reading. These numbers have different boundaries from the Nsight union. Memory clock and used GiB cannot establish HBM throughput. The constant configured power ceiling was 700 W. Sparse samples cannot exclude transient throttling or other contention. The early passes and clean controls lack these continuous samples.

| ID | GPUs | Samples | GPU % | SM MHz | Memory MHz | °C | W | GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(rows)


def system(context):
    edges = {}
    for line in (ROOT / "exports/events.jsonl").read_text().splitlines():
        edges.update(json.loads(line))
    assert len(edges) == 7
    for k, updates in edges.items():
        for u, counts in updates.items():
            calls = context["streams"][k]["steps"][u]
            assert (
                sum(v for a, v in calls.items() if a.startswith("cudaStreamWaitEvent"))
                == sum(counts.values()) - counts["sentinel"]
                == 4408
            )
            assert counts["sentinel"] == sum(
                v for a, v in calls.items() if a.startswith("cudaStreamSynchronize")
            )
            if k != "S07":
                assert (
                    counts["primary to aux"] == 4393 and counts["aux to primary"] == 1
                )
    graph = []
    rows = []
    for k, u in [
        ("S01", 236),
        ("S01", 237),
        ("S07", 236),
        ("S04", 236),
        ("S05", 236),
        ("S06", 322),
    ]:
        r = load(k)["windows"][str(u)]
        a = r["activity"]
        gap = r["launch_gaps_including_edges"]["max_ms"]
        graph.append((f"{k}   /   {u}", gap, ORANGE if gap > 1000 else BLUE))
        rows.append(
            f"| {k} | {u} | {gap:,.1f} | {r['longest_gpu_gaps'][0]['duration_ms']:,.1f} | {a['HtoD']['busy_ms']:.1f} | {a['DtoD']['busy_ms']:.1f} | {a['DtoH']['busy_ms']:.1f} | {r['nccl_without_other_activity_ms']:,.1f} |"
        )
    bar(
        "launch",
        "Longest interval between CUDA submissions",
        "One traced rank   /   includes window edges   /   no sum across ranks",
        graph,
        "ms",
        1,
    )
    payload = context["payload"]
    assert [r["bytes"] for r in payload] == [8, 0, 8, 0, 33176, 0, 1473175152]
    write(
        "reports/system",
        f"""# CUDA submissions, dependencies and device samples

The gradient buffer contained 1,473,175,152 bytes per rank on update 236. Rank 0 spent more than six seconds without CUDA submissions before it could use that buffer.

![Largest submission gaps](../figures/launch.svg)

| Trace | Step | Launch gap | GPU gap | HtoD | DtoD | DtoH | NCCL alone |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

All values are ms. Gaps are maxima. Each copy column is the interval union for that direction. The final column excludes overlap with all other recorded work. The two gaps can coincide, and the columns cannot be added. S07 is rank 1 in a separate run. The rest trace rank 0. See [Nsight Systems](nsys.md) for timing disturbance.

## What crossed the reduction boundary?

Rank 0’s [T01](../results/T01.md) Chrome metadata contains a broadcast of one 64-bit integer, then three barrier and all-reduce pairs on an eight-rank group. The reductions carried 1 and 4,147 signed 64-bit integers (8 and 33,176 bytes) and 368,293,788 FP32 values (1,473,175,152 bytes). The order agrees with the three [M01 reduction ranges](communication.md). The metadata gives logical input sizes. NCCL can use multiple kernels or combine work, and barrier metadata reports zero elements. Actual packets, link bandwidth and sequence numbers on peers remain unknown. T01's export delayed the next step, so its timing is excluded.

## Which streams depended on each other?

Each of the 34 traced updates issued 4,408 runtime stream waits. Joining event records to synchronization activity on process, device, context, event and event synchronization ID yielded the same pattern on all 29 rank 0 updates.

| Event source → waiting stream | Waits per update |
|---|---:|
| Most kernels → auxiliary kernel stream | 4,393 |
| Auxiliary → most kernels | 1 |
| Most kernels → stream without kernels | 7 |
| Stream without kernels → most kernels | 7 |

The primary stream carries the most kernel launches. Event ordering alone cannot establish how long a dependent kernel waited. Records with both event IDs set to the unsigned 32-bit maximum were excluded. Their counts match stream synchronization API calls, including 8,426 at S01 update 236. The S07 synchronization rows reported device 0 while events and kernels reported device 1. We kept these 22,040 waits unresolved under the strict join. Source and target streams may have additional dependencies outside the capture.

{telemetry(context)}

[Measurements](../exports/context.json) · [Event matches](../exports/events.jsonl) · [Utilization and HBM](utilization.md) · [PyTorch shapes and stacks](../results/T02.md)

The original worker used the private `context_stats.py` helper. With the archived campaign directory, extract stream dependencies using `python3 scripts/openbind/analysis/edges.py "$C"`. Rebuild with `python3 scripts/openbind/reports/context_report.py`.""",
    )


if __name__ == "__main__":
    context = load("context")
    torch_detail(context)
    dimensions()
    system(context)
