"""Generate synthesis, report index and ledger from validated public measurements."""

# ruff: noqa: E501
import csv
import json
from statistics import mean

from plots import BLUE, ROOT, TEAL, bar


def read(key):
    return json.loads((ROOT / "exports" / (key + ".json")).read_text())


def linked(path):
    title = path.read_text().splitlines()[0].removeprefix("# ")
    return f"- [{title}]({path.relative_to(ROOT)})"


def index(resources):
    runs = resources["attempts"]
    total = clean = 0
    with (ROOT / "run-index.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "id",
                "state",
                "outcome",
                "seconds",
                "gpus",
                "gpu_hours",
                "backend",
                "crop",
                "mode",
                "first",
                "last",
                "stop",
                "detail_rank",
                "result",
            ]
        )
        for k, r in sorted(runs.items()):
            file = ROOT / "exports/panel" / (k + ".json")
            x = read("panel/" + k) if file.exists() else {}
            if x.get("mode") == "off":
                x = {**x, "first": 221, "last": 400, "rank": "all"}
            elif k.startswith("N") and len(k) == 3 or k == "T02":
                case = "K02" if k == "T02" else "K" + k[1:]
                x = read("panel/" + case)
                x = dict(
                    backend=x["backend"],
                    crop=x["crop"],
                    mode="isolated",
                    first=236,
                    last=236,
                    rank="captured 0",
                )
            elif k == "I01":
                x = dict(
                    backend="cpu", crop=384, mode="loader", first=201, last=242, rank=0
                )
            hours = r["gpus"] * r["seconds"] / 3600
            total += hours
            if x.get("mode") == "off":
                clean += hours
            status = (
                "verified"
                if r["state"] == "COMPLETED"
                else "failed"
                if r["state"] == "FAILED"
                else "cancelled"
            )
            if x.get("stop", 400) < 400:
                status = "partial-verified"
            stem = "R01-R02" if k in ("R01", "R02") else k
            path = ROOT / "results" / (stem + ".md")
            w.writerow(
                [
                    k,
                    r["state"],
                    status,
                    r["seconds"],
                    r["gpus"],
                    f"{hours:.6f}",
                    *[
                        x.get(a, "")
                        for a in (
                            "backend",
                            "crop",
                            "mode",
                            "first",
                            "last",
                            "stop",
                            "rank",
                        )
                    ],
                    str(path.relative_to(ROOT))
                    if path.exists()
                    else "reports/evidence.md",
                ]
            )
    return total, clean


def evidence(resources, total, clean):
    runs = resources["attempts"]
    cleanrows = [r for k, r in runs.items() if len(k) == 2 and k[0] in "ABCDEF"]
    assert len(cleanrows) == 15 and all(
        r["gpus"] == 8 and r["state"] == "COMPLETED" for r in cleanrows
    )
    before = [r["before_ranks_s"] for r in cleanrows]
    after = [r["after_ranks_s"] for r in cleanrows]
    size = [r["checkpoint"]["bytes"] / 2**30 for r in cleanrows]
    rss = [r["task_maxrss_kib"] / 2**20 for r in cleanrows if "task_maxrss_kib" in r]
    task = [runs[k]["task_maxrss_kib"] / 2**20 for k in ("R01", "R02")]
    assert all(r["ordered"] for r in resources["matched"].values())
    assert (
        resources["historical"]["D1"]["shared"] == 0
        and resources["historical"]["E1"]["ordered"]
    )
    bar(
        "budget",
        "Allocated H100 hours",
        "Slurm allocation duration × allocated devices   /   queue time excluded",
        [
            ("Clean 15 restarts", clean, TEAL),
            ("All other allocations", total - clean, BLUE),
        ],
        "h",
    )
    body = f"""# Evidence, resource use and recovery

The investigation used **{total:.2f} H100-hours** including failed attempts, smoke checks and isolated replays. Clean controls accounted for {clean:.2f}. The initial estimate was 82 hours for controls. Partial diagnostics limited the additional cost to {total - clean:.2f} hours. Each training allocation used one eight-GPU node. CPU-only work adds zero H100-hours.

![Allocation time](../figures/budget.svg)

## What was verified?

The staged pilot regenerated its reference report against the three CPU audits. The parent checkpoint digest matched, with all eight epoch-1 replay sidecars present. The isolated campaign source used upstream `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569` plus the checked local pilot helpers, including missing untracked helpers. Runtime and data checksums were checked on workers. The original parent, historical comparisons and validator code were left in place. All full controls resumed the local step-200 checkpoint with optimizer, EMA, scheduler and replay state, seed 42 and epoch length 1,600. They used eight native Slurm ranks, one H100 each, one crop and one nonpersistent loader worker per rank, no accumulation beyond one batch, 32 diffusion samples, sampled recycles, BF16 mixed precision, high FP32 matmul and Torch 2.10.0+cu128.

Each full control passed the stock checks, including the full checkpoint comparison and CPU audit. Warmup was 201–220. Only updates 221–400 count for throughput. Each timed run contributed 1,440 draws. M01 ran through 400 with markers and is excluded from controls. Diagnostics stopping earlier checked only their observed prefixes. No training optimization was applied or convergence claim tested.

Slurm recorded {min(before)}–{max(before)} s before the eight-rank step across clean runs, including staging, runtime unpack and configuration. After rank exit it recorded {min(after)}–{max(after)} s for summary, checkpoint checks and audit. Final checkpoints held about {max(size):.2f} GiB each. Rank execution includes restoration, startup, 200 updates, checkpoint writing and shutdown. Filesystem modification times do not isolate write duration. Each control note gives the first update and finer log boundaries. Task MaxRSS ranged from {min(rss):.1f} to {max(rss):.1f} GiB, with {task[0]:.1f} and {task[1]:.1f} GiB in R01 and R02. This sampled per-task accounting cannot establish total node pressure or peak queue memory.

All matched controls used the same ordered GPU identities within each group, as did R01/R02 and L03/L04. The historical 640 allocation shared no GPU identities with D1 despite a reused scheduler label. The historical 768 allocation matched E1 in all eight positions. Limits were 700 W. Caches under scratch were fresh per job. Filesystem caches, background traffic, thermal transients and NUMA page locality were uncontrolled. Core binding alone cannot prove local memory access.

## Failures and retained attempts

| Evidence | Outcome and recovery |
|---|---|
| smoke1–3 | The first test rejected a dedicated NCCL tracing option and could not import the Python CUPTI binding. CUDA/NVTX/OSRT capture succeeded. A compiled process-local collector passed its separate smoke test. |
| S01 | The original job failed after capture during path resolution for the audit. The recheck passed all 352 observed crops. The launcher now resolves relative audit locations. |
| perf1–2 | The worker lacked the executable on PATH and the first private binary lacked libraries. The second test succeeded after staging the dependencies. A dependent submission was cancelled and replaced by P01. |
| early-read | An extraction began before its counter CSV was complete. The completed export parsed successfully. |
| L01–04 | Short history missed the earlier peak. The first L03 reverse replay confused requested and rounded sizes. The retry tracked addresses, retained the failed output and reproduced the high-water mark. L04's earlier high predates its retained window. |
| dims-error | M01 lacked per-draw shapes. The dimension analysis uses audited S01/S06 replays with the limitation stated. |
| Resource export | Early-stop rank metrics retain a partial suffix. The first placement check missed them. The corrected extractor confirmed all eight ordered identities for both diagnostic pairs. |
| Event joins | Sentinel event IDs could masquerade as waits. The corrected join reconciles runtime counts and retains the rank 1 device mismatch as unresolved. |
| T01–02 | Synchronous trace export distorted the next update. Shape and stack collection moved to isolated replay. Key-average stacks were empty, while Python frames remained in Chrome. |
| Scope | No direct distributed HBM counters, per-link NCCL traffic, complete allocation ownership, exact template occupancy, physical storage latency or fully resolved autograd attribution. Nsight event drops are unknown. No collector result replaces uninstrumented timing. |

## Evidence map

The [run index](../run-index.csv) uses the timed bounds for clean controls, detailed marker bounds for diagnostics and original call steps for isolated replays. It covers GPU allocations and named supporting jobs. The [resource export](../exports/resources.json) retains allocation and rank-step totals. [The ledger](../ledger.csv) is chronological. The early C01 planning alias became A1. Private job IDs, node labels and paths are excluded. Use the public ID with the private artifacts-final mapping and jobs registry. Raw artifacts are not distributed with this report. The final checksum receipt is stored with the portable results after verification. No independent backup or retention guarantee was established. A quota utility was unavailable.

See the [reproduction guide](../../../../../scripts/openbind/profiling/README.md). Every individual report identifies its window or links the source replay. Relative times use monotonic clocks within one node. The panel directory includes the shared timelines and ready-batch measurements. The first directory keeps distinct initial exports used by the independent check.
"""
    (ROOT / "reports/evidence.md").write_text(body)


def build_index():
    lines = [
        "# H100 report index",
        "",
        "[Run catalogue](RUNS.md) · [Illustrated guide](README.md) · [GPU profiles](gpu.md) · [Detailed synthesis](methods.md) · [Run index](run-index.csv) · [Counter CSV](exports/counters.csv) · [Allocation accounting](exports/resources.json) · [Reproduction guide](../../../../scripts/openbind/profiling/README.md)",
        "",
        "## Reports",
        "",
    ]
    lines.extend(linked(p) for p in sorted((ROOT / "reports").glob("*.md")))
    lines += ["", linked(ROOT / "second-reader.md"), linked(ROOT / "independent.md")]
    for label, pattern in [
        ("Clean timing and paired comparisons", "ABCDEF"),
        ("Loader, host, communication and activity", "IMRHTPUS"),
        ("Memory and isolated calls", "LKN"),
    ]:
        lines += ["", "## " + label, ""]
        lines.extend(
            linked(p)
            for p in sorted((ROOT / "results").glob("*.md"))
            if p.stem[0] in pattern
        )
    (ROOT / "index.md").write_text("\n".join(lines) + "\n")


def main():
    resources = read("resources")
    total, clean = index(resources)
    evidence(resources, total, clean)
    receipt = read("archive")
    assert receipt["mismatches"] == 0 and len(receipt["sha256"]) == 64
    archive_summary = f"{receipt['files']:,} regular files ({receipt['bytes'] / 2**30:.2f} GiB) and {receipt['links']:,} symbolic links"
    build_index()
    stats = read("comparisons")["stats"]
    native, triton, wide = [stats[k] for k in ("native", "triton", "768")]
    t = read("panel/M01-timeline")

    def exposed(f):
        values = []
        for u in t.values():
            r = u["ranks"][u["late"]]
            a, b = r["wait"]
            c, d = r["worker"][f]
            values.append(max(0, min(b, d) - max(a, c)))
        return mean(values)

    windows = read("S05")["windows"].values()
    solo = mean(
        sum(e["solo_ms"] for e in r["kernel_targets"] if e["id"] == "dabd9d319cd87048")
        for r in windows
    )
    wall = mean(r["wall_ms"] for r in windows)
    baseline = read("first/M01")["timed_seconds"] / 0.18
    model = read("model")
    budgets = []
    for name, f in [
        ("MSA", "create_msa_features"),
        ("Structure", "create_structure_features"),
    ]:
        d = model[f]
        budgets.append(
            f"| {name} 384 | {exposed(f):,.0f} | {d['10']:.0f}–{d['25']:.0f} | {d['100']:,.0f} | {baseline / (baseline - d['100']):.2f}× |"
        )
    budgets.append(
        f"| Attention backward 768 | {solo:,.0f} | {solo * 0.10:.0f}–{solo * 0.25:.0f} | {solo:,.0f} | {wall / (wall - solo):.2f}× |"
    )
    observed = []
    for c in (384, 640, 768):
        arms = [
            r
            for p in sorted((ROOT / "exports/panel").glob("??.json"))
            if (r := json.loads(p.read_text()))["backend"] == "cueq" and r["crop"] == c
        ]
        assert len(arms) == 3
        r = sorted(arms, key=lambda a: a["timed_seconds"])[1]
        observed.append(
            f"| {c} | {r['seconds_per_update']:.3f} | {r['crops_per_second']:.3f} | {r['tokens_per_second']:.1f} | {r['p50_max_rank_seconds']:.2f} / {r['p95_max_rank_seconds']:.2f} | {r['peak']:.2f} | {100 * (1 - sum(r['valid']) / (1440 * c)):.1f}% |"
        )
    text = f"""# Detailed findings and methods

[Start with the illustrated guide](README.md) · Updates 236 and 237 are the 16th and 17th timed batches after warm-up.

Rank 0 waited **7.59 seconds for input at update 236 and 0.15 seconds at 237** in the marked 384-token rerun. Both used two recycles. The loader was still preparing the multiple sequence alignment (MSA) at 236. At 237 it had finished collation more than three seconds early. **Test faster MSA preparation first.** A 20% cut in service time projects 651 ms per update, about 10% of elapsed time. That saving remains unmeasured.

[Download interactive ZIP](visuals/H100-offline.zip) · [Visual briefing](visuals/H100-profiling.pdf) · [Download the guide figures](visuals/H100-plots.zip) · [Report index](index.md)

Extract the ZIP and open **H100-profiling.html** in a browser to search the CPU flamegraphs, filter 269 kernel measurements and explore all 76 figures offline. [HTML source](visuals/H100-profiling.html) · [Counter CSV](exports/counters.csv)

![Aligned host timeline](figures/ranks.svg)

The [pilot](second-reader.md) took 14.99 and 4.79 seconds. [M01](results/M01.md) took 12.63 and 5.12 seconds. Rank 0 reached the first gradient reduction 8.13 seconds after its earliest peer at 236. Across 180 updates, the last rank had the longest input wait 117 times. The delayed rank changed. A peer can spend seconds in NCCL waiting for a late trainer. [Communication](reports/communication.md) and [payload evidence](reports/system.md) explain why a long collective is weak evidence of a slow interconnect.

![Host phases on the latest rank](figures/phases.svg)

The selected rank changes by update, so the bars total 6,753 ms versus 6,747 ms on the synchronized window. Unmarked host time is 335 ms. The [paired ready-batch test](results/R01-R02.md) cut 24 timed updates from 163.51 to 108.10 seconds. Preparing those batches took 105 seconds outside the timer. Including it made the diagnostic 49.59 seconds slower. Earlier delivery can matter, but moving work outside the window overstates the benefit.

## Where cuEq saved time

Across three ordered-GPU comparisons per backend, **cuEq throughput rose {native["median"]:.2f}% over native** ({native["low"]:.2f}–{native["high"]:.2f}%) and **{triton["median"]:.2f}% over stock Triton** ({triton["low"]:.2f}–{triton["high"]:.2f}%) at 384. The 83 updates with two or three recycles contributed {native["high_recycles"]:.1f} of {native["seconds"]:.1f} seconds mean savings versus native. Host intervals can shift across boundaries. [Clean controls](reports/controls.md) give all 15 restarts and nine ratios.

[Five-update rank 0 traces](reports/nsys.md) showed 2,167 ms less GPU work per update than native. Attention groups accounted for 1,177 ms and multiplication 517 ms. Explicit copies barely changed. The unassigned difference was 597 ms and NCCL moved in the opposite direction. Recomputed kernels saved 487 ms within those categories. Against stock Triton, which retains native training multiplication, the corresponding attention and multiplication differences were 139 and 513 ms. GPU work includes overlap and cannot be added to host savings.

## The 640 and 768 tie disappeared

On identical ordered GPUs within each pair, 768 took **{wide["median"]:.1f}% longer** ({wide["low"]:.1f}–{wide["high"]:.1f}%). Low-recycle and high-recycle updates added {wide["seconds"] - wide["high_recycles"]:.1f} and {wide["high_recycles"]:.1f} seconds on average. The historical 640 run was unusually slow. D1 shared no GPU identities with that run. The original cause remains unresolved.

![Crops and recycles](figures/recycles.svg)

| cuEq crop | s/update | Crops/s | Valid tokens/s | p50 / p95 s | Peak GiB/GPU | Padding |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(observed)}

Each row is the median-duration restart. Eight ranks resumed the verified OpenBind-0 step-200 state, warmed through 220 and timed 221–400. Rates use the longest rank’s whole interval. Cadence percentiles use individual host intervals. Same inputs and seed limit generalization. The ranges above span the three pairs.

At 768, rank 0 GPU busy time rose from 8.38 to 11.47 seconds per update versus 640 while input in gaps stayed near 0.12 seconds. The stock cuEq wrapper counts agreed at 236. Rank 2 saw 14,388 versus 6,826 atoms at 244. [Allocation stacks](reports/memory.md) attributed at least 22.36 GiB to smooth lDDT sites at the 768 peak. [Draw dimensions](reports/draws.md) explain why valid tokens alone miss this change.

![HBM throughput by kernel](figures/util-N02.svg)

[Seven traces](reports/utilization.md) measured busy time. [Isolated counters](reports/ncu.md) covered 269 launches. Symbol and grid/block matches span 38.5–50.8% of non-NCCL kernel work by trace. The 768 attention backward launch reached 12.5% occupancy, 27.5% SM throughput and 3.8% HBM throughput. Gated multiplication reached 75.8% HBM. These are leads for testing. A compute or bandwidth limit remains unresolved for many kernels.

## Three ranked experiments

| Target | Observed ms | Projected ms saved | Ceiling ms | Amdahl limit |
|---|---:|---:|---:|---:|
{chr(10).join(budgets)}

The first two observations measure input wait overlapping that worker phase on the latest rank. The [queue model](reports/input.md) also propagates earlier batches, so service changes can help later updates. The last observation is rank 0 solo kernel time during five profiled updates. Projections assume 10–25% shorter service or kernel duration. Limits use 1 / (1 − exposed share), with complete removal in the model against 6,747 ms or full criticality against {wall:,.0f} ms in S05. Real savings could be zero. Do not add these rows.

1. **Reduce MSA decoding at 384.** At `base_of3.py:346`, test indexed reads of the same serialized arrays. [CPU replay](results/I01.md) spent 5.26 seconds loading arrays at 236. Check order, features, RNG and gradients. Reject if lower service time leaves last arrivals and full wall time unchanged.
2. **Reduce structure preparation at 384.** At `base_of3.py:332`, isolate deterministic structure preparation from random cropping. Preserve atom order, conformers and masks. Reject if cache cost or queue feedback erases the projected benefit. Only 46 ms directly overlapped current waits, making this particularly sensitive to prefetch assumptions.
3. **Test attention backward scheduling at 768.** Start at `attention.py:743` with the [captured call](results/N02.md). Keep precision, masks, biases and gradients fixed. Track registers and eligible warps. Reject if isolated latency falls without less exposed time on the late rank. For a 768-only workload, prioritize this test.

Require three alternating matched restarts with synchronized endpoints and all preparation costs for each decision. No optimization or model change was included here.

[Report and result index](index.md) · [Independent check](independent.md) · [Run index](run-index.csv) · [Evidence and failures](reports/evidence.md) · [Rebuild](../../../../scripts/openbind/profiling/README.md)

The study used {total:.2f} H100-hours. [A second worker](exports/archive.json) verified {archive_summary} with no mismatches. Raw traces and tensor captures remain private.
"""
    (ROOT / "methods.md").write_text(text)


if __name__ == "__main__":
    main()
