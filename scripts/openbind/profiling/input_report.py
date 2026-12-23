"""Rebuild M01 and I01, the input and communication reports and their figures."""

# Markdown tables and prose use one source line per row or paragraph.
# ruff: noqa: E501
import csv
import json
import re
from collections import Counter
from statistics import mean
from xml.etree import ElementTree

from plots import BLUE, GRAY, ORANGE, ROOT, TEAL, bar, plot_ranks
from simulate import scenarios

PHASES = {
    "ema": "Previous EMA",
    "wait": "Input wait",
    "transfer": "Transfer",
    "run_trunk": "Trunk",
    "_rollout": "Mini-rollout and heads",
    "_train_diffusion": "Training diffusion",
    "loss": "Loss",
    "backward": "Backward",
    "clip_and_accumulate": "Clip and accumulate",
    "_sync_and_average_grads": "Sync and average",
    "adam": "Adam",
    "reset_accumulator": "Reset accumulator",
}
CANDIDATES = {
    "create_msa_features": "MSA features",
    "create_structure_features": "Structure features",
    "create_template_features": "Template features",
    "run_trunk": "Trunk",
    "backward": "Backward",
    "_rollout": "Mini-rollout and heads",
}
REBUILD = "Run `python3 scripts/openbind/profiling/input_report.py` at the repository root to rebuild these numbers and figures from the linked exports."


def load(name):
    return json.loads((ROOT / "exports" / f"{name}.json").read_text())


def save(name, data):
    path = ROOT / name
    path.write_text(data.strip() + "\n")


def duration(pair):
    a, b = pair
    if b < a:
        raise ValueError("Reversed interval")
    return b - a


def latest(entry):
    return max(entry["ranks"], key=lambda r: r["arrival"])


def first(entry):
    return min(entry["ranks"], key=lambda r: r["arrival"])


def decompose(timeline, marker):
    if list(timeline) != [str(u) for u in range(221, 401)]:
        raise ValueError("Incomplete marker window")
    for u, step in timeline.items():
        if [r["rank"] for r in step["ranks"]] != list(range(8)):
            raise ValueError(f"Rank mismatch {u}")
        for r in step["ranks"]:
            if r["cycles"] != marker["recycles"][int(u) - 221] + 1:
                raise ValueError(f"Cycle mismatch {u}")
            if len(r["reduce"]) != 3 or r["reduce"][0][0] != r["arrival"]:
                raise ValueError(f"Reduction mismatch {u}")
            worker = r["worker"]
            if not (
                worker["create_all_features"][1]
                <= worker["collate"][0]
                <= worker["collate"][1]
                <= r["wait"][1] + 1
            ):
                raise ValueError(f"Worker ordering {u}")
        r = latest(step)
        if r["rank"] != step["late"]:
            raise ValueError(f"Late rank mismatch {u}")
        stop = r["end"] - r["elapsed"]
        for p in PHASES:
            if r[p][0] < stop - 0.002:
                raise ValueError(f"Overlapping phases at {u}, {p}")
            stop = r[p][1]
        if stop > r["end"] + 0.002:
            raise ValueError(f"Out-of-window phase {u}")
        residual = r["elapsed"] - sum(duration(r[p]) for p in PHASES)
        if abs(residual - r["unknown"]) > 0.015 or residual < 0:
            raise ValueError(f"Coverage mismatch {u}")
    chosen = [latest(e) for e in timeline.values()]
    values = {desc: mean(duration(r[p]) for r in chosen) for p, desc in PHASES.items()}
    values["Unmarked"] = mean(r["unknown"] for r in chosen)
    bar(
        "phases",
        "Input wait and backward dominate the last rank’s host interval",
        "M01   /   180 updates   /   one rank per update, chosen at the first reduction   /   disjoint CPU ranges",
        [
            (k, v, ORANGE if k == "Input wait" else GRAY if k == "Unmarked" else BLUE)
            for k, v in sorted(values.items(), key=lambda z: -z[1])
        ],
        "ms",
        1,
    )
    return chosen, values


def marker_report(t, m, a):
    chosen, values = decompose(t, m)
    plot_ranks(t)
    gap = mean(r["elapsed"] for r in chosen) - 1000 * m["seconds_per_update"]
    tally = Counter(r["rank"] for r in chosen)
    changed = sum(r["rank"] != s["rank"] for r, s in zip(chosen, chosen[1:]))
    table = []
    for u in (233, 234, 235, 236, 237, 242, 320, 321, 322, 323, 329):
        e = t[str(u)]
        r = latest(e)
        w = r["worker"]
        coll = w["collate"][1] - r["wait"][0]
        table.append(
            f"| {u} | {r['cycles'] - 1} | {r['rank']} | {m['valid'][u - 221]:,} | {duration(r['wait']):,.1f} | {coll:+,.1f} | {duration(w['create_msa_features']):,.1f} | {e['skew']:,.1f} |"
        )
    row = latest(t["236"])
    w = row["worker"]
    overlap = min(w["create_msa_features"][1], row["wait"][1]) - max(
        w["create_msa_features"][0], row["wait"][0]
    )
    windows = []
    for key in ("233-237", "236-236", "236-237", "320-323", "221-400"):
        clean, marked = a["windows"][key], m["windows"][key]
        windows.append(
            f"| {key} | {clean:.3f} | {marked:.3f} | {marked / clean - 1:+.1%} |"
        )
    save(
        "results/M01.md",
        f"""
# M01 · How one loader held up the other seven ranks

Rank 0 spent {duration(row["wait"]) / 1000:.3f} s waiting for input at 236 and arrived {t["236"]["skew"] / 1000:.3f} s after the first peer at gradient reduction.

## Where did the delay begin?

M01 resumed the complete OpenBind-0 step-200 state with stock cuEq at 384 tokens, eight H100s on one node, one crop and one nonpersistent loader worker per rank. The run preserved BF16 mixed precision, the high matmul setting, seed 42, 32 diffusion samples and the training objective. We measured host ranges on ranks 0–7 and inspected detailed rank 0 markers at 232–238. Both 236 and 237 used two recycles. On each update, rank 0 recorded {m["dispatch"]["236"]["_cueq_triangle_attn"]} cuEq attention and {m["dispatch"]["236"]["_cueq_triangle_mult"]} cuEq multiplication calls. The wrappers do not identify the kernels.

![All ranks at updates 236 and 237 in the marker run](../figures/ranks.svg)

On 236, rank 0 had started preparing features {abs(w["create_all_features"][0]) / 1000:.3f} s before the preceding callback boundary. Its multiple sequence alignment (MSA) processing overlapped the trainer wait by {overlap / 1000:.3f} s. Collation finished at {w["collate"][1] / 1000:.3f} s. The trainer received the batch at {row["wait"][1] / 1000:.3f} s. On 237 the worker had already finished collation {abs(latest(t["237"])["worker"]["collate"][1]) / 1000:.3f} s before the boundary. The same rank remained last at the first reduction, so compute and other delays also matter.

All times below are ms. Positive collation lag means the worker completed collation after the trainer requested the batch. MSA duration includes prefetched work. The timing columns describe the last rank except for the first-to-last spread at reduction entry. Valid tokens cover all eight crops.

| Step | Recycles | Last rank | Valid tokens | Wait | Collation lag | MSA | Spread |
|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

The last rank changed {changed} times in 179 transitions. Counts for ranks 0–7 were {", ".join(str(tally[i]) for i in range(8))}. At 242 and 329 the worker was still preparing structures when the trainer requested input. MSA work followed. At 320–323 the last ranks had already finished collation, yet some waits persisted. Queue handoff and deserialization can still take time.

## What the host ranges explain

![Mean host time by phase on the last arriving rank](../figures/phases.svg)

We select the last entrant to the first gradient reduction once per update. Its disjoint outer ranges and {values["Unmarked"]:.1f} ms of unmarked work average **{sum(values.values()):,.1f} ms** together. Unmarked time includes gaps between hooks and any work outside these ranges. Worker ranges, nested reduction calls and concurrent device work are excluded from this sum. The resulting mean differs by {gap:+.1f} ms from the synchronized M01 window mean of {1000 * m["seconds_per_update"]:,.1f} ms because the selected rank changes. Use the longest rank’s full elapsed window for throughput.

## Instrumentation and controls

| Updates | Clean A1 s | Marker M01 s | Difference |
|---|---:|---:|---:|
{chr(10).join(windows)}

Each row uses the longest rank’s elapsed time over that interval. Only 221–400 has synchronized GPU endpoints. M01 peaked at {m["peak"]:.3f} GiB allocated and {m["reserved"]:.3f} GiB reserved per GPU, versus {a["peak"]:.3f} and {a["reserved"]:.3f} in A1. One run per mode on different placements cannot isolate marker overhead. The outer `fetch_with_collate` marker increments its step too early. We excluded it and checked the inner `create_all_features` and `collate` sequence against each trainer handoff. The trace does not establish raw MSA depth or physical I/O latency.

[M01 metrics](../exports/first/M01.json) · [M01 rank ranges](../exports/panel/M01-timeline.json) · [A1 clean control](../exports/first/A1.json) · [Independent check](../second-reader.md) · [Input](../reports/input.md) · [Communication](../reports/communication.md)

{REBUILD} To repeat on an authorized worker placement, use `bash scripts/openbind/profiling/launch.sh cueq 384 markers "$NODE"` with the private campaign environment.
""",
    )


def cpu_report(t):
    with (ROOT / "exports/I01.csv").open(newline="") as f:
        profile = {int(r["update"]): r for r in csv.DictReader(f)}
    if list(profile) != [236, 237, 242]:
        raise ValueError("Incomplete CPU replay")
    lines = []
    bars = []
    for u, r in profile.items():
        msa = float(r["msa_s"])
        existing = (
            duration(t[str(u)]["ranks"][0]["worker"]["create_msa_features"]) / 1000
        )
        bars.extend(
            [
                (f"{u}   ·   CPU replay", msa, ORANGE),
                (f"{u}   ·   Marker run", existing, TEAL),
            ]
        )
        lines.append(
            f"| {u} | {msa:.3f} | {r['parse_calls']} | {r['parse_s']} | {r['pickle_calls']} | {r['pickle_s']} | {r['main_s']} | {existing:.3f} |"
        )
    bar(
        "I01",
        "Rank 0 spent over 12 seconds building MSA features on 236",
        "I01   /   cProfile in one restored loader   /   M01 comparison uses rank 0 on the full training job",
        bars,
        "s",
        3,
    )
    save(
        "results/I01.md",
        f"""
# I01 · Rank 0 loader replay

Loading serialized arrays took {profile[236]["pickle_s"]} s inside the {profile[236]["msa_s"]} s multiple sequence alignment (MSA) call for 236, versus {profile[237]["pickle_s"]} s inside {profile[237]["msa_s"]} s for 237.

## What kept the worker busy?

The CPU-only job restored rank 0’s loader generator from the epoch-1 replay sidecar, selected sampler epoch 1 and iterated the 384-token loader through 242. All 42 ordered draws from 201 through 242 matched the CPU audit on identity, chain or interface preference, width, valid tokens and crop digest. The check also tested finite floating-point features. It does not compare every MSA value.

![Rank zero MSA creation duration in CPU replay and training](../figures/I01.svg)

The loader ran Python cProfile around `create_msa_features` for three samples. Timings are inclusive seconds. `_pickle.load` runs inside `parse_msas_preparsed`, and both parsing and `create_main_msa` contribute to total MSA time. Adding nested calls would double count their time.

| Step | MSA s | Parse calls | Parse s | Pickle calls | Pickle s | Main MSA s | M01 rank 0 MSA s |
|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

The isolated replay reproduced the contrast without GPU work. It does not measure the distributed critical path or isolate profiler overhead. CPU contention, prefetch pacing and the cache can differ between jobs. Rank **2** held up update 242 in M01, so the rank 0 profile there does not explain that stall. The profiler cannot separate time in storage from deserialization inside the nested load. [H01](H01.md) provides process CPU and I/O evidence.

The relevant call sites are `openfold3/core/data/io/sequence/msa.py:356` and `openfold3/core/data/pipelines/sample_processing/msa.py:620`. Test whether reducing decode work preserves ordered alignment arrays, masks, crops and random draws. A faster CPU call alone cannot establish a faster training update.

[I01 measurements](../exports/I01.csv) · [M01 rank ranges](../exports/panel/M01-timeline.json) · [Input report](../reports/input.md)

{REBUILD} The live replay command in the private campaign checkout is `sbatch scripts/openbind/profiling/replay_cpu.sbatch`. The private I01 archive retains per-step pstats and the ordered audit log.
""",
    )


def input_report(t, m, chosen):
    model = scenarios(t)
    for phase in CANDIDATES:
        if model[phase]["0"] != 0:
            raise ValueError("Baseline model drift")
    save("exports/model.json", json.dumps(model, indent=2))
    order = sorted(CANDIDATES, key=lambda k: -model[k]["20"])
    bars = [
        (CANDIDATES[k], model[k]["20"], TEAL if k.startswith("create_") else BLUE)
        for k in order
    ]
    bar(
        "model",
        "MSA processing has the largest projected effect",
        "M01   /   20% shorter duration in one phase at a time   /   modelled ms saved per update across 180 updates",
        bars,
        "ms",
        1,
    )
    lines = [
        "| "
        + CANDIDATES[k]
        + " | "
        + " | ".join(f"{model[k][str(i)]:,.1f}" for i in [10, 20, 25, 50, 100])
        + " |"
        for k in order
    ]
    late = sum(r["worker"]["collate"][1] > r["wait"][0] for r in chosen)
    longest = sum(
        e["late"] == max(e["ranks"], key=lambda r: duration(r["wait"]))["rank"]
        for e in t.values()
    )
    projected = model["create_msa_features"]["20"]
    total = 1000 * m["seconds_per_update"]
    save(
        "reports/input.md",
        f"""
# Input · When prefetch fell behind

Cutting multiple sequence alignment (MSA) preparation time by 20% in a queue model advances the last rank’s entry to the first reduction by **{projected:.1f} ms per update** over the window. The hardware speedup remains unmeasured.

## What limited the slow updates?

[M01](../results/M01.md) followed all eight trainer and loader pairs on one H100 node after restoring step 200. It used stock cuEq at 384 tokens, batch one, one worker per rank and sampled recycles. Across updates 221–400, the last rank at the first reduction also had the longest trainer wait on {longest} of 180 updates. On {late} updates the last rank requested input before its worker finished collation. Some waits continued even with a ready batch.

On 236 rank 0 waited 7.590 s, including 7.181 s during MSA creation. [H01](../results/H01.md) recorded 17.318 CPU seconds over 17.397 wall seconds of rank 0 feature work. [S01](../results/S01.md) found 6.340 s of rank 0 wait with no recorded GPU activity. [I01](../results/I01.md) repeated the expensive MSA processing without GPUs and localized 5.255 s to serialized array loading. Those separate runs support CPU-heavy input processing. File cache behavior, the cost of other samples and worker scheduling still matter.

On 237 the worker finished before the request. At 242 and 329 the delayed ranks changed to 2 and 7. In the faster 320–323 window collation was already complete on each last rank. The [eight-rank comparison](../results/M01.md) shows why one sample or one fixed rank gives a misleading estimate.

## Which intervention is worth testing?

![Projected savings when one phase takes 20 percent less time](../figures/model.svg)

The entries are projected ms saved per update. Each column removes the indicated fraction of one phase’s duration on every rank. The final column is a hypothetical limit under the model. Each row starts from the same observations. Savings from different rows overlap.

| Phase | 10% | 20% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

The model reconstructs worker order, assumes two outstanding draws per worker, carries forward each trainer request and waits for the later of request and collation. It propagates the latest arrival at the first gradient reduction to the next update. Work before the opening boundary stays fixed. It preserves observed slack, handoff cost and other phase durations. With no changes it reproduces the original timing by construction. It cannot predict cache feedback, new contention, GPU overlap changes or the exact response of asynchronous prefetch. The input is a single marked run. The 20% scenario is a sensitivity test, with no fitted confidence interval.

Holding queues fixed instead and removing all wait above 100 ms projects {model["fixed_wait_ms"]:,.1f} ms/update of earlier arrivals. That experiment assumes ready batches on demand. The [independent calculation](../second-reader.md) shows why this is optimistic. On the marked {total:,.1f} ms/update baseline, the 20% MSA scenario would imply {total / (total - projected):.3f}× throughput if every projected millisecond survived through the final callback. The 10–25% scenarios bracket {model["create_msa_features"]["10"]:.0f}–{model["create_msa_features"]["25"]:.0f} ms/update under the same assumptions.

## Decisive test

Start at `openfold3/core/data/framework/single_datasets/base_of3.py:260`. Replay identical ready batches and compare trainer waits, last reduction arrivals and full synchronized updates on matched GPUs. A large cut in worker service time with unchanged reduction entry and throughput would reject the projected benefit. Verify feature equality, random state and gradients before testing any persistent cache or data representation change.

[M01 rank ranges](../exports/panel/M01-timeline.json) · [A1 control](../exports/first/A1.json) · [Model table](../exports/model.json) · [Communication](communication.md)

{REBUILD} For the queue model alone run `python3 scripts/openbind/profiling/simulate.py docs/research/profiling/h100-20261223/exports/panel/M01-timeline.json`.
""",
    )


def communication(t, chosen):
    nsys = load("S01")
    early = [first(e) for e in t.values()]
    groups = [("Global count", 0), ("Participation counts", 1), ("Flat gradients", 2)]
    rows = []
    for label, i in groups:
        values = [
            mean(duration(r["reduce"][i]) for r in group) for group in (early, chosen)
        ]
        rows.append(f"| {label} | {values[0]:,.3f} | {values[1]:,.3f} |")
    skew = mean(e["skew"] for e in t.values())
    tail = mean(r["_sync_and_average_grads"][1] - r["reduce"][-1][1] for r in chosen)
    sync = mean(duration(r["_sync_and_average_grads"]) for r in chosen)
    api = [
        x["host"]["api_sync_in_averaging"]["union_ms"] for x in nsys["windows"].values()
    ]
    counts = [x["small_DtoH_in_averaging"] for x in nsys["issued_counts"].values()]
    if len(api) != 5 or set(counts) != {4148}:
        raise ValueError("S01 count coverage")
    plot = []
    points = []
    for u in (236, 237, 242, 320, 321, 322, 323, 329):
        step = t[str(u)]
        a, b = first(step), latest(step)
        first_call = duration(a["reduce"][0])
        final_call = duration(b["reduce"][0])
        plot.append(
            (
                f"{u}   ·   rank {a['rank']} to {b['rank']}",
                step["skew"],
                ORANGE if step["skew"] > 2000 else BLUE,
            )
        )
        points.append(
            f"| {u} | {a['rank']} | {b['rank']} | {step['skew']:,.1f} | {first_call:,.1f} | {final_call:.2f} |"
        )
    bar(
        "arrival",
        "The first reduction waited for different ranks",
        "M01   /   time between first and last host entry into the count reduction   /   eight ranks per update",
        plot,
        "ms",
        1,
    )
    save(
        "reports/communication.md",
        f"""
# Communication · Separate late arrival from collective execution

The first rank spent **{mean(duration(r["reduce"][0]) for r in early):,.1f} ms** on average inside the first reduction, almost exactly the **{skew:,.1f} ms** spread in host arrivals.

## Where did ranks wait?

[M01](../results/M01.md) followed eight ranks of stock cuEq at 384 tokens on one H100 node for updates 221–400. All 1,440 rank updates had three host reduction calls within gradient averaging. The training loop in `openfold3/projects/of3_all_atom/runner.py` wraps forward, loss, manual backward and clipping in `no_sync()`. The gradient manager then reduces the global count, per-parameter participation counts and flattened gradients. The marked reductions follow backward. The ranges cannot rule out other asynchronous traffic.

![Spread at entry to first reduction](../figures/arrival.svg)

First and last refer to entry into the **first** reduction in each update. The table compares the duration of that call on those ranks. Measurements are host ms.

| Step | First rank | Last rank | Arrival spread | First call | Last call |
|---|---:|---:|---:|---:|---:|
{chr(10).join(points)}

At 236 rank 0’s input arrived late, while rank 6 waited over eight seconds in the first reduction. The comparable delay shrank at 237 and changed ranks at 242 and 329. Faster input should move both the latest arrival and early ranks’ return times. A faster link alone cannot make a missing participant arrive earlier.

## Participation and scalar reads

Mean host ms per call across 180 updates, retaining the same two rank selections for all three calls.

| Reduction | Earliest entrant | Latest entrant |
|---|---:|---:|
{chr(10).join(rows)}

The latest entrant averaged {sync:.1f} ms in synchronization and averaging, including {tail:.1f} ms after the final reduction returned. This tail includes unflattening, averaging, copies and any outstanding work. It bounds the local host interval available to remove there. The host calls do not isolate NCCL execution, transferred bytes or network bandwidth.

[S01](../results/S01.md), a separate rank 0 Nsight pass at 233–237, found {counts[0]:,} small device-to-host transfers per update in averaging. The CUDA synchronization API intervals there occupied {min(api):.1f}–{max(api):.1f} ms per update. These intervals overlap device activity, and neither number isolates the cost of evaluating `if count > 0`. The counts are consistent with one global scalar and a test for each of 4,147 parameter entries. Participation can vary by sample, so using one denominator for all parameters can change the update.

Check `openfold3/core/utils/grad_manager.py:183–240` with a matched replay of the same reduced gradients and active counts. Retain zero-count behavior and validate every gradient before timing. If removing scalar reads leaves the post-reduction tail and full update unchanged, deprioritize this change. Capture operation IDs, actual byte counts and stream dependencies before assigning any residual to interconnect performance.

The marker window took 2.6% less time than a separate uninstrumented control. The short Nsight window took 9.3% longer than its control. Placement and run variation confound both differences. Do not add waiting across ranks or combine overlapping API, GPU and host spans.

[M01 timeline](../exports/panel/M01-timeline.json) · [S01 API and device intervals](../exports/S01.json) · [Independent check](../second-reader.md) · [Input analysis](input.md)

{REBUILD}
""",
    )


def main():
    for d in ("results", "reports", "figures"):
        (ROOT / d).mkdir(exist_ok=True)
    t = load("panel/M01-timeline")
    m = load("first/M01")
    a = load("first/A1")
    chosen = [latest(e) for e in t.values()]
    marker_report(t, m, a)
    cpu_report(t)
    input_report(t, m, chosen)
    communication(t, chosen)
    for name in ("ranks", "phases", "model", "I01", "arrival"):
        ElementTree.parse(ROOT / "figures" / f"{name}.svg")
    for name in (
        "results/M01",
        "results/I01",
        "reports/input",
        "reports/communication",
    ):
        path = ROOT / f"{name}.md"
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if not (path.parent / link).is_file():
                raise ValueError(f"Missing link {link}")


if __name__ == "__main__":
    main()
