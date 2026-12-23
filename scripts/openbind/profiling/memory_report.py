"""Report snapshot state separately from the allocated-byte high-water mark."""

# ruff: noqa: E501
import json

from plots import BLUE, ORANGE, ROOT, TEAL, bar

G = 2**30


def read(code):
    return json.loads((ROOT / "exports" / f"{code}.json").read_text())


def main():
    sections = []
    rows = []
    for code in ["L01", "L02", "L03", "L04"]:
        x = read("panel/" + code)
        d = read("details/" + code)
        t = x["telemetry"]
        width = x["crop"]
        peak = x["peak"]
        used = t["used_mib"][1] / 1024
        start, stop = x["first"], x["last"]
        control = {384: "A1", 640: "D1", 768: "E1"}[width]
        overhead = 100 * (
            x["windows"]["233-237"] / read("panel/" + control)["windows"]["233-237"] - 1
        )
        question = f"Across eight H100s the highest allocation through update {x['stop']} was {peak:.2f} GiB per GPU. The largest reservation was {x['reserved']:.2f} GiB."
        if code in ("L01", "L02"):
            graph = [
                ("Live at end", d["allocated"] / G, TEAL),
                ("Reserved at end", d["reserved"] / G, BLUE),
            ]
            detail = f"""At the rank 0 snapshot boundary {d["allocated"] / G:.2f} GiB remained live and {d["reserved"] / G:.2f} GiB was reserved. The 100,000-event history filled. This snapshot cannot reconstruct the earlier all-rank high. That prompted the targeted rank 2 captures."""
            title = f"Allocator at the end of {stop}"
        else:
            phases = x["live"]
            largest = max(y["peak"] for y in phases)
            first = next(y for y in phases if y["peak"] == largest)
            discrepancy = d["peak"] - largest
            rows.append((code, width, largest / G, d))
            title = "Live bytes after each host phase"
            graph = [
                (y["phase"], y["live"] / G, TEAL)
                for y in phases
                if y["phase"]
                in (
                    "run_trunk",
                    "_rollout",
                    "_train_diffusion",
                    "loss",
                    "backward",
                    "adam",
                )
            ]
            graph.append(("High-water mark", largest / G, ORANGE))
            lines = "\n".join(
                f"| {site} | {size / G:.3f} |" for site, size in d["sites"][:10]
            )
            detail = f"""At 244 the first recorded host phase ending with the run-to-date high was **{first["phase"]}** on rank 2. Its cumulative high was {largest / G:.3f} GiB. Live bytes after the phase were {first["live"] / G:.3f} GiB. The simultaneous device-used estimate minus PyTorch reservation was {first["outside_estimate"] / G:.2f} GiB. That residual includes context, libraries and other non-allocator use.

The snapshot retained {d["retained"]:,} events. Reverse reconstruction started from the final live blocks and restored frees by address. The within-history maximum was {d["peak"] / G:.3f} GiB, a difference of {discrepancy / G:+.4f} GiB from the cumulative allocator counter. Allocations predating the history contribute {d["live_before"] / G:.2f} GiB without a current allocation stack. Requested and rounded sizes can differ. A prior update’s high can exceed this step’s maximum.

| First OF3 source frame | Live GiB at reconstructed maximum |
|---|---:|
{lines}

These are storage allocation sites. One allocation may serve multiple users. The line at `tensor_utils.py:27` adds residuals in many blocks. It cannot identify a single owning tensor."""
        bar(
            code,
            title,
            f"{code}   /   cuEq {width}   /   rank {x['rank']}   /   updates {start}–{stop}",
            graph,
            "GiB",
        )
        note = f"""# {code} · cuEq {width} memory

{question}

![Allocator state](../figures/{code}.svg)

Which allocations survived? This separate allocator pass traced rank {x["rank"]} at {start}–{stop} with the ordinary eight-rank step-200 restart. The diagnostic stopped after {x["stop"]}. All observed crops matched the CPU audit.

{detail}

Two-second device samples across all eight GPUs peaked at {used:.2f} GiB used, {t["temperature"][1]:.0f} °C and {t["power"][1]:.1f} W. These maxima can occur at different times or on different GPUs. The configured limit was {t["limit"][1]:.0f} W. The live allocations, reservation and sampled device use are not additive. Samples cannot rule out transient throttling.

Updates 233–237 differed by {overhead:+.1f}% in wall time from clean {control} on a separate placement. {"This window precedes the snapshot and cannot measure its cost." if start > 237 else "History and export can perturb timing."} No throughput claim uses this pass.

[Metrics](../exports/panel/{code}.json) · [Allocator summary](../exports/details/{code}.json) · [All snapshots](../reports/memory.md)

Reproduce with `FIRST={start} LAST={stop} STOP={x["stop"]} DETAIL_RANK={x["rank"]} bash scripts/openbind/profiling/launch.sh cueq {width} memory "$NODE"`. Run `python3 scripts/openbind/profiling/memory_report.py` to rebuild.
"""
        (ROOT / "results" / f"{code}.md").write_text(note)
        sections.append(
            f"| [{code}](../results/{code}.md) | {width} | {x['rank']} | {start}–{stop} | {peak:.2f} | {x['reserved']:.2f} | {used:.2f} | {t['temperature'][1]:.0f} |"
        )
    heights = [
        (str(w) + "   /   rank 2", d["peak"] / G, TEAL if w == 640 else BLUE)
        for _, w, h, d in reversed(rows)
    ]
    bar(
        "memory",
        "Peak reconstruction at update 244",
        "cuEq   /   rank 2   /   from allocator history, excluding other device allocations",
        heights,
        "GiB",
    )
    site_rows = []
    for _c, w, _h, d in reversed(rows):
        footprint = sum(
            v
            for k, v in d["sites"]
            if k.startswith("diffusion.py#") and 387 <= int(k.split("#")[1]) <= 426
        )
        site_rows.append(
            f"| {w} | {d['peak'] / G:.2f} | {footprint / G:.2f} | {dict(d['sites']).get('tensor_utils.py#27', 0) / G:.2f} |"
        )
    body = (
        """# Memory · Which tensors set the high-water mark?

Rank 2 reached 59.74 GiB during backward on update 244 at 768 tokens. Allocation stacks implicate the smooth lDDT loss and retained residuals. The peak does not by itself establish a bandwidth bottleneck.

![Reconstructed peak](../figures/memory.svg)

| Run | Tokens | Rank | Window | Allocated GiB | Reserved GiB | Sampled used GiB | Max °C |
|---|---:|---:|---|---:|---:|---:|---:|
"""
        + "\n".join(sections)
        + """

The first two columns of memory numbers are maxima across ranks through the diagnostic stop. The two-second device samples can miss a short spike. Rank 0 snapshots after 237 missed the largest allocation. We used the per-rank high-water marks to select the next snapshot.

## Comparing the same draw and GPU

| Crop | Reconstructed GiB | Smooth lDDT sites, at least GiB | Residual add site GiB |
|---|---:|---:|---:|
"""
        + "\n".join(site_rows)
        + """

The source attribution includes only the top 20 sites, making grouped totals lower bounds. In `openfold3/core/loss/diffusion.py:387–426`, the distance loss constructs atom-by-atom differences, distances, thresholds, sigmoid outputs and masks. The same pair shape can exist in several live allocations. The largest temporary can overlap other live tensors in backward. The peak also depends on valid atom count, padding, checkpoint recomputation and the particular draw. Allocation site sums are not projected savings.

An exact chunking test would preserve masks, reductions, loss weights and gradients. Repeat the same step and then the complete window, rejecting any result with changed objective or unacceptable numerical drift. No chunking or training change was made.

See [clean measurements](controls.md), [bandwidth counters](ncu.md) and [GPU utilization](utilization.md). Rebuild with `python3 scripts/openbind/profiling/memory_report.py`. Private snapshots remain on the cluster.
"""
    )
    (ROOT / "reports/memory.md").write_text(body)


if __name__ == "__main__":
    main()
