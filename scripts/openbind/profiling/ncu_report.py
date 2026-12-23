"""Regenerate Nsight Compute reports and SVGs from allowlisted exports only."""

# Markdown paragraphs and SVG elements use one source line each.
# ruff: noqa: E501
import json
import math
import re
from html import escape
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/h100-20261223"
CROPS = {"N01": 384, "N02": 768, "N03": 384, "N04": 384, "N05": 768}
NAMES = {"attention": "Attention", "multiply": "Multiplication", "norm": "Layer norm"}
SM = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
HBM = "dram__throughput.avg.pct_of_peak_sustained_elapsed"
TENSOR = "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
OCC = "sm__warps_active.avg.pct_of_peak_sustained_active"
SCORE = "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
REG = "launch__registers_per_thread"
LOCAL = (
    "smsp__sass_inst_executed_op_local_ld.sum",
    "smsp__sass_inst_executed_op_local_st.sum",
)
BYTES = "dram__bytes.sum"
L2 = "lts__t_bytes.sum"
TOOLS = "../../../../../scripts/openbind/profiling"
REBUILD = "Run `python3 scripts/openbind/profiling/ncu_report.py` at the repository root to rebuild from the linked JSON files without a GPU."
OPS = ("forward", "backward")


def read(code):
    path = ROOT / f"exports/details/{code}.json"
    d = json.loads(path.read_text())
    assert set(d) == ({"attention", "multiply"} if code in ("N01", "N02") else {"norm"})
    n = CROPS[code]
    for kind, r in d.items():
        assert (
            r["step"] == 236
            and math.isfinite(r["gradient_norm"])
            and r["gradient_norm"] > 0
        )
        shape = r["shape"]
        if code == "N03":
            assert shape == [1, 199, 32, 128]
        else:
            assert shape == [1, n, n] + ([4, 32] if kind == "attention" else [128])
        assert {x["phase"] for x in r["entries"]} == set(OPS)
        for i, x in enumerate(r["entries"]):
            assert x["ordinal"] == i and len(x["geometry"]) == 6 and x["us"] > 0
            assert x["passes"] == 11 and x["live"]
            assert all(
                math.isfinite(x["metrics"][key])
                for key in (SM, HBM, TENSOR, OCC, SCORE, REG, *LOCAL, BYTES, L2)
            )
    return d


def records(record, phase):
    return [x for x in record["entries"] if x["phase"] == phase]


def hot(record, phase):
    return max(records(record, phase), key=lambda x: x["us"])


def clock(record, phase):
    return sum(x["us"] for x in records(record, phase))


def symbol(x):
    for name, label in (
        ("cudnn_sm80_fprop", "cuDNN SDPA"),
        ("cudnn_sm80_bprop", "cuDNN FMHA"),
        ("fused_sigmoid", "Gated dual GEMM"),
        ("CatArrayBatchedCopy", "Batched copy"),
        ("vectorized_layer_norm", "Layer norm"),
        ("layer_norm_grad_input", "Input gradient"),
    ):
        if x["name"].startswith(name):
            return label
    return x["name"][:26]


def selected(data):
    for kind, record in data.items():
        for phase in OPS:
            yield kind, phase, hot(record, phase)
            if kind == "multiply" and phase == "backward":
                gemm = max(
                    (
                        x
                        for x in records(record, phase)
                        if x["name"].startswith("fused_sigmoid")
                    ),
                    key=lambda x: x["us"],
                )
                if gemm != hot(record, phase):
                    yield kind, phase, gemm


def rows_for_chart(cases):
    for code, data in cases.items():
        for kind, phase, x in selected(data):
            if (
                kind == "multiply"
                and phase == "backward"
                and symbol(x) != "Batched copy"
            ):
                continue
            label = "Small norm" if code == "N03" else NAMES[kind]
            yield f"{code}   {label} {phase}", x


def svg(name, cases):
    rows = list(rows_for_chart(cases))
    height = 127 + len(rows) * 47
    items = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="950" height="{height}" viewBox="0 0 950 {height}" role="img">',
        "<title>H100 counter replay for the longest ordinary launch in each phase</title>",
        f'<rect width="950" height="{height}" fill="#f7fafb"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#143248" font-size="14">',
        '<text x="20" y="32" font-size="20" font-weight="bold">H100 · Longest launch in each isolated phase</text>',
        '<text x="20" y="57">Bars show percent of sustained peak. Timing comes from a separate single invocation.</text>',
        '<text x="20" y="87">Case and phase</text><text x="320" y="87">HBM throughput</text><text x="574" y="87">Tensor pipe activity</text><text x="925" y="87" text-anchor="end">Launch µs</text>',
    ]
    for index, (label, x) in enumerate(rows):
        y = 113 + index * 47
        items.extend(
            [
                f'<text x="20" y="{y}">{escape(label)}</text>',
                f'<text x="20" y="{y + 17}" font-size="12" fill="#536675">{escape(symbol(x))} · #{x["ordinal"]}</text>',
                f'<text x="925" y="{y + 7}" text-anchor="end">{x["us"]:,.3f}</text>',
            ]
        )
        for left, key, color in ((320, HBM, "#167c77"), (574, TENSOR, "#495d9d")):
            value = x["metrics"][key]
            items.extend(
                [
                    f'<rect x="{left}" y="{y - 7}" width="155" height="18" fill="#dee6e9"/>',
                    f'<rect x="{left}" y="{y - 7}" width="{value * 1.55:.2f}" height="18" fill="{color}"/>',
                    f'<text x="{left + 212}" y="{y + 7}" text-anchor="end">{value:.2f}</text>',
                ]
            )
    items.append("</g></svg>")
    content = "\n".join(items) + "\n"
    ElementTree.fromstring(content)
    (ROOT / f"figures/{name}.svg").write_text(content)


def intensity(record):
    launch = hot(record, "forward")
    assert symbol(launch) == "cuDNN SDPA"
    batch, outer, n, heads, head_width = record["shape"]
    products = 4 * batch * outer * n * n * heads * head_width
    # Dense QK^T and PV, each MAC counts twice. Excludes softmax and bias.
    return products / launch["metrics"][BYTES]


def anchor(crop):
    live = "S01" if crop == 384 else "S05"
    path = ROOT / f"exports/{live}.json"
    if not path.is_file():
        return f"The symbol and launch geometry check uses the private {live} trace. The portable per-symbol time breakdown is unavailable here."
    windows = json.loads(path.read_text())["windows"]
    if "236" not in windows:
        return f"The geometry check uses [{live}](../exports/{live}.json) across its recorded window."
    targets = {x["id"]: x for x in windows["236"]["kernel_targets"]}
    seen = []
    for key, title in (
        ("1eb555b4a349d3bb", "Vectorized layer norm"),
        ("dabd9d319cd87048", "cuDNN attention backward"),
        ("ca1f0018c0451cc5", "cuDNN attention forward"),
    ):
        if key in targets:
            x = targets[key]
            seen.append(
                f"{title} {x['solo_ms']:,.2f} ms ({x['intersections']:,} records)"
            )
    if not seen:
        return f"See [{live}](../exports/{live}.json) for the live ranking."
    return (
        f"At crop {crop}, [{live}](../exports/{live}.json) recorded the following rank 0 solo times on 236, across all matching shapes and sites. "
        + ", ".join(seen)
        + ". Solo time excludes other GPU activity on this rank. It can still overlap host work or a slower rank."
    )


def method():
    return f"""Each case replayed one captured rank 0 call from update 236 of a stock cuEq continuation on a single H100. Original arguments, tensor views, autocast state and incoming gradients were restored. [The replay]({TOOLS}/isolate.py) required exact output equality to the capture and checked finite gradients. It compared two replay gradients with relative tolerance 0.02 and absolute tolerance 0.001. No full-model gradient equivalence follows.

[The worker job]({TOOLS}/replay.sbatch) recorded timing with Nsight Systems after a warmup call. Nsight Compute 2025.3.1 then ran [kernel replay](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#kernel-replay) in a separate invocation. Each launch required **11 passes** with [cache flushing](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) and no profiler clock control. Counters never ran on a distributed collective. The passes collect different counters and provide no timing replicates.

[The extractor]({TOOLS}/counters.py) checked replay launch counts, ordinal and grid/block geometry against isolated Nsight Systems. It found each isolated symbol and geometry in the corresponding live trace. A match can occur at multiple call sites. Timing noise, cold-cache counter collection and unknown overlap prevent conversion into update speedups. The isolated process cannot measure disturbance to distributed training."""


def result(code, data):
    n = CROPS[code]
    rows = []
    metrics = []
    traffic = []
    all_entries = [x for r in data.values() for x in r["entries"]]
    for k, r in data.items():
        for phase in OPS:
            rows.append(
                f"| {NAMES[k]} | {phase} | {len(records(r, phase))} | {clock(r, phase):,.3f} | {hot(r, phase)['us']:,.3f} |"
            )
    for kind, phase, x in selected(data):
        m = x["metrics"]
        label = f"{NAMES[kind]} {phase} #{x['ordinal']}"
        metrics.append(
            f"| {label} | {symbol(x)} | {m[SM]:.2f} | {m[TENSOR]:.2f} | {m[HBM]:.2f} | {m[OCC]:.2f} |"
        )
        traffic.append(
            f"| {label} | {x['us']:,.3f} | {m[BYTES] / 1e6:,.2f} | {m[L2] / 1e6:,.2f} | {m[REG]:.0f} | {m[SCORE]:.2f} |"
        )
    local = sum(x["metrics"][key] for x in all_entries for key in LOCAL)
    shapes = " · ".join(
        f"{NAMES[k]} {' × '.join(map(str, r['shape']))}, incoming gradient norm {r['gradient_norm']:.4g}"
        for k, r in data.items()
    )
    if "attention" in data:
        label = "Triangle attention and multiplication"
        attn = hot(data["attention"], "backward")
        lead = f"The cuDNN attention backward kernel took {attn['us']:,.3f} µs at {n} and accounted for {attn['us'] / clock(data['attention'], 'backward'):.1%} of the isolated backward kernel time."
        explanation = f"""The cuDNN kernel names carry the `sm80` symbol on H100. The backward launch used {attn["metrics"][REG]:.0f} registers per thread with {attn["metrics"][OCC]:.2f}% occupancy. Neither HBM nor tensor activity approached sustained peak. Check whether reducing register demand raises active warps and cuts latency at fixed geometry. Occupancy alone cannot identify the limiter.

For the forward attention core, dense QKᵀ and probability × V contribute 4 × {n}³ × 4 × 32 nominal FLOPs with two operations per multiply-add. Dividing by the profiled HBM bytes of that launch gives **{intensity(data["attention"]):.1f} nominal FLOP/byte**. This model omits bias, softmax, masking and any implementation-specific work. Executed FLOPs and backward arithmetic intensity remain unmeasured.

The longest multiplication backward launch was a batched copy. Compare it with the adjacent gated dual GEMM before proposing layout changes. Their execution can overlap other ranks. One captured differentiable orientation does not cover both directions, every recycle or every fallback."""
    else:
        label = "Small layer norm" if code == "N03" else "Pair layer norm"
        x = hot(data["norm"], "forward")
        lead = f"The longest forward normalization kernel took {x['us']:,.3f} µs in this one isolated {n}-crop case and reached {x['metrics'][HBM]:.2f}% of sustained HBM throughput."
        explanation = (
            "This initial sample normalized a 199 × 32 grid of 128-channel vectors. It cannot represent a square pair activation. The very small incoming gradient further limits what the backward tolerance can establish. The subsequent selection rule requires a square pair grid."
            if code == "N03"
            else "The capture required equal pair dimensions and 128 channels. Compare traffic and occupancy with the smaller [N03](N03.md) call before extrapolating across shapes. A useful test would keep the incoming gradient and layout fixed and vary only the replayed normalization implementation."
        )
    return f"""# {code} · {label} at crop {n}

{lead}

Which launches warrant closer inspection? **{shapes}.** The table sums kernel work for one invocation per phase. It excludes host gaps and overlaps with other ranks remain unknown.

![Selected kernel timings and counters](../figures/{code}.svg)

| Call | Phase | Launches | Work µs | Longest µs |
|---|---|---:|---:|---:|
{chr(10).join(rows)}

## Launch counters

Rows use zero-based ordinals within each operation. SM throughput, tensor pipe activity and HBM throughput are percentages of sustained peak over elapsed cycles. Occupancy is the active warp percentage during active cycles.

| Launch | Kernel | SM % | Tensor % | HBM % | Occupancy % |
|---|---|---:|---:|---:|---:|
{chr(10).join(metrics)}

| Launch | µs | HBM MB | L2 MB | Registers/thread | Long scoreboard % |
|---|---:|---:|---:|---:|---:|
{chr(10).join(traffic)}

Traffic uses decimal MB. Long scoreboard measures issue stalls per active warp. It cannot be treated as exposed wall time. The {len(all_entries)} launches reported {local:,.0f} local load or store instructions in total. These instructions are a proxy for possible spills. No direct spill count was captured.

{explanation}

{anchor(n)}

## Validation and reproduction

{method()}

On the private stage, select the archived case directory and matching live trace by evidence ID. Use an isolated GPU allocation for replay and a CPU allocation for extraction. Set the replay directory after the submitted job completes. Use a fresh path for the summary.

```bash
sbatch scripts/openbind/profiling/replay.sbatch "$CASE" {" ".join(data)}
srun -N1 -n1 -c2 --mem=8G -p main --mpi=none python3 scripts/openbind/profiling/counters.py "$REPLAY" "$LIVE_SQLITE" {" ".join(data)} > "$NEW_EXPORT"
```

Evidence [{code} counters and geometry](../exports/details/{code}.json) · [Comparison](../reports/ncu.md)

{REBUILD}"""


def report(cases):
    base, wide = cases["N01"], cases["N02"]
    rows = []
    for key in ("attention", "multiply"):
        for phase in OPS:
            a, b = (clock(x[key], phase) for x in (base, wide))
            rows.append(
                f"| {NAMES[key]} {phase} | {a:,.3f} | {b:,.3f} | {b / a:.2f}× |"
            )
    counters = []
    for code, data in cases.items():
        for _key, phase, x in selected(data):
            m = x["metrics"]
            counters.append(
                f"| [{code}](../results/{code}.md) | {symbol(x)} {phase} #{x['ordinal']} | {x['us']:,.3f} | {m[TENSOR]:.2f} | {m[HBM]:.2f} | {m[OCC]:.2f} | {m[BYTES] / 1e6:,.1f} |"
            )
    norm = "The [first normalization replay](../results/N03.md) used a 199 × 32 grid. Its kernel ID occurs across many shapes in training."
    for code in ("N04", "N05"):
        if code in cases:
            entry = hot(cases[code]["norm"], "forward")
            norm += f" For the [{CROPS[code]} square grid](../results/{code}.md), the leading forward launch took {entry['us']:,.3f} µs with {entry['metrics'][HBM]:.2f}% HBM throughput."
    a, b = (hot(x["attention"], "backward") for x in (base, wide))
    return f"""# Nsight Compute · Captured H100 calls at 384 and 768

One cuDNN triangle attention backward launch took **{a["us"]:,.3f} µs at 384** and **{b["us"]:,.3f} µs at 768**. Both reached about {a["metrics"][OCC]:.0f}% occupancy. This is the clearest isolated kernel to investigate at the larger crop. It cannot explain the 384 input stall.

## How did the isolated calls scale?

![Single-launch counters and isolated timing by crop and direction](../figures/ncu.svg)

Each column sums ordinary kernel durations within one captured call from update 236 on rank 0. Ratios compare two noisy single invocations on different shapes. They cannot predict the 640 to 768 step difference.

| Call | 384 work µs | 768 work µs | Ratio |
|---|---:|---:|---:|
{chr(10).join(rows)}

{anchor(384)}

{anchor(768)}

## What do the counters suggest?

The longest kernel in each direction is shown, plus the largest gated dual GEMM for multiplication backward. The ordinal identifies the launch in each linked export. Timing comes from ordinary isolated execution. Counter replay measures tensor pipe activity and HBM throughput relative to sustained peak, active warp occupancy and decimal megabytes transferred.

| Note | Launch | µs | Tensor % | HBM % | Occupancy % | HBM MB |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(counters)}

**Attention.** The cuDNN forward and backward symbols carry the same `sm80` designation at both sizes. The main backward launch used {a["metrics"][REG]:.0f} registers per thread at 384 and {b["metrics"][REG]:.0f} at 768. Low HBM throughput alongside low tensor activity makes a pure HBM bandwidth limit unlikely. Check dependency and occupancy limits by comparing active warps and time on identical inputs. The dense forward products divided by measured HBM traffic give {intensity(base["attention"]):.1f} and {intensity(wide["attention"]):.1f} nominal FLOP/byte. The [384](../results/N01.md) and [768](../results/N02.md) notes give assumptions and counter details.

**Multiplication.** The batched copy led backward at both sizes, close to the gated dual GEMM. The latter used {next(x for k, p, x in selected(wide) if k == "multiply" and p == "backward" and symbol(x) == "Gated dual GEMM")["metrics"][REG]:.0f} registers per thread on its largest 768 backward launch. Test layout and projection traffic separately. Attributing every copy to a particular tensor would require a more detailed memory trace.

**Layer normalization.** {norm} The total live symbol time spans many sites and cannot be assigned to one call.

## How reliable is the comparison?

{method()}

{REBUILD}"""


def build():
    cases = {
        code: read(code)
        for code in CROPS
        if (ROOT / f"exports/details/{code}.json").exists()
    }
    assert {"N01", "N02", "N03"} <= cases.keys()
    for name in ("figures", "results", "reports"):
        (ROOT / name).mkdir(exist_ok=True)
    pages = {}
    for code, data in cases.items():
        svg(code, {code: data})
        pages[ROOT / f"results/{code}.md"] = result(code, data)
    svg("ncu", cases)
    pages[ROOT / "reports/ncu.md"] = report(cases)
    for path, body in pages.items():
        path.write_text(body + "\n")
    for path, body in pages.items():
        for url in re.findall(r"\]\(([^)]+)\)", body):
            if not url.startswith("https://") and not (path.parent / url).is_file():
                raise ValueError(f"Missing {url}")


if __name__ == "__main__":
    build()
