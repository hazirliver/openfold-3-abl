"""Regenerate one result note and SVG from sanitized Nsight analysis JSON."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from xml.sax.saxutils import escape


def breakdown(rows, title):
    """Columns show time budgets. Their order is not chronological."""
    width, height = 980, 146 + 46 * len(rows)
    scale = 730 / max(w["wall_ms"] for w in rows.values())
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"'
        f' viewBox="0 0 {width} {height}" role="img">',
        f"<title>{escape(title)}</title>",
        '<rect width="100%" height="100%" fill="#f6f8fb"/>',
        '<g font-family="sans-serif" font-size="17" fill="#112743">',
        f'<text x="24" y="35" font-size="22" font-weight="bold">{escape(title)}</text>',
    ]
    parts = [
        ("gpu_busy_ms", "#146a82", "Recorded GPU activity"),
        ("no_recorded_activity_ms", "#edbb72", "No recorded activity"),
    ]
    for index, (_, color, label) in enumerate(parts):
        x = 24 + 260 * index
        svg.append(f'<rect x="{x}" y="56" width="16" height="16" fill="{color}"/>')
        svg.append(f'<text x="{x + 23}" y="70">{label}</text>')
    for index, (step, w) in enumerate(rows.items()):
        x, y = 98.0, 92 + index * 46
        svg.append(f'<text x="24" y="{y + 20}">{int(step)}</text>')
        for k, color, label in parts:
            size = w[k] * scale
            svg.append(
                f'<rect x="{x:.3f}" y="{y}" width="{size:.3f}" height="26"'
                f' fill="{color}"><title>{label} {w[k]:,.2f} ms</title></rect>'
            )
            x += size
        svg.append(f'<text x="{x + 8:.2f}" y="{y + 20}">{w["wall_ms"]:,.1f} ms</text>')
    svg.append(
        f'<text x="24" y="{height - 20}" font-size="15">'
        "One rank, bounded by consecutive EMA starts. Bar segments show totals only."
        "</text></g></svg>"
    )
    return "\n".join(svg) + "\n"


def host(w, phase, metric="union_ms"):
    value = w["host"].get(phase, {}).get(metric)
    return "—" if value is None else f"{value:,.1f}"


def render(report, evidence, backend, crop, digest, overhead=None):
    rank = int(report["rank"])
    rows = report["windows"]
    first, last = map(int, report["requested_steps"])
    if not rows:
        raise ValueError("Missing windows")
    for step, w in rows.items():
        if not first <= int(step) <= last:
            raise ValueError("Update out of range")
        if (
            not math.isclose(
                w["wall_ms"],
                w["gpu_busy_ms"] + w["no_recorded_activity_ms"],
                abs_tol=0.000002,
            )
            or w["wall_ms"] <= 0
        ):
            raise ValueError("Wall time does not reconcile")
    total = sum(w["wall_ms"] for w in rows.values())
    busy = sum(w["gpu_busy_ms"] for w in rows.values())
    coverage = report["coverage"]
    matched = coverage.get("attributed_records", 0)
    count = coverage.get("device_records", 0)
    title = f"{evidence} · {backend} {crop} · rank {rank} · GPU activity by update"
    lines = [
        f"# {title}",
        "",
        f"Rank {rank} recorded GPU activity during {100 * busy / total:.1f}% of "
        f"{total / 1000:.3f} s across {len(rows)} update intervals."
        if count
        else "No matching GPU activity. Utilization is unknown.",
        "",
        f"How much time coincided with GPU work? Nsight Systems traced CUDA, NVTX "
        f"and OS runtime on one rank of the eight-H100 stock continuation from "
        f"step 200. The requested updates were {first}–{last}. "
        "The start of each EMA call approximates the previous callback boundary. "
        "A step includes the preceding update’s EMA and input wait.",
        "",
    ]
    if report["warnings"]:
        lines.extend(["**Partial capture.** " + " · ".join(report["warnings"]), ""])
    if overhead is None:
        lines.append(
            "Disturbance is unmeasured here. Use clean controls for throughput."
        )
    else:
        lines.append(
            f"The interval differed by {100 * (total / overhead - 1):+.1f}% "
            f"from the matched {overhead:,.1f} ms control window. "
            "Run variability contributes to this difference."
        )
    lines.extend(
        [
            "",
            f"![Per-update GPU busy and unobserved time](../figures/{evidence}.svg)",
            "",
            "Time is in milliseconds. Device work adds concurrent records. "
            "Busy time counts their union. The gap is wall time minus that union.",
            "",
            "| Update | Wall | Work | Busy | Gap | NCCL alone | Input wait in gap | "
            "CUDA sync in averaging |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for step, w in rows.items():
        lines.append(
            f"| {step} | {w['wall_ms']:,.1f} | {w['gpu_work_ms']:,.1f} | "
            f"{w['gpu_busy_ms']:,.1f} | {w['no_recorded_activity_ms']:,.1f} | "
            f"{w['nccl_without_other_activity_ms']:,.1f} | "
            f"{host(w, 'wait', 'without_recorded_gpu_ms')} | "
            f"{host(w, 'api_sync_in_averaging')} |"
        )
    lines.extend(
        [
            "",
            "Dashes indicate missing ranges. NCCL alone counts kernels named "
            "NCCL with no other recorded activity. This can include waiting for "
            "peers. CPU synchronization can overlap GPU execution.",
            "",
        ]
    )
    if "236" in rows and "237" in rows:

        def delta(key):
            return rows["236"][key] - rows["237"][key]

        lines.extend(
            [
                f"Update 236 minus 237 gives {delta('wall_ms'):+,.1f} ms wall, "
                f"{delta('gpu_busy_ms'):+,.1f} ms busy and "
                f"{delta('no_recorded_activity_ms'):+,.1f} ms of gaps. "
                "Compare all ranks’ arrival times before assigning a cause.",
                "",
            ]
        )
    lines.extend(
        [
            "## Candidate launches",
            "",
            "Each row shows the kernel with the most time running alone on this rank. "
            "Kernel IDs resolve to private symbol and launch geometry records. Another "
            "rank or a dependency can limit recoverable time.",
            "",
            "| Update | Kernel ID | Solo ms | Work ms | Small DtoH in averaging |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for step, w in rows.items():
        if w["kernel_targets"]:
            k = w["kernel_targets"][0]
            small = (
                report["issued_counts"].get(step, {}).get("small_DtoH_in_averaging", 0)
            )
            lines.append(
                f"| {step} | `{k['id']}` | {k['solo_ms']:,.2f} | "
                f"{k['work_ms']:,.2f} | {small:,} |"
            )
    lines.extend(
        [
            "",
            f"{matched:,} of {count:,} device records were linked by process and CUDA "
            "correlation ID to an innermost same-thread phase. Copies of 1–8 bytes "
            "to the host are scalar-read candidates. Unmarked autograd threads and "
            "boundary crossings can reduce coverage. Check collection logs for losses. "
            "An empty interval alone cannot establish GPU idleness.",
            "",
            "## Reproduce",
            "",
            f"Evidence `{evidence}` covers rank {rank}, updates {first}–{last}. "
            f"SHA-256 of the aggregate input is `{digest}`. "
            "Run the extractor on the private worker. The second command uses the "
            "sanitized aggregate only. Set OUT to the campaign report directory.",
            "",
            "```bash",
            "python3 scripts/openbind/profiling/nsys_extract.py window.sqlite "
            f"--rank {rank} --first {first} --last {last} > analysis.json",
            "python3 scripts/openbind/profiling/nsys_report.py analysis.json "
            f'--id {evidence} --backend {backend} --crop {crop} --out "$OUT"'
            + (f" --control-ms {overhead}" if overhead is not None else ""),
            "```",
            "",
        ]
    )
    return "\n".join(lines), breakdown(rows, title)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("analysis", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--backend", choices=["cueq", "native", "triton"], default="cueq")
    p.add_argument("--crop", type=int, choices=[384, 640, 768], default=384)
    p.add_argument("--control-ms", type=float)
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", args.id):
        p.error("Invalid evidence ID")
    if args.control_ms is not None and not (0 < args.control_ms < math.inf):
        p.error("Control duration must be finite and positive")
    raw = args.analysis.read_bytes()
    note, plot = render(
        json.loads(raw),
        args.id,
        args.backend,
        args.crop,
        hashlib.sha256(raw).hexdigest(),
        args.control_ms,
    )
    for name, extension, content in [("figures", "svg", plot), ("results", "md", note)]:
        dest = args.out / name
        dest.mkdir(exist_ok=True, parents=True)
        (dest / f"{args.id}.{extension}").write_text(content)


if __name__ == "__main__":
    main()
