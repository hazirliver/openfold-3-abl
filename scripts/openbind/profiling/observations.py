# ruff: noqa: E501
"""Rebuild step-aligned telemetry from monotonic NVML and trainer clocks."""

import bisect
import csv
import hashlib
import json
import math
from collections import Counter
from statistics import fmean

from scripts.openbind.summarize import require

GAUGES = ("watts", "temp", "gpu", "memory", "used_gib", "sm_mhz", "mem_mhz", "limited")
HOST = ("ticks", "idle", "read", "write", "ram_gib")


def average(rows, times, lo, hi, leader):
    """Clip both edges. Integrate gauges, difference cumulative counters."""
    i = bisect.bisect_right(times, lo) - 1
    j = bisect.bisect_left(times, hi)
    require(0 <= i < j < len(rows) and lo < hi, "Telemetry does not bracket the window")
    keys = GAUGES + (("ram_gib",) if leader else ())
    total = Counter()
    for a, b in zip(rows[i:j], rows[i + 1 : j + 1], strict=True):
        dt = b["t"] - a["t"]
        begin = max(lo, a["t"])
        end = min(hi, b["t"])
        span = end - begin
        alpha = ((begin + end) / 2 - a["t"]) / dt
        for k in keys:
            total[k] += span * ((1 - alpha) * a[k] + alpha * b[k])
        for k in ("mj", "ticks", "idle", "read", "write") if leader else ("mj",):
            total[k] += (b[k] - a[k]) * span / dt
    result = {k: total[k] / (hi - lo) for k in keys}
    result.update(seconds=hi - lo, joules=total["mj"] / 1000)
    if leader:
        if total["ticks"] <= 0:
            raise ValueError("Missing CPU ticks")
        result.update(
            cpu=100 * (1 - total["idle"] / total["ticks"]),
            read_mib_s=total["read"] / 2**20 / (hi - lo),
            write_mib_s=total["write"] / 2**20 / (hi - lo),
        )
    return result


def device(record, per):
    bounds = record["bounds"]
    require(
        [s for s, t in bounds] == list(range(200, 401)), "Missing update boundaries"
    )
    times = [t for s, t in bounds]
    require(
        all(math.isfinite(t) and t > p for p, t in zip(times, times[1:], strict=False)),
        "Invalid update clock",
    )
    rank = record["rank"]
    leader = rank % per == 0
    require(
        divmod(rank, per) == (record["node"], record["local"]),
        "Non-block rank placement",
    )
    rows = record["samples"]
    stamps = [r["t"] for r in rows]
    require(
        len(rows) > 2
        and all(0 < b - a <= 6 for a, b in zip(stamps, stamps[1:], strict=False)),
        "Missing or unordered telemetry",
    )
    for row in rows:
        # Idle is bit 0. Report any other asserted clock event separately.
        row["limited"] = 100 * bool(row["reasons"] & ~1)
        require(
            all(
                math.isfinite(row[k]) and row[k] >= 0
                for k in GAUGES + ("mj",) + (HOST if leader else ())
            )
            and max(row["gpu"], row["memory"]) <= 100,
            "Invalid sensor reading",
        )
    require(
        all(b["mj"] >= a["mj"] for a, b in zip(rows, rows[1:], strict=False)),
        "Energy counter reset",
    )

    if leader:
        for a, b in zip(rows, rows[1:], strict=False):
            require(
                0 <= b["idle"] - a["idle"] <= b["ticks"] - a["ticks"]
                and b["read"] >= a["read"]
                and b["write"] >= a["write"],
                "Worker counter reset",
            )

    def window(i, j):
        return average(rows, stamps, times[i], times[j], leader)

    phases = [window(0, 20), window(20, 200)]
    steps = [window(i, i + 1) for i in range(200)]
    for phase, start, end in zip(phases, (0, 20), (20, 200), strict=True):
        require(
            phase["joules"] > 0
            and math.isclose(
                phase["joules"],
                sum(s["joules"] for s in steps[start:end]),
                rel_tol=1e-7,
            ),
            "Energy does not reconcile",
        )
        section = [r for r in rows if times[start] <= r["t"] < times[end]]
        require(bool(section), "No sensor samples in phase")
        phase["peak_temp"] = max(r["temp"] for r in section)
        phase["reason_mask"] = 0
        for s in section:
            phase["reason_mask"] |= s["reasons"]
    return phases, steps


def combine(rows, steps):
    result = {k: fmean(row[k] for row in rows) for k in GAUGES}
    for key in ("cpu", "ram_gib", "read_mib_s", "write_mib_s"):
        result[key] = fmean(row[key] for row in rows if key in row)
    result["peak_temp"] = max(row["peak_temp"] for row in rows)
    result["joules"] = sum(row["joules"] for row in rows)
    result["j_update"] = result["joules"] / steps
    result["gpu_spread"] = max(row["gpu"] for row in rows) - min(
        row["gpu"] for row in rows
    )
    return result


def training(root, plan, key, summary, rate, writer):
    per = plan["per_node"]
    world = per * plan["nodes"]
    files = sorted((root / "observations" / key).glob("gpu-*.json"))
    require(len(files) == world, "Incomplete GPU telemetry")
    devices = []
    warm = []
    timed = []
    job = summary["run"].split("-")[-1]
    for rank, path in enumerate(files):
        r = json.loads(path.read_text())
        require(r["rank"] == rank and r["job"] == job, "Wrong rank or telemetry job")
        devices.append(r["device"])
        (w, t), steps = device(r, per)
        warm.append(w)
        timed.append(t)
        for i, step in enumerate(steps):
            writer.writerow(
                dict(
                    arm_round=key,
                    rank=rank,
                    node=rank // per,
                    step=i + 201,
                    phase="warmup" if i < 20 else "timed",
                    **step,
                )
            )
    digest = hashlib.sha256(json.dumps(devices).encode()).hexdigest()
    require(
        len(set(devices)) == world and digest == summary["provenance"]["placement"],
        "Wrong GPU assignments",
    )
    seconds = summary["timed_seconds"]
    require(
        math.isclose(max(r["seconds"] for r in timed), seconds, abs_tol=1e-6),
        "Telemetry time mismatch",
    )
    totals = combine(timed, 180)
    totals["tokens_j"] = rate * seconds / totals["joules"]
    return dict(
        warmup=combine(warm, 20),
        timed=totals,
        gpus=timed,
        warmup_gpus=warm,
        nodes=[combine(timed[i : i + per], 180) for i in range(0, world, per)],
    )


def trace_summary(report, rank):
    windows = report["windows"]
    require(
        report["rank"] == rank
        and not report["warnings"]
        and set(windows) == set(map(str, range(233, 238)))
        and report["requested_steps"] == [233, 237],
        "Incomplete or mismatched Nsight trace",
    )

    for window in windows.values():
        active = window["gpu_busy_ms"]
        gap = window["no_recorded_activity_ms"]
        collective = window["activity"].get("nccl", {}).get("busy_ms", 0)
        require(
            gap >= 0
            and 0 <= window["nccl_without_other_activity_ms"] <= collective <= active
            and math.isclose(active + gap, window["wall_ms"], abs_tol=1e-4),
            "Invalid GPU window",
        )

    def avg(fn):
        return fmean(fn(w) for w in windows.values())

    def host(w, name, key="union_ms"):
        return w["host"].get(name, {}).get(key, 0)

    wall = avg(lambda w: w["wall_ms"])
    busy = avg(lambda w: w["gpu_busy_ms"])
    idle = avg(lambda w: w["no_recorded_activity_ms"])
    solo = avg(lambda w: w["nccl_without_other_activity_ms"])
    overlap = avg(lambda w: w["activity"].get("nccl", {}).get("busy_ms", 0)) - solo
    require(
        wall > 0
        and busy > 0
        and math.isclose(wall, busy + idle, abs_tol=1e-4)
        and overlap >= -1e-4,
        "Unreconciled GPU activity",
    )
    require(
        report["kernels"] and report["coverage"]["attributed_records"] > 0,
        "Missing kernel attribution",
    )
    if "all_kernels" in report:
        totals = report["all_kernels"]
        check_calls = sum(v["calls"] for v in totals.values())
        require(
            bool(totals)
            and all(
                math.isfinite(v["ms"]) and v["ms"] >= 0 and v["calls"] > 0
                for v in totals.values()
            ),
            "Bad kernel aggregate",
        )
        require(
            sum(v["calls"] for v in report["kernels"].values())
            <= check_calls
            <= report["coverage"]["device_records"],
            "Kernel coverage mismatch",
        )
        require(
            sum(v["ms"] for v in totals.values())
            <= sum(w["gpu_work_ms"] for w in windows.values()) + 0.001,
            "Kernel work exceeds recorded GPU work",
        )
    return dict(
        wall=wall,
        busy=100 * busy / wall,
        idle=idle,
        solo=solo,
        overlap=max(0, overlap),
        wait=avg(lambda w: host(w, "wait", "without_recorded_gpu_ms")),
        sync=avg(lambda w: host(w, "api_sync")),
        launch=avg(lambda w: host(w, "runtime_launch_api")),
        calls=avg(lambda w: host(w, "runtime_launch_api", "calls")),
    )


def fingerprints(root):
    raw = root / "observations"
    return {
        str(path.relative_to(raw)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(raw.rglob("*.json"))
    }


def inspect(root, plan, data, records):
    output = {}
    with (root / "steps.csv").open("w", newline="") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=(
                "arm_round",
                "rank",
                "node",
                "step",
                "phase",
                "seconds",
                "joules",
                *GAUGES,
                "cpu",
                "ram_gib",
                "read_mib_s",
                "write_mib_s",
            ),
        )
        writer.writeheader()
        for arm, rows in data.items():
            for i, row in enumerate(rows, 1):
                key = f"{arm}-{i}"
                output[key] = training(
                    root, plan, key, records[key], row["tokens"], writer
                )
    profiles = {}
    if plan.get("profiles"):
        jobs = [
            s.split() for s in (root / "submission/profiles").read_text().splitlines()
        ]
        require(
            [j[:2] for j in jobs] == [j[:2] for j in plan["profiles"]],
            "Missing replay job",
        )
        for _side, key, job in jobs:
            record = json.loads((root / "observations" / (key + ".json")).read_text())
            arm = key.split("-")[0]
            clean = records[arm + "-1"]
            world = clean["world_size"]
            require(
                record["job"] == job
                and record["reference"] == clean["run"]
                and record["provenance"] == clean["provenance"]
                and record["prefix"]
                == dict(first=201, last=244, ranks=world, matched=44 * world),
                "Replay identity or sample mismatch",
            )
            require(len(record["traces"]) == plan["nodes"], "Missing worker trace")
            profiles[arm] = [
                trace_summary(trace, n * plan["per_node"])
                for n, trace in enumerate(record["traces"])
            ]
        require(set(profiles) == {"native", "candidate"}, "Need a matched replay pair")
    return dict(runs=output, profiles=profiles)


def present(root, results, labels, bars):
    from statistics import median

    runs = results["runs"]
    arms = list(dict.fromkeys(key.split("-")[0] for key in runs))

    def med(arm, field):
        return median(
            v["timed"][field] for k, v in runs.items() if k.startswith(arm + "-")
        )

    fields = [
        ("GPU energy per update · joules, all ranks", "j_update"),
        ("Valid tokens per GPU joule · higher is better", "tokens_j"),
        ("Average power per GPU · watts", "watts"),
        ("GPU active time · %", "gpu"),
        ("Memory read/write activity · % of time", "memory"),
        ("Peak sampled GPU temperature · °C", "peak_temp"),
    ]
    bars(
        root / "infrastructure.svg",
        "Steady state   /   updates 221–400",
        [(label, {a: med(a, key) for a in arms}) for label, key in fields],
        arms,
        labels,
    )
    lines = [
        "",
        "## Energy and utilization",
        "",
        "NVML cumulative board energy, excluding host power. Timed charts use paired-run medians. Memory activity measures time with reads or writes. It does not estimate bandwidth. Clock events exclude idle. Host CPU, RAM and local block I/O include other activity on each worker.",
        "",
        "![Infrastructure](infrastructure.svg)",
        "",
        "| Arm and round | Phase | J/update | W/GPU | GPU % | Memory % | Used GiB | SM MHz | Mem MHz | Peak °C | Clock events % | GPU spread pp |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, run in runs.items():
        for phase in ("warmup", "timed"):
            r = run[phase]
            lines.append(
                f"| {key} | {phase} | {r['j_update']:.0f} | {r['watts']:.1f} | {r['gpu']:.1f} | {r['memory']:.1f} | {r['used_gib']:.2f} | {r['sm_mhz']:.0f} | {r['mem_mhz']:.0f} | {r['peak_temp']:.0f} | {r['limited']:.1f} | {r['gpu_spread']:.1f} |"
            )
    lines += [
        "",
        "| Arm and round | Node | J/update | GPU % | CPU % | RAM GiB | Read MiB/s | Write MiB/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, run in runs.items():
        for n, r in enumerate(run["nodes"]):
            lines.append(
                f"| {key} | {n} | {r['j_update']:.0f} | {r['gpu']:.1f} | {r['cpu']:.1f} | {r['ram_gib']:.1f} | {r['read_mib_s']:.2f} | {r['write_mib_s']:.2f} |"
            )
    with (root / "infrastructure.csv").open("w", newline="") as f:
        fields = list(
            dict.fromkeys(
                k for run in runs.values() for gpu in run["gpus"] for k in gpu
            )
        )
        writer = csv.DictWriter(f, fieldnames=["arm_round", "phase", "rank", *fields])
        writer.writeheader()
        for key, run in runs.items():
            for phase, field in (("warmup", "warmup_gpus"), ("timed", "gpus")):
                for rank, gpu in enumerate(run[field]):
                    writer.writerow(dict(arm_round=key, phase=phase, rank=rank, **gpu))
    lines += [
        "",
        "## Candidate energy comparison",
        "",
        "GPU board energy includes every training rank. Comparisons use the median ratio across matched rounds.",
        "",
        "| Compared with | J/update change | Tokens/J change |",
        "|---|---:|---:|",
    ]
    for arm in arms:
        if arm == "candidate":
            continue
        changes = []
        for metric in ("j_update", "tokens_j"):
            changes.append(
                median(
                    runs["candidate-" + k.split("-")[1]]["timed"][metric]
                    / run["timed"][metric]
                    - 1
                    for k, run in runs.items()
                    if k.startswith(arm + "-")
                )
            )
        lines.append(f"| {labels[arm]} | {changes[0]:+.2%} | {changes[1]:+.2%} |")
    timeline(root, labels)
    lines += [
        "",
        "## Changes over training",
        "",
        "Each horizontal position represents one update. Shading marks the first 20 warmup updates. The node and rank tables use time-weighted means.",
        "",
        "![Training timeline](telemetry.svg)",
        "",
    ]
    for key, run in runs.items():
        thermal = [str(i) for i, r in enumerate(run["gpus"]) if r["reason_mask"] & 0x60]
        capped = [str(i) for i, r in enumerate(run["gpus"]) if r["reason_mask"] & 0x04]
        if thermal or capped:
            lines += [
                f"{key} · timed thermal slowdown ranks {', '.join(thermal) or 'none'} · software power cap ranks {', '.join(capped) or 'none'}.",
                "",
            ]
    if results["profiles"]:
        lines += profile_lines(root, results["profiles"], labels, bars)
    return lines


def profile_lines(root, profiles, labels, bars):
    fields = [
        ("Idle gaps · ms", "idle"),
        ("Input waits in idle gaps · ms", "wait"),
        ("NCCL alone · ms", "solo"),
        ("NCCL overlapping other GPU activity · ms", "overlap"),
        ("Host CUDA synchronization · ms", "sync"),
        ("Host runtime launch APIs · ms", "launch"),
    ]
    means = {
        k: {arm: fmean(n[k] for n in nodes) for arm, nodes in profiles.items()}
        for _, k in fields
    }
    bars(
        root / "replay.svg",
        "Nsight replay   /   mean milliseconds per update",
        [(label, means[k]) for label, k in fields],
        profiles,
        labels,
    )
    lines = [
        "",
        "## Separate diagnostic replays",
        "",
        "One rank per node. Five EMA-to-EMA intervals, 233–237. Host synchronization and launches can overlap GPU work. Idle gaps mean no recorded GPU activity. Replay durations include instrumentation. Only clean runs contribute throughput.",
        "",
        "![Nsight](replay.svg)",
        "",
        "| Arm | Node | ms/update | Busy % | Idle ms | Input gap ms | NCCL alone ms | NCCL overlap ms | Sync ms | Launch API ms | Launch calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    kernels = {}
    names = {}
    coverage = []
    formats = set()
    for arm, nodes in profiles.items():
        traces = json.loads(
            (root / "observations" / (arm + "-profile.json")).read_text()
        )["traces"]
        kernels[arm] = Counter()
        for i, r in enumerate(nodes):
            lines.append(
                f"| {labels[arm]} | {i} | {r['wall']:.2f} | {r['busy']:.2f} | {r['idle']:.2f} | {r['wait']:.2f} | {r['solo']:.2f} | {r['overlap']:.2f} | {r['sync']:.2f} | {r['launch']:.2f} | {r['calls']:.0f} |"
            )
            trace = traces[i]
            count = trace["coverage"]
            coverage.append(count["attributed_records"] / count["device_records"])
            formats.add("all_kernels" in trace)
            for digest, item in trace.get("all_kernels", trace["kernels"]).items():
                names[digest] = item["name"]
                kernels[arm][digest] += item["ms"] / (5 * len(nodes))
    require(len(formats) == 1, "Mixed kernel coverage")
    complete = formats.pop()
    base = kernels["native"]
    new = kernels["candidate"]
    require(bool(names), "No kernels")
    top = sorted(names, key=lambda k: -max(base[k], new[k]))[:12]

    def delta(k):
        return new[k] - base[k]

    for k in [max(names, key=delta), min(names, key=delta)]:
        if k not in top:
            top.append(k)
    lines += [
        "",
        "## Largest kernels" if complete else "## Largest attributed kernels",
        "",
        f"Python phase markers covered {min(coverage):.1%}–{max(coverage):.1%} of recorded device activities. "
        + (
            "The ranking includes all recorded kernels clipped to the five-step window."
            if complete
            else "This older capture ranks only launches attributed to markers."
        ),
        "",
        "Summed work per sampled rank and update, including concurrent launches. A missing symbol can reflect fusion or renaming. The table includes both extremes of the change in attributed time.",
        "",
        "| Kernel · symbol hash | Native ms | Candidate ms | Δ ms |",
        "|---|---:|---:|---:|",
    ]
    with (root / "kernels.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["symbol", "hash", "native_ms", "candidate_ms", "delta_ms"])
        for key in sorted(names, key=lambda k: -max(base[k], new[k])):
            writer.writerow([names[key], key, base[key], new[key], delta(key)])
    for k in top:
        lines.append(
            f"| {names[k]} · {k[:8]} | {base[k]:.3f} | {new[k]:.3f} | {delta(k):+.3f} |"
        )
    lines += [
        "",
        "## Diagnostic differences",
        "",
        "These intervals overlap. A larger NCCL interval can include time waiting for a peer. Use the original traces to investigate before assigning a cause.",
        "",
        "| Interval | Candidate minus native, ms/update |",
        "|---|---:|",
    ]
    for title, key in fields:
        change = means[key]["candidate"] - means[key]["native"]
        lines.append(f"| {title.split(' · ')[0]} | {change:+.2f} |")
    return lines


def timeline(root, labels):
    """Visualize within-run drift for round 1. Preserve all ranks in steps.csv."""
    from collections import defaultdict
    from xml.sax.saxutils import escape

    series = defaultdict(list)
    fields = (
        ("watts", "Power · W per GPU"),
        ("gpu", "GPU active · %"),
        ("memory", "Memory active · %"),
        ("temp", "Temperature · °C"),
    )
    with (root / "steps.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["arm_round"] in ("native-1", "candidate-1"):
                for field, _ in fields:
                    series[row["arm_round"], field, int(row["step"])].append(
                        float(row[field])
                    )
    colors = {"native": "#25496f", "candidate": "#bd4b19"}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 795" width="920" height="795"><rect width="100%" height="100%" fill="#f5f7fb"/><g font-family="sans-serif" font-size="15" fill="#1a2e46">',
        '<text x="20" y="32" font-size="20">Round 1   /   GPU means per update</text>',
    ]
    for i, arm in enumerate(colors):
        parts.append(
            f'<text x="{590 + 145 * i}" y="32" fill="{colors[arm]}">{escape(labels[arm])}</text>'
        )
    for n, (field, title) in enumerate(fields):
        top = 80 + n * 176
        high = {"watts": 700, "gpu": 100, "memory": 100, "temp": 100}[field]
        high = max(
            high, max(max(v) for (arm, k, step), v in series.items() if k == field)
        )
        parts.append(
            f'<text x="70" y="{top - 8}">{title}</text><rect x="70" y="{top}" width="82" height="125" fill="#f1e2c9"/>'
        )
        for tick in (0, 0.5, 1):
            y = top + 125 * (1 - tick)
            parts.append(
                f'<path d="M70 {y}h820" stroke="#cbd5df"/><text x="15" y="{y + 4}">{high * tick:g}</text>'
            )
        for arm, color in colors.items():
            points = " ".join(
                f"{72 + (i - 201) * 4.1:.1f},{top + 125 - 125 * fmean(series[arm + '-1', field, i]) / high:.2f}"
                for i in range(201, 401)
            )
            parts.append(
                f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="1.6"/>'
            )
    parts.append(
        '<text x="70" y="766">201</text><text x="143" y="766">221</text><text x="467" y="766">300</text><text x="862" y="766">400</text></g></svg>'
    )
    (root / "telemetry.svg").write_text("\n".join(parts))
