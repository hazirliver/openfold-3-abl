# ruff: noqa: E501
"""CPU follow-up job for paired, audited timing and Nsight captures."""

import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

if __package__:
    from scripts.openbind.profiling.nsys_panel import summarize
else:
    from nsys_panel import summarize
from scripts.openbind.summarize import compare, load_run, provenance

HERE = Path(__file__).resolve().parent
SIDES = ("baseline", "candidate")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def attempt(root, side, key):
    d = Path((root / side / "plan" / key).read_text().splitlines()[-1])
    require(d.resolve().parent == (root / side).resolve(), "Unexpected attempt path")
    return d


def run_path(d):
    return Path((d / "run").read_text().strip())


def check_trace(d, plan):
    expected = [plan[k] for k in ("backend", "crop")] + [
        "nsys",
        plan["first"] - 1,
        plan["last"] + 1,
        plan["stop"],
        plan["rank"],
    ]
    require(
        (d / "config").read_text().split() == list(map(str, expected)),
        "Unexpected configuration",
    )
    require((d / "partial-verified").exists(), "Prefix audit missing")
    run = run_path(d)
    ids = []
    draws = []
    losses = []
    for rank in range(8):
        path = run / "metrics" / f"rank-{rank:05d}.jsonl.partial"
        start, *events = map(json.loads, path.read_text().splitlines())
        require(
            start["rank"] == rank and start["step"] == 200 and start["world_size"] == 8,
            "Start mismatch",
        )
        ids.append(start["device_assignment"])
        rows = [e for e in events if e["event"] == "update"]
        require(
            [e["step"] for e in rows] == list(range(201, plan["stop"] + 1)),
            "Incomplete updates",
        )
        for e in rows:
            require(
                e["rank"] == rank
                and e["finite"]
                and math.isfinite(e["loss"])
                and math.isfinite(e["grad_norm"]),
                "Invalid rank or metrics",
            )
            (sample,) = e["microbatches"]
            draws.append(
                (
                    e["lr"],
                    sample["crop_sha256"],
                    sample["recycles"],
                    sample["valid_tokens"],
                )
            )
            losses.append(e["loss"])
    require(all(ids) and len(set(ids)) == 8, "Need eight distinct GPUs")
    prov = provenance(run, start, ids)
    require(
        all(
            prov.get(k)
            for k in ("runtime", "source", "data", "instrumentation", "placement")
        ),
        "Missing provenance",
    )
    return prov, draws, losses


def trace(d, plan, output):
    raw = d / f"rank-{plan['rank']}"
    report = raw / "window.nsys-rep"
    require(report.stat().st_size > 0, "Empty Nsight report")
    output.mkdir(parents=True)
    for file in (report, raw / "window.sqlite", d / "rank-0/telemetry.csv"):
        require(file.stat().st_size > 0, f"Missing or empty {file.name}")
        (output / file.name).symlink_to(file.resolve())
    with (output / "analysis.json").open("x") as stream:
        subprocess.run(
            [
                sys.executable,
                str(HERE / "nsys_extract.py"),
                str(raw / "window.sqlite"),
                "--detail",
                str(output / "detail.json"),
                "--rank",
                str(plan["rank"]),
                "--first",
                str(plan["first"]),
                "--last",
                str(plan["last"]),
            ],
            stdout=stream,
            check=True,
        )
    values = summarize(json.loads((output / "analysis.json").read_text()), plan["case"])
    values["busy_pct"] = 100 * values["gpu_busy_ms"] / values["wall_ms"]
    with (d / "rank-0/telemetry.csv").open() as f:
        data = list(csv.reader(f))[1:]
    require(len({row[1] for row in data if len(row) == 9}) == 8, "Incomplete telemetry")
    for i, key in [(4, "mean_temperature_c"), (5, "mean_power_w")]:
        values[key] = statistics.mean(
            float(row[i].split()[0])
            for row in data
            if len(row) == 9 and row[i].strip()[:1].isdigit()
        )
    return values


def clean_pair(a, b, world=8):
    check = compare(b, a)
    require(
        check["speedup"] is not None and check["same_rank_placement"],
        "Unmatched devices, inputs, dispatch, runtime or checkpoint",
    )
    for r in (a, b):
        require(
            r[0]["world_size"] == world and r[3] == list(range(221, 401)),
            "Expected 180 timed updates per GPU",
        )
    return dict(
        baseline=a[0]["seconds_per_update"],
        candidate=b[0]["seconds_per_update"],
        throughput_pct=(check["speedup"] - 1) * 100,
        max_loss_delta=check["max_abs_mean_loss_delta"],
    )


def clean_results(root, plan):
    if "zip_stream" in plan or plan.get("experiment") in ("zip-stream", "zip-wide-12"):
        from scripts.openbind.profiling.zip_compare import validate

        return validate(root, plan)
    if plan.get("shared_graph_loop"):
        from scripts.openbind.profiling.graph_depth import validate

        return validate(root, plan)
    rows = []
    for side, key, mode in plan["jobs"]:
        if side != "baseline" or mode != "off":
            continue
        runs = []
        for label in SIDES:
            d = attempt(root, label, key)
            require((d / "verified").exists(), "Missing full-run audit")
            runs.append(load_run(run_path(d)))
        rows.append(clean_pair(*runs))
    return rows


def main(root):
    plan = json.loads((root / "plan.json").read_text())
    code = plan["case"]
    lines = [
        f"# {code} · {plan['backend']} · {plan['crop']} tokens",
        "",
        f"Reference revision `{plan['reference']}`. Changed files: {len(plan['changes'])}. See plan.json for both sets of file digests.",
        "",
    ]
    results = {"clean": clean_results(root, plan)}
    if results["clean"]:
        delta = statistics.median(r["throughput_pct"] for r in results["clean"])
        lines.extend(
            [
                f"Median change in clean training throughput across {len(results['clean'])} pair(s): **{delta:+.2f}%**. Positive means faster. One pair is exploratory.",
                "",
                "| Pair | Baseline s/update | Candidate s/update | Throughput change | Max mean loss difference |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for i, r in enumerate(results["clean"], 1):
            lines.append(
                f"| {i} | {r['baseline']:.4f} | {r['candidate']:.4f} | {r['throughput_pct']:+.2f}% | {r['max_loss_delta']:.6g} |"
            )
    else:
        lines.append("Trace-only experiment. No clean speed estimate.")
    if plan.get("shared_graph_loop"):
        results["shared_graph_loop"] = True
        if plan.get("zip_stream"):
            results["zip_stream"] = True
            if plan["experiment"] == "zip-wide-12":
                results.update(
                    experiment=plan["experiment"],
                    zip_parity_sha256=plan["zip_parity_sha256"],
                )
                comparison = "Bounded reads vs wide native ZIP decoding at depth 12 with identical graph replay and optimizer work."
            else:
                comparison = "Bounded reads vs native ZIP decoding at depth 8 with identical graph replay and optimizer work."
        else:
            comparison = "Depth 8 vs 12 with identical bounded reads, graph replay and batched optimizer work. Clean timings only."
        lines.extend(
            [
                "",
                comparison,
                "",
            ]
        )
    else:
        add_traces(root, plan, results, lines)
    (root / "comparison.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    (root / "comparison.md").write_text("\n".join(lines))


def add_traces(root, plan, results, lines):
    code = plan["case"]
    paths = [attempt(root, side, code) for side in SIDES]
    a, b = [check_trace(d, plan) for d in paths]
    require(a[:2] == b[:2], "Trace inputs, runtime, placement or provenance differ")
    results["trace_loss_delta"] = max(
        abs(x - y) for x, y in zip(a[2], b[2], strict=True)
    )
    lines.extend(
        [
            "",
            f"## Rank {plan['rank']} · updates {plan['first']}–{plan['last']}",
            "",
            "Use these diagnostic differences to explain clean timings. GPU work sums concurrent operations. Temperature and power include startup and export.",
            "",
            "| Metric | Baseline | Candidate | Candidate − baseline |",
            "|---|---:|---:|---:|",
        ]
    )
    for label, d in zip(SIDES, paths, strict=True):
        results[label] = trace(d, plan, root / "traces" / label)
    for key, title in (
        ("wall_ms", "Wall ms/update"),
        ("gpu_work_ms", "Summed GPU ms/update"),
        ("busy_pct", "GPU busy %"),
        ("wait", "Input wait in idle gaps ms/update"),
        ("att", "Attention work ms/update"),
        ("mult", "Multiplication work ms/update"),
        ("nccl_without_other_activity_ms", "NCCL alone ms/update"),
        ("mean_temperature_c", "Temperature °C"),
        ("mean_power_w", "Power W/GPU"),
    ):
        x, y = [results[s][key] for s in SIDES]
        lines.append(f"| {title} | {x:.3f} | {y:.3f} | {y - x:+.3f} |")
    lines.extend(
        [
            "",
            f"Maximum per-rank loss difference across the diagnostic runs: {results['trace_loss_delta']:.6g}. Check numerical equivalence separately. A matched audit alone cannot establish correctness.",
            "",
        ]
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
