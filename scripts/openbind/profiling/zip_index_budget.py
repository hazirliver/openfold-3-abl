"""Sensitivity to reducing the whole post-rollout interval at 384 tokens.

Pipe --emit into PYTHONPATH=candidate/src python3 -BS - 9594 9595 in the
phase campaign. Feed the numeric result to this module locally for Markdown
or use --json for the underlying table.
"""

import argparse
import hashlib
import inspect
import json
import math
import sys
from pathlib import Path
from statistics import fmean

from scripts.openbind.profiling import zip_handoff_budget as budget
from scripts.openbind.profiling import zip_phase_size as phase
from scripts.openbind.profiling.hopper_checks import require, unique

ROOT = phase.ROOT
STEPS = range(221, 401)
CUTS = (25, 40, 50, 60)
CAPTURE = "34b001aa41f2f934cc7927862fc07416aa8407035e8de2fc27bd9b3797e7b2ff"
PAIRS = (
    (
        "zip-wide-12-index-receiver.json",
        "a2c2041397ee3757ff6e246469d468647f036ddb7098f251afec9cd5d729c7e6",
    ),
    (
        "zip-wide-12-index-receiver-reverse.json",
        "824c20c128212979bd4e5adbdfe271a39f0c8793a89804b48cb8a826b0a4f5a3",
    ),
    (
        "group-index-batch-768-pair.json",
        "cc6a53500bae7dc1d418daf850a78468a085460643281d90f5d85a5b6e6c58f5",
    ),
    (
        "group-index-batch-768-reverse-pair.json",
        "3b31339399771606ddfe14ec6d76b8b04e3be25ae69efb07941f4dc8cef6bb53",
    ),
)


def collect(report, root, jobs):
    """Retain only relative times for the candidate, ordered by step and rank."""
    from scripts.openbind.profiling import queue_thread

    report.require(jobs == (9594, 9595), "Unexpected phase jobs")
    proof = report.extract(root, *jobs)
    stamp = list(hashlib.sha256(report.canonical(proof).encode()).digest())
    job = jobs[1]
    with report.clock.window():
        attempt, _ = report.graph_depth.receipt_paths(
            root, "candidate", report.zip_suffix.KEY, str(job)
        )
        parts = [
            report.skew.intervals(r, report.energy.segments)
            for r in report.clock.check(attempt)
        ]
        deliveries = []
        for rank in range(8):
            path = attempt / f"rank-{rank}/receiver.json"
            report.require(path.is_file() and path.resolve() == path, "Bad receiver")
            record = json.loads(
                path.read_bytes(), object_pairs_hook=report.clock._unique
            )
            queue_thread.check_record(record, rank, count=200)
            deliveries.append(record["deliveries"]["draws"])
        rows = []
        for step in range(221, 401):
            start = min(p[step][0] for p in parts)
            batch = []
            for costs, draws in zip(parts, deliveries, strict=True):
                _, entry, cost = costs[step]
                draw = draws[step - 201]
                report.require(draw["ordinal"] == step - 200, "Misordered receiver")
                row = [
                    entry - start,
                    cost["post_rollout"],
                    draw["ready_minus_request_ns"],
                ]
                report.require(all(type(t) is int for t in row), "Noninteger clock")
                batch.append(row)
            rows.append(batch)
    return dict(job=job, first=221, last=400, proof_sha256=stamp, rows=rows)


def emit():
    base, marker, _ = phase.emit().partition("def check(ok):")
    require(marker and "def extract(" in base)
    return "\n".join(
        [
            base,
            inspect.getsource(phase.canonical),
            inspect.getsource(collect),
            """def check_source():
    for side in ("baseline", "candidate"):
        source = Path.cwd() / side / "src/openfold3/core/utils/permutation_alignment.py"
        require(source.resolve(strict=True) == source, "Unexpected source path")
        require(hashlib.sha256(source.read_bytes()).hexdigest() ==
                "7f51dea4f3ce3aad9d4886783782f2e7986b58019325dda5e7d5f586e0639935",
                "Expected stock indexing in the retention comparison")

try:
    jobs = tuple(map(int, sys.argv[1:]))
    check_source()
    capture = collect(sys.modules[__name__], Path.cwd(), jobs)
    print(json.dumps(capture, separators=(",", ":"), allow_nan=False))
except Exception:
    sys.exit("Invalid 384-token post-rollout capture")""",
        ]
    )


def measured(folder):
    records = []
    for name, pin in PAIRS:
        pair = phase.load(folder / name, pin)
        if pair["crop"] == 384:
            trial, control, method = pair["candidate"], pair["baseline"], "ordered"
        else:
            trial, control, method = pair["indexed"], pair["control"], "batched"
        a, b = control["seconds_per_update"], trial["seconds_per_update"]
        records.append(
            dict(
                file=name,
                crop=pair["crop"],
                method=method,
                stock=control["job"],
                trial=trial["job"],
                saved_ms=1000 * (a - b),
                gain_pct=100 * (a / b - 1),
            )
        )
    return records


def project(rows, cut_pct, tau):
    """Use zip_phase_size.project's queue rule with proportional savings."""
    require(rows and 0 <= cut_pct <= 100 and tau in phase.TAU)
    lead, changed = 0.0, 0
    for batch in rows:
        last = max(range(len(batch)), key=lambda i: batch[i][0])
        new = [
            entry - post * cut_pct / 100 - min(lead, tau * lead + max(0, -offset))
            for entry, post, offset in batch
        ]
        lead = batch[last][0] - max(new)
        changed += new.index(max(new)) != last
    return dict(tau=tau, changed=changed, ms_per_update=lead / len(rows) / 1e6)


def threshold(rows, target_ms, tau):
    """Smallest tenth of a percentage point passing the requested rate."""
    lo, hi = 0, 1001
    while lo < hi:
        mid = (lo + hi) // 2
        if project(rows, mid / 10, tau)["ms_per_update"] >= target_ms:
            hi = mid
        else:
            lo = mid + 1
    return lo / 10 if lo <= 1000 else None


def validate(raw, proof, reference):
    expected = dict(
        job=9595,
        first=221,
        last=400,
        proof_sha256=list(hashlib.sha256(phase.canonical(proof).encode()).digest()),
    )
    require(type(raw) is dict and "rows" in raw)
    require(
        phase.canonical({k: v for k, v in raw.items() if k != "rows"})
        == phase.canonical(expected)
    )
    rows = raw["rows"]
    require(type(rows) is list and len(rows) == len(STEPS) == budget.TIMED)
    for batch in rows:
        require(type(batch) is list and len(batch) == len(phase.RANKS))
        for row in batch:
            require(
                type(row) is list and len(row) == 3 and all(type(t) is int for t in row)
            )
            entry, post, offset = row
            require(0 < post <= entry < 3600e9 and abs(offset) < 3600e9)
    # Join every arrival and delivery in the independent 109-step window.
    require(
        [[r[::2] for r in b] for b in rows[: len(phase.WINDOW)]]
        == [[[r[1], r[4]] for r in b] for b in reference]
    )
    sync = proof["candidate"]["sync"]
    post = sync["phases"]["post_rollout"]
    require(math.isclose(fmean(r[1] for b in rows for r in b) / 1e6, post["mean_ms"]))
    for pct, key in ((50, "half_cost_ms"), (100, "removed_ms")):
        require(math.isclose(project(rows, pct, 1)["ms_per_update"], post[key]))
    return rows


def analyze(raw, root=ROOT):
    folder = root / "hopper-20261225"
    require(hashlib.sha256(phase.canonical(raw).encode()).hexdigest() == CAPTURE)
    proof = phase.load(folder / phase.PHASES)
    data = phase.load(folder / "zip-wide-12-suffix-phase-size.json", budget.SIZE)
    rows = validate(raw, proof, data["candidate"]["matrix"])
    runs = budget.controls(folder)
    steady_ms = max(r["step_s"] for r in runs) * 1000 / 101
    target_s = max(r["allocation_s"] for r in runs) / 101
    both_ms = max(steady_ms, target_s * 1000 / budget.TIMED)
    windows = []
    for n in (len(phase.WINDOW), len(rows)):
        samples = rows[:n]
        windows.append(
            dict(
                updates=n,
                cuts=[
                    dict(pct=pct, queue=[project(samples, pct, t) for t in phase.TAU])
                    for pct in CUTS
                ],
                steady_pct=[threshold(samples, steady_ms, t) for t in phase.TAU],
                both_pct=[threshold(samples, both_ms, t) for t in phase.TAU],
            )
        )
    # Describe the late loss of lead even though these deliveries were early.
    tail = []
    for step in (384, 385, 386):
        n = step - STEPS.start + 1
        tail.append(
            dict(
                step=step,
                rank3_slack_s=-rows[n - 1][3][2] / 1e9,
                lead_s=project(rows[:n], 50, 0.5)["ms_per_update"] * n / 1000,
            )
        )
    return dict(
        measured=measured(folder),
        steady_ms=steady_ms,
        target_s=target_s,
        both_ms=both_ms,
        post=proof["candidate"]["sync"]["phases"]["post_rollout"],
        windows=windows,
        removed_ms=[project(rows, 100, tau)["ms_per_update"] for tau in phase.TAU],
        tail=tail,
    )


def report(data):
    before, first, second = data["tail"]
    ceiling = " / ".join(f"{x:.2f}" for x in data["removed_ms"])
    lines = [
        "# 384-token post-rollout budget",
        "",
        "## Measured stock comparisons",
        "",
        "| Crop | Change | Jobs | Saved ms/update | Throughput |",
        "|---:|---|---|---:|---:|",
    ]
    for pair in data["measured"]:
        lines.append(
            f"| {pair['crop']} | Stock → {pair['method']} | "
            f"[{pair['stock']} → {pair['trial']}]({pair['file']}) | "
            f"{pair['saved_ms']:.2f} | +{pair['gain_pct']:.2f}% |"
        )
    lines += [
        "",
        "Neither comparison measures stock → batched at 384. The 384 runs used "
        "an earlier training setup. The 768 runs change both the crop and workload.",
        "",
        "## Hypothetical earlier gradient sync",
        "",
        f"[9595]({phase.PHASES}) uses stock indexing. Both archived source files "
        "match the stock SHA-256 prefix `7f51dea4`. Post-rollout averaged "
        f"{data['post']['mean_ms']:.2f} ms per rank and "
        f"{data['post']['latest_ms']:.2f} ms on the last rank. This stream "
        "interval includes other work and submission gaps.",
        "",
        "Cut the entire interval proportionally on every rank in the "
        "[measured window](zip-index-384-window.json). Begin at step 221 "
        "with zero lead and reselect the last rank on each update. Readiness "
        "advances by τ times the prior lead, with existing delivery slack retained. "
        "Cells show the final lead divided by updates in ms (last-rank changes).",
        "",
        "| Updates | Cut | τ = 0 | τ = ½ | τ = 1 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for window in data["windows"]:
        for cut in window["cuts"]:
            cells = " | ".join(
                f"{q['ms_per_update']:.2f} ({q['changed']})" for q in cut["queue"]
            )
            lines.append(f"| {window['updates']} | {cut['pct']}% | {cells} |")
    lines += [
        "",
        f"Rank 3 had {first['rank3_slack_s']:.3f} and {second['rank3_slack_s']:.3f} s "
        "of delivery slack on steps 385 and 386. With a 50% cut and τ = ½, "
        f"modeled lead falls from {before['lead_s']:.3f} to {first['lead_s']:.3f} "
        f"to {second['lead_s']:.3f} s. Even removing the entire interval gives "
        f"{ceiling} ms/update over 180 updates for τ = 0 / ½ / 1.",
        "",
        "## Cut needed for 1% more throughput",
        "",
        "Using the longer of [9528](zip-wide-12-suffix-gc.json) and "
        "[9569](zip-wide-12-suffix-gc-reverse.json) for each clock requires "
        f"{data['steady_ms']:.2f} ms/update in steady state and "
        f"{data['target_s']:.3f} s per [allocation](scorecard-allocations.json). "
        f"Both require {data['both_ms']:.2f} ms/update over 180 timed updates with "
        "zero warmup credit and no extra costs. The 109-step screen extrapolates "
        "its rate. The full window uses steps 221–400 directly.",
        "",
        "| Updates | Target | τ = 0 | τ = ½ | τ = 1 |",
        "|---:|---|---:|---:|---:|",
    ]
    for window in data["windows"]:
        for key, label in (("steady_pct", "Steady"), ("both_pct", "Both")):
            cells = " | ".join(
                "unreachable" if x is None else f"{x:.1f}%" for x in window[key]
            )
            lines.append(f"| {window['updates']} | {label} | {cells} |")
    lines += [
        "",
        "Cuts round up to 0.1 percentage points. All other work and overlap are "
        "held fixed. A matched training comparison must verify throughput and replay.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--emit", action="store_true")
    mode.add_argument("--json", action="store_true")
    cli.add_argument("--root", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.emit:
        print(emit())
    else:
        data = analyze(json.load(sys.stdin, object_pairs_hook=unique), args.root)
        print(
            json.dumps(data, indent=2, allow_nan=False) if args.json else report(data)
        )
