"""Offline 384-token loss compiler handoff budget. Print Markdown or --json."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from scripts.openbind.profiling import zip_phase_size as phase
from scripts.openbind.profiling.hopper_checks import require

ROOT = phase.ROOT
TIMED = 180
PAIRS = {
    9528: (
        "",
        1037,
        "90261848331925dfc70ffebd7bef11f2e2a247cd957ab71b3f1889a2ed7040cc",
    ),
    9569: (
        "-reverse",
        1034,
        "43039a7fcec8470924718f9e2a0deb49fe0f95a5f05792516cb7f40f5bf302fd",
    ),
}
SIZE = "b8f3277abde4ec5a38e46c823dd0f332b7f4c36daf1bd067c6cecf0461d52029"
START = "0edcbcc64d0304dc7774a7ce64a02ff4f64d6efad1b34b051764a6d93edc9ae4"
RESTART = "74234e9a8fd998d48f1f607ded51eb1fb994dbaa7eb2954a444d78835a65ec4a"


def controls(folder):
    """Bind only the relevant rows of the growing Slurm ledger."""
    ledger = phase.load(folder / "scorecard-allocations.json")
    require(type(ledger["version"]) is int and ledger["version"] == 1)
    rows = []
    for job, (suffix, elapsed, pin) in PAIRS.items():
        matches = [r for r in ledger["jobs"] if r["job"] == job]
        expected = [dict(job=job, ranks=8, elapsed_s=elapsed)]
        require(phase.canonical(matches) == phase.canonical(expected))
        pair = phase.load(folder / f"zip-wide-12-suffix-gc{suffix}.json", pin)
        trial = pair["candidate"]
        require(
            pair["timed_updates"] == TIMED
            and trial["job"] == job
            and trial["retained_blocks"] == 16
            and trial["timed_seconds"] / TIMED == trial["seconds_per_update"]
        )
        rows.append(
            dict(
                job=job,
                allocation_s=matches[0]["elapsed_s"],
                warmup_s=trial["warmup_seconds"],
                step_s=trial["seconds_per_update"],
                all_updates_s=trial["all_updates_seconds"],
            )
        )
    return rows


def rotations(rows, sizes, anchor, target_s, count=TIMED):
    """Rotate whole eight-rank updates. Carry queue lead across every wrap."""
    n = len(rows)
    require(n == len(sizes) > 0 and type(count) is int and count > 0)
    repeat = math.ceil((count + n - 1) / n)
    times, heights = rows * repeat, sizes * repeat
    leads = {tau: [] for tau in phase.TAU}
    for start in range(n):
        span = slice(start, start + count)
        model = phase.project(times[span], heights[span], anchor)
        for q in model["queue"]:
            leads[q["tau"]].append(q["ms_per_update"] * count / 1000)
    return [
        dict(
            tau=tau,
            first_s=v[0],
            minimum_s=min(v),
            median_s=median(v),
            maximum_s=max(v),
            below_target=sum(s < target_s for s in v),
        )
        for tau, v in leads.items()
    ]


def analyze(root=ROOT):
    folder = root / "hopper-20261225"
    runs = controls(folder)
    allocation = max(r["allocation_s"] for r in runs)
    # Solve A / (A - saved + added) >= 1.01.
    target = allocation / 101
    data = phase.load(folder / "zip-wide-12-suffix-phase-size.json", SIZE)
    proof, s06, anchors = phase.inputs(root)
    phase.validate(data, proof, s06, anchors)
    heights = phase.shapes(s06, [data[s]["matrix"] for s in phase.SIDES])
    retained = data["candidate"]
    rows = retained["matrix"]
    # Use the smaller projected saving across both compiler calibrations and
    # all three delivery assumptions. Compilation already includes reuse.
    rate, index, tau = min(
        (q["ms_per_update"], i, q["tau"])
        for i, p in enumerate(retained["projections"])
        if "cold_ms" in anchors[i]
        for q in p["queue"]
    )
    anchor = anchors[index]
    gross = TIMED * rate / 1000
    budget = gross - target
    start = phase.load(folder / "job-overhead-9418-9419.json", START)["jobs"]
    restart = phase.load(folder / "compile-restart-4401.json", RESTART)["records"][0]
    cold = [r["process_ms"] / 1000 for r in restart["runs"] if not r["files_before"]]
    require(len(cold) == 3)
    return dict(
        controls=runs,
        timed=TIMED,
        warmup_credit_s=0,
        target_s=target,
        allocation_s=allocation,
        source_job=retained["job"],
        anchor_job=anchor["job"],
        offsets=len(rows),
        linear_tau=tau,
        rate_ms=rate,
        linear_s=gross,
        budget_s=budget,
        budget_with_rounding_s=budget - 1 - 1 / 1.01,
        cold_excess_s=anchor["cold_ms"] / 1000,
        producer_process_s=cold,
        launcher_s=[r["launcher_s"] for r in start],
        pre_epoch_s=[r["observation"]["approx_before_updates_s"] for r in start],
        late_steps=[
            i
            for i, batch in zip(phase.WINDOW, rows, strict=True)
            if any(r[4] > 0 for r in batch)
        ],
        sensitivity=rotations(rows, heights, anchor, target),
    )


def report(data):
    a, b = data["controls"]
    n = data["offsets"]
    cold = data["producer_process_s"]
    launch, epoch = data["launcher_s"], data["pre_epoch_s"]
    late = ", ".join(map(str, data["late_steps"]))
    table = "\n".join(
        f"| {r['tau']:g} | {r['first_s']:.3f} | {r['minimum_s']:.3f} | "
        f"{r['median_s']:.3f} | {r['maximum_s']:.3f} | {r['below_target']}/{n} |"
        for r in data["sensitivity"]
    )
    return f"""# 384-token loss compilation and the startup budget

## Measured controls

Jobs [9528](zip-wide-12-suffix-gc.json) and [9569](zip-wide-12-suffix-gc-reverse.json)
kept 16 blocks with depth 12, background delivery and scheduled collections.
They took {a["step_s"]:.4f} and {b["step_s"]:.4f} s/update on eight H100s.
The first 20 updates took {a["warmup_s"]:.2f} and {b["warmup_s"]:.2f} s.
The [allocations](scorecard-allocations.json) lasted
{a["allocation_s"]} and {b["allocation_s"]} s.

## Linear screen for 1% more throughput

The longer run requires {data["allocation_s"]} / 101 = {data["target_s"]:.3f} s saved.
The lowest [projected saving](zip-wide-12-suffix-phase-size.json)
for job {data["source_job"]} is {data["rate_ms"]:.3f} ms/update
(probe {data["anchor_job"]}, τ = {data["linear_tau"]:g}).
This includes loss reuse. Extrapolating to {data["timed"]} timed updates gives
{data["linear_s"]:.3f} s with zero warmup credit. **Extra cost may total at most
{data["budget_s"]:.3f} s** under this model, or {data["budget_with_rounding_s"]:.3f} s
if each allocation clock moves one second against the trial.

## Queue sensitivity

Job 9595 supplies gradient sync entries and delivery offsets on steps 221–329.
Savings scale with the square of atom length from S06. Valid token counts
match by step and rank, but draw identity is assumed.
Start each of {n} rotations with zero lead. Repeat whole updates cyclically
to 180, carrying the lead across wraps and reselecting the last rank each step.
At τ = 0 readiness stays fixed. At τ = 1 it advances with the trainer.
Late deliveries at steps {late} can erase earlier savings.

| τ | Start at 221, s | Min s | Median s | Max s | Below 1% even with free startup |
|---|---:|---:|---:|---:|---:|
{table}

These are hypothetical final leads, conditional on unchanged work elsewhere.
The rotations share data and cannot estimate probabilities or recover steps 330–400.

## What to charge

[9418 and 9419](job-overhead-9418-9419.json) had {min(launch)}–{max(launch)} s
after runtime setup before rank launch and roughly {min(epoch):.0f}–{max(epoch):.0f} s
from launch to the first epoch. Those jobs used different delivery settings.
[9474](compile-restart-4401.json) took {min(cold):.2f}–{max(cold):.2f} s
per cold synthetic process, including checks.
The [first-call excess](loss-compile-14388.json)
of {data["cold_excess_s"]:.2f} s is a separate calibration.
Neither measures ahead-of-time artifact transfer.

Time an isolated producer alongside setup. Count exposed build and publication,
contention, verification, load through the last rank and first-use delays once.
Include all warmup, checkpoint and verification time in the matched allocation.
Only that comparison can establish the gain."""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--json", action="store_true")
    args = cli.parse_args()
    result = analyze(args.root)
    print(
        json.dumps(result, indent=2, allow_nan=False) if args.json else report(result)
    )
