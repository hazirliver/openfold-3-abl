"""Render the saved Hopper attention measurements without remote access."""

# ruff: noqa: E501
import argparse
import json
import statistics
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import hopper_extract as check
else:
    import hopper_extract as check


def table(folder):
    rows = []
    details = []
    for path in sorted(folder.glob("attention-*.json")):
        case = json.loads(path.read_text())
        n = case["crop"]
        check.require(
            path.name == f"attention-{n}.json"
            and case["step"] == 236
            and case["shape"] == [1, n, n, 4, 32]
            and case["acquisition"]["source_sha256"]["hopper_attention.py"]
            == check.REPLAY_SHA256,
            "Unexpected capture or timing recipe",
        )
        calls = check.events(
            [dict(arm=arm, **case["timings"][arm]) for arm in check.ARMS]
        )
        a, b = (calls[arm]["samples_ms"] for arm in check.ARMS)
        ratio = statistics.median(x[2] / y[2] for x, y in zip(a, b, strict=True))
        errors = case["relative_l2"]
        check.require(
            set(errors) == {"output", "dq", "dk", "dv", "dbias"}
            and all(0 <= e <= 0.05 for e in errors.values()),
            "Unexpected errors",
        )
        times = [t for arm in check.ARMS for t in calls[arm]["median_ms"]]
        rows.append(
            f"| [{n}]({path.name}) | {case['capture_job']} → {case['job_id']} | "
            + " | ".join(f"{x:.3f}" for x in times)
            + f" | {ratio:.2f}× | {errors['output']:.4%} | {max(v for k, v in errors.items() if k != 'output'):.3%} |"
        )
        for arm in check.ARMS:
            entries = case["profiles"][arm]["entries"]
            check.require(
                [e["ordinal"] for e in entries] == list(range(len(entries))),
                "Missing kernel",
            )
            for phase in check.PHASES:
                work = [e for e in entries if e["phase"] == phase]
                check.require(
                    abs(
                        sum(e["us"] for e in work)
                        - case["profiles"][arm]["summed_us"][phase]
                    )
                    < 1e-4,
                    "Incomplete phase",
                )
                e = max(work, key=lambda e: e["us"])
                m = [e["metrics"][key] for key in check.METRICS]
                details.append(
                    f"| {n} | {'cuEq' if arm == 'cueq' else 'TPF'} | {phase} | `{e['name']}` | {e['us']:.1f} | {m[0]:.1f} | {m[5]:.1f} | {m[1]:.1f} | {m[4]:.1f} | {m[9]:.0f} | {m[7]:,.0f} | {m[8]:,.0f} |"
                )
    check.require(rows, "No verified attention measurements")
    return f"""# H100 triangle attention · matched operator replays

Each job reused one real differentiable cuEq call from update 236 with its incoming gradient. Each provider ran on the same H100 within a row. Four warmup pairs preceded 20 alternating pairs. The table reports median CUDA event milliseconds for forward, backward and total separately, then the median of paired total-time ratios. Host submission gaps can affect these intervals. The numerical columns give relative L2 drift from cuEq. The gradient column takes the maximum across Q, K, V and shared bias. The archived cuEq forward matched exactly.

| Tokens | Capture → replay | cuEq F | cuEq B | cuEq total | TPF F | TPF B | TPF total | Speedup | Output | Worst gradient |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Longest device launch per direction

Durations come from a separate single Nsight Systems replay. Nsight Compute supplied the counters, joined by launch order and geometry. Tensor and HBM columns refer to the respective sustained peaks. Occupancy is active warps relative to the hardware maximum. Local loads and stores are instruction counts and can have causes other than register spills.

| Tokens | Arm | Phase | Symbol | µs | SM % | Tensor % | HBM % | Occupancy % | Registers/thread | Local loads | Local stores |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(details)}

The timings include provider-specific packing and layout handling inside the call. They exclude upstream projections and downstream gating. Only one captured input per crop was tested. Check both orientations, additional draws and clean whole-model timing before projecting training impact. See the [static instruction audit](../tpf-sass.md), [baseline](../hopper-baseline.md) and [run log](../../hopper-plan.md).
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(table(parser.parse_args().folder), end="")
