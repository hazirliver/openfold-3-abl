"""Independent offline cross-check. No imports from the runner or report generator."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def check(condition, message):
    if not condition:
        raise ValueError(message)


def near(a, b):
    check(
        math.isfinite(a)
        and math.isfinite(b)
        and math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-5),
        f"Expected {a}, got {b}",
    )


def energy(samples, t):
    # Difference interpolated endpoints, independent of interval integration.
    for a, b in zip(samples, samples[1:], strict=False):
        if a["t"] <= t <= b["t"]:
            frac = (t - a["t"]) / (b["t"] - a["t"])
            return (a["mj"] + frac * (b["mj"] - a["mj"])) / 1000
    raise ValueError("Counter does not cover boundary")


def verify(root):
    report = json.loads((root / "comparison.json").read_text())
    plan = report["plan"]
    data = report["observations"]
    world = plan["per_node"] * plan["nodes"]
    exports = defaultdict(list)
    with (root / "steps.csv").open() as stream:
        for row in csv.DictReader(stream):
            exports[row["arm_round"], int(row["rank"])].append(row)
    differences = []
    for _side, key, mode in plan["jobs"]:
        check(mode == "off", "Trace included in training")
        arm, index = key.split("-")
        timing = report["timings"][arm][int(index) - 1]
        run = data["runs"][key]
        durations = []
        for phase, start, end in (("warmup", 0, 20), ("timed", 20, 200)):
            joules = []
            for rank in range(world):
                raw = json.loads(
                    (root / "observations" / key / f"gpu-{rank:05d}.json").read_text()
                )
                boundaries = dict(raw["bounds"])
                samples = raw["samples"]
                t0 = boundaries[200 + start]
                t1 = boundaries[200 + end]
                total = energy(samples, t1) - energy(samples, t0)
                check(total > 0, "Non-positive energy")
                joules.append(total)
                if phase == "timed":
                    durations.append(t1 - t0)
                    power = [s["watts"] for s in samples if t0 <= s["t"] < t1]
                    differences.append(
                        abs(sum(power) / len(power) * (t1 - t0) / total - 1)
                    )
                rows = exports[key, rank][start:end]
                check(
                    [int(r["step"]) for r in rows]
                    == list(range(start + 201, end + 201))
                    and all(r["phase"] == phase for r in rows),
                    "Step labels differ",
                )
                near(total, sum(float(r["joules"]) for r in rows))
                near(t1 - t0, sum(float(r["seconds"]) for r in rows))
                for r in rows:
                    step = int(r["step"])
                    near(boundaries[step] - boundaries[step - 1], float(r["seconds"]))
            near(sum(joules) / (end - start), run[phase]["j_update"])
        near(max(durations) / 180, timing["seconds"])
        near(timing["tokens"] * max(durations) / sum(joules), run["timed"]["tokens_j"])
    check(
        sum(map(len, exports.values())) == world * 200 * len(plan["jobs"]),
        "Unexpected step rows",
    )
    count = 0
    for _, key, _ in plan.get("profiles", []):
        payload = json.loads((root / "observations" / (key + ".json")).read_text())
        check(len(payload["traces"]) == plan["nodes"], "Missing node")
        for node, trace in enumerate(payload["traces"]):
            check(trace["rank"] == node * plan["per_node"], "Wrong trace rank")
            check(
                set(trace["windows"]) == set(map(str, range(233, 238))),
                "Unexpected steps",
            )
            count += 1
            for w in trace["windows"].values():
                near(w["wall_ms"], w["gpu_busy_ms"] + w["no_recorded_activity_ms"])
                near(w["gpu_work_ms"], w["gpu_busy_ms"] + w["overlap_excess_ms"])
                check(
                    0
                    <= w["nccl_without_other_activity_ms"]
                    <= w["activity"].get("nccl", {}).get("busy_ms", 0)
                    <= w["gpu_busy_ms"],
                    "Impossible NCCL overlap",
                )
            phases = [
                r for r in trace["issued_phases"] if r["kind"] in ("kernel", "nccl")
            ]
            near(
                sum(r["work_ms"] for r in phases),
                sum(k["ms"] for k in trace["kernels"].values()),
            )
            check(
                sum(r["count"] for r in phases)
                == sum(k["calls"] for k in trace["kernels"].values()),
                "Kernel counts do not reconcile",
            )
    return dict(
        gpu_updates=world * 200 * len(plan["jobs"]),
        traces=count,
        max_power_counter_difference_pct=max(differences) * 100,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root), indent=2))
