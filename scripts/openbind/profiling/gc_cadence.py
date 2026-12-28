"""Test coordinated collection on the 44-update 9956 clock harness.

Both roles explicitly collect once after warmup and twice at the timed
window end. Only the scheduled role adds a midpoint collection. Automatic
collection stays enabled. The measured window includes the final drains.
"""

import argparse
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import gc768_launch as base
from scripts.openbind.profiling import gc768_probe as probe
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace
from scripts.openbind.profiling.stack_seed_stage import replace_once

PINS = {
    "control": "4d14d3af45aea2e952309613ec543ddc0fb22c2cf72e16150e9d727c63a0bdc0",
    "scheduled": "fb0aaf96fd33301918b69448cc2c894155fe1a18fd596b79b4f9be1e25f3ff78",
}
ANCHOR = "            if phases and step == 244:\n                # End the window"
SCHEDULE = """            if phases and step in (220, 232, 244):
                import gc
                import resource

                if not gc.isenabled() or gc.garbage:
                    raise ValueError("Collector unavailable")
                if step == 220:
                    self.cadence = []
                count = 2 if step == 244 else int(step == 220 or SCHEDULED)
                calls = []
                for _ in range(count):
                    start = monotonic_ns()
                    freed = gc.collect(2)
                    calls.append([monotonic_ns() - start, freed])
                self.cadence.append(dict(
                    step=step, calls=calls, thresholds=gc.get_threshold(),
                    rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    allocated=torch.cuda.memory_allocated(),
                    reserved=torch.cuda.memory_reserved(),
                ))
"""
END = "                        json.dump(gc_payload, stream, allow_nan=False)"
EXPORT = """    result = collect(records, boards, payloads)
    result["cadence"] = []
    for rank, payload in enumerate(payloads):
        calls = read(attempt / f"rank-{rank}/cadence.json")
        bounds = payload["boundaries"]
        events = [e for e in payload["events"]
                  if e["generation"] == 2 and 220 < e["step"] <= 244]
        result["cadence"].append(dict(
            rank=rank, calls=calls, elapsed_s=(bounds[-1] - bounds[19])/1e9,
            steps_s=[(b-a)/1e9 for a,b in zip(bounds[19:-1],bounds[20:])],
            full=[[e["step"], (e["end"]-e["start"])/1e6] for e in events],
        ))"""


def stage(root, role):
    folder = base.stage(root)
    worker = folder / "trace_rank.py"
    replace(
        worker,
        rerun.sha(worker),
        [
            (
                ANCHOR,
                SCHEDULE.replace("SCHEDULED", str(role == "scheduled")) + ANCHOR,
                1,
            ),
            (
                END,
                END
                + """
                    with (out / "cadence.json").open("x") as receipt:
                        json.dump(self.cadence, receipt, allow_nan=False)""",
                1,
            ),
        ],
    )
    return folder


def emit(role):
    with patch.object(base, "HELPERS", PINS[role]):
        text = probe.emit()
    from textwrap import indent

    script = replace_once(
        text,
        "        result = collect(records, boards, payloads)",
        indent(EXPORT, "    "),
    )
    compile(script, "gc-cadence", "exec")
    return script


def validate(data, job, role):
    proof = {k: v for k, v in data.items() if k != "cadence"}
    probe.validate(proof, job)
    require(len(data["cadence"]) == 8)
    for i, row in enumerate(data["cadence"]):
        require(
            row["rank"] == i
            and len(row["steps_s"]) == 24
            and min(row["steps_s"]) > 0
            and abs(sum(row["steps_s"]) - row["elapsed_s"]) < 1e-6
        )
        calls = row["calls"]
        require([c["step"] for c in calls] == [220, 232, 244])
        require([len(c["calls"]) for c in calls] == [1, int(role == "scheduled"), 2])
        for c in calls:
            require(
                c["rss_kib"] > 0
                and c["reserved"] >= c["allocated"] > 0
                and all(ns > 0 and freed >= 0 for ns, freed in c["calls"])
            )
            require(c["thresholds"] == calls[0]["thresholds"])
            if c["step"] > 220:
                require(sum(t == c["step"] for t, _ in row["full"]) >= len(c["calls"]))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=tuple(PINS))
    parser.add_argument("node", nargs="?")
    group = parser.add_mutually_exclusive_group()
    for mode in ("check", "submit", "emit"):
        group.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    if args.emit:
        print(emit(args.role), end="")
        return
    if not args.node:
        parser.error("Expected a worker")
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(base, "HELPERS", PINS[args.role]),
    ):
        folder = stage(Path(tmp) / "trial", args.role)
        dry = base.rehearsal(folder, args.node)
        if args.check or args.submit:
            cmd = base.command(folder, args.node)
            subprocess.run(
                [*cmd, "--check" if args.check else "--submit"],
                cwd=folder.parents[2],
                check=True,
            )
        else:
            print(dry, end="")


if __name__ == "__main__":
    main()
