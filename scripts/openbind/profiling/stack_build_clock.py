"""Separate private compilation from eight-rank execution on 768-token jobs.

Pipe --emit through python3 -BS - at the profiling stage root. Validate
that numeric result with --check and render it with --report locally.
"""

import argparse
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median

from scripts.openbind.profiling import job_overhead as jobs
from scripts.openbind.profiling import stack_receiver_variation as history
from scripts.openbind.profiling.hopper_checks import unique

require, read, measure = jobs.require, jobs.read, jobs.measure
ROOT = history.ROOT
PREBUILD = "40bef25e6fd9d6ba116e4fd2ba7f9a93004f7e044f4531905469877a7b9b63b9"
CONTROL = (9358, 9459, 9490, 9518, 9543)
JOINT = (9573, 9574)
RELEASE = "b6447796b49434fc65fc1d8d8e5d1de9ced9b122445e3f44c634c5ab80c5b2da"


def digest(data):
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def steps(ids):
    """Require a single eight-task training step per allocation."""
    output = subprocess.check_output(
        [
            "sacct",
            "-nP",
            "-j",
            ",".join(map(str, ids)),
            "-o",
            "JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,NTasks,NNodes",
        ],
        env=dict(os.environ, TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard"),
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=30,
    )
    result = {}
    for line in output.splitlines():
        key, state, code, a, b, seconds, n, m = line.split("|")
        number, _, suffix = key.partition(".")
        job = int(number)
        require(job in ids)
        if suffix in ("", "extern", "batch"):
            continue
        require(
            key == f"{job}.0"
            and job not in result
            and (state, code, n, m) == ("COMPLETED", "0:0", "8", "1")
            and re.fullmatch(jobs.ISO, a)
            and re.fullmatch(jobs.ISO, b)
        )
        start, end = map(datetime.fromisoformat, (a, b))
        require((end - start).total_seconds() == int(seconds) > 0)
        result[job] = start, end
    require(result.keys() == set(ids))
    return result


def check_launcher(folder, build):
    lines = read(folder / "job").splitlines()
    markers = [i for i, line in enumerate(lines) if line == "date -u +%FT%TZ"]
    (launch,) = [i for i, line in enumerate(lines) if line.startswith("srun -N")]
    require(len(markers) == 4 and markers[1] < launch < markers[2])
    source = 'source "$ATTEMPT/tools/prebuild.sh"'
    require(
        lines.count(source) == int(build)
        and lines[markers[1] + 1 : launch] == ([source] if build else [])
    )
    if build:
        script = folder / "tools/prebuild.sh"
        require(hashlib.sha256(read(script).encode()).hexdigest() == PREBUILD)
        proof = json.loads(read(folder / "joint-build.json"))
        require(
            type(proof["pinned"]) is int
            and proof["pinned"] == 1
            and proof["text_sha256"] == proof["replica_sha256"]
        )
    else:
        require(not os.path.lexists(folder / "joint-build.json"))


def measure_one(base, spec, bounds, step, binding=None):
    job, campaign, side, key, case, build = spec
    root = base / ("repeat-" + campaign)
    plan = json.loads(read(root / "plan.json"))
    require(
        plan["case"] == case
        and plan["crop"] == 768
        and plan["nodes"] == 1
        and plan["per_node"] == 8
        and plan["backend"] == "turbo"
        and plan["jobs"].count([side, key, "off"]) == 1
    )
    ledger = [s.split() for s in read(root / "submission/ids").splitlines()]
    require(
        [x for x in ledger if x[:2] == [side, key] or x[-1:] == [str(job)]]
        == [[side, key, str(job)]]
    )
    row = measure(root, plan, side, key, job, "turbo", bounds)
    folder = Path(read(root / side / "plan" / key).strip())
    check_launcher(folder, build)
    if binding is not None:
        require(
            build
            and hashlib.sha256((root / "plan.json").read_bytes()).hexdigest()
            == binding["plan"]
            and plan["manifests"][side + "/helpers"] == binding["helpers"]
            and plan["tpf_joint_text"] == binding["text"]
            and json.loads(read(folder / "joint-build.json"))["text_sha256"]
            == binding["text"]
        )
    start = bounds[0] + timedelta(seconds=row["setup_s"] + row["launcher_s"])
    stop = start + timedelta(seconds=row["rank_s"])
    require(start <= step[0] < step[1] <= stop)
    return dict(
        job=job,
        prebuild=int(build),
        allocation_s=row["elapsed_s"],
        setup_s=row["setup_s"],
        launch_s=row["launcher_s"],
        before_step_s=int((step[0] - start).total_seconds()),
        step_s=int((step[1] - step[0]).total_seconds()),
        after_step_s=int((stop - step[1]).total_seconds()),
        validation_s=row["validation_s"],
        postcheck_s=row["postcheck_s"],
        all_updates_s=row["all_updates_s"],
        timed_s=row["timed_s"],
    )


def emit():
    roster = [
        (s.job, s.campaign, s.side, s.key, s.case, s.job in JOINT)
        for s in history.JOINT_RUNS
    ]
    require(tuple(x[0] for x in roster) == CONTROL + JOINT)
    return assemble(roster)


def assemble(roster, binding=None, *, prebuild=PREBUILD):
    """Generate a read-only stage collector for an explicit list of jobs."""
    require(re.fullmatch("[0-9a-f]{64}", prebuild))
    script = """
import hashlib,json,math,os,re,subprocess,sys
from datetime import datetime,timedelta
from pathlib import Path
from types import SimpleNamespace
"""
    script += f"PREBUILD={prebuild!r}\nISO={jobs.ISO!r}\nID={jobs.ID!r}\n"
    script += "jobs=SimpleNamespace(ISO=ISO)\n"
    for f in (
        jobs.require,
        jobs.read,
        jobs.account,
        jobs.trainer,
        jobs.measure,
        steps,
        check_launcher,
        measure_one,
    ):
        script += inspect.getsource(f) + "\n"
    script += f"""
roster={roster!r}
binding={binding!r}
try:
    ids=[s[0] for s in roster]
    allocations=account(ids)
    times=steps(ids)
    results=[measure_one(Path.cwd(),s,allocations[s[0]],times[s[0]],binding)
             for s in roster]
    print(json.dumps(results,allow_nan=False))
except Exception as exc:
    tb=exc.__traceback__
    while tb.tb_next:
        tb=tb.tb_next
    sys.exit("Check failed in %s at %d" % (tb.tb_frame.f_code.co_name,tb.tb_lineno))
"""
    compile(script, "build-clock", "exec")
    return script


def validate(data, root=ROOT):
    require(type(data) is list and len(data) == len(CONTROL + JOINT))
    validate_rows(data, history.JOINT_RUNS, JOINT, root)
    require(digest(data) == RELEASE)
    return data


def validate_rows(data, runs, built, root, *, reference_job=9310, tokens=810930):
    require(type(data) is list and len(data) == len(runs))
    components = (
        "setup_s",
        "launch_s",
        "before_step_s",
        "step_s",
        "after_step_s",
        "validation_s",
        "postcheck_s",
    )
    for s, row in zip(runs, data, strict=True):
        timing = json.loads(
            (root / (s.source + "-pair.json")).read_bytes(), object_pairs_hook=unique
        )
        arm = timing[s.role]
        require(
            timing["reference_job"] == reference_job
            and timing["comparison"]["matched_samples"] == 1600
            and arm["timed_valid_tokens"] == tokens
            and arm["job"] == s.job
            and type(row) is dict
            and row.keys()
            == {
                *components,
                "job",
                "prebuild",
                "allocation_s",
                "all_updates_s",
                "timed_s",
            }
            and all(
                type(row[k]) is int and row[k] >= 0
                for k in (*components, "job", "prebuild", "allocation_s")
            )
            and row["job"] == s.job
            and row["prebuild"] == int(s.job in built)
            and sum(row[k] for k in components) == row["allocation_s"]
            and row["step_s"] >= row["all_updates_s"] == arm["all_updates_seconds"]
            and row["timed_s"] == arm["timed_seconds"]
        )
    return data


def report(data):
    validate(data)
    controls = data[: len(CONTROL)]
    a, b = data[-2:]
    offset = median(r["before_step_s"] for r in controls)
    gap = b["before_step_s"] - offset
    saving = (a["timed_s"] - b["timed_s"]) / 180
    adjusted = a["allocation_s"] - a["before_step_s"] + offset
    net = adjusted - (b["allocation_s"] - gap)
    rows = [
        f"| {r['job']} | {r['allocation_s']} | {r['setup_s'] + r['launch_s']} "
        f"| {r['before_step_s']} | {r['step_s']} |"
        f" {r['step_s'] - r['all_updates_s']:.1f} "
        f"| {r['after_step_s'] + r['validation_s'] + r['postcheck_s']} |"
        for r in data
    ]
    return "\n".join(
        [
            "# Cost of building Hopper attention before training",
            "",
            "Each [job](stack-build-clock.json) ran 200 updates at 768 tokens "
            "on eight H100s. The launch script writes a UTC marker immediately "
            "before srun on the first five jobs. For the last two, the private "
            "build runs between that marker and srun. The next boundary is "
            "Slurm’s start of the eight-task step. The interval includes "
            "process startup and scheduling. All columns are seconds.",
            "",
            "| Job | Allocation | Setup and launch | Marker to step | Step "
            "| Step overhead | After step |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "Step overhead is the time outside updates within the step. "
            "Markers and accounting have one-second resolution and can differ "
            "by clock offset. A zero can hide a subsecond interval.",
            "",
            "Without the private build, the median marker-to-step time was "
            f"{offset:g} s. Subtracting it from the two build runs gives "
            f"{a['before_step_s'] - offset:g} and {gap:g} s of estimated "
            "additional startup. The [matched pair](stack-joint-768-pair.json) "
            f"saved {1000 * saving:.2f} ms/update after warmup and "
            f"{a['allocation_s'] - b['allocation_s']} s per allocation. "
            "Both arms paid for rebuilding.",
            "",
            "Charging only the trial and removing the estimated build time "
            f"from the control gives {adjusted:g} → {b['allocation_s']} s "
            "for the full job "
            f"({100 * (adjusted / b['allocation_s'] - 1):+.2f}% throughput). "
            f"At a fixed steady-state gain, {gap:g} s would take about "
            f"{gap / saving:,.0f} updates to recover.",
            "",
            f"Removing estimated build time from both jobs leaves {net:g} s "
            "for all extra setup on a 200-update run. A warm start would "
            "need to fit lookup, verification and loading within that budget "
            "to win. This estimate assumes unchanged warmup and teardown. "
            "It does not measure the speed of a cached deployment.",
        ]
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--emit", action="store_true")
    group.add_argument("--report", action="store_true")
    group.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.emit:
        print(emit())
        return
    result = validate(json.load(sys.stdin, object_pairs_hook=unique))
    print(
        report(result) if args.report else json.dumps(result, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
