"""Reconcile concurrent compilation with the seed-42 training allocations.

Pipe --emit CAMPAIGN ORIGINAL_JOB TILES_JOB to PYTHONPATH=candidate/src
python3 -BS - inside CAMPAIGN. After saving tpf-overlap-768-pair.json,
feed the returned rows to --check or --report with the same arguments.
"""

import argparse
import hashlib
import inspect
import json
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from scripts.openbind.profiling import tpf_dual_clock as dual
from scripts.openbind.profiling import tpf_overlap_timing as overlap
from scripts.openbind.profiling.hopper_checks import unique
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.profiling.tpf_concurrent_prefix import startup_clock

clock, require, read, digest = dual.clock, dual.require, dual.read, dual.digest
STEM = "tpf-overlap-768"


def _binding(campaign, ids):
    from scripts.openbind.profiling import tpf_overlap_pair as pair

    dual._request(campaign, ids)
    require(10042 < ids[1] < ids[0] < 10**9)
    pins = pair.snapshot()
    require(
        type(pins) is dict
        and pins.keys() == {"plan", "helpers", "text", "prebuild"}
        and all(
            type(pins[k]) is str and re.fullmatch("[0-9a-f]{64}", pins[k])
            for k in ("plan", "helpers", "prebuild")
        )
    )
    return pins, dual._calibration(pins["text"])


def check_launcher(folder, build):
    script = read(folder / "job")
    lines = script.splitlines()
    markers = [i for i, line in enumerate(lines) if line == "date -u +%FT%TZ"]
    require(len(markers) == 4)
    gate = "scripts.openbind.profiling.tpf_concurrent_gate"
    prefix = f"python -B -m {gate} concurrent " if build else ""
    command = prefix + 'srun -N"$nodes" -n"$SLURM_NTASKS" '
    (launch,) = [i for i, line in enumerate(lines) if line.startswith(command)]
    source = 'source "$ATTEMPT/tools/prebuild.sh"'
    # pilot.sbatch retains two indented scratch commands for a second
    # host. Both occur before the first marker, outside the timed step.
    scratch = 'srun -N1 -n1 -w "$other" --exact --mpi=none '
    setup = [s for s in lines[: markers[0]] if "srun -N" in s]
    require(
        len(setup) == 2
        and setup[0].startswith("  " + scratch + "--kill-on-bad-exit=1 bash -ec ")
        and setup[1].startswith("    " + scratch + "/usr/bin/python3 -c ")
        and script.count("srun -N") == len(setup) + 1
        and script.count("tpf_concurrent_gate")
        == script.count("prebuild.sh")
        == int(build)
        and markers[1] < launch < markers[2]
        and lines[markers[1] + 1 : launch] == ([source] if build else [])
        and not os.path.lexists(folder / "joint-seconds.json")
    )
    clocks = sorted(folder.glob("rank-*/startup.json"))
    if build:
        require(clocks == [folder / f"rank-{i}/startup.json" for i in range(8)])
    else:
        require(not clocks)
        for pattern in (
            "tools/prebuild.sh",
            "joint-*",
            "rank-*/joint-*",
            "startup.json",
            "concurrent-build.json",
        ):
            require(not any(folder.glob(pattern)))


def _reconcile(row, startup, summary):
    """Only the overlap beyond the last rank's arrival delays the barrier."""
    before, step, after = (row[k] for k in ("before_step_s", "step_s", "after_step_s"))
    wrapper, srun, end = (
        summary[k] for k in ("wrapper_s", "srun_start_s", "step_exit_s")
    )
    first = min(rank["entry"] for rank in startup["ranks"]) / 1e9
    # The monotonic interval encloses the Slurm step and lies inside the
    # two UTC markers. Each difference of whole-second timestamps can lose 1 s.
    require(
        wrapper + srun <= before + 1
        and step <= end - srun + 1
        and wrapper + end <= min(row["allocation_s"], before + step + after) + 1
        and summary["release_s"] + row["all_updates_s"] <= min(end, first + step) + 1
    )
    builder = startup["builder"]
    return (builder["build_end_ns"] - builder["build_start_ns"]) / 1e9


def _startup(root, folder, job, receipt, pins):
    # Authenticate the private imports against the already pinned helper manifest.
    src = root / "candidate/src"
    require(root == Path.cwd() and src.resolve(strict=True) == src)
    names = set()
    for line in read(root / "candidate/preflight/helpers").splitlines():
        sha, name = line.split("  ")
        path = src / name
        require(
            path.is_relative_to(src)
            and path.resolve(strict=True) == path
            and path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == sha
        )
        names.add(name)
    module = "scripts/openbind/profiling/tpf_concurrent_gate.py"
    require(module in names)
    from scripts.openbind.profiling import tpf_concurrent_gate as gate

    require(Path(gate.__file__) == src / module)
    startup = gate.export(folder, job)
    summary = startup_clock(
        startup, "concurrent", job, receipt, pins, gate, training=True
    )
    return startup, summary


def emit(campaign, ids):
    binding, proof = _binding(campaign, ids)
    # Preserve the trial-first plan, ledger, attempts, single-step accounting
    # and build fingerprints. Only the serialized build stopwatch is replaced.
    collector = replace_once(
        inspect.getsource(dual._collect),
        '            seconds = json.loads(read(folder / "joint-seconds.json", 128))\n'
        "        _timing(row, seconds)",
        """            startup, summary = _startup(
                root, folder, job, receipt, binding["text"])
            seconds = _reconcile(row, startup, summary)
            row.update(startup=startup, build=receipt)""",
    )
    script = f"""
import hashlib, json, math, os, re, subprocess, sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
ISO, ID = {clock.jobs.ISO!r}, {clock.jobs.ID!r}
jobs = SimpleNamespace(ISO=ISO)
"""
    for fn in (
        require,
        unique,
        read,
        digest,
        dual.account,
        clock.jobs.trainer,
        clock.measure,
        dual.steps,
        check_launcher,
        dual.measure_one,
        dual._fingerprint,
        startup_clock,
        _reconcile,
        _startup,
    ):
        script += inspect.getsource(fn) + "\n"
    script += (
        collector
        + f"""
try:
    rows = _collect(Path.cwd().parent, {campaign!r}, {tuple(ids)!r},
                    {binding!r}, {proof!r})
    print(json.dumps(rows, allow_nan=False))
except Exception as exc:
    tb = exc.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    sys.exit("Clock check failed in %s at %d" %
             (tb.tb_frame.f_code.co_name, tb.tb_lineno))
"""
    )
    compile(script, "overlap-clock", "exec")
    return script


def _checked(data, campaign, ids, root):
    from scripts.openbind.profiling import tpf_overlap_pair as pair

    binding, proof = _binding(campaign, ids)
    pair.validate(
        json.loads(read(root / (STEM + "-pair.json")), object_pairs_hook=unique), ids
    )
    require(type(data) is list and len(data) == 2)
    rows, runs = [], []
    for role, job, raw in zip(dual.ROLES, ids, data, strict=True):
        require(type(raw) is dict and "build_s" in raw and "binding_sha256" in raw)
        row = raw.copy()
        stamp = row.pop("binding_sha256")
        require(stamp == digest([campaign, ids, binding, row]))
        seconds = row.pop("build_s")
        require(type(seconds) is float and math.isfinite(seconds))
        require(
            all(
                type(row.get(k)) in (float, int) and math.isfinite(row[k])
                for k in ("timed_s", "all_updates_s")
            )
            and 0 < row["timed_s"] < row["all_updates_s"]
        )
        rows.append(row)
        runs.append(SimpleNamespace(job=job, source=STEM, role=role))
    trial = rows[1]
    require(data[0]["build_s"] == 0.0 and "startup" in trial and "build" in trial)
    startup, receipt = trial.pop("startup"), trial.pop("build")
    clock.validate_rows(rows, runs, ids[1:], root)
    require(dual._fingerprint(receipt) == proof)
    summary = overlap.timing(startup, ids[1], receipt)
    require(data[1]["build_s"] == _reconcile(trial, startup, summary))
    return summary


def validate(data, campaign, ids, root=clock.ROOT):
    _checked(data, campaign, ids, root)
    return data


def allocation_margin(control, trial):
    """Stress both integer Slurm durations by a second in opposite directions."""
    require(all(type(s) is int and s > 1 for s in (control, trial)))
    low = 100 * (control - 1) - 101 * (trial + 1)
    high = 100 * (control + 1) - 101 * (trial - 1)
    if low >= 0:
        verdict = "meets the 1% target throughout"
    elif high < 0:
        verdict = "misses the 1% target throughout"
    else:
        verdict = "can cross the 1% target"
    margin = (100 * control - 101 * trial) / 101
    lower = 100 * ((control - 1) / (trial + 1) - 1)
    upper = 100 * ((control + 1) / (trial - 1) - 1)
    return (
        f"At observed times the trial has **{margin:+.2f} s** "
        "of margin against a 1% full allocation throughput gain. Moving the two "
        "Slurm durations by one second each in opposite directions gives "
        f"{lower:+.3f}% to {upper:+.3f}%. The gain {verdict}. "
        "This checks clock precision only. Run-to-run variation can be larger."
    )


def report(data, campaign, ids, root=clock.ROOT):
    time = _checked(data, campaign, ids, root)
    a, b = data
    saving = a["all_updates_s"] - b["all_updates_s"]
    net = a["allocation_s"] - b["allocation_s"]

    def rate(key):
        return f"{100 * (a[key] / b[key] - 1):+.2f}%"

    return "\n".join(
        [
            "# Concurrent Hopper build at 768 tokens",
            "",
            "The trial ran first on eight H100s with training seed 42. "
            f"The [clock rows]({STEM}-clock.json) show the control first. "
            "All times are seconds. The last four columns sum to the allocation.",
            "",
            "| Job | Allocation | Setup and launch | Marker to step | Step | Finish |",
            "|---|---:|---:|---:|---:|---:|",
            *[
                f"| {r['job']} | {r['allocation_s']} | {r['setup_s'] + r['launch_s']} "
                f"| {r['before_step_s']} | {r['step_s']} "
                f"| {r['after_step_s'] + r['validation_s'] + r['postcheck_s']} |"
                for r in data
            ],
            "",
            f"**Measured throughput** changed by {rate('allocation_s')} over the full "
            f"allocation, {rate('all_updates_s')} across all 200 updates and "
            f"{rate('timed_s')} over [updates 221–400]({STEM}-pair.json) "
            f"({a['timed_s'] / 180:.5f} → {b['timed_s'] / 180:.5f} s/update).",
            "",
            f"Time saved over 200 updates was {saving:+.2f} s. Everything outside "
            f"those updates contributed {net - saving:+.2f} s, leaving "
            f"{net:+d} s saved overall. The outside time includes checkpoint "
            "and verification costs as well as startup.",
            "",
            allocation_margin(a["allocation_s"], b["allocation_s"]),
            "",
            f"**Trial startup** took {time['cold_to_release_s']:.2f} s through "
            f"rank release. The wrapper took {time['wrapper_s']:.2f} s, "
            f"launching srun took {time['srun_start_s']:.2f} s and "
            f"rank setup took {time['rank_setup_s']:.2f} s. After the last rank "
            f"arrived, the build added {time['exposed_build_s']:.2f} s. "
            f"Verification and synchronization took {time['gate_s']:.2f} s more. "
            f"All ranks completed the first installation by "
            f"{time['installed_s'] + time['wrapper_s']:.2f} s from wrapper entry, "
            "including preparation of the first batch. "
            f"The {b['build_s']:.2f} s of compiler work overlapped startup and is "
            "already included in these times.",
        ]
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for action in ("emit", "check", "report"):
        mode.add_argument("--" + action, action="store_true")
    cli.add_argument("campaign")
    cli.add_argument("jobs", type=int, nargs=2)
    args = cli.parse_args()
    if args.emit:
        print(emit(args.campaign, args.jobs))
        return
    data = json.load(sys.stdin, object_pairs_hook=unique)
    if args.report:
        print(report(data, args.campaign, args.jobs))
    else:
        print(
            json.dumps(
                validate(data, args.campaign, args.jobs), indent=2, allow_nan=False
            )
        )


if __name__ == "__main__":
    main()
