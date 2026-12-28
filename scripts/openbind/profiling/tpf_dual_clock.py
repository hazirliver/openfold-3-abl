"""Separate the measured two-extension-pair build from each 768 run.

Use --emit CAMPAIGN ORIGINAL_JOB TRIAL_JOB locally and stream the result to
python3 -BS - in the profiling directory. Pipe the resulting JSON to --check
or --report with the same arguments after saving tpf-dual-768-pair.json.
The installed control ran second on seed 42. Add --seed43 to every command
for the control-first repeat and save its pair as tpf-dual-seed43-768-pair.json.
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
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from scripts.openbind.profiling import stack_build_clock as clock
from scripts.openbind.profiling.hopper_checks import unique

require, read, digest = clock.require, clock.read, clock.digest
account, steps, measure_one = clock.jobs.account, clock.steps, clock.measure_one
STEM = "tpf-dual-768"
STEM43 = "tpf-dual-seed43-768"
PREBUILD43 = "f6fa32de8e178e003b7e46524a882ef45b025d67fb6d14233e638ce5b3b00109"
ROLES = ("original", "tiles")


def _request(campaign, ids, seed43=False):
    require(
        type(campaign) is str
        and re.fullmatch("repeat-[a-zA-Z0-9]{8}", campaign)
        and len(ids) == 2
        and all(
            type(job) is int and re.fullmatch(clock.jobs.ID, str(job)) for job in ids
        )
        and type(seed43) is bool
        and (9835 < ids[0] < ids[1] if seed43 else ids[0] > ids[1])
    )


def _seed_binding():
    from scripts.openbind.profiling import tpf_dual_seed as seed

    # The seed-specific prebuild checks a different parent. Hash the exact
    # heredoc installed in the trial's private attempt, including its newline.
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        plan = seed.build(root)
        script = root / "candidate/src/scripts/openbind/profiling/launch.sh"
        _, body = script.read_bytes().split(b"<<'JOINT'\n")
        command, _ = body.split(b"\nJOINT\n")
        require(hashlib.sha256(command + b"\n").hexdigest() == PREBUILD43)
        return dict(
            plan=seed.PLAN,
            helpers=plan["manifests"]["candidate/helpers"],
            text=plan["tpf_joint_text"],
            prebuild=PREBUILD43,
        )


def _binding(seed43=False):
    from scripts.openbind.profiling import tpf_dual_pair as pair

    pins = _seed_binding() if seed43 else pair.snapshot()
    require(
        type(pins) is dict
        and pins.keys() == {"plan", "helpers", "text", "prebuild"}
        and all(
            type(pins[k]) is str and re.fullmatch("[0-9a-f]{64}", pins[k])
            for k in ("plan", "helpers", "prebuild")
        )
    )
    return pins


def _fingerprint(receipt):
    """Only the number of whole-ELF matches may vary between pinned builds."""
    require(type(receipt) is dict and receipt.keys() == {"attention", "multiplication"})
    fixed = {}
    for name, field, keys in (
        ("attention", "matching_9553_elf", {"forward", "backward"}),
        ("multiplication", "matching_9708_elf", {"input", "output"}),
    ):
        require(type(receipt[name]) is dict)
        row = receipt[name].copy()
        matches = row.pop(field, None)
        require(
            type(matches) is dict
            and matches.keys() == keys
            and all(type(n) is int and 0 <= n <= 2 for n in matches.values())
        )
        fixed[name] = row
    return digest(fixed)


def _calibration(text):
    """Bind the complete build schema locally before emitting a stdlib reader."""
    from scripts.openbind.profiling import tpf_dual_build as builder
    from scripts.openbind.profiling import tpf_stack_combo_probe as combo

    attention = combo.calibration() | dict(pinned=1)
    trimul = builder.triangle._receipt(
        builder._pins(text)["multiplication"], dict(input=0, output=0), True
    )
    proof = dict(attention=attention, multiplication=trimul)
    return _fingerprint(builder.validate(proof, text))


def check_launcher(folder, build):
    """Used by the emitted copy of stack_build_clock.measure_one."""
    script = read(folder / "job")
    lines = script.splitlines()
    markers = [i for i, line in enumerate(lines) if line == "date -u +%FT%TZ"]
    (launch,) = [i for i, line in enumerate(lines) if line.startswith("srun -N")]
    require(len(markers) == 4 and markers[1] < launch < markers[2])
    source = 'source "$ATTEMPT/tools/prebuild.sh"'
    require(
        script.count("prebuild.sh") == int(build)
        and lines[markers[1] + 1 : launch] == ([source] if build else [])
    )
    if not build:
        require(
            not os.path.lexists(folder / "tools/prebuild.sh")
            and not any(folder.glob("joint-*"))
            and not any(folder.glob("rank-*/joint-*"))
        )


def _timing(row, seconds):
    require(type(seconds) is float and math.isfinite(seconds))
    if row["prebuild"]:
        require(
            0 < seconds < 720
            and seconds <= row["before_step_s"] + 1
            and seconds + row["step_s"] <= row["allocation_s"]
        )
    else:
        require(seconds == 0.0)


def _collect(base, campaign, ids, binding, proof):
    """Collect with the emitted measure_one and paired check_launcher."""
    root = base / campaign
    require(root.resolve(strict=True) == root and root.is_dir())
    plan_path = root / "plan.json"
    plan = json.loads(read(plan_path), object_pairs_hook=unique)
    helpers = root / "candidate/preflight/helpers"
    routes = [
        ["candidate", "candidate-joint-" + role, "off"]
        for role in ("tiles", "original")
    ]
    ledger = [line.split() for line in read(root / "submission/ids").splitlines()]
    require(
        hashlib.sha256(plan_path.read_bytes()).hexdigest() == binding["plan"]
        and plan["manifests"]["candidate/helpers"] == binding["helpers"]
        and helpers.resolve(strict=True) == helpers
        and helpers.is_file()
        and hashlib.sha256(helpers.read_bytes()).hexdigest() == binding["helpers"]
        and plan["tpf_joint_text"] == binding["text"]
        and plan["jobs"] == routes
        and ledger
        == [[s, k, str(j)] for (s, k, _), j in zip(routes, ids[::-1], strict=True)]
        and not os.path.lexists(root / "submission/profiles")
    )
    windows = account(ids)
    require(windows[ids[1]][1] <= windows[ids[0]][0])
    times = steps(ids)
    rows = []
    for i, (job, (side, key, _)) in enumerate(zip(ids, routes[::-1], strict=True)):
        spec = job, campaign[7:], side, key, "stack-joint-pair", bool(i)
        row = measure_one(base, spec, windows[job], times[job])
        seconds = 0.0
        if i:
            folder = Path(read(root / side / "plan" / key).strip())
            prebuild = folder / "tools/prebuild.sh"
            receipt = json.loads(
                read(folder / "joint-build.json"), object_pairs_hook=unique
            )
            require(
                prebuild.resolve(strict=True) == prebuild
                and prebuild.is_file()
                and hashlib.sha256(prebuild.read_bytes()).hexdigest()
                == binding["prebuild"]
                and _fingerprint(receipt) == proof
            )
            seconds = json.loads(read(folder / "joint-seconds.json", 128))
        _timing(row, seconds)
        row["build_s"] = seconds
        row["binding_sha256"] = digest([campaign, ids, binding, row])
        rows.append(row)
    return rows


def _control_first(source):
    """Keep the seed-42 collector byte-identical and change only physical order."""
    from scripts.openbind.profiling.stack_seed_stage import replace_once

    for old, new in (
        ('("tiles", "original")', '("original", "tiles")'),
        ("ids[::-1]", "ids"),
        ("routes[::-1]", "routes"),
        (
            "windows[ids[1]][1] <= windows[ids[0]][0]",
            "windows[ids[0]][1] <= windows[ids[1]][0]",
        ),
    ):
        source = replace_once(source, old, new)
    return source


def emit(campaign, ids, *, seed43=False):
    """Return a read-only collector without importing the remote campaign."""
    _request(campaign, ids, seed43)
    binding = _binding(seed43)
    proof = _calibration(binding["text"])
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
        account,
        clock.jobs.trainer,
        clock.measure,
        steps,
        check_launcher,
        measure_one,
        _fingerprint,
        _timing,
        _collect,
    ):
        source = inspect.getsource(fn)
        if seed43 and fn is _collect:
            source = _control_first(source)
        script += source + "\n"
    script += f"""
try:
    rows = _collect(Path.cwd(), {campaign!r}, {tuple(ids)!r}, {binding!r}, {proof!r})
    print(json.dumps(rows, allow_nan=False))
except Exception as exc:
    tb = exc.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    name = tb.tb_frame.f_code.co_name
    sys.exit("Clock check failed in %s at %d" % (name, tb.tb_lineno))
"""
    compile(script, "dual-clock", "exec")
    return script


def validate(data, campaign, ids, root=clock.ROOT, *, seed43=False):
    """Match independently collected accounting to the verified timing export."""
    _request(campaign, ids, seed43)
    stem = STEM43 if seed43 else STEM
    path = root / (stem + "-pair.json")
    require(path.is_file() and path.resolve() == path)
    timing = json.loads(read(path), object_pairs_hook=unique)
    if seed43:
        from scripts.openbind.profiling import tpf_dual_seed as seed

        seed.validate(timing, *ids)
    else:
        from scripts.openbind.profiling import tpf_dual_pair as pair

        pair.validate(timing, ids)
    binding = _binding(seed43)
    require(type(data) is list and len(data) == 2)
    rows, runs = [], []
    for role, job, raw in zip(ROLES, ids, data, strict=True):
        require(type(raw) is dict and "build_s" in raw and "binding_sha256" in raw)
        row = raw.copy()
        stamp = row.pop("binding_sha256")
        require(stamp == digest([campaign, ids, binding, row]))
        row.pop("build_s")
        require(
            all(
                type(row.get(k)) in (float, int) and math.isfinite(row[k])
                for k in ("timed_s", "all_updates_s")
            )
            and 0 < row["timed_s"] < row["all_updates_s"]
        )
        rows.append(row)
        runs.append(SimpleNamespace(job=job, source=stem, role=role))
    expected = dict(reference_job=ids[0], tokens=820614) if seed43 else {}
    clock.validate_rows(rows, runs, ids[1:], root, **expected)
    for row in data:
        _timing(row, row["build_s"])
    return data


def report(data, campaign, ids, root=clock.ROOT, *, seed43=False):
    a, b = validate(data, campaign, ids, root, seed43=seed43)
    stem = STEM43 if seed43 else STEM
    label = " · training seed 43" if seed43 else ""
    order = (
        "The installed control ran first on eight H100s. "
        f"The [rows]({stem}-clock.json) follow submission order."
        if seed43
        else f"The trial ran first on eight H100s. The [rows]({stem}-clock.json) "
        "show the installed control first for comparison."
    )
    original, cold = a["allocation_s"], b["allocation_s"]
    build = b["build_s"]
    ideal = cold - build
    saving = (a["timed_s"] - b["timed_s"]) / 180

    def rate(x, y):
        return f"{100 * (x / y - 1):+.2f}%"

    if saving > 0:
        recovery = (
            f"At the measured steady rate, the build alone costs about "
            f"{build / saving:,.0f} updates of savings."
        )
        if cold > original:
            recovery += (
                f" Starting from the actual 200-update allocation gap and holding "
                f"other costs fixed, estimated break-even is near "
                f"{200 + (cold - original) / saving:,.0f} total updates."
            )
        else:
            recovery += " The cold trial already broke even within 200 updates."
    else:
        recovery = "There is no positive steady saving to amortize the build."
    rows = [
        f"| {r['job']} | {r['allocation_s']} | {r['setup_s'] + r['launch_s']} "
        f"| {r['before_step_s']} | {r['build_s']:.2f} | {r['step_s']} "
        f"| {r['all_updates_s']:.2f} "
        f"| {r['after_step_s'] + r['validation_s'] + r['postcheck_s']} |"
        for r in data
    ]
    return "\n".join(
        [
            f"# Combined attention and multiplication startup at 768 tokens{label}",
            "",
            f"{order} All times are seconds. "
            "Build time falls within the marker-to-step interval. Updates are part "
            "of the eight-rank step. Slurm and the UTC markers resolve whole seconds.",
            "",
            "| Job | Allocation | Setup and launch | Marker to step | Build | Step "
            "| 200 updates | After step |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            f"**Measured.** [Updates 221–400]({stem}-pair.json) took "
            f"{a['timed_s'] / 180:.5f} → {b['timed_s'] / 180:.5f} s/update "
            f"({rate(a['timed_s'], b['timed_s'])} throughput, "
            f"{1000 * saving:+.2f} ms saved per update). Including all 200 updates "
            f"throughput changed by {rate(a['all_updates_s'], b['all_updates_s'])}. "
            f"Only the trial paid the measured {build:.2f} s private build. "
            f"Full allocation time was {original} → {cold} s "
            f"({rate(original, cold)} throughput).",
            "",
            f"**Estimate.** Removing only the timed build from the trial gives "
            f"{original} → {ideal:.2f} s ({rate(original, ideal)} throughput). "
            "This holds other startup, imports, warmup and teardown fixed and "
            "assumes zero cache retrieval cost. A warm job remains unmeasured.",
            "",
            recovery,
        ]
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for action in ("emit", "check", "report"):
        mode.add_argument("--" + action, action="store_true")
    cli.add_argument("--seed43", action="store_true")
    cli.add_argument("campaign")
    cli.add_argument("original_job", type=int)
    cli.add_argument("trial_job", type=int)
    args = cli.parse_args()
    ids = (args.original_job, args.trial_job)
    if args.emit:
        print(emit(args.campaign, ids, seed43=args.seed43))
        return
    data = json.load(sys.stdin, object_pairs_hook=unique)
    print(
        report(data, args.campaign, ids, seed43=args.seed43)
        if args.report
        else json.dumps(
            validate(data, args.campaign, ids, seed43=args.seed43),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
