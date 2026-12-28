"""Compare the 768-token triangle trial with and without cold build cost.

Run --emit locally and pipe through python3 -BS - from the profiling directory.
Use --check and --report after regenerating both the timing and allocation rows.
Add --seed43 to each step for the independent 9729/9730 comparison.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from scripts.openbind.profiling import stack_build_clock as clock
from scripts.openbind.profiling import tpf_tri_pair as pair
from scripts.openbind.profiling import tpf_tri_quality as quality
from scripts.openbind.profiling.hopper_checks import require, unique

JOBS = (9714, 9715)
STEM = "tpf-tri-768"
PLAN = "326d8f55cbe13c1c38a454d135a5ac073135c0b8b1607310cf9242efd517f3c9"
JOBS43 = (9729, 9730)
STEM43 = "tpf-tri-seed43-768"
PREBUILD43 = "59b91d216ea467be824581310933d3f15e7a3e3226c790e369c187d33c54ea0d"


def _runs(jobs, stem):
    return tuple(
        SimpleNamespace(job=job, source=stem, role=role)
        for job, role in zip(jobs, ("original", "tiles"), strict=True)
    )


RUNS, RUNS43 = _runs(JOBS, STEM), _runs(JOBS43, STEM43)


def _seed_binding():
    from scripts.openbind.profiling import tpf_tri_seed as seed

    # The independent launcher validates a different parent during prebuild.
    # Bind its exact shell payload as well as the plan and compiled instructions.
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
        )


def emit(*, seed43=False):
    if seed43:
        pins = _seed_binding()
        runs, campaign, prebuild = RUNS43, "qRiZgYvv", PREBUILD43
    else:
        pins = quality.snapshot(pair)
        require(pins["plan"] == PLAN and pins["helpers"] == pair.HELPERS)
        runs, campaign, prebuild = RUNS, "P5bY4DEf", clock.PREBUILD
    roster = [
        (
            s.job,
            campaign,
            "candidate",
            "candidate-joint-" + s.role,
            "stack-joint-pair",
            True,
        )
        for s in runs
    ]
    binding = {k: pins[k] for k in ("plan", "helpers", "text")}
    return clock.assemble(roster, binding, prebuild=prebuild)


def validate(data, root=clock.ROOT, *, seed43=False):
    def load(name):
        path = root / name
        require(path.is_file() and not path.is_symlink())
        return json.loads(path.read_bytes(), object_pairs_hook=unique)

    if seed43:
        from scripts.openbind.profiling import tpf_tri_seed as seed

        seed.validate(load(STEM43 + "-pair.json"), *JOBS43)
        clock.validate_rows(
            data, RUNS43, JOBS43, root, reference_job=JOBS43[0], tokens=820614
        )
    else:
        pair.validate(load(STEM + "-pair.json"), JOBS)
        clock.validate_rows(data, RUNS, JOBS, root)
    allocation = load("scorecard-allocations.json")
    require(type(allocation["version"]) is int and allocation["version"] == 1)
    for row in data:
        job = row["job"]
        records = [s for s in allocation["jobs"] if s["job"] == job]
        require(
            records == [dict(job=job, ranks=8, elapsed_s=row["allocation_s"])]
            and all(type(x) is int for x in records[0].values())
            and 0 < row["timed_s"] < row["all_updates_s"]
            and row["before_step_s"] > 0
        )
    return data


def report(data, root=clock.ROOT, *, seed43=False):
    a, b = validate(data, root, seed43=seed43)
    stem = STEM43 if seed43 else STEM
    label = " · training seed 43" if seed43 else ""
    prior = " on training seed 42" if seed43 else ""
    history = clock.validate(
        json.loads(
            (clock.ROOT / "stack-build-clock.json").read_bytes(),
            object_pairs_hook=unique,
        )
    )
    offset = median(x["before_step_s"] for x in history if not x["prebuild"])
    ca, cb = [x["before_step_s"] - offset for x in data]
    require(min(ca, cb) > 0)
    aa, ab = [x["allocation_s"] for x in data]
    budget = (aa - ca) - (ab - cb)
    saving = (a["timed_s"] - b["timed_s"]) / 180
    recovery = (
        f"At the measured steady rate, recovering {cb:g} s takes about "
        f"{cb / saving:,.0f} updates."
        if saving > 0
        else "There is no positive steady saving to recover the build."
    )
    cache = (
        f"A warm launch has a budget of {budget:g} s for extra setup on this run."
        if budget > 0
        else "Removing both estimated build costs leaves no margin for extra setup."
    )
    rows = [
        f"| {r['job']} | {r['allocation_s']} | {r['setup_s'] + r['launch_s']} "
        f"| {r['before_step_s']} | {r['step_s']} | {r['all_updates_s']:.2f} "
        f"| {r['after_step_s'] + r['validation_s'] + r['postcheck_s']} |"
        for r in data
    ]
    return "\n".join(
        [
            f"# Triangle multiplication startup cost at 768 tokens{label}",
            "",
            f"Each [allocation]({stem}-clock.json) included a private build, then "
            "200 updates on eight H100s. All columns are seconds. The updates are "
            "part of the eight-rank step.",
            "",
            "| Job | Allocation | Setup and launch | Marker to step | Step | Updates "
            "| After step |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            f"[Training]({stem}-pair.json) saved {1000 * saving:+.2f} ms/update "
            f"after warmup. Measured full allocation throughput changed by "
            f"{100 * (aa / ab - 1):+.2f}%. Both arms compiled the projections.",
            "",
            "The marker-to-step interval includes scheduling and process startup. "
            "Subtracting the median of [five earlier controls](stack-build-clock.md)"
            f"{prior} without a private build ({offset:g} s) gives estimated "
            "additions of "
            f"{ca:g} and {cb:g} s. The scheduler clock resolves whole seconds.",
            "",
            f"Charging only the trial for a cold build gives {aa - ca:g} → {ab:g} s "
            f"({100 * ((aa - ca) / ab - 1):+.2f}% estimated throughput). {recovery}",
            "",
            f"Removing both estimates gives {aa - ca:g} → {ab - cb:g} s. {cache} "
            "This estimate holds warmup and teardown fixed. A cached deployment "
            "still needs its own timing.",
        ]
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed43", action="store_true")
    mode = cli.add_mutually_exclusive_group(required=True)
    for name in ("emit", "check", "report"):
        mode.add_argument("--" + name, action="store_true")
    args = cli.parse_args()
    if args.emit:
        print(emit(seed43=args.seed43))
        return
    data = json.load(sys.stdin, object_pairs_hook=unique)
    print(
        report(data, seed43=args.seed43)
        if args.report
        else json.dumps(validate(data, seed43=args.seed43), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
