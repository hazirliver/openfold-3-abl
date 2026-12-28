"""Add private phase clocks to two fresh, scheduled retention snapshots.

Keep the clean reader and launcher unchanged. The diagnostic reader in
candidate/src must verify both attempts, including their private clocks.
"""

import json
import sys
from itertools import pairwise
from pathlib import Path
from statistics import median
from textwrap import indent

if not __package__:  # Direct invocation of the sibling rerun.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import graph_depth as graph
from scripts.openbind.profiling import rerun

require = graph.require
TOOLS = "scripts/openbind/profiling"
RANK = "zip_suffix_gc_rank.py"
ORIGINAL = {
    RANK: rerun.ZIP_SUFFIX_GC_RANK_SHA256,
    "zip_suffix.py": "8380d80c14b6ea245e926db74438ae2743030fb370c8a15e400e57101d0a6629",
    "launch.sh": "ffbc8f758f6d85f8479b0fd1996b846be633f7025844b2de2957438d6109f517",
    "monitor.py": "f4fb9e83363908b1e1bb877eea938303ee1e33f03ef29797dd26e56cdd7083d1",
}
PINS = {
    RANK: "f98bf0097f2835cf41fab8e7d0dca293c0a301e67543eb426d248d216a940ef9",
    "zip_suffix.py": "212bb041773463df4a92ce75aa3cf8c5c4cef86f80739c47f72bdeee306e109c",
    "launch.sh": "c48ac6d95bc947418dc44dcb6d902d8b59fa0d22ccb597dcb3bb0c9d28c52a44",
    "monitor.py": "1581c08fd3d4c619db2cc359bb0e93bef38ee3304aa877bfc65e3b95bbb917f6",
    "phase_clock.py": (
        "be67bed4290ff6b1a9f62b6341955b0ef4b8d4bb933cbb1f5d9d7f7077beb54d"
    ),
    "phase_energy.py": (
        "f7507c948e6028c51e6dc4248fbe7e12c72037407597942e021e9d437caf702f"
    ),
    "phase_skew.py": "6c825ebec4bd1665127f3d60878cb535658dea2d3b7e8098d430f6e5a49b3068",
    "zip_phase_clock.py": rerun.ZIP_PHASE_CLOCK_SHA256,
    "zip_phase_prepare.py": rerun.sha(Path(__file__)),
}


def project(plan):
    """Validate the diagnostic delta before applying every clean plan check."""
    clean = plan.copy()
    require(
        clean.pop("zip_suffix_phases", None) is True
        and clean.pop("zip_phase_sha256", None) == PINS
        and all(graph.digest(pin) for pin in PINS.values())
        and clean.get("suffix_gc_sha256") == PINS[RANK]
        and "suffix_first" not in clean,
        "Expected the control-first scheduled phase diagnostic",
    )
    clean["suffix_gc_sha256"] = ORIGINAL[RANK]
    return clean


def check_files(tools):
    require(
        not tools.is_symlink()
        and all(
            path.is_file() and not path.is_symlink() and rerun.sha(path) == pin
            for name, pin in PINS.items()
            for path in (tools / name,)
        ),
        "Changed phase diagnostic sources",
    )


def verify(attempt, key, samples):
    """Require the observed rank entry and dense telemetry on each rank."""
    from scripts.openbind.profiling import phase_energy, zip_phase_clock

    check_files(attempt / "tools")
    job = attempt / "job"
    require(
        job.is_file()
        and not job.is_symlink()
        and job.read_text().count(f"exec python {TOOLS}/{RANK}") == 1,
        "Unexpected phase entry",
    )
    records = zip_phase_clock.check(attempt)
    folder = attempt.parents[1] / "observations" / f"{attempt.parent.name}-{key}"
    for rank, record in enumerate(records):
        path = folder / f"gpu-{rank:05d}.json"
        require(not path.is_symlink(), "Linked phase telemetry")
        gpu = graph.read(path)
        with zip_phase_clock.window():
            phase_energy.check_bounds(gpu["bounds"], record)
        require(
            zip_phase_clock.cycles(record)
            == [samples[step][rank]["recycles"] + 1 for step in zip_phase_clock.STEPS],
            "Unexpected phase recycle counts",
        )
        lo, hi = gpu["bounds"][20][1], gpu["bounds"][-1][1]
        times = [s["t"] for s in gpu["samples"] if lo <= s["t"] < hi]
        require(
            len(times) > 2
            and 0.08 <= median(b - a for a, b in pairwise(times)) <= 0.15,
            "Missing 100 ms telemetry",
        )


MEASURE = """        zip_gc_clean_rank.measure(
            target,
            rank,
            attempt / f"rank-{rank}",
            scheduled=True,
            metrics=metrics,
            pilot=pilot,
        )"""
EDITS = {
    RANK: {
        "from scripts.openbind.profiling import zip_gc_clean_rank,": (
            "from scripts.openbind.profiling import phase_clock, zip_phase_clock\n"
            "from scripts.openbind.profiling import zip_gc_clean_rank,"
        ),
        "    modules = (": (
            "    modules = (\n        phase_clock,\n        zip_phase_clock,"
        ),
        MEASURE: (
            "        with zip_phase_clock.observe(metrics, rank,"
            ' attempt / f"rank-{rank}"):\n' + indent(MEASURE, "    ")
        ),
    },
    "zip_suffix.py": {
        "graph = zip_compare.graph": (
            "from scripts.openbind.profiling import zip_phase_prepare as phase\n\n"
            "graph = zip_compare.graph"
        ),
        "common = dict(plan, jobs=": "common = dict(phase.project(plan), jobs=",
        "def check_receiver(tools, plan):": (
            "def check_receiver(tools, plan):\n    phase.check_files(tools)"
        ),
        '                    "phase_clock.py",\n': "",
        "    return result, data, identity": (
            "    phase.verify(attempt, key, data[1])\n    return result, data, identity"
        ),
        "dict(suffix_smoke_job=9034)": (
            "dict(suffix_smoke_job=9034, zip_suffix_phases=True)"
        ),
    },
    "launch.sh": {
        "-s $tools/zip_worker.py && ! -e $tools/phase_clock.py": (
            "-s $tools/zip_worker.py && -s $tools/phase_clock.py"
            " && -s $tools/zip_phase_clock.py && -s $tools/zip_suffix_gc_rank.py"
            " && -s $tools/zip_suffix_receiver_rank.py"
        )
    },
    "monitor.py": {"\nPERIOD = 2.0\n": "\nPERIOD = 0.1\n"},
}


def _replace(path):
    require(
        not path.is_symlink()
        and path.stat().st_nlink == 1
        and rerun.sha(path) == ORIGINAL[path.name],
        "Expected an unmodified private source",
    )
    source = path.read_text()
    for old, new in EDITS[path.name].items():
        require(source.count(old) == 1, "Unexpected phase overlay anchor")
        source = source.replace(old, new)
    path.write_text(source)


def adapt(root, plan):
    """Run after ordinary suffix preparation, before any dry or live launch."""
    from scripts.openbind.profiling import zip_suffix

    require(
        "suffix_first" not in plan
        and plan.get("suffix_gc_sha256") == ORIGINAL[RANK]
        and not (root / "submission").exists(),
        "Expected a fresh control-first scheduled pair",
    )
    zip_suffix.stage(root, plan)
    for side in zip_suffix.SIDES:
        base = root / side
        src = base / "src"
        tools = src / TOOLS
        manifest = base / "preflight/helpers"
        paths = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
        for name in ORIGINAL:
            _replace(tools / name)
        for name in PINS.keys() - ORIGINAL.keys():
            with (tools / name).open("xb") as dst:
                dst.write((rerun.HERE / name).read_bytes())
            paths.add(f"{TOOLS}/{name}")
        check_files(tools)
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in paths})
        plan["manifests"][f"{side}/helpers"] = rerun.sha(manifest)
    plan.update(
        zip_suffix_phases=True,
        zip_phase_sha256=PINS.copy(),
        suffix_gc_sha256=PINS[RANK],
    )
    zip_suffix.validate_plan(project(plan), receiver=True)
    graph.sources(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan
