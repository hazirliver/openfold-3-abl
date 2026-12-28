"""Isolated 44-update phase diagnostic for mask coverage at 768 tokens.

Run as a module with worker-N and optionally --check or --submit. Use --emit
to generate the offline reader for an already completed private campaign.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun, tpf_slot60
from scripts.openbind.profiling.hopper_checks import require, unique

COUNTER = "c31b053750a262c4fa5c4fda653108cc84a537a2b392706d82b6c339f4543f5c"
RECORDER = "66815be479baa32850940cf135227ad40e072f807034665a8649c8c4a2d6a693"
PINS = {"tile_coverage.py": COUNTER, "tile_record.py": RECORDER}
TRACE = "7c9e98be9e819504f3ae0a2c34021474307dcbb2bca1d7deabb14073f7634027"
LAUNCHER = "e68a662eea532628c841b3916f9f9dd9eef12e0b4e4e729c4b1469c3c25183a0"
ORIGINAL = """        with suppress(PrefixComplete):
            pilot_rank.main(Path(sys.argv[1]))"""
OBSERVER = f"""        from scripts.openbind.profiling import rerun, tile_record

        rerun.validate_phase_probe(plan)
        for filename, expected in {PINS!r}.items():
            if rerun.sha(Path(tile_record.__file__).with_name(filename)) != expected:
                raise ValueError("Changed tile observer")
        with tile_record.record(rank, out), suppress(PrefixComplete):
            pilot_rank.main(Path(sys.argv[1]))"""
CLOCK = '            helpers.append(HERE / "phase_clock.py")'
STAGE = CLOCK + f"\n            helpers.extend(HERE / k for k in {tuple(PINS)!r})"


def stage(root):
    folder = tpf_slot60.checkout(root)
    for name, digest in PINS.items():
        path = rerun.HERE / name
        require(path.resolve(strict=True) == path and rerun.sha(path) == digest)
        require(not (folder / name).exists())
        shutil.copy(path, folder / name)
    tpf_slot60.rewrite(folder / "trace_rank.py", TRACE, [(ORIGINAL, OBSERVER, 1)])
    tpf_slot60.rewrite(folder / "rerun.py", LAUNCHER, [(CLOCK, STAGE, 1)])
    require(rerun.sha(folder / "compile_chunk.py") == rerun.CHUNK_SHA256)
    return folder


READER = """
import sys
from scripts.openbind.profiling import rerun, tile_record
try:
    root = Path.cwd()
    job = int(sys.argv[1])
    report = extract(root, job)
    attempt = Path((root / "candidate/plan/candidate-phases").read_text().strip())
    folder = Path(tile_record.__file__).resolve().parent
    require(folder == root / "candidate/src/scripts/openbind/profiling", "Bad folder")
    for name, digest in expected_files.items():
        require(rerun.sha(folder / name) == digest, "Unexpected observer")
    rows = []
    run = Path((attempt / "run").read_text().strip())
    for rank in range(8):
        path = attempt / f"rank-{rank}/tile-counts.json"
        require(path.resolve(strict=True) == path, "Invalid evidence")
        raw = (run / f"chunk-{rank:05d}.json").read_bytes()
        heights = [v["height"] for v in json.loads(raw)]
        payload = json.loads(path.read_bytes())
        tile_record.validate(payload, rank, heights)
        rows.append(payload)
    data = dict(proof=report, observers=expected_files, records=rows)
    print(json.dumps(data, allow_nan=False))
except Exception as exc:
    frame = exc.__traceback__
    while frame.tb_next:
        frame = frame.tb_next
    name = frame.tb_frame.f_code.co_name
    sys.exit(f"Invalid tile observation in {name} at line {frame.tb_lineno}")
"""


def pins():
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp) / "snapshot")
        return {k: rerun.sha(folder / k) for k in (*PINS, "trace_rank.py", "rerun.py")}


def emit():
    text, guard, _ = (
        (rerun.HERE / "phase_energy.py")
        .read_text()
        .partition('if __name__ == "__main__":')
    )
    require(guard)
    return text + f"\nexpected_files = {pins()!r}\n" + READER


def coverage(data, job):
    from scripts.openbind.profiling import (
        phase_followup,
        stack_power_height,
        tile_record,
    )

    require(type(job) is int and job > 9666)
    require(
        set(data) == {"records", "proof", "observers"} and data["observers"] == pins()
    )
    proof = data["proof"]
    require(
        proof["core_sha256"] == rerun.PHASE_CORE
        and phase_followup.numeric(
            {k: v for k, v in proof.items() if k != "core_sha256"}
        )
        and (
            proof["job"],
            proof["reference_job"],
            proof["verified_draws"],
            proof["compiled_calls"],
            proof["first"],
            proof["last"],
            proof["rank_updates"],
            proof["limit_w"],
            proof["per_node"],
        )
        == (job, 9310, 352, 11264, 221, 244, 192, 700, 8)
    )
    ref = phase_followup.ROOT / stack_power_height.FILE
    heights = json.loads(ref.read_bytes(), object_pairs_hook=unique)
    require(stack_power_height.digest(heights) == stack_power_height.PIN)
    require(type(data["records"]) is list and len(data["records"]) == 8)
    return [
        tile_record.validate(record, rank, heights["heights"][rank][:44])
        for rank, record in enumerate(data["records"])
    ]


def report(data, job):
    """Render observed geometry separately from timing on historical clocks."""
    from statistics import median

    from scripts.openbind.profiling import tile_cost as cost

    rows = coverage(data, job)
    timed = [row for rank in rows for row in rank[20:]]
    total = sum(r["height"] ** 2 for r in timed)
    lines = [
        "# Measured tile coverage at 768 tokens",
        "",
        f"[{job}](stack-tiles-768-coverage.json) matched all 352 rank inputs to "
        "the 44-update prefix of 9310. All 32 calls per rank and update shared "
        "the same reference. Only one count transfer per rank and update was "
        "needed. Timings from the instrumented run are excluded.",
        "",
        "The table covers 192 timed rank updates. Count a square once if "
        "either sample uses at least one directed entry in it. Clip the "
        "boundary to the input size. The total weights by actual dense area. "
        "The other columns weight each rank update equally.",
        "",
        "| Tile side | Total covered | Smallest | Median | Largest |",
        "|---:|---:|---:|---:|---:|",
    ]
    for size in cost.tiles.TILES:
        key = f"covered_{size}"
        fractions = [r[key] / r["height"] ** 2 for r in timed]
        lines.append(
            f"| {size} | {sum(r[key] for r in timed) / total:.2%} "
            f"| {min(fractions):.2%} | {median(fractions):.2%} "
            f"| {max(fractions):.2%} |"
        )
    return "\n".join([*lines, "", cost.report(rows)])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("target", nargs="?")
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--submit", action="store_true")
    action.add_argument("--emit", action="store_true")
    action.add_argument("--validate", type=int)
    action.add_argument("--report", type=int)
    args = cli.parse_args()
    if args.emit or args.validate is not None or args.report is not None:
        if args.target:
            cli.error("Cannot use a worker in an offline operation")
        if args.emit:
            print(emit())
        elif args.report is not None:
            print(report(json.load(sys.stdin, object_pairs_hook=unique), args.report))
        else:
            data = json.load(sys.stdin, object_pairs_hook=unique)
            coverage(data, args.validate)
            print(json.dumps(data, indent=2, allow_nan=False))
        return
    if not re.fullmatch("worker-([0-9]|10)", args.target or ""):
        cli.error("Expected worker-N")
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp) / "pilot")
        cmd = [
            sys.executable,
            "-BS",
            str(folder / "rerun.py"),
            "--candidate-phases",
            "--experiment",
            "stack-compile",
            "--candidate-backend",
            "turbo",
            "--shared-prefetch",
            "8",
            "--turbo-runtime",
            "8399",
            "--crop",
            "768",
            "--node",
            args.target,
        ]
        if args.submit or args.check:
            cmd.append("--check" if args.check else "--submit")
        subprocess.run(cmd, cwd=folder.parents[2], check=True)


if __name__ == "__main__":
    main()
