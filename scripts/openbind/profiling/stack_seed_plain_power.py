"""Check H100 activity for seed-43 ordered additions with the standard optimizer.

After saving the timing and block receipts, pipe --emit to PYTHONPATH=candidate/src
python3 -BS - in the private campaign. Use --candidate-digest on its output, bind
MATRIX after review, then use --check and --report with the same JSON on stdin.
"""

import argparse
import inspect
import json
import sys
from statistics import fmean

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import stack_seed_plain as trial
from scripts.openbind.profiling import tpf_dual_power as boards
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_seed_stage import replace_once

SPEC = card.PLAIN_ADDS
CAMPAIGN = "repeat-HVoggdRJ"
HELPERS = "a101fb2005756345da0c78c1c95709db1ecbda9ef1c9066f2d6361b51ef5455d"
READER = "8226112931f249c0413f7a0d4cb4f03815f96caabdbe1cc174361a529ff47409"
MATRIX = "0e19e66b56eabf4627db2047e0093e35e2fbbc2fc9ac136a9150707fec72c3d2"


def emit():
    """Verify the private helpers before importing the staged campaign reader."""
    require(SPEC.jobs == (9939, 9940) and SPEC.roles == trial.quality.ROLES)
    guard = f"""import hashlib, sys
from pathlib import Path
try:
    root = Path.cwd()
    src = root / "candidate/src"
    manifest = root / "candidate/preflight/helpers"
    def verify(path, pin):
        if (path.resolve(strict=True) != path
                or hashlib.sha256(path.read_bytes()).hexdigest() != pin):
            raise ValueError()
    if root.name != {CAMPAIGN!r}:
        raise ValueError()
    verify(root / "plan.json", {trial.PLAN!r})
    verify(manifest, {HELPERS!r})
    for line in manifest.read_text().splitlines():
        pin, name = line.split("  ", 1)
        verify(src / name, pin)
    verify(src / {trial.reader.TOOL!r}, {READER!r})
    sys.path.insert(0, str(src))
except Exception:
    sys.exit("Invalid timing campaign or sources")
"""
    reader = replace_once(
        inspect.getsource(boards.export),
        "import stack_joint_pair as pair",
        "import stack_seed_pair as pair",
    )
    return guard + boards.assemble(reader, SPEC, boards.DRAWS43, trial.PLAN)


def check(data, *, candidate=False):
    stamp = boards._reconcile(data, card.ROOT, SPEC)
    require(stamp == MATRIX or (candidate is True and MATRIX == ""))
    return stamp


def _line(data, recycles):
    a, b, gains, omitted = boards.group_updates(
        data, SPEC.roles, boards.DRAWS43, recycles
    )
    saved = 1000 * fmean(gains)
    idle = 1000 * (a["idle"] - b["idle"])
    label = "All" if recycles is None else recycles
    return (
        f"| {label} | {sum(x > 0 for x in gains)}/{len(gains)} "
        f"| {saved:+.1f} | {1000 * min(omitted):+.1f} "
        f"| {idle:+.1f} | {saved - idle:+.1f} "
        f"| {a['active']:.2f} → {b['active']:.2f} "
        f"| {a['watts']:.1f} → {b['watts']:.1f} "
        f"| {a['full']:.1f} → {b['full']:.1f} "
        f"| {a['full_hot']:.1f} → {b['full_hot']:.1f} |"
    )


def report(data):
    check(data)
    return "\n".join(
        [
            "# H100 activity with ordered FP32 additions at 768 tokens",
            "",
            f"[Original 9939 → fused 9940]({SPEC.timing}.json), training seed 43, "
            "standard optimizer and background delivery on eight H100s. Each row "
            "compares the same updates across both arms. The [board measurements]"
            f"({SPEC.panel}-power.json) cover 1,440 rank updates per arm.",
            "",
            "| Recycles | Wins | Saved ms | Min ms | Idle saved ms | Active saved ms "
            "| GPU active % | Counter W/GPU | Full % | Full and ≥630 W % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *(_line(data, n) for n in (None, 0, 1, 2, 3)),
            "",
            "A win means lower mean rank time with fusion. Min shows the smallest "
            "mean saving after omitting each adjacent pair of [15-update blocks]"
            f"({SPEC.timing}-blocks.json) in turn. Throughput uses the slowest "
            "cumulative rank over updates 221–400.",
            "",
            "Time-weighted GPU activity splits mean rank time into active and idle "
            "estimates. Collective waits can count as active. Counter watts divide "
            "energy by board time. Full counts samples at 100% activity. The final "
            "column also requires at least 90% of the 700 W limit in that reading. "
            "Two-second sampling can miss short peaks.",
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for key in ("emit", "candidate-digest", "check", "report"):
        mode.add_argument("--" + key, action="store_true")
    args = parser.parse_args()
    if args.emit:
        print(emit())
        return
    data = json.load(sys.stdin, object_pairs_hook=unique)
    if args.report:
        print(report(data))
    elif args.candidate_digest:
        print(check(data, candidate=True))
    else:
        check(data)
        print(json.dumps(data, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
