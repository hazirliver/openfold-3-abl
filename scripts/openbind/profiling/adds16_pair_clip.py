"""Audit gradient clipping for the two-node ordered FP32 additions comparison.

After saving stack16-adds-768-pair.json, pipe --emit repeat-XXXXXXXX to
PYTHONPATH=candidate/src python3 -BS - in the verified campaign. Use --check
and --report locally with the aggregate JSON on stdin. No board export needed.
"""

import argparse
import inspect
import json
import re
import sys
from unittest.mock import patch

from scripts.openbind.profiling import adds16_pair_check as timing_check
from scripts.openbind.profiling import adds16_pair_power as source
from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_pair_clip as base
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_seed_stage import replace_once

STEM = "stack16-adds-768"
ROLES = timing_check.ROLES
GROUPS = ("neither", "original_only", "fused_only", "both")


def jobs(record):
    return tuple(record[role]["job"] for role in ROLES)


def timing():
    path = card.ROOT / f"{STEM}-pair.json"
    require(path.resolve(strict=True) == path and path.is_file())
    record = card.read(path)
    return timing_check.validate(record, jobs(record))


def emit(campaign):
    require(re.fullmatch(r"repeat-[A-Za-z0-9]{8}", campaign))
    record = timing()
    methods = "\n".join(
        inspect.getsource(f) for f in (base.digest, base._group, base._summarize)
    )
    # The shared collector names the per-arm sums and the two one-sided groups.
    for old, new in zip(base.ROLES, ROLES, strict=True):
        methods = replace_once(methods, f"{old}=fsum(", f"{new}=fsum(")
        methods = replace_once(methods, f'"{old}_only"', f'"{new}_only"')
    code = f"""import hashlib, json, sys
from math import fsum
from pathlib import Path
from statistics import fmean

JOBS, ROLES, GROUPS = {jobs(record)!r}, {ROLES!r}, {GROUPS!r}
CAP, N = {base.CAP}, {base.N}

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def verify(path, stamp):
    require(path.resolve(strict=True) == path, "Unexpected link")
    require(hashlib.sha256(path.read_bytes()).hexdigest() == stamp, "Changed source")

{methods}

def collect():
    root = Path.cwd()
    require(root.name == {campaign!r}, "Unexpected campaign")
    verify(root / "plan.json", {source.PLAN!r})
    verify(root / "run_pair.sh", {source.LAUNCHER!r})
    for side in ("baseline", "candidate"):
        manifest = root / side / "preflight/helpers"
        verify(manifest, {source.HELPERS!r})
        for line in manifest.read_text().splitlines():
            stamp, name = line.split("  ", 1)
            verify(root / side / "src" / name, stamp)
    reader = root / "candidate/src/scripts/openbind/profiling/adds16_pair.py"
    verify(reader, {source.READER!r})
    from scripts.openbind.profiling import adds16_pair as pair
    require(Path(pair.__file__).resolve() == reader, "Unexpected reader")
    report = pair.extract(root, *JOBS)
    require(digest(report) == {base.digest(record)!r}, "Changed timing receipt")
    runs = []
    for key in pair.KEYS:
        folder = pair.compare_runs.attempt(root, "candidate", key)
        runs.append(pair.compare_runs.load_run(pair.compare_runs.run_path(folder)))
    pair.compare_runs.clean_pair(*runs, 16)
    return _summarize(report, runs)

try:
    print(json.dumps(collect(), allow_nan=False))
except Exception:
    sys.exit("Failed to reconcile ordered additions with the timing receipt")
"""
    compile(code, "adds16-pair-clip", "exec")
    return code


class _Timing(dict):
    """Expose the shared checker's role names without changing the JSON digest."""

    def __missing__(self, key):
        return self[dict(zip(base.ROLES, ROLES, strict=True))[key]]


def _check(row, record):
    require(
        type(row) is dict
        and type(row.get("groups")) is dict
        and row["groups"].keys() == set(GROUPS)
    )
    groups = {}
    for name, alias in zip(GROUPS, base.GROUPS, strict=True):
        group = row["groups"][name]
        require(
            type(group) is dict
            and group.keys() == {*ROLES, "count", "norm", "capped", "loss", "maximum"}
        )
        groups[alias] = dict(group)
        for role, key in zip(ROLES, base.ROLES, strict=True):
            groups[alias][key] = groups[alias].pop(role)
    with patch.multiple(base, JOBS=jobs(record), timing=lambda: _Timing(record)):
        base.check(row | dict(groups=groups))
    return row


def check(row):
    return _check(row, timing())


def report(row):
    record = timing()
    _check(row, record)
    original, fused = jobs(record)
    lines = [
        "# Gradient clipping with ordered FP32 additions on two nodes",
        "",
        f"The [timing pair]({STEM}-pair.json) ran fused job {fused} first, "
        f"then original job {original}. Both used the standard optimizer and "
        "background delivery. The comparison covers 3,200 matched draws across "
        "16 ranks and updates 201–400, including warmup. Norms strictly above "
        "10 count as clipped.",
        "",
        "| Role | Job | Clipped draws | Peak norm | Mean norm | Mean capped at 10 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for role in ROLES:
        arm = record[role]
        p = arm["preclip"]
        lines.append(
            f"| {role.title()} | {arm['job']} | {p['above_threshold']} | "
            f"{p['maximum']:.6f} | {p['mean']:.6f} | {p['mean_capped']:.6f} |"
        )
    lines += [
        "",
        f"Clipping decisions differed on **{row['clip_disagreements']}** draws. "
        "Each contribution divides the sum of absolute differences in that "
        "group by all 3,200 draws.",
        "",
        "| Clipped in | Draws | Norm contribution | Capped contribution |",
        "|---|---:|---:|---:|",
    ]
    for name in GROUPS:
        g = row["groups"][name]
        lines.append(
            f"| {name.replace('_', ' ').capitalize()} | {g['count']} | "
            f"{g['norm'] / base.N:.6f} | {g['capped'] / base.N:.6f} |"
        )
    lines += [
        "",
        f"Mean absolute norm difference **{row['mean_abs_rank_preclip_delta']:.6f}** "
        f"before clipping and **{row['mean_abs_rank_capped_delta']:.6f}** "
        "after capping each scalar at 10. The mean absolute loss difference was "
        f"{row['mean_abs_rank_loss_delta']:.6f} per draw and "
        f"{row['mean_abs_mean_loss_delta']:.6f} across the 200 update means. "
        "Scalar norms cannot establish gradient direction or checkpoint equivalence.",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--emit", metavar="CAMPAIGN")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.emit is not None:
        print(emit(args.emit))
        return
    row = json.load(sys.stdin, object_pairs_hook=unique)
    print(
        report(row)
        if args.report
        else json.dumps(check(row), allow_nan=False, indent=2)
    )


if __name__ == "__main__":
    main()
