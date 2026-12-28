"""Compare scalar differences across four 16-rank controls and fused job 9954.

Use --history alone to check the archived controls offline. Feed --emit to
python3 -BS - in the private profiling directory. Run --check and --report
locally with the ten aggregate comparisons on stdin. Add --history to --emit
or --check for the three archived comparisons before the new timing exists.
"""

import argparse
import inspect
import json
import sys
from itertools import combinations

from scripts.openbind.profiling import adds16_pair_clip as clip
from scripts.openbind.profiling import adds16_pair_quality as quality
from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_variation as base
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_clip_check import digest

HISTORY = (9552, 9627, 9888)
JOBS = (*HISTORY, 9955, 9954)
CLIP_FIELDS = (
    "clip_disagreements",
    "mean_abs_rank_preclip_delta",
    "mean_abs_rank_capped_delta",
    "mean_abs_rank_loss_delta",
    "mean_abs_mean_loss_delta",
)


def archived():
    """Recover only the three control pairs from the pinned indexing report."""
    path = card.ROOT / (base.power.STEM + "-variation.json")
    rows = base.validate(card.read(path))
    require(digest(rows) == base.PIN)
    return [r for r in rows if r["left"] in HISTORY and r["right"] in HISTORY]


def _campaigns(history):
    for (spec, record), (folder, module, plan, roles) in zip(
        base.records(), base.PINS, strict=True
    ):
        # Validate each whole timing pair, then retain only its standard control.
        yield spec, record, folder, module, plan, roles[:1]
    if not history:
        spec = card.ADDS16
        record = clip.timing()
        require(
            quality.qualification(record) == spec.jobs == JOBS[-2:]
            and spec.roles == clip.ROLES
            and rerun.sha(rerun.HERE / "adds16_pair.py") == clip.source.READER
        )
        roles = tuple((j, "candidate") for j in spec.jobs)
        yield spec, record, quality.CAMPAIGN, "adds16_pair", clip.source.PLAN, roles


def _reader(module, plan, jobs):
    """Each campaign needs its own installed pair reader and helper versions."""
    stamp = rerun.sha(rerun.HERE / (module + ".py"))
    return f"""import hashlib,json,sys
from pathlib import Path
def verify(path, expected):
    if path.resolve(strict=True) != path:
        sys.exit(1)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        sys.exit(1)
root = Path.cwd()
verify(root / "plan.json", {plan!r})
plan = json.loads((root / "plan.json").read_bytes())
verify(root / "run_pair.sh", plan["launcher_sha256"])
for side in ("baseline", "candidate"):
    manifest = root / side / "preflight/helpers"
    verify(manifest, plan["manifests"][side + "/helpers"])
    for line in manifest.read_text().splitlines():
        sha, name = line.split("  ", 1)
        verify(root / side / "src" / name, sha)
reader = root / "candidate/src/scripts/openbind/profiling/{module}.py"
verify(reader, {stamp!r})
from scripts.openbind.profiling import {module} as pair
if Path(pair.__file__).resolve() != reader:
    sys.exit(1)
print(json.dumps(pair.extract(root, *{jobs!r}), allow_nan=False))
"""


def _inputs(history):
    readers, arms = [], []
    for spec, record, folder, module, plan, roles in _campaigns(history):
        runs = []
        for job, side in roles:
            arm = record[spec.roles[spec.jobs.index(job)]]
            require(
                arm["job"] == job
                and arm["timed_valid_tokens"] == 1611690
                and arm["preclip"]["count"] == 3200
            )
            runs.append((job, side, digest(arm["preclip"])))
            arms.append(arm)
        script = _reader(module, plan, spec.jobs)
        readers.append((folder, spec.jobs, runs, script, digest(record)))
    require(tuple(arm["job"] for arm in arms) == (HISTORY if history else JOBS))
    return readers, arms


def emit(history=False):
    readers, _ = _inputs(history)
    helpers = "\n".join(
        inspect.getsource(fn)
        for fn in (
            require,
            digest,
            base.verify_campaigns,
            base.differences,
            base.collect,
        )
    )
    code = f"""import hashlib, json, subprocess, sys
from itertools import combinations
from pathlib import Path
from statistics import fmean
{helpers}
try:
    print(json.dumps(collect({readers!r}), allow_nan=False))
except Exception as exc:
    t = exc.__traceback__
    while t.tb_next:
        t = t.tb_next
    where = t.tb_frame.f_code.co_name
    sys.exit(f"Variation check failed in {{where}} at {{t.tb_lineno}}")
"""
    compile(code, "adds16-variation", "exec")
    return code


def _consistent(rows, jobs):
    """The same aligned samples underlie all distances and times of divergence."""
    lookup = {(r["left"], r["right"]): r for r in rows}
    for triple in combinations(jobs, 3):
        edges = [lookup[p] for p in combinations(triple, 2)]
        for k in base.FIELDS:
            a, b, c = sorted(r[k] for r in edges)
            require(c <= a + b + 1e-12)
        for k in ("first_loss", "first_norm"):
            a, b, _ = sorted(r[k] or 401 for r in edges)
            require(a == b)


def validate(rows, history=False):
    jobs = HISTORY if history else JOBS
    require(type(rows) is list and len(rows) == (3 if history else 10))
    _, arms = _inputs(history)
    for row, (x, y) in zip(rows, combinations(arms, 2), strict=True):
        require(type(row) is dict)
        base._compare(row, x, y)
    _consistent(rows, jobs)
    prior = [r for r in rows if r["left"] in HISTORY and r["right"] in HISTORY]
    require(digest(prior) == digest(archived()))
    if not history:
        receipt = clip.check(card.read(card.ROOT / f"{clip.STEM}-clip.json"))
        require((receipt["left"], receipt["right"]) == JOBS[-2:])
        for key, metric in zip(base.FIELDS, CLIP_FIELDS, strict=True):
            card.close(rows[-1][key], receipt[metric])
    return rows


def report(rows):
    validate(rows)
    controls = [r for r in rows if r["right"] != 9954]
    trials = [r for r in rows if r["right"] == 9954]
    lines = [
        "# Ordered FP32 additions and variation across two-node controls",
        "",
        "Four controls and fused job 9954 used 16 H100s, the standard optimizer, "
        "background delivery, training seed 42 and parent 8433. All 3,200 draws, "
        "200 learning rates and 16 final replay files matched. The "
        f"[paired run]({clip.STEM}-pair.json) ran fused job 9954 first, then "
        "original job 9955 on the same devices.",
        "",
        "| Jobs | First norm change | First loss change | Clip disagreements | "
        "Norm | Capped norm | Rank loss | Update loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in controls + trials:
        lines.append(
            f"| {r['left']} → {r['right']} | {r['first_norm'] or 'None'} | "
            f"{r['first_loss'] or 'None'} | {r['clip_disagreements']} | "
            f"{r['norm_mae']:.6f} | {r['capped_mae']:.6f} | "
            f"{r['loss_mae']:.6f} | {r['update_mae']:.6f} |"
        )
    capped = [r["capped_mae"] for r in controls]
    loss = [r["update_mae"] for r in controls]
    lines += [
        "",
        "First change means the first update with a different logged scalar "
        "on any rank, starting at 201. The final four columns are mean absolute "
        "gaps. Capping uses 10 per rank. Update loss averages ranks first.",
        "",
        f"The matched [clipping comparison]({clip.STEM}-clip.md) had a capped "
        f"norm gap of {trials[-1]['capped_mae']:.6f} versus "
        f"{min(capped):.6f}–{max(capped):.6f} across the six control pairs. "
        f"The update loss gap was {trials[-1]['update_mae']:.6f} versus "
        f"{min(loss):.6f}–{max(loss):.6f}. These comparisons reuse controls "
        "on one training seed and cannot establish equivalence.",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for name in ("emit", "check", "report"):
        modes.add_argument("--" + name, action="store_true")
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    if args.emit:
        print(emit(args.history))
        return
    if args.history and args.report:
        parser.error("The report requires both additions jobs.")
    if args.check or args.report:
        rows = json.load(sys.stdin, object_pairs_hook=unique)
    elif args.history:
        rows = archived()
    else:
        parser.error("Choose --emit, --check, --report or --history.")
    if args.report:
        print(report(rows))
    else:
        print(json.dumps(validate(rows, args.history), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
