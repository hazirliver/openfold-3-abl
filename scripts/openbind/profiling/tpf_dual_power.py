"""Compare activity and elapsed time by recycle count for the dual 768 pair.

Pipe --emit to PYTHONPATH=candidate/src python3 -BS - in the verified
campaign. Validate the resulting numeric matrices locally with --check,
then generate the report with --report. No new GPU run is needed.

Use --seed43 on every command for the control-first repeat. After saving the
timing and block records, --seed43 --candidate-digest checks the raw export
against both and prints only its prospective MATRIX43 pin. Checking and
reporting require the pinned digest.
"""

import argparse
import hashlib
import inspect
import json
import math
import sys
from statistics import fmean
from types import SimpleNamespace

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import paired_blocks
from scripts.openbind.profiling import stack_power_adds as power
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.hopper_flops import SCHEDULES

SPEC = card.DUAL
STEM = SPEC.timing
ROLES = SPEC.roles
DRAWS = [int(v) for v in SCHEDULES[42]]
DRAWS43 = [int(v) for v in SCHEDULES[43]]
MATRIX = "0936a6686039c832ba396e68a065ef3c20cd83b0079ed20746ced0dc1d7ffafc"
MATRIX43 = "68cb287e7d82897bb90dd3198943e2676dbcf4c8106a87831fa810f7beec805b"


def digest(data):
    text = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def export(root, jobs, stamp, columns, cells):
    """Run only inside the pinned private timing checkout."""
    from scripts.openbind.profiling import compare_runs
    from scripts.openbind.profiling import stack_joint_pair as pair
    from scripts.openbind.summarize import read_rank, require

    require(digest(pair.extract(root, *jobs)) == stamp, "Timing changed")
    records = {}
    for key, job, role in zip(pair.KEYS, jobs, ROLES, strict=True):
        folder = compare_runs.attempt(root, "candidate", key)
        run = compare_runs.run_path(folder)
        rows = []
        devices = set()
        for rank in range(8):
            p = root / "observations" / key / f"gpu-{rank:05d}.json"
            require(p.resolve(strict=True) == p and p.is_file(), "Missing observations")
            record = json.loads(p.read_bytes())
            require(
                record["rank"] == rank and record["job"] == str(job), "Monitor owner"
            )
            devices.add(record["device"])
            _, updates, _, timed = read_rank(
                run / "metrics" / f"rank-{rank:05d}.jsonl", rank, 8
            )
            require(
                timed == list(range(221, 401)) and len(updates) == 200, "Timed window"
            )
            for step, r in enumerate(DRAWS, 201):
                (draw,) = updates[step]["microbatches"]
                require(
                    type(draw["recycles"]) is int and draw["recycles"] == r,
                    "Draw order",
                )
            data = cells(record)
            require(
                all(
                    abs(cell[4] - updates[s]["seconds"]) <= 1e-6
                    for cell, s in zip(data, timed, strict=True)
                ),
                "Timing drift",
            )
            rows.append(data)
        require(len(devices) == 8, "Distinct devices")
        records[role] = rows
    return dict(version=1, columns=columns, timing=stamp, **records)


def emit(*, seed43=False):
    reader = inspect.getsource(export)
    if seed43:
        from scripts.openbind.profiling import tpf_dual_seed as trial

        spec, draws = card.SEED_DUAL, DRAWS43
        require(reader.count("import stack_joint_pair as pair") == 1)
        reader = reader.replace(
            "import stack_joint_pair as pair", "import stack_dual_seed_pair as pair"
        )
    else:
        from scripts.openbind.profiling import tpf_dual_pair as trial

        spec, draws = SPEC, DRAWS
    return assemble(reader, spec, draws, trial.PLAN)


def assemble(reader, spec, draws, plan_digest):
    """Bind the emitted observation reader to a validated campaign and schedule."""
    record = card.read(card.ROOT / (spec.timing + ".json"))
    card.timing(spec, 768, record)
    return f"""import hashlib, json, sys
from pathlib import Path
from bisect import bisect_left
from scripts.openbind.profiling import observations
from scripts.openbind.summarize import require
JOBS={spec.jobs!r}
ROLES={spec.roles!r}
DRAWS={draws!r}
COLUMNS={power.HEADER["columns"]!r}
STAMP={digest(record)!r}
{inspect.getsource(digest)}
{inspect.getsource(power.cells)}
{reader}
try:
    plan = hashlib.sha256(Path("plan.json").read_bytes()).hexdigest()
    require(plan == {plan_digest!r}, "Plan")
    result=export(Path.cwd(), JOBS, STAMP, COLUMNS, cells)
    print(json.dumps(result,allow_nan=False))
except Exception as e:
    tb=e.__traceback__
    while tb.tb_next:
        tb=tb.tb_next
    sys.exit("Invalid observation %s at %s:%d" % (
        type(e).__name__,tb.tb_frame.f_code.co_name,tb.tb_lineno))
"""


def _reconcile(data, root, spec):
    pair = card.read(root / (spec.timing + ".json"))
    blocks = card.read(root / (spec.timing + "-blocks.json"))
    card.timing(spec, 768, pair)
    paired_blocks.verify(blocks, pair)
    require(
        type(data) is dict
        and data.keys() == {"version", "columns", "timing", *spec.roles}
        and type(data["version"]) is int
        and data["version"] == 1
        and data["columns"] == power.HEADER["columns"]
        and data["timing"] == digest(pair)
    )
    for i, role in enumerate(spec.roles):
        arm = data[role]
        run = SimpleNamespace(job=spec.jobs[i], role=role, group=0)
        power._summarize(run, arm, pair[role])
        for j, rank in enumerate(arm):
            for k, block in enumerate(blocks["rank_seconds"][i]):
                observed = math.fsum(cell[4] for cell in rank[k * 15 : (k + 1) * 15])
                require(abs(block[j] - observed) <= 15e-6)
    return digest(data)


def validate(data, root=None, *, seed43=False):
    spec = card.SEED_DUAL if seed43 else SPEC
    expected = MATRIX43 if seed43 else MATRIX
    require(expected and _reconcile(data, root or card.ROOT, spec) == expected)
    return data


def group_updates(data, roles, draws, recycles):
    """Group by draw, avoiding any assumption about board order between jobs."""
    selected = [
        i for i, r in enumerate(draws[20:]) if recycles is None or r == recycles
    ]
    require((recycles is None or type(recycles) is int) and selected)
    arms = []
    for role in roles:
        cells = [[r[i] for r in data[role]] for i in selected]
        sums = power._totals([row for batch in cells for row in batch])
        elapsed = [fmean(row[4] for row in batch) for batch in cells]
        arms.append(
            dict(
                times=elapsed,
                seconds=fmean(elapsed),
                active=sums["gpu"],
                watts=sums["counter_w"],
                full=100 * sums["full_gpu"] / sums["samples"],
                full_hot=sums["full_near_pct"],
                idle=fmean(elapsed) * (1 - sums["gpu"] / 100),
            )
        )
    a, b = arms
    savings = [x - y for x, y in zip(a["times"], b["times"], strict=True)]
    omissions = [
        fmean(
            value
            for i, value in zip(selected, savings, strict=True)
            if not start <= i < start + 30
        )
        for start in range(0, 151, 15)
    ]
    return a, b, savings, omissions


def summarize(data, recycles, *, seed43=False):
    require(type(recycles) is int)
    draws = DRAWS43 if seed43 else DRAWS
    a, b, savings, omissions = group_updates(data, ROLES, draws, recycles)
    return dict(
        recycles=recycles,
        n=len(savings),
        wins=sum(x > 0 for x in savings),
        original=a,
        tiles=b,
        omissions=omissions,
    )


def report(data, *, seed43=False):
    validate(data, seed43=seed43)
    stem = card.SEED_DUAL.timing if seed43 else STEM
    power_file = stem.removesuffix("-pair") + "-power.json"
    order = (
        "On eight H100s with training seed 43 the installed control ran first. "
        if seed43
        else "On eight H100s the combined trial ran before the installed control. "
    )
    out = [
        "# H100 activity and time by recycle count at 768 tokens",
        "",
        order + "Each row groups the same draws from updates 221–400 in both jobs. "
        "Read control → trial. A win means lower mean rank time for that update.",
        "",
        "| Recycles | Wins | Mean rank s/update | Saved ms | Omit 30, ms | "
        "GPU active | Counter W "
        "| Full and ≥630 W | Estimated idle ms |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in range(4):
        row = summarize(data, r, seed43=seed43)
        a, b = row["original"], row["tiles"]
        out.append(
            f"| {r} | {row['wins']}/{row['n']} "
            f"| {a['seconds']:.3f} → {b['seconds']:.3f} "
            f"| {1000 * (a['seconds'] - b['seconds']):+.1f} "
            f"| {1000 * min(row['omissions']):.1f}–{1000 * max(row['omissions']):.1f} "
            f"| {a['active']:.2f}% → {b['active']:.2f}% "
            f"| {a['watts']:.0f} → {b['watts']:.0f} "
            f"| {a['full_hot']:.1f}% → {b['full_hot']:.1f}% "
            f"| {1000 * a['idle']:.0f} → {1000 * b['idle']:.0f} |"
        )
    out.extend(
        [
            "",
            f"The [board measurements]({power_file}) reconcile with both "
            f"[timing reports]({stem}.json) and all [rank blocks]"
            f"({stem}-blocks.json). These means weight the eight ranks "
            "equally. Training throughput uses the slowest cumulative rank over all "
            "180 updates. Per-update wins include ordinary synchronization jitter. "
            "The omission range drops two consecutive 15-update blocks at a time "
            "from both jobs, then recalculates the mean saving for that recycle "
            "count."
            + ("" if seed43 else " Each group stayed faster across all 11 omissions."),
            "",
            "Activity is time weighted. Idle time is the complement of sampled GPU "
            "activity. Collective waits can count as active. Counter W divides total "
            "energy by total board time. The joint fraction counts readings where a "
            "GPU was 100% active and drawing at least 630 W. The roughly two-second "
            "sampling interval limits how accurately activity can be assigned to a "
            "single update. The groups differ in input composition and repeat count. "
            "These measurements cannot isolate a specific kernel or Tensor Core use.",
        ]
    )
    return "\n".join(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed43", action="store_true")
    mode = cli.add_mutually_exclusive_group(required=True)
    for name in ("emit", "check", "report", "candidate-digest"):
        mode.add_argument("--" + name, action="store_true")
    args = cli.parse_args()
    if args.emit:
        print(emit(seed43=args.seed43))
        return
    if args.candidate_digest and not args.seed43:
        cli.error("--candidate-digest requires --seed43")
    data = json.load(sys.stdin, object_pairs_hook=unique)
    if args.candidate_digest:
        pin = _reconcile(data, card.ROOT, card.SEED_DUAL)
        require(not MATRIX43 or pin == MATRIX43)
        print(pin)
    elif args.check:
        checked = validate(data, seed43=args.seed43)
        print(json.dumps(checked, allow_nan=False, separators=(",", ":")))
    else:
        print(report(data, seed43=args.seed43))


if __name__ == "__main__":
    main()
