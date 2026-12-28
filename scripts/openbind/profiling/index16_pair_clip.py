"""Audit clipping in the 16-rank indexing comparison.

Pipe --emit to PYTHONPATH=candidate/src python3 -BS - in the verified
campaign after saving its timing export. Only aggregate values leave the
campaign. Use --check and --report locally with the JSON on stdin.
"""

import argparse
import inspect
import json
import sys
from math import fsum
from statistics import fmean

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_pair_quality as quality
from scripts.openbind.profiling.hopper_checks import unique
from scripts.openbind.profiling.stack_clip_check import digest
from scripts.openbind.summarize import require

CAMPAIGN = "repeat-RPzKIkJA"
STEM = "group-index-batch-768-2x8-pair"
JOBS = (9888, 9889)
ROLES = ("control", "indexed")
GROUPS = ("neither", "control_only", "indexed_only", "both")
N = 3200
CAP = 10.0
TOKENS = 1611690


def timing():
    record = card.read(card.ROOT / f"{STEM}.json")
    require(
        quality.qualification(record) == JOBS
        and record.get("train_seed", 42) == 42
        and all(
            record[role]["timed_valid_tokens"] == TOKENS
            and "first_clip_calls" not in record[role]
            and record[role]["preclip"].get("threshold", CAP) == CAP
            for role in ROLES
        ),
        "Unexpected comparison or clip threshold",
    )
    return record


def _group(values):
    return dict(
        count=len(values),
        control=fsum(x for x, _, _ in values),
        indexed=fsum(y for _, y, _ in values),
        norm=fsum(abs(y - x) for x, y, _ in values),
        capped=fsum(abs(min(y, CAP) - min(x, CAP)) for x, y, _ in values),
        loss=fsum(loss for _, _, loss in values),
        maximum=max((abs(y - x) for x, y, _ in values), default=0.0),
    )


def _summarize(report, runs):
    """Aggregate aligned scalar norms after both original timing checks."""
    from scripts.openbind.profiling import hopper_tails as tails

    require(tails.THRESHOLD == CAP, "Unexpected clipping threshold")
    pairs = {name: [] for name in GROUPS}
    for role, data in zip(ROLES, runs, strict=True):
        summary, batch, means, timed, lr = data
        require(
            summary["world_size"] == 16
            and summary["finite"] is True
            and list(batch) == list(means) == list(lr) == list(range(201, 401))
            and timed == list(range(221, 401))
            and tails.stats(tails.norms(batch, 16)) == report[role]["preclip"]
            and all(
                fmean(m["components"]["loss"] for m in batch[s]) == means[s]
                for s in batch
            ),
            "Unmatched rank coverage, norms or loss",
        )
    a, b = runs
    for step in range(201, 401):
        for left, right in zip(a[1][step], b[1][step], strict=True):
            x, y = left["grad_norm"], right["grad_norm"]
            loss = abs(left["components"]["loss"] - right["components"]["loss"])
            require(tails.finite(loss), "Nonfinite loss")
            pairs[GROUPS[(x > CAP) + 2 * (y > CAP)]].append((x, y, loss))
    groups = {name: _group(values) for name, values in pairs.items()}
    step_gaps = [abs(b[2][s] - a[2][s]) for s in a[2]]
    return dict(
        left=JOBS[0],
        right=JOBS[1],
        threshold=CAP,
        matched_samples=N,
        timing_sha256=digest(report),
        groups=groups,
        both_clipped=groups["both"]["count"],
        shared_unclipped=groups["neither"]["count"],
        clip_disagreements=groups["control_only"]["count"]
        + groups["indexed_only"]["count"],
        mean_abs_rank_preclip_delta=fsum(g["norm"] for g in groups.values()) / N,
        mean_abs_rank_capped_delta=fsum(g["capped"] for g in groups.values()) / N,
        mean_abs_rank_loss_delta=fsum(g["loss"] for g in groups.values()) / N,
        mean_abs_mean_loss_delta=fmean(step_gaps),
        max_abs_mean_loss_delta=max(step_gaps),
    )


def emit():
    expected = digest(timing())
    pins = quality.pins(quality.snapshot())
    methods = "\n".join(inspect.getsource(f) for f in (digest, _group, _summarize))
    source = f"""import hashlib, json, sys
from pathlib import Path
from statistics import fmean
from math import fsum
JOBS, ROLES, GROUPS = {JOBS!r}, {ROLES!r}, {GROUPS!r}
CAP, N = {CAP}, {N}

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def verified(path, expected):
    p = Path(path)
    require(p.resolve(strict=True) == p.absolute(), "Unexpected link")
    require(hashlib.sha256(p.read_bytes()).hexdigest() == expected, "Changed source")

{methods}

def collect():
    root = Path.cwd()
    require(root.name == {CAMPAIGN!r}, "Unexpected campaign")
    verified("plan.json", {pins["plan"]!r})
    verified("run_pair.sh", {pins["launcher"]!r})
    for side in ("baseline", "candidate"):
        verified(side + "/preflight/helpers", {pins["helpers"]!r})
    reader = root / "candidate/src/scripts/openbind/profiling/index16_pair.py"
    verified(reader, {pins["reader"]!r})
    from scripts.openbind.profiling import index16_pair as pair
    require(Path(pair.__file__).resolve() == reader, "Wrong pair reader")
    report = pair.extract(root, *JOBS)
    require(digest(report) == {expected!r}, "Wrong timing digest")
    runs = []
    for side, key in zip(pair.SIDES, pair.KEYS, strict=True):
        folder = pair.compare_runs.attempt(root, side, key)
        runs.append(pair.load_run(pair.compare_runs.run_path(folder)))
    pair.compare_runs.clean_pair(*runs, 16)
    return _summarize(report, runs)

try:
    print(json.dumps(collect(), allow_nan=False))
except Exception:
    sys.exit("Failed to reconcile both indexing jobs with their timing receipt")
"""
    compile(source, "index16-pair-clip", "exec")
    return source


def _validate_group(group, control, indexed, peaks):
    n = group["count"]
    require(
        type(n) is int
        and 0 <= n <= N
        and group.keys() == _group([]).keys()
        and all(card.number(v) >= 0 for v in group.values()),
        "Unexpected clipping stratum",
    )
    if not n:
        require(not any(group.values()), "Nonempty sums for an empty group")
        return
    for role, clipped, peak in zip(ROLES, (control, indexed), peaks, strict=True):
        require(
            (group[role] > n * CAP) == clipped and group[role] <= n * peak + 1e-9,
            "Group sum exceeds threshold or maximum",
        )
    a, b = group["control"], group["indexed"]
    require(
        abs(a - b) <= group["norm"] + 1e-9
        and group["maximum"] <= group["norm"] + 1e-9
        and group["norm"] <= min(a + b, n * group["maximum"]) + 1e-9
        and group["capped"] <= min(group["norm"], n * CAP) + 1e-9,
        "Inconsistent norm differences",
    )
    if control != indexed:
        card.close(group["norm"], abs(a - b))
        card.close(group["capped"], n * CAP - (b if control else a))
    else:
        card.close(group["capped"], 0 if control else group["norm"])


def check(row):
    record = timing()
    fields = dict(
        left=JOBS[0],
        right=JOBS[1],
        threshold=CAP,
        matched_samples=N,
        timing_sha256=digest(record),
    )
    distances = {f"mean_abs_rank_{k}_delta": k for k in ("preclip", "capped", "loss")}
    require(
        type(row) is dict
        and row.keys()
        == {
            *fields,
            *distances,
            "both_clipped",
            "clip_disagreements",
            "shared_unclipped",
            "groups",
            "mean_abs_mean_loss_delta",
            "max_abs_mean_loss_delta",
        }
        and all(type(row[k]) is type(v) and row[k] == v for k, v in fields.items())
        and type(row["groups"]) is dict
        and row["groups"].keys() == set(GROUPS),
        "Unexpected clip export",
    )
    groups = row["groups"]
    peaks = [record[role]["preclip"]["maximum"] for role in ROLES]
    for i, name in enumerate(GROUPS):
        _validate_group(groups[name], bool(i & 1), bool(i & 2), peaks)
    both = groups["both"]["count"]
    shared = groups["neither"]["count"]
    counts = dict(
        both_clipped=both, shared_unclipped=shared, clip_disagreements=N - shared - both
    )
    require(
        sum(g["count"] for g in groups.values()) == N
        and all(type(row[k]) is int and row[k] == v for k, v in counts.items()),
        "Incorrect clipping coverage",
    )
    for role in ROLES:
        arm = record[role]
        norms = arm["preclip"]
        require(
            type(norms["above_threshold"]) is int
            and norms["above_threshold"] == both + groups[role + "_only"]["count"],
            "Mismatched clipped counts",
        )
        card.close(norms["maximum"], arm["max_preclip_grad_norm"])
        card.close(norms["mean"], arm["mean_preclip_grad_norm"])
        card.close(norms["mean"], fsum(g[role] for g in groups.values()) / N)
        card.close(
            norms["mean_capped"],
            fsum(min(g[role], CAP * g["count"]) for g in groups.values()) / N,
        )
    for k, name in distances.items():
        metric = "norm" if name == "preclip" else name
        card.close(row[k], fsum(g[metric] for g in groups.values()) / N)
    comparison = record["comparison"]
    card.close(row["mean_abs_mean_loss_delta"], comparison["mean_abs_mean_loss_delta"])
    card.close(row["max_abs_mean_loss_delta"], comparison["max_loss_delta"])
    card.close(
        record["indexed"]["preclip"]["mean_capped"]
        - record["control"]["preclip"]["mean_capped"],
        comparison["mean_capped_norm_delta"],
    )
    largest = comparison["largest_changes"][0]
    card.close(
        max(g["maximum"] for g in groups.values()),
        abs(largest["candidate"] - largest["control"]),
    )
    require(
        0 <= row["mean_abs_mean_loss_delta"] <= row["mean_abs_rank_loss_delta"] + 1e-12
        and row["mean_abs_mean_loss_delta"] <= row["max_abs_mean_loss_delta"] + 1e-12,
        "Invalid loss distance",
    )
    return row


def _controls():
    (delivery,) = [s for s in card.GROUPS[768] if s.jobs == (9551, 9552)]
    optimizer = card.optimizer16_pair(card.ROOT)
    require(optimizer.jobs == (9627, 9628), "Wrong optimizer pair")
    for spec, role in ((delivery, "receive"), (optimizer, "compiled")):
        record = card.read(card.ROOT / f"{spec.timing}.json")
        card.timing(spec, 768, record)
        arm = record[role]
        require(
            record["parent_job"] == 8433
            and record["audit_job"] == 8432
            and record["schedule_job"] == 9007
            and record["reference_job"] == 9368
            and arm["timed_valid_tokens"] == TOKENS
            and arm["preclip"]["count"] == N,
            "Unmatched archived schedule",
        )
        yield spec.timing, arm


def report(row):
    check(row)
    record = timing()
    output = [
        "# Gradient clipping with batched indexing on two nodes",
        "",
        f"[{JOBS[0]} → {JOBS[1]}]({STEM}.json) matched 3,200 draws over 16 ranks "
        "and updates 201–400, including warmup. Both jobs used background "
        "delivery and the standard optimizer. A norm strictly above 10 counts "
        "as clipped.",
        "",
        "| Run | Job | Clipped draws | Peak norm | Mean norm | Mean capped at 10 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    runs = [("Control", STEM, record["control"]), ("Indexed", STEM, record["indexed"])]
    runs.extend(("Earlier control", stem, arm) for stem, arm in _controls())
    for name, stem, arm in runs:
        p = arm["preclip"]
        output.append(
            f"| {name} | [{arm['job']}]({stem}.json) | {p['above_threshold']} | "
            f"{p['maximum']:.6f} | {p['mean']:.6f} | {p['mean_capped']:.6f} |"
        )
    output += [
        "",
        "The earlier controls used the same seed, parent and draw schedule. "
        "They provide context for run variation. Their summaries cannot "
        "identify shared clipping positions.",
        "",
        f"The two new jobs disagreed on **{row['clip_disagreements']}** draws. "
        "Each contribution below divides the sum of absolute differences "
        "in that group by all 3,200 draws.",
        "",
        "| Clipped in | Draws | Norm contribution | Capped contribution |",
        "|---|---:|---:|---:|",
    ]
    for label, name in zip(
        ("Neither", "Control only", "Indexed only", "Both"), GROUPS, strict=True
    ):
        g = row["groups"][name]
        output.append(
            f"| {label} | {g['count']} | {g['norm'] / N:.6f} | {g['capped'] / N:.6f} |"
        )
    output += [
        "",
        f"Mean absolute norm difference **{row['mean_abs_rank_preclip_delta']:.6f}** "
        f"before clipping and **{row['mean_abs_rank_capped_delta']:.6f}** "
        "after capping each scalar at 10. The mean absolute loss gap "
        f"across the 200 update means was {row['mean_abs_mean_loss_delta']:.6f}. "
        "Scalar norms cannot establish gradient direction or checkpoint equivalence.",
    ]
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("emit", "check", "report"):
        modes.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.emit:
        print(emit())
        return
    row = json.load(sys.stdin, object_pairs_hook=unique)
    print(
        report(row)
        if args.report
        else json.dumps(check(row), allow_nan=False, indent=2)
    )


if __name__ == "__main__":
    main()
