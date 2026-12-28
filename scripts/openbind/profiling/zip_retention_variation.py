"""Descriptive 384-token variation across five matched receiver comparisons.

From the stage root with PYTHONPATH=profiling/repeat-2hEDSt6P/candidate/src
run python3 -BS - < zip_retention_variation.py. Add --include-reverse
to recheck all twelve runs and compare the two scheduled retention trials.

Each job contributes all 200 updates, including warmup. Pair deltas are
treatment minus control regardless of submission order. Ranges are observed
minima and maxima, with no inference of significance or equivalence. Hosts
can differ across pairs. A capped scalar cannot recover the gradient vector.
"""

import json
import sys
from math import fsum
from pathlib import Path
from typing import NamedTuple

from scripts.openbind.profiling import compare_runs, zip_receive, zip_suffix

graph = zip_suffix.graph
require = graph.require


class Pair(NamedTuple):
    name: str
    control: int
    treatment: int
    retention: bool
    reader: str


# Pin each archived reader independently of the scripts used for rechecking.
PAIRS = (
    Pair(
        "iOUqGxtm",
        9455,
        9456,
        True,
        "b6f51f66b902a28d9fc198c18f78aa973de05b9b9b3fd37a224e7ad59bb546ca",
    ),
    Pair(
        "wcau5nXw",
        9487,
        9486,
        True,
        "3455e1fe21f30d8fdcfbe683f2896e4a60f5caca05a6ce63b68eb2e538e06217",
    ),
    Pair(
        "39cRGPrs",
        9483,
        9482,
        False,
        "a9352b9f890b09b4c1c09c25280db334b01da8bb1b206d052c93c7a3c85af67d",
    ),
    Pair(
        "ZwMqyEmt",
        9522,
        9523,
        False,
        "f95df8ca5f55070bfbeff9e76839a4f6073f1edb57b3a6cd3fb5088b9637cd64",
    ),
    Pair(
        "2hEDSt6P",
        9527,
        9528,
        True,
        "8380d80c14b6ea245e926db74438ae2743030fb370c8a15e400e57101d0a6629",
    ),
)
SCHEDULED = (9482, 9523, 9527, 9528)
REVERSE = Pair("2mTT7rwC", 9570, 9569, True, PAIRS[-1].reader)
WITH_GC = (*SCHEDULED, REVERSE.control, REVERSE.treatment)
REGULAR = (9455, 9487, 9483, 9522)
THRESHOLD = 10


def pair(stage, spec):
    """Apply the original pair checks and retain data only in memory."""
    root = stage / "profiling" / f"repeat-{spec.name}"
    ledger = root / "submission/ids"
    require(
        root.resolve() == root
        and not ledger.is_symlink()
        and not (root / "submission/profiles").exists(),
        "Unexpected campaign or ledger",
    )
    if spec.retention:
        plan = graph.read(root / "plan.json")
        require(
            plan.get("suffix_receiver_384") is True
            and ("suffix_gc_sha256" in plan) == (spec.control in WITH_GC),
            "Wrong delivery or schedule",
        )
        expected = zip_suffix.stage(root, plan)
        roles = zip_suffix.JOBS
        arm, reader = zip_suffix.arm, "zip_suffix.py"
    else:
        plan, expected = zip_receive._stage(root)
        require("gc_counts_sha256" in plan, "Expected clean scheduling")
        roles = zip_receive.JOBS
        arm, reader = zip_receive._arm, "zip_receive.py"
    jobs = (spec.control, spec.treatment)
    order = sorted(zip(jobs, roles, strict=True))
    require(
        [role for _, role in order] == plan["jobs"]
        and ledger.read_text().splitlines()
        == [f"{side} {key} {job}" for job, (side, key, _) in order]
        and graph.rerun.sha(root / "candidate/src/scripts/openbind/profiling" / reader)
        == spec.reader,
        "Unexpected reader, order or job",
    )
    rows = []
    for job, (side, key, _) in zip(jobs, roles, strict=True):
        attempt, run = graph.receipt_paths(root, side, key, str(job))
        require(
            attempt.resolve() == attempt and not (attempt / "verified").is_symlink(),
            "Linked attempt",
        )
        row, data, identity = arm(root, plan, expected, run, attempt, key)
        # Both arm readers use receiver_pair.tails, following hopper_tails.
        counts = row.get("gen2", {})
        explicit = 128 if job in WITH_GC else 0 if spec.retention else 16
        require(
            row["job"] == job
            and row["receiver"]["timed"]["deliveries"] == 1440
            and row["preclip"]["count"] == 1600
            and row["preclip"]["threshold"] == THRESHOLD
            and counts.get("explicit", 0) == explicit
            and counts.get("residual", 0) == 0
            and list(data[1])
            == list(data[2])
            == list(data[4])
            == list(range(201, 401)),
            "Incomplete receiver, schedule or rank data",
        )
        rows.append((row, data, identity))
    require(rows[0][2] == rows[1][2], "Different placement, dispatch or traffic")
    compare_runs.clean_pair(rows[0][1], rows[1][1])
    return rows


def summarize(metrics, draws, specs=PAIRS):
    """Measure recurrence on matched (step, rank) positions, never export IDs."""

    def clipped(job):
        return {k for k, (norm, _) in draws[job].items() if norm > THRESHOLD}

    def bounds(jobs):
        result = {}
        for key in metrics[9528]:
            values = [metrics[j][key] for j in jobs]
            result[key] = [min(values), max(values)]
        return dict(jobs=list(jobs), ranges=result)

    pairs = []
    for spec in specs:
        a, b = spec.control, spec.treatment
        delta = {k: metrics[b][k] - v for k, v in metrics[a].items()}
        pairs.append(
            dict(
                control=a,
                treatment=b,
                delta=delta,
                shared_clips=len(clipped(a) & clipped(b)),
            )
        )

    earlier = [j for j in metrics if j < 9527]
    control, treatment = specs[-1].control, specs[-1].treatment
    reverse = specs[-1] == REVERSE
    if reverse:
        earlier = [j for j in metrics if j < 9569]
    current = clipped(treatment)
    previous = set.union(*(clipped(j) for j in earlier))
    peak = max(draws[treatment], key=lambda k: draws[treatment][k][0])
    shared = draws[treatment].keys() - (current | clipped(control))

    # Keep the original denominator. Index 0 is used only for shared draws,
    # where the cap changes neither norm.
    def contribution(keys, index):
        return (
            fsum(draws[treatment][k][index] - draws[control][k][index] for k in keys)
            / 1600
        )

    return dict(
        draws_per_job=1600,
        updates=200,
        clip_threshold=THRESHOLD,
        runs=[
            dict(
                job=j,
                scheduled=int(j in WITH_GC),
                retained=int(any(s.retention and j == s.treatment for s in specs)),
                **m,
            )
            for j, m in metrics.items()
        ],
        pairs=pairs,
        regular_controls=bounds(REGULAR),
        scheduled_controls=bounds(
            [j for j in (9482, 9523, 9527, 9570) if j in metrics]
        ),
        earlier=bounds(earlier),
        latest=dict(
            clips_seen_earlier=len(current & previous),
            clips_seen_in_regular_controls=len(
                current & set.union(*(clipped(j) for j in REGULAR))
            ),
            **(
                dict(
                    clips_unseen_in_other_eleven=len(
                        current - previous - clipped(control)
                    ),
                    shared_with_first_trial=len(current & clipped(9528)),
                    first_trial_seen_in_either_reverse_arm=len(
                        clipped(9528) & (current | clipped(control))
                    ),
                )
                if reverse
                else dict(
                    clips_unseen_in_other_nine=len(
                        current - previous - clipped(control)
                    )
                )
            ),
            earlier_jobs_clipping_at_peak=sum(peak in clipped(j) for j in earlier),
            shared_unclipped=len(shared),
            shared_unclipped_loss_contribution=contribution(shared, 1),
            shared_unclipped_capped_contribution=contribution(shared, 0),
            treatment_clipped_loss_contribution=contribution(current, 1),
        ),
    )


def extract(stage, *, include_reverse=False):
    stage = Path(stage).resolve()
    metrics, draws = {}, {}
    anchor = reference = None
    specs = (*PAIRS, REVERSE) if include_reverse else PAIRS
    for spec in specs:
        for row, data, identity in pair(stage, spec):
            # The arm readers return config and dispatch in opposite orders.
            common = (identity[1 if spec.retention else 2], *identity[-2:])
            if anchor is None:
                anchor, reference = data, common
            else:
                check = compare_runs.compare(data, anchor)
                require(
                    common == reference
                    and check["lr_matches"]
                    and all(check["provenance_matches"].values())
                    and all(check["input_matches"].values()),
                    "Different inputs, provenance, traffic, LR or configuration",
                )
            job = row["job"]
            norm = row["preclip"]
            metrics[job] = dict(
                mean_loss=row["loss"]["mean"],
                mean_preclip=norm["mean"],
                peak_preclip=norm["maximum"],
                clips=norm["above_threshold"],
                mean_capped=norm["mean_capped"],
            )
            draws[job] = {
                (s, r): (m["grad_norm"], m["components"]["loss"])
                for s, batch in data[1].items()
                for r, m in enumerate(batch)
            }
    return summarize(metrics, draws, specs)


if __name__ == "__main__":
    try:
        require(sys.argv[1:] in ([], ["--include-reverse"]), "Unknown option")
        report = extract(Path.cwd(), include_reverse=len(sys.argv) == 2)
        print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"Invalid retention evidence in {name} at line {tb.tb_lineno}")
