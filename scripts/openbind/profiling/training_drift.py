"""Compare component drift with repeated builds and the very first update.

Run capture from the private campaigns directory, passing one relative
campaign name per argument. Only numeric metrics leave that directory.
Run report against the matching, verified combined_report readbacks to
check the measurements again and generate the public aggregate.
"""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import fmean

COMPONENTS = (
    "plddt_loss",
    "pde_loss",
    "experimentally_resolved_loss",
    "pae_loss",
    "confidence_loss",
    "mse_loss",
    "smooth_lddt_loss",
    "diffusion_loss",
    "distogram_loss",
    "scaled_distogram_loss",
    "loss",
)
METRICS = (*COMPONENTS, "norm")
READBACKS = {
    "pair768": (10321, 10320),
    "pair43": (10326, 10327),
    "pairClock": (10325, 10324),
    "allarm": (10412,),
    "integrated": (10397,),
    "live_gate": (10615,),
    "profilearm": (10716,),
}


def require(ok):
    if not ok:
        raise ValueError("Inconsistent trajectory or measurement")


def component(row):
    (batch,) = row["microbatches"]
    values = batch["components"]
    require(
        row["finite"] is True
        and set(values) in (set(COMPONENTS), set(COMPONENTS[5:]))
        and values["loss"] == row["loss"]
        and batch["grad_norm"] == row["grad_norm"]
    )
    metrics = [values.get(k) for k in COMPONENTS] + [row["grad_norm"]]
    require(
        all(
            type(v) in (int, float) and math.isfinite(v)
            for v in [*values.values(), row["grad_norm"]]
        )
    )
    # Verify the draw identity on the controller. Never publish the key.
    key = [
        batch[k]
        for k in (
            "pdb_id",
            "preferred_chain_or_interface",
            "crop_sha256",
            "valid_tokens",
            "recycles",
        )
    ]
    return [*key, row["lr"], len(values)], metrics


def capture(names):
    records, references = {}, {}
    for name in names:
        require(re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", name))
        root = Path.cwd() / name
        require(root.resolve(strict=True) == root)
        digest = hashlib.sha256((root / "plan.json").read_bytes()).hexdigest()
        for line in (root / "submission/ids").read_text().splitlines():
            side, role, raw = line.split()
            job = int(raw)
            require(
                job in {j for jobs in READBACKS.values() for j in jobs}
                and job not in records
                and side == "candidate"
                and role in ("candidate-joint-tiles", "candidate-joint-original")
            )
            path = root / side / "plan" / role
            attempt = Path(path.read_text().splitlines()[-1])
            require(
                attempt.resolve().is_relative_to(root)
                and (attempt / "verified").is_file()
            )
            run = Path((attempt / "run").read_text().strip())
            require(
                (attempt / "id").read_text().strip() == raw
                and run.resolve()
                == run
                == root / side / f"runs/compare-turbo-768-{job}"
            )
            seed = 43 if job in READBACKS["pair43"] else 42
            schedule, samples = [], []
            for rank in range(8):
                file = run / f"metrics/rank-{rank:05d}.jsonl"
                require(file.resolve(strict=True) == file)
                rows = [
                    r
                    for r in map(json.loads, file.read_bytes().splitlines())
                    if r["event"] == "update"
                ]
                require(len(rows) == 200)
                for step, row in enumerate(rows, 201):
                    require(row["step"] == step and row["rank"] == rank)
                    key, metrics = component(row)
                    schedule.append(key)
                    samples.append(metrics)
            require(references.setdefault(seed, schedule) == schedule)
            records[job] = dict(plan=digest, samples=samples)
    return records


def differences(left, right):
    """Samples are rank-major. Update 201 precedes the first optimizer step."""
    require(len(left) == len(right) == 1600)
    result = {}
    for i, name in enumerate(METRICS):
        indices = [j for j, vals in enumerate(left) if vals[i] is not None]
        require(
            indices
            and indices == [j for j, vals in enumerate(right) if vals[i] is not None]
        )
        changes = [right[j][i] - left[j][i] for j in indices]
        require(all(math.isfinite(d) for d in changes))
        first = [v for j, v in zip(indices, changes, strict=True) if j % 200 == 0]
        peak = max(range(len(changes)), key=lambda j: abs(changes[j]))
        result[name] = dict(
            samples=len(changes),
            first_present=len(first),
            first_changed=sum(d != 0 for d in first),
            first_max_abs=max(map(abs, first), default=None),
            mean_signed=fmean(changes),
            mean_abs=fmean(map(abs, changes)),
            maximum_abs=abs(changes[peak]),
            peak_step=201 + indices[peak] % 200,
            peak_rank=indices[peak] // 200,
        )
    spike = result["norm"]
    rank = spike["peak_rank"]
    step = spike["peak_step"]
    context = []
    for update in range(max(201, step - 2), min(400, step + 2) + 1):
        j = rank * 200 + update - 201
        context.append(
            dict(
                step=update,
                rank=rank,
                control=dict(zip(METRICS, left[j], strict=True)),
                trial=dict(zip(METRICS, right[j], strict=True)),
            )
        )
    return dict(
        largest_norm_difference=context,
        clip_changes=sum(
            (a[-1] > 10) != (b[-1] > 10) for a, b in zip(left, right, strict=True)
        ),
        metrics=result,
    )


def report(folder, records):
    from scripts.openbind.profiling.campaign_summary import read

    jobs = {}
    for label, expected in READBACKS.items():
        if label in ("live_gate", "profilearm") and str(expected[0]) not in records:
            continue
        reference = read(folder / f"{label}.json")
        arms = [reference["arm"]] if len(expected) == 1 else reference["arms"]
        for job, arm in zip(expected, arms, strict=True):
            record = records[str(job)]
            samples = record["samples"]
            require(
                job == arm["job"]
                and record["plan"] == reference["plan_sha256"]
                and len(samples) == 1600
                and len(arm["ranks"]) == 8
            )
            for rank, rows in enumerate(arm["ranks"]):
                require(len(rows) == 200)
                for i, row in enumerate(rows):
                    values = samples[200 * rank + i]
                    require(
                        len(values) == len(METRICS)
                        and values[-2:] == [row["loss"], row["norm"]]
                        and row["step"] == 201 + i
                    )
            jobs[job] = samples
    require(set(records) == {str(j) for j in jobs})
    pairs = [
        (10321, 10320),
        (10326, 10327),
        (10321, 10325),
        (10320, 10324),
        (10320, 10412),
        (10320, 10397),
        (10321, 10397),
    ]
    if 10615 in jobs:
        pairs.extend([(10397, 10615), (10321, 10615)])
    if 10716 in jobs:
        require(10615 in jobs)
        pairs.extend([(10412, 10716), (10615, 10716)])
    return [dict(control=a, trial=b, **differences(jobs[a], jobs[b])) for a, b in pairs]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("capture").add_argument("names", nargs="+")
    sub.add_parser("report").add_argument("folder", type=Path)
    args = cli.parse_args()
    if args.action == "capture":
        output = capture(args.names)
    else:
        output = report(args.folder, json.load(sys.stdin))
    print(
        json.dumps(
            output, allow_nan=False, indent=2 if args.action == "report" else None
        )
    )
