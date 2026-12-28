"""Compare shared update ordinals across two 2×8 continuations.

Feed to PYTHONPATH=candidate/src python3 -B - 9368 from the clean 768 root.
For ZIP use --emit-zip-reader locally and stream stdout to the same command
with --zip-pair 9392 9393 instead of 9368 from the depth-12 ZIP root. The
ZIP reference is the control. Its own slowest nine are descriptive. The
separate preselected_9007 block uses the original depth-eight step/rank pairs.
Crop, software stack and potentially physical boards differ. Rank numbers
match draw positions. Sensor clocks are local to each trainer. Inactivity
is an estimate from reported GPU activity and cannot identify a wait cause.
"""

import json
import math
import sys
from bisect import bisect_right
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

if __name__ == "__main__" and sys.argv[1:] == ["--emit-zip-reader"]:
    # The ZIP snapshot contains the verifier's dependencies. Bundle the
    # verifier itself inside a function so its globals stay separate.
    from textwrap import indent

    src = Path(__file__)
    body, guard, _ = (
        src.with_name("zip16_compare.py")
        .read_text()
        .partition('\nif __name__ == "__main__":\n')
    )
    if not guard:
        sys.exit("Unexpected ZIP verifier")
    print("def _zip_verifier():")
    print(indent(body, "    "))
    print("    return SimpleNamespace(extract=extract, SIDES=SIDES, KEY=KEY)")
    print(src.read_text())
    sys.exit(0)

from scripts.openbind.profiling import compare_runs, observations, rerun, suite
from scripts.openbind.profiling.graph_depth import read, require
from scripts.openbind.summarize import load_run, read_rank

STEPS = list(range(221, 401))
RANKS = range(16)
COUNTS = ("samples", "full_gpu", "full_under_200w", "full_at_least_630w")
# In reference_worst_steps order from prefetch-8-4x4-spread.json.
PRESELECTED = (
    (351, 3),
    (252, 8),
    (253, 8),
    (222, 9),
    (354, 3),
    (243, 8),
    (226, 9),
    (391, 10),
    (251, 8),
)


def reference(stage):
    run = stage / rerun.GRAPH_REFERENCE
    root = run.parents[2]
    plan = read(root / "plan.json")
    folder = compare_runs.attempt(root, "candidate", "candidate-1")
    expected = dict(
        case="suite",
        crop=384,
        nodes=2,
        per_node=8,
        train_seed=42,
        experiment="prefetch-8",
        candidate_backend="cueq",
        turbo_runtime=8399,
        parent_job=8433,
        audit_job=8431,
        observe=1,
    )
    require(
        all(plan[k] == v for k, v in expected.items())
        and plan["jobs"].count(["candidate", "candidate-1", "off"]) == 1
        and not plan.get("compile_triangles")
        and not plan.get("expandable")
        and compare_runs.run_path(folder) == run
        and (folder / "id").read_text().strip() == "9007"
        and (folder / "verified").is_file()
        and (folder / "config").read_text().split()
        == ["cueq", "384", "off", "232", "238", "400", "0"],
        "Wrong reference campaign",
    )
    suite.check_prefetch((folder / "job.log").read_text(errors="replace"), 8, 16)
    if plan.get("observation_hashes"):
        saved = read(root / "comparison.json")
        require(
            saved["plan"] == plan
            and saved["observation_sha256"] == observations.fingerprints(root),
            "Changed reference telemetry",
        )
    return run


def readings(run, key, cycles):
    root = run.parents[2]
    plan = read(root / "plan.json")
    summary, batches, _, timed, _ = load_run(run)
    saved = read(run / "summary.json")
    require(
        timed == STEPS
        and "H100" in summary["device"]
        and summary["provenance"]["dispatch_observed"]
        and all(
            math.isclose(value, saved[k]) if type(value) is float else value == saved[k]
            for k, value in summary.items()
        ),
        "Unexpected training window or hardware",
    )
    if key == "candidate-1":
        require(
            not summary["turbo_backend"]
            and {k for k, v in summary["requested_backends"].items() if v}
            == {"use_cueq_triangle_kernels"},
            "Wrong reference dispatch",
        )
    for step in timed:
        n = cycles.setdefault(step, batches[step][0]["recycles"])
        require(
            len(batches[step]) == 16
            and all(
                m["recycles"] == n and m["tokens"] == plan["crop"]
                for m in batches[step]
            ),
            "Unmatched recycle count or crop",
        )
    rate = (
        sum(m["valid_tokens"] for s in timed for m in batches[s])
        / summary["timed_seconds"]
    )
    rows, boards, limits = [], [], set()
    obs = observations.training(
        root, plan, key, summary, rate, SimpleNamespace(writerow=rows.append)
    )
    windows = {(r["step"], r["rank"]): r for r in rows}
    require(len(windows) == len(rows) == 3200, "Missing sensor window")
    for rank in RANKS:
        path = root / "observations" / key / f"gpu-{rank:05d}.json"
        record = read(path)
        boards.append(record["device"])
        start, events, _, _ = read_rank(
            run / f"metrics/rank-{rank:05d}.jsonl", rank, 16
        )
        require(
            not path.is_symlink()
            and record["rank"] == rank
            and boards[-1] == start["device_assignment"],
            "Changed sensor assignment",
        )
        for step, event in events.items():
            row = windows[step, rank]
            require(
                row["joules"] > 0
                and math.isclose(row["seconds"], event["seconds"], abs_tol=1e-6),
                "Sensor window drift",
            )
            row.update(dict.fromkeys(COUNTS, 0))
        edges = [t for s, t in record["bounds"] if s >= 220]
        for sample in record["samples"]:
            limits.add(sample.get("limit_w"))
            if edges[0] <= sample["t"] < edges[-1]:
                row = windows[220 + bisect_right(edges, sample["t"]), rank]
                row["samples"] += 1
                if sample["gpu"] == 100:
                    row["full_gpu"] += 1
                    row["full_under_200w"] += sample["watts"] < 200
                    row["full_at_least_630w"] += sample["watts"] >= 630
    require(
        limits == {700} or (key == "candidate-1" and limits == {None}), "Invalid limits"
    )
    return (
        windows,
        boards,
        dict(
            crop=plan["crop"],
            limit_recorded=int(limits == {700}),
            seconds_per_update=summary["seconds_per_update"],
            joules=obs["timed"]["joules"],
        ),
    )


def measures(rows):
    """Per rank-update means. Counter and sampled power use total rank seconds."""
    if not rows:
        return dict(rank_updates=0)
    seconds = sum(r["seconds"] for r in rows)
    joules = sum(r["joules"] for r in rows)
    idle = sum(r["seconds"] * max(0, 100 - r["gpu"]) / 100 for r in rows)
    return dict(
        rank_updates=len(rows),
        mean_seconds=seconds / len(rows),
        mean_activity_pct=fmean(r["gpu"] for r in rows),
        weighted_activity_pct=100 * (1 - idle / seconds),
        mean_inactive_s=idle / len(rows),
        joules=joules,
        counter_w=joules / seconds,
        sampled_w=sum(r["seconds"] * r["watts"] for r in rows) / seconds,
    )


def rank_order(rows, step):
    order = sorted(RANKS, key=lambda r: rows[step, r]["gpu"])
    a, b = (rows[step, r]["gpu"] for r in order[:2])
    least = -1 if math.isclose(a, b, abs_tol=1e-10) else order[0]
    return least, order[7:9]


def maximum(rows, step):
    return max(rows[step, r]["seconds"] for r in RANKS)


def window(rows, steps, fixed):
    """The middle two ranks by activity represent the median for each update."""
    selected = [rows[s, r] for s in steps for r in RANKS]
    order = {s: rank_order(rows, s) for s in steps}
    counts = {k: sum(r[k] for r in selected) for k in COUNTS}
    if counts["full_gpu"]:
        for k in ("under_200w", "at_least_630w"):
            counts[f"fraction_{k}_given_full"] = (
                counts[f"full_{k}"] / counts["full_gpu"]
            )
    return dict(
        mean_max_rank_s=fmean(maximum(rows, s) for s in steps),
        all=measures(selected),
        median=measures([rows[s, r] for s in steps for r in order[s][1]]),
        least=measures([rows[s, r] for s, (r, _) in order.items() if r >= 0]),
        fixed_384_least=measures([rows[s, fixed[s]] for s in steps if fixed[s] >= 0]),
        **counts,
    )


def worst(rows):
    return sorted(STEPS, key=lambda s: (-maximum(rows, s), s))[:9]


def compare(a, b, cycles, prior=None):
    left, right = worst(a), worst(b)
    ra, rb = ({s: rank_order(rows, s)[0] for s in STEPS} for rows in (a, b))

    def group(steps, fixed=ra):
        if not steps:
            return dict(updates=0)
        unique = [s for s in steps if min(ra[s], rb[s]) >= 0]
        result = dict(
            updates=len(steps),
            unique_minima=len(unique),
            same_least_active=sum(ra[s] == rb[s] for s in unique),
            reference=window(a, steps, fixed),
            candidate=window(b, steps, fixed),
        )
        if fixed is not ra:
            for key, ranks in (("reference", ra), ("candidate", rb)):
                result[key]["same_as_9007"] = sum(
                    ranks[s] == fixed[s] >= 0 for s in steps
                )
        return result

    def strata(selected, fixed):
        return [
            dict(
                recycles=n,
                reference_worst=group([s for s in selected if cycles[s] == n], fixed),
                reference_other=group(
                    [s for s in STEPS if cycles[s] == n and s not in selected], fixed
                ),
            )
            for n in range(4)
        ]

    result = dict(
        reference_worst_steps=left,
        candidate_worst_steps=right,
        worst_overlap=len(set(left) & set(right)),
        overall=group(STEPS),
        reference_worst9=group(left),
        reference_other171=group([s for s in STEPS if s not in left]),
        candidate_worst9=group(right),
        by_recycles=strata(left, ra),
        fixed_steps=[
            dict(
                step=s,
                recycles=cycles[s],
                reference_max_s=maximum(a, s),
                candidate_max_s=maximum(b, s),
                reference_least_rank=ra[s],
                candidate_least_rank=rb[s],
            )
            for s in left
        ],
    )
    if prior is not None:
        selected = worst(prior)
        fixed = {s: rank_order(prior, s)[0] for s in STEPS}
        require(
            tuple((s, fixed[s]) for s in selected) == PRESELECTED,
            "Wrong archived step or least-active rank",
        )
        result["preselected_9007"] = dict(
            reference_overlap=len(set(selected) & set(left)),
            candidate_overlap=len(set(selected) & set(right)),
            worst9=group(selected, fixed),
            other171=group([s for s in STEPS if s not in selected], fixed),
            by_recycles=strata(selected, fixed),
            fixed_steps=[
                dict(
                    step=s,
                    recycles=cycles[s],
                    rank_9007=fixed[s],
                    reference_least_rank=ra[s],
                    candidate_least_rank=rb[s],
                    reference_max_s=maximum(a, s),
                    candidate_max_s=maximum(b, s),
                )
                for s in selected
            ],
        )
    return result


def extract(root, job):
    from scripts.openbind.profiling import stack16

    root = Path(root).resolve()
    receipt = stack16.extract(root, job)  # Includes schedule() and the 768 smoke.
    require(receipt["updates"] == 200, "Clean continuation required")
    cycles = {}
    a, old, ref = readings(reference(root.parents[1]), "candidate-1", cycles)
    run = root / "candidate/runs" / f"compare-turbo-768-{job}"
    b, new, cand = readings(run, "candidate-scale", cycles)
    result = compare(a, b, cycles)
    for side, info in (("reference", ref), ("candidate", cand)):
        measured = result["overall"][side]
        require(
            math.isclose(measured["all"]["joules"], info["joules"], rel_tol=1e-7),
            "Energy mismatch",
        )
    measured = result["overall"]["candidate"]
    require(
        cand["joules"] == receipt["telemetry"]["joules"]
        and measured["samples"] == receipt["power"]["samples"]
        and measured["full_gpu"] == receipt["power"]["full_gpu"]
        and measured["full_at_least_630w"] == receipt["power"]["full_near_limit"],
        "Telemetry changed",
    )
    return dict(
        receipt=receipt,
        reference=ref,
        candidate=cand,
        shared_boards=len(set(old) & set(new)),
        same_rank_boards=sum(x == y for x, y in zip(old, new, strict=True)),
        **result,
    )


def zip_pair(root, control, decoder):
    if bundled := globals().get("_zip_verifier"):
        pair = bundled()
    else:
        from scripts.openbind.profiling import zip16_compare as pair

    root = Path(root).resolve()
    receipt = pair.extract(root, control, decoder)
    archived = reference(root.parents[1])
    require(
        read(archived / "verified.json")["sha256"] == rerun.GRAPH_REFERENCE_SHA256,
        "Wrong 9007 checkpoint",
    )
    cycles = {}
    prior, _, _ = readings(archived, "candidate-1", cycles)
    hashes = read(archived / "summary.json")["input_hashes"]
    arms = []
    for side in pair.SIDES:
        run = compare_runs.run_path(compare_runs.attempt(root, side, pair.KEY))
        require(
            read(run / "summary.json")["input_hashes"] == hashes,
            "Changed draw order or recycles",
        )
        arms.append(readings(run, f"{side}-{pair.KEY}", cycles))
    (a, old, _), (b, new, _) = arms
    require(old == new, "ZIP boards changed order")
    result = compare(a, b, cycles, prior)
    for side, key in zip(pair.SIDES, ("reference", "candidate"), strict=True):
        recorded = receipt[side]
        power = recorded["power"]
        measured = result["overall"][key]
        require(
            math.isclose(
                measured["all"]["joules"], recorded["telemetry"]["joules"], rel_tol=1e-7
            )
            and measured["samples"] == power["samples"]
            and measured["full_gpu"] == power["full_activity"]
            and measured["full_at_least_630w"] == power["full_and_90pct"],
            "ZIP telemetry changed",
        )
    return dict(receipt=receipt, same_rank_boards=len(old), **result)


if __name__ == "__main__":
    try:
        if len(sys.argv) == 4 and sys.argv[1] == "--zip-pair":
            data = zip_pair(Path.cwd(), *map(int, sys.argv[2:]))
        else:
            require(len(sys.argv) == 2, "Expected clean job")
            data = extract(Path.cwd(), int(sys.argv[1]))
        print(json.dumps(data, allow_nan=False))
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"Spread check failed in {name} at line {tb.tb_lineno}")
