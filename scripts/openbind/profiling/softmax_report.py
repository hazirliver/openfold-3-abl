"""Verify the 9607 strided softmax against measured upstream gradients.

Run on stdin from the smoke root using PYTHONPATH=candidate/src, then call
validate() in the local checkout to bind the published sources and counts.
"""

import json
import re
import sys
from pathlib import Path

from scripts.openbind.profiling import compare_runs, graph_depth, rerun, suite

require = graph_depth.require


def report(job, rows, helpers):
    require(type(job) is int and job > 9607 and len(rows) == 40, "Wrong softmax job")
    require(
        {r["rotating"] for r in rows} == set(range(2, 25))
        and all(
            type(row["version"]) is int
            and row["version"] == 2
            and (row["rank"], row["step"]) == (i // 5, 201 + i % 5)
            and row["eligible"] == 1
            and all(
                (obs["enabled"], obs["dtype"]) == (1, 2)
                for observations in row["hooks"].values()
                for obs in observations
            )
            for i, row in enumerate(rows)
        ),
        "Incomplete parity or precision coverage",
    )
    return dict(
        job=job,
        synthetic_job=9607,
        reference_job=9513,
        crop=768,
        matches=40,
        helpers=helpers,
        core_sha256=rerun.PHASE_CORE,
        peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in rows),
        totals={k: sum(r["softmax"][k] for r in rows) for k in rows[0]["softmax"]},
        proofs=rows,
    )


def extract(root, job):
    from scripts.openbind.profiling import verify_pair_grad

    plan = graph_depth.read(root / "plan.json")
    rerun.validate_adds(plan)
    graph_depth.sources(root, plan)
    folder = compare_runs.attempt(root, "candidate", "candidate-smoke")
    run = root / f"candidate/runs/compare-turbo-768-{job}"
    require(
        rerun.sha(root / "candidate.patch") == rerun.STACK_PLACEMENT_PATCH
        and plan["manifests"]["candidate/core"] == rerun.PHASE_CORE
        and (root / "submission/ids").read_text().splitlines()
        == [f"candidate candidate-smoke {job}"]
        and re.fullmatch(r"turbo-768-markers\.[a-zA-Z0-9]+", folder.name)
        and folder.resolve() == folder
        and compare_runs.run_path(folder) == run == run.resolve()
        and run.is_dir()
        and (folder / "partial-verified").is_file()
        and (folder / "id").read_text().strip() == str(job)
        and (folder / "config").read_text().split()
        == ["turbo", "768", "markers", "202", "204", "205", "0"]
        and graph_depth.read(folder / "prefix.json")
        == dict(first=201, last=205, ranks=8, matched=40),
        "Unverified softmax smoke",
    )
    helpers = {name: plan[name + "_sha256"] for name in rerun.adds_helpers(True)}
    calls = graph_depth.read(run / "dispatch.json")
    suite.check_hybrid(plan, "candidate", calls)
    suite.check_chunks(plan, "candidate", calls, run, smoke=True)
    for rank in range(8):
        checks = graph_depth.read(folder / f"rank-{rank}/update-checks.json")
        verify_pair_grad.validate(checks, rank)
    return report(job, suite.adds_proofs(plan, folder), helpers)


def validate(data, job):
    from scripts.openbind.profiling import softmax_prepare as prepare
    from scripts.openbind.profiling import verify_adds_control as reference

    files = rerun.adds_helpers(True) | prepare.PINS
    helpers = {name: digest for name, (_, digest) in files.items()}
    for i, row in enumerate(data["proofs"]):
        prior = dict(row, version=1)
        counts = prior.pop("softmax")
        require(
            type(counts) is dict
            and counts == prepare.COUNTS
            and all(type(value) is int for value in counts.values()),
            "Incomplete softmax coverage",
        )
        reference.validate(prior, rank=i // 5, step=201 + i % 5)
    expected = report(job, data["proofs"], helpers)
    require(
        json.dumps(data, sort_keys=True, allow_nan=False)
        == json.dumps(expected, sort_keys=True, allow_nan=False),
        "Inconsistent softmax replay aggregate",
    )
    return data


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 2, "Expected job number")
        print(json.dumps(extract(Path.cwd(), int(sys.argv[1])), allow_nan=False))
    except Exception as error:
        tb = error.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"Softmax replay failed in {name} at line {tb.tb_lineno}")
