"""Recover only the detached output-gate checks from one private smoke job.

Run on stdin under PYTHONPATH=candidate/src from the private campaign.
Validate the aggregate again in the local checkout against the staged hashes.
"""

import json
import re
import sys
from pathlib import Path

from scripts.openbind.profiling import compare_runs, graph_depth, rerun, suite

require = graph_depth.require
GATE = ("gate_calls", "gate_dense", "gate_vjp")
METRICS = (
    "direct",
    "stock",
    "head_major",
    "stock_y",
    "stock_dx",
    "stock_dw",
    "direct_y",
    "direct_dx",
    "direct_dw",
    "reverse",
    "transposed_dy",
    "confidence_fp32",
    "mask_checks",
    "forward_autocast",
    "backward_autocast",
    "sampled_backward_autocast",
    "dense_upstream",
    "rng_checks",
    *GATE,
)


def report(job, proofs, helpers):
    require(
        type(job) is int and job > 9598 and len(proofs) == 40, "Unexpected replay job"
    )
    sites = set()
    for i, row in enumerate(proofs):
        require(
            type(row) is dict
            and all(type(v) is int for v in row.values())
            and row["version"] == 2
            and (row["rank"], row["step"]) == (i // 5, 201 + i % 5)
            and all(row[k] == 3 for k in GATE),
            "Incomplete gate replay",
        )
        sites.update(row[k] for k in ("first", "second", "third"))
    counts = {k: sum(r[k] for r in proofs) for k in METRICS}
    require(
        sites == set(range(104))
        and counts["direct"] == 14976
        and counts["stock"] == 640
        and counts["reverse"] == 60
        and counts["direct_dw"] == counts["stock_dw"] == 720
        and counts["direct_dx"] == counts["stock_dx"] == 120
        and counts["rng_checks"] == 15216,
        "Missing upstream coverage",
    )
    return dict(
        job=job,
        crop=768,
        synthetic_job=9598,
        sites=len(sites),
        matches=40,
        core_sha256=rerun.PHASE_CORE,
        helpers=helpers,
        proofs=proofs,
        counts=counts,
        peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in proofs),
    )


def extract(root, job):
    plan = graph_depth.read(root / "plan.json")
    rerun.validate_head(plan)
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
        "Unverified output gate smoke",
    )
    helpers = {name: plan[name + "_sha256"] for name in rerun.head_helpers(True)}
    return report(job, suite.head_proofs(plan, folder), helpers)


def validate(data, job):
    """Replay the public joint verifier on the common part of every proof."""
    from scripts.openbind.profiling import output_leaf_prepare, verify_head_joint

    files = rerun.HEAD_HELPERS | output_leaf_prepare.PINS
    helpers = {key: spec[1] for key, spec in files.items()}
    for i, row in enumerate(data["proofs"]):
        common = {k: v for k, v in row.items() if k not in GATE}
        common["version"] = 1
        verify_head_joint.validate(common, rank=i // 5, step=201 + i % 5)
    expected = report(job, data["proofs"], helpers)
    require(
        json.dumps(data, sort_keys=True, allow_nan=False)
        == json.dumps(expected, sort_keys=True, allow_nan=False),
        "Incorrect aggregate",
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
        sys.exit(f"Gate replay verification failed in {name} at line {tb.tb_lineno}")
