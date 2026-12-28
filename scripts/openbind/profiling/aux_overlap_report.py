"""Export only anonymous parity and timing evidence for the side-stream replay.

From the completed campaign, pipe this module on stdin to
PYTHONPATH=candidate/src python3 -BS - JOB. A positive overlap is a span
intersection only. The shadow call duplicates work and can contend for
resources. Its serial reference is warm and always runs second.
"""

import json
import sys
from pathlib import Path
from statistics import fmean, median

from scripts.openbind.profiling import graph_depth as graph
from scripts.openbind.profiling import rerun, suite
from scripts.openbind.profiling import verify_aux_overlap as trial
from scripts.openbind.profiling import verify_pair_grad as grad
from scripts.openbind.summarize import require


def summarize(job, rows):
    """Summarize measured intervals without adding concurrent spans."""
    require(type(job) is int and job > 9575 and len(rows) == 40, "Wrong window")
    for i, row in enumerate(rows):
        trial.validate(row, crop=768, rank=i // 5, step=201 + i % 5)
    require(len({r["fp32_autocast"] for r in rows}) == 1, "Mixed autocast modes")

    def times(field):
        v = [r[field] / 1e6 for r in rows]
        return dict(min=min(v), median=median(v), mean=fmean(v), max=max(v))

    counters = (
        "ready",
        "embeddings",
        "joins",
        "fp32_autocast",
        "side_calls",
        "serial_calls",
        "shape_checks",
        "bitwise_checks",
        "checked_bytes",
        "rng_checks",
        "untouched",
        "exact",
        "fallbacks",
        "alloc_retries",
        "ooms",
    )
    return dict(
        job=job,
        clock_job=9575,
        crop=768,
        ranks=8,
        steps=list(range(201, 206)),
        matched_draws=len(rows),
        totals={k: sum(r[k] for r in rows) for k in counters},
        peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in rows),
        peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in rows),
        spans_ms={k[:-3]: times(k) for k in sorted(rows[0]) if k.endswith("_ns")},
        positive_intersections=sum(r["overlap_ns"] > 0 for r in rows),
        per_rank_update=rows,
    )


def extract(root, job):
    plan = graph.read(root / "plan.json")
    rerun.validate_aux_overlap(plan)
    graph.sources(root, plan)
    key = "candidate-smoke"
    require(
        (root / "submission/ids").read_text().split() == ["candidate", key, str(job)]
        and Path(trial.__file__).parent == rerun.HERE
        and rerun.sha(root / "candidate.patch") == plan["patch_sha256"],
        "Unexpected diagnostic",
    )
    attempt = Path((root / "candidate/plan" / key).read_text().splitlines()[-1])
    run = Path((attempt / "run").read_text().strip())
    require(
        attempt.resolve() == attempt
        and attempt.parent == root / "candidate"
        and (attempt / "id").read_text().strip() == str(job)
        and (attempt / "partial-verified").is_file()
        and graph.read(attempt / "prefix.json")
        == dict(first=201, last=205, ranks=8, matched=40)
        and run.resolve() == run
        and run == attempt.parent / "runs" / f"compare-turbo-768-{job}",
        "Unexpected run or replay window",
    )
    calls = graph.read(run / "dispatch.json")
    suite.check_hybrid(plan, "candidate", calls)
    suite.check_chunks(plan, "candidate", calls, run, smoke=True)
    for rank in range(8):
        grad.validate(graph.read(attempt / f"rank-{rank}/update-checks.json"), rank)
    return summarize(job, suite.aux_overlap_proofs(plan, attempt))


if __name__ == "__main__":
    try:
        print(json.dumps(extract(Path.cwd(), int(sys.argv[1])), allow_nan=False))
    except Exception as error:
        tb = error.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(f"Failed in {tb.tb_frame.f_code.co_name} at line {tb.tb_lineno}")
