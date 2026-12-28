"""Export one matched plain and fused 768-token residual comparison.

From the private campaign root with this file on stdin, run
PYTHONPATH=candidate/src python3 -B - PLAIN_JOB FUSED_JOB
Job 9310 anchors the workload. Only the two fresh jobs supply timings.
"""

import json
import sys
from pathlib import Path
from statistics import fmean

from scripts.openbind.profiling import compare_runs, receiver_pair, rerun
from scripts.openbind.profiling import stack_placement as stack
from scripts.openbind.profiling.graph_depth import read, sources
from scripts.openbind.summarize import compare, require


def campaign(root, jobs):
    plan = read(root / "plan.json")
    rerun.validate_residual_pair(plan)
    ledger = [
        line.split() for line in (root / "submission/ids").read_text().splitlines()
    ]
    require(
        all(type(job) is int and job > 0 for job in jobs)
        and len({*jobs, stack.REFERENCE}) == 3
        and ledger
        == [
            ["candidate", key, str(job)]
            for key, job in zip(rerun.RESIDUAL_KEYS, jobs, strict=True)
        ]
        and not (root / "submission/profiles").exists(),
        "Wrong residual pair submission",
    )
    sources(root, plan)
    tools = root / "candidate/src/scripts/openbind/profiling"
    rerun.check_residual_files(tools)
    require(
        rerun.sha(root / "candidate.patch") == plan["patch_sha256"]
        and rerun.sha(tools.parent / "dispatch.py") == rerun.STACK_HOOKS
        and rerun.sha(tools / "compile_chunk.py") == rerun.CHUNK_SHA256
        and not (tools / "receive_rank.py").exists()
        and not (tools / "bmm_rank.py").exists(),
        "Unmatched compiled stack helpers",
    )
    return plan


def arm(root, plan, key, job, reference, identity):
    from scripts.openbind.profiling import residual_fast

    require(
        tuple(rerun.RESIDUAL_KEYS) == residual_fast.KEYS
        and key in rerun.RESIDUAL_KEYS
        and rerun.sha(Path(residual_fast.__file__)) == rerun.RESIDUAL_FAST,
        "Unmatched residual role or coverage reader",
    )
    result, data, host = receiver_pair.arm(root, plan, key, job, reference, identity)
    folder = compare_runs.attempt(root, "candidate", key)
    fused = key == rerun.RESIDUAL_KEYS[1]
    result["coverage"] = residual_fast.coverage(folder, fused)
    if fused:
        # A structurally valid proof for a different draw must still fail.
        for rank in range(8):
            rows = read(folder / f"rank-{rank}/residual-coverage.json")
            require(
                [r["proof"]["recycles"] for r in rows]
                == [batch[rank]["recycles"] for batch in data[1].values()],
                "Residual proof does not match the ordered recycle schedule",
            )
    return result, data, host


def extract(root, plain_job, fused_job):
    root = Path(root).resolve()
    plan = campaign(root, (plain_job, fused_job))
    archive = root.parents[1] / rerun.PHASE_PROBE_REFERENCE
    _, reference, identity = stack.arm(archive.parents[2], stack.REFERENCE)
    first, second = rerun.RESIDUAL_KEYS
    plain, a, host = arm(root, plan, first, plain_job, reference, identity)
    fused, b, other = arm(root, plan, second, fused_job, reference, identity)
    pair = compare(b, a)
    require(
        host == other
        and pair["same_rank_placement"]
        and pair["cross_node_ratio"] is None
        and stack.number(pair["speedup"]) > 0,
        "Expected the same ordered H100 assignments",
    )
    deltas = {s: b[2][s] - v for s, v in a[2].items()}
    worst = max(deltas, key=lambda s: abs(deltas[s]))
    rank_gaps = [
        y["components"]["loss"] - x["components"]["loss"]
        for x, y in zip(a[1][worst], b[1][worst], strict=True)
    ]
    return dict(
        reference_job=stack.REFERENCE,
        depth=8,
        crop=768,
        world_size=8,
        updates=200,
        timed_updates=180,
        plain=plain,
        fused=fused,
        comparison=dict(
            matched_samples=1600,
            matched_rank_heights=1600,
            compiled_calls_per_run=51200,
            graphs_per_rank=1,
            lr_updates=len(a[4]),
            speedup=pair["speedup"],
            throughput_pct=100 * (pair["speedup"] - 1),
            seconds_saved_per_update=plain["seconds_per_update"]
            - fused["seconds_per_update"],
            p95_saved_s=plain["p95_max_rank_seconds"] - fused["p95_max_rank_seconds"],
            all_updates_saved_s=plain["all_updates_seconds"]
            - fused["all_updates_seconds"],
            mean_abs_mean_loss_delta=fmean(map(abs, deltas.values())),
            max_abs_mean_loss_delta=pair["max_abs_mean_loss_delta"],
            worst_step=worst,
            worst_mean_loss_delta=deltas[worst],
            worst_step_largest_rank_delta=max(rank_gaps, key=abs),
            mean_capped_norm_delta=fused["preclip"]["mean_capped"]
            - plain["preclip"]["mean_capped"],
        ),
    )


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 3, "Expected plain and fused job numbers")
        print(
            json.dumps(
                extract(Path.cwd(), int(sys.argv[1]), int(sys.argv[2])), allow_nan=False
            )
        )
    except Exception:
        sys.exit("Residual pair verification failed")
