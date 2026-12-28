"""Export one matched 768 BF16 gate comparison from a private campaign.

Feed this file to PYTHONPATH=candidate/src python3 -B - UNFUSED_JOB GATED_JOB.
Job 9310 pins the workload. Only the two fresh runs contribute to the timing
ratio. The compiled stack reader also checks all eight endpoint replay files.
"""

import json
import sys
from pathlib import Path

from scripts.openbind.profiling import compare_runs, gate_rank, receiver_pair, rerun
from scripts.openbind.profiling import stack_index_pair as paired
from scripts.openbind.profiling import stack_placement as stack
from scripts.openbind.profiling.graph_depth import read, sources
from scripts.openbind.summarize import require


def campaign(root, jobs):
    plan = read(root / "plan.json")
    rerun.validate_gate_pair(plan)
    ledger = [
        line.split() for line in (root / "submission/ids").read_text().splitlines()
    ]
    require(
        plan["case"] == "gate-pair"
        and tuple(rerun.GATE_KEYS) == gate_rank.KEYS
        and all(type(job) is int for job in jobs)
        and 0 < jobs[0] < jobs[1]
        and stack.REFERENCE not in jobs
        and ledger
        == [
            ["candidate", key, str(job)]
            for key, job in zip(gate_rank.KEYS, jobs, strict=True)
        ]
        and not (root / "submission/profiles").exists(),
        "Wrong gate pair submission",
    )
    sources(root, plan)
    tools = root / "candidate/src/scripts/openbind/profiling"
    rerun.check_gate_files(tools)
    require(
        rerun.sha(root / "candidate.patch") == plan["patch_sha256"]
        and rerun.sha(tools.parent / "dispatch.py") == rerun.STACK_HOOKS
        and rerun.sha(tools / "compile_chunk.py") == rerun.CHUNK_SHA256
        and rerun.sha(Path(gate_rank.__file__)) == plan["gate_rank_sha256"]
        and not any(
            (tools / name).exists()
            for name in (
                "receive_rank.py",
                "stack_index_pair_rank.py",
                "bmm_rank.py",
                "residual_fast.py",
                "gate_observer.py",
                "phase_clock.py",
            )
        ),
        "Unmatched compiled gate helpers",
    )
    return plan


def arm(root, plan, key, job, reference, identity):
    require(key in gate_rank.KEYS, "Unexpected gate role")
    result, data, host = receiver_pair.arm(root, plan, key, job, reference, identity)
    folder = compare_runs.attempt(root, "candidate", key)
    gated = key == gate_rank.KEYS[1]
    result["coverage"] = gate_rank.coverage(folder, gated)
    if gated:
        # Internal agreement across ranks also holds for a consistently
        # permuted set of proofs. Bind every proof to its logged training draw.
        for rank in range(8):
            rows = read(folder / f"rank-{rank}/gate-coverage.json")
            require(
                [row["proof"]["recycles"] for row in rows]
                == [batch[rank]["recycles"] for batch in data[1].values()],
                "Gate proof does not match the ordered recycle schedule",
            )
    return result, data, host, paired._replay(compare_runs.run_path(folder))


def extract(root, unfused_job, gated_job):
    root = Path(root).resolve()
    plan = campaign(root, (unfused_job, gated_job))
    archive = root.parents[1] / rerun.PHASE_PROBE_REFERENCE
    _, reference, identity = stack.arm(archive.parents[2], stack.REFERENCE)
    first, second = gate_rank.KEYS
    unfused = arm(root, plan, first, unfused_job, reference, identity)
    gated = arm(root, plan, second, gated_job, reference, identity)
    return dict(
        reference_job=stack.REFERENCE,
        depth=8,
        crop=768,
        world_size=8,
        updates=200,
        timed_updates=180,
        unfused=unfused[0],
        gated=gated[0],
        comparison=paired._comparison(unfused, gated),
    )


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 3, "Expected unfused and gated job numbers")
        print(
            json.dumps(
                extract(Path.cwd(), int(sys.argv[1]), int(sys.argv[2])), allow_nan=False
            )
        )
    except Exception:
        sys.exit("Gate pair verification failed")
