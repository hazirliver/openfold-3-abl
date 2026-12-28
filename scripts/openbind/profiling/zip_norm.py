"""One clean, paired 384-token normalization screen with synchronous wide ZIP.

The worker checks each run before its verified marker. For a completed pair,
use PYTHONPATH=candidate/src python3 -B - CONTROL_JOB NORM_JOB < zip_norm.py
in the campaign directory. Only aggregates leave the campaign.

This measures the combined FP32 and direct BF16 forwards and ordered BF16
backward. First-batch counts describe forward path selection, including
recomputation. Numerical backward comparisons belong to the separate smoke.
"""

import json
import re
import sys
from pathlib import Path

if __package__ or __name__ == "__main__":
    from scripts.openbind.profiling import zip_compare, zip_receive
else:
    import zip_compare
    import zip_receive

graph = zip_compare.graph
rerun = zip_compare.rerun
require = graph.require
SIDES = zip_compare.SIDES
KEY = "clean-1"
JOBS = [[side, KEY, "off"] for side in SIDES]
CALLS = {rerun.NORM_CALL: 492, rerun.GRAD_CALL: 468}
COMMON = {
    graph.CLIP: 1,
    graph.GRAPH: 20,
    "_cueq_triangle_attn": 376,
    "_cueq_triangle_mult": 328,
}
SOURCE = rerun.EXPERIMENTS["pair-grad"]
# The graph and optimizer are common here. The smoke diff also includes them.
PATCH = "e3820e7022177026f1d901ed79b6e323442d724e8d290babfddf4c6674fae620"
DISPATCH_SHA = "4d0035f1315ec7535bd2b4ba4ca39b5489a2c4c4d55b76c64bc6fbedaa9d6e8b"
FILES = [
    "2b65093dd223fe6f6f6d826790dbda92b104b90588137e7c59526ed3ad9b5aee",
    "61e8b5609d9661fa1e1f231beb69053c65923bb676a57b714ca645362be147f1",
]
HELPERS = {
    "zip_norm_rank.py": "norm_rank_sha256",
    "pair_norm.py": "norm_sha256",
    "pair_norm_bf16.py": "direct_sha256",
    "pair_norm_grad.py": "grad_sha256",
}


def validate_plan(plan):
    """Verify every new field before delegating shared gates to wide ZIP."""
    fields = dict(
        norm_pair_384=True,
        norm_rank_sha256=rerun.ZIP_NORM_RANK_SHA256,
        norm_sha256=rerun.NORM_SHA256,
        direct_sha256=rerun.DIRECT_SHA256,
        grad_sha256=rerun.GRAD_SHA256,
        patch_sha256=PATCH,
    )
    require(
        type(plan) is dict
        and plan.get("experiment") == "zip-wide-12"
        and plan.get("jobs") == JOBS
        and plan.get("changes") == {SOURCE: FILES}
        and type(plan.get("manifests")) is dict
        and plan["manifests"].get("candidate/core") == rerun.NORM384_CORE
        and all(
            type(plan.get(k)) is type(v) and plan[k] == v for k, v in fields.items()
        ),
        "Expected one depth-12 ordered normalization pair",
    )
    common = {k: v for k, v in plan.items() if k not in fields}
    common.update(jobs=graph.JOBS, changes={})
    common["manifests"] = plan["manifests"] | {
        "candidate/core": graph.CORE["candidate"]
    }
    return zip_compare.validate_plan(common)


def stage(root, plan):
    """Verify both source trees and the shared 200-update decoder proof."""
    mode = validate_plan(plan)
    graph.sources(root, plan)
    delta = root / "candidate.patch"
    require(
        not delta.is_symlink() and rerun.sha(delta) == PATCH,
        "Unexpected normalization patch",
    )
    expected = []
    for side, digest in zip(SIDES, FILES, strict=True):
        src = root / side / "src"
        tools = src / "scripts/openbind/profiling"
        require(
            rerun.sha(src / SOURCE) == digest
            and rerun.sha(tools.parent / "dispatch.py") == DISPATCH_SHA
            and all(rerun.sha(tools / f) == plan[k] for f, k in HELPERS.items())
            and all(
                (tools / name).is_file()
                for name in (
                    "zip_norm.py",
                    "zip_receive.py",
                    "stack_placement.py",
                    "hopper_tails.py",
                )
            )
            and not any(
                (tools / name).exists()
                for name in (
                    "queue_thread.py",
                    "receive_rank.py",
                    "zip_receive_rank.py",
                    "zip_index.py",
                    "zip_index_rank.py",
                    "norm384_probe.py",
                    "compile_chunk.py",
                    "phase_clock.py",
                )
            ),
            "Unexpected normalization, index, observer or receiver sources",
        )
        expected.append(zip_compare.check_helpers(src, mode.experiment))
    require(expected[0] == expected[1], "Wide ZIP proofs differ")
    return expected[0]


def dispatch_counts(calls, side):
    """Validate treatment counts before comparing all remaining dispatch."""
    expected = COMMON | CALLS if side == "candidate" else COMMON
    require(
        side in SIDES
        and type(calls) is dict
        and all(type(v) is int and v >= 0 for v in calls.values())
        and all(calls.get(k) == v for k, v in expected.items())
        and calls.keys() - expected.keys() <= {"_attention", "_combine_projections"},
        "Unexpected first-batch dispatch",
    )
    return {k: v for k, v in calls.items() if k not in CALLS}


def arm(root, plan, expected, run, attempt, key):
    from scripts.openbind.profiling import compare_runs, suite
    from scripts.openbind.profiling import stack_placement as stack

    side = attempt.parent.name
    job = (attempt / "id").read_text().strip()
    node = (attempt / "node").read_text().strip()
    require(
        side in SIDES
        and key == KEY
        and attempt.parent == root / side
        and not attempt.is_symlink()
        and re.fullmatch(r"cueq-384-off\.[A-Za-z0-9]{8}", attempt.name)
        and compare_runs.attempt(root, side, key) == attempt
        and compare_runs.run_path(attempt) == run
        and re.fullmatch(r"[1-9][0-9]*", job)
        and run == root / side / "runs" / f"compare-cueq-384-{job}"
        and run.resolve() == run
        and node
        and node != "auto"
        and "," not in node
        and (attempt / "config").read_text().split()
        == ["cueq", "384", "off", "232", "238", "400", "0"]
        and not any(
            any(attempt.glob(f"rank-*/{name}.json"))
            for name in ("receiver", "resource-check", "update-checks", "pair-layout")
        ),
        "Unexpected clean normalization attempt",
    )
    calls = graph.read(run / "dispatch.json")
    dispatch = dispatch_counts(calls, side)
    suite.check_prefetch((attempt / "job.log").read_text(errors="replace"), 12, 8)
    suite.compiler_stats(run, 8, False)
    traffic, workers = zip_receive._workers(attempt, expected)
    data = compare_runs.load_run(run)
    summary = data[0]
    audit, hashes = graph.audit(attempt, run, data)
    require(
        audit == "audit-8047"
        and summary["provenance"]["dispatch_observed"] is True
        and all(graph.digest(v) for v in summary["input_hashes"].values()),
        "Wrong audit or input evidence",
    )
    config = stack.runner(root, plan, run, summary["provenance"])
    result = dict(
        job=int(job),
        first_batch_fused_calls=calls.get(rerun.NORM_CALL, 0),
        first_batch_ordered_path_calls=calls.get(rerun.GRAD_CALL, 0),
        **workers,
        **zip_receive._measurements(root, plan, run, key, data, side=side),
    )
    return result, data, (node, config, dispatch, hashes, traffic)


def extract(root, control_job, norm_job):
    from scripts.openbind.profiling import compare_runs, hopper_tails

    root = Path(root).resolve()
    plan = graph.read(root / "plan.json")
    expected = stage(root, plan)
    jobs = (control_job, norm_job)
    require(
        all(type(j) is int and j > 0 for j in jobs)
        and control_job != norm_job
        and (root / "submission/ids").read_text().splitlines()
        == [f"{s} {KEY} {j}" for s, j in zip(SIDES, jobs, strict=True)]
        and not (root / "submission/profiles").exists(),
        "Wrong paired jobs or order",
    )
    arms = []
    for side, job in zip(SIDES, jobs, strict=True):
        attempt, run = graph.receipt(root, side, KEY, str(job))
        arms.append(arm(root, plan, expected, run, attempt, KEY))
    (control, a, identity), (candidate, b, other) = arms
    require(identity == other, "Placement, dispatch, configuration or traffic differs")
    paired = compare_runs.clean_pair(a, b)
    tails = hopper_tails.compare_verified(jobs, (a, b))
    control["preclip"] = tails["control"]
    candidate["preclip"] = tails["candidate"]
    paired.update(
        seconds_saved_per_update=paired["baseline"] - paired["candidate"],
        p95_saved_s=control["p95_max_rank_seconds"] - candidate["p95_max_rank_seconds"],
        all_updates_saved_s=control["all_updates_seconds"]
        - candidate["all_updates_seconds"],
        mean_abs_mean_loss_delta=tails["mean_absolute_loss_delta"],
        mean_capped_norm_delta=candidate["preclip"]["mean_capped"]
        - control["preclip"]["mean_capped"],
    )
    return dict(
        crop=384,
        depth=12,
        world_size=8,
        updates=200,
        matched_samples=1600,
        timed_updates=180,
        cpu_job=zip_compare.WIDE_JOB,
        baseline=control,
        candidate=candidate,
        comparison=paired,
    )


if __name__ == "__main__":
    try:
        if __package__:
            require(len(sys.argv) == 4, "Expected run, attempt and key")
            run, attempt = map(Path, sys.argv[1:3])
            root = attempt.parent.parent
            plan = graph.read(root / "plan.json")
            arm(root, plan, stage(root, plan), run, attempt, sys.argv[3])
        else:
            require(len(sys.argv) == 3, "Expected control and normalization jobs")
            print(
                json.dumps(
                    extract(Path.cwd(), *map(int, sys.argv[1:])), allow_nan=False
                )
            )
    except Exception as err:
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(
            f"ZIP normalization verification failed in {name} at line {tb.tb_lineno}"
        )
