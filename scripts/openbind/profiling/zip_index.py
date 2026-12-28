"""One ordered-index comparison with native ZIP workers on both arms.

Worker postcheck runs before the verified marker. For anonymous results, use
PYTHONPATH=candidate/src python3 -B - CONTROL_JOB INDEX_JOB < zip_index.py
from the private campaign directory. This is a single paired timing screen.
Only --zip-index-receiver requires background receipt on both arms.
Even with --index-first, pass the control job first when reading receipts.
"""

import json
import math
import re
import sys
from pathlib import Path
from statistics import fmean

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
CALL = "openfold3.core.utils.permutation_alignment:_split_ordered_groups"
SOURCE = rerun.EXPERIMENTS["group-index"]
# Job 9157's exact one-file diff, now over the common depth-12 graph core.
PATCH = "9127bef7aff57f22a4b245e76a6fe209d9bad0766f9dc6f460a5eed926e88c26"
CORE = "c2dc569b04e7bf5f69698f011e3ab2c720f97fe6001f8e189f565c6cbe2cb423"
FILES = [
    "7f51dea4f3ce3aad9d4886783782f2e7986b58019325dda5e7d5f586e0639935",
    "0f31d78e43895eb479fd143c34df2c6f763dd6e5b89e62549abcef17db32b822",
]


def validate_plan(plan, *, receiver=False):
    """Validate the single allowed difference before reusing the wide ZIP gates."""
    require(
        type(plan) is dict
        and type(receiver) is bool
        and plan.get("experiment") == "zip-wide-12"
        and plan.get("index_pair_384") is True
        and plan.get("index_rank_sha256") == rerun.ZIP_INDEX_RANK_SHA256
        and ("index_first" not in plan or (receiver and plan["index_first"] is True))
        and plan.get("jobs") == (JOBS[::-1] if plan.get("index_first") else JOBS)
        and plan.get("changes") == {SOURCE: FILES}
        and plan.get("patch_sha256") == PATCH
        and plan.get("manifests", {}).get("candidate/core") == CORE,
        "Expected one ordered-index pair on the depth-12 wide decoder",
    )
    legacy = dict(plan, jobs=graph.JOBS, changes={})
    if receiver:
        legacy.pop("index_first", None)
        require(
            legacy.pop("index_receiver_384", None) is True
            and legacy.pop("index_receiver_rank_sha256", None)
            == rerun.ZIP_INDEX_RECEIVER_RANK_SHA256
            and legacy.pop("receiver_sha256", None) == rerun.ZIP_RECEIVER_SHA256,
            "Expected identical depth-12 receivers on both indexing arms",
        )
    legacy["manifests"] = plan["manifests"] | {
        "candidate/core": graph.CORE["candidate"]
    }
    del legacy["index_pair_384"], legacy["index_rank_sha256"], legacy["patch_sha256"]
    return zip_compare.validate_plan(legacy)


def check_dependency(root, campaign, after):
    """Match the background pair's second submission to the first job ID."""
    from scripts.openbind.profiling import compare_runs

    plan = graph.read(root / "plan.json")
    validate_plan(plan, receiver=True)
    first, second = (job[0] for job in plan["jobs"])
    ledger = root / "submission/ids"
    if campaign == root / first:
        require(not after and not ledger.exists(), "Unexpected first index job")
        return
    require(
        campaign == root / second
        and re.fullmatch(r"[1-9][0-9]*", after)
        and ledger.read_text().splitlines() == [f"{first} {KEY} {after}"]
        and (compare_runs.attempt(root, first, KEY) / "id").read_text().strip()
        == after,
        "Wrong index dependency",
    )


def check_receiver(tools, plan):
    """Pin the common receiver, the original index hook and the joint wrapper."""
    require(
        rerun.sha(tools / "queue_thread.py") == plan["receiver_sha256"]
        and rerun.sha(tools / "receive_rank.py") == rerun.RECEIVE_RANK_SHA256
        and rerun.sha(tools / "zip_index_rank.py") == plan["index_rank_sha256"]
        and rerun.sha(tools / "zip_index_receiver_rank.py")
        == plan["index_receiver_rank_sha256"]
        and (tools / "receiver_pair.py").is_file(),
        "Changed index receiver sources",
    )


def stage(root, plan):
    """Check both snapshots before either worker runs and again at extraction."""
    receiver = "index_receiver_384" in plan
    mode = validate_plan(plan, receiver=receiver)
    graph.sources(root, plan)
    require(rerun.sha(root / "candidate.patch") == PATCH, "Unexpected index patch")
    expected = []
    for side, digest in zip(SIDES, FILES, strict=True):
        src = root / side / "src"
        tools = src / "scripts/openbind/profiling"
        if receiver:
            check_receiver(tools, plan)
        else:
            require(
                not any(
                    (tools / name).exists()
                    for name in (
                        "queue_thread.py",
                        "receive_rank.py",
                        "zip_index_receiver_rank.py",
                    )
                ),
                "Unexpected receiver on synchronous pair",
            )
        require(
            rerun.sha(src / SOURCE) == digest
            and rerun.sha(tools / "zip_index_rank.py") == plan["index_rank_sha256"]
            and not any(
                (tools / name).exists()
                for name in (
                    "zip_receive_rank.py",
                    "zip_gc_rank.py",
                    "zip_norm_rank.py",
                    "zip_suffix_rank.py",
                    "phase_clock.py",
                )
            ),
            "Wrong index or receiver sources",
        )
        expected.append(zip_compare.check_helpers(src, mode.experiment))
    require(expected[0] == expected[1], "Wide ZIP proofs differ")
    return expected[0]


def _index_dispatch(calls, side, _log):
    require(type(calls) is dict, "Invalid first-batch dispatch")
    dispatch = dict(calls)
    require((CALL in dispatch) == (side == "candidate"), "Wrong index arm")
    count = dispatch.pop(CALL, None)
    require(
        (count is None if side == "baseline" else type(count) is int and count == 8)
        and all(type(v) is int and v >= 0 for v in dispatch.values())
        and all(
            dispatch.get(k) == v
            for k, v in {
                graph.GRAPH: 20,
                graph.CLIP: 1,
                "_cueq_triangle_attn": 376,
                "_cueq_triangle_mult": 328,
            }.items()
        ),
        "Unexpected first-batch dispatch",
    )
    return dispatch, dict(first_batch_group_calls=count or 0)


def _arm(root, plan, expected, run, attempt, key, *, verify, check_memory=False):
    """Check each dispatch and its selected handoff before pairing."""
    from scripts.openbind.profiling import compare_runs, suite
    from scripts.openbind.profiling import stack_placement as stack
    from scripts.openbind.summarize import read_rank

    side = attempt.parent.name
    receiver = "index_receiver_384" in plan or "suffix_receiver_384" in plan
    job = (attempt / "id").read_text().strip()
    node = (attempt / "node").read_text().strip()
    require(
        side in SIDES
        and key == KEY
        and attempt.parent == root / side
        and not attempt.is_symlink()
        and re.fullmatch(r"cueq-384-off\.[A-Za-z0-9]+", attempt.name)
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
        and (receiver or not any(attempt.glob("rank-*/receiver.json"))),
        "Unexpected clean ZIP attempt",
    )
    log = (attempt / "job.log").read_text(errors="replace")
    dispatch, details = verify(graph.read(run / "dispatch.json"), side, log)
    if receiver:
        from scripts.openbind.profiling import queue_thread, receiver_pair

        if "suffix_receiver_384" in plan:
            from scripts.openbind.profiling import zip_suffix

            zip_suffix.validate_plan(plan, receiver=True)
        else:
            validate_plan(plan, receiver=True)
        require(
            rerun.sha(Path(queue_thread.__file__)) == plan["receiver_sha256"],
            "Expected the staged depth-12 receiver validator",
        )
        zip_receive.check_gc_observations(attempt, plan)
        details.update(receiver_pair.resources(attempt, receive=True))
    suite.check_prefetch(log, 12, 8)
    suite.compiler_stats(run, 8, False)
    traffic, workers = zip_receive._workers(attempt, expected)
    data = compare_runs.load_run(run)
    if receiver:
        details.update(receiver_pair.tails(data))
    summary, samples, _, timed, _ = data
    audit, hashes = graph.audit(attempt, run, data)
    config = stack.runner(root, plan, run, summary["provenance"])
    name = f"{side}-{key}"
    hw = zip_compare.hardware(root, plan, name, run)
    require(
        audit == "audit-8047"
        and timed == stack.TIMED
        and summary["provenance"]["dispatch_observed"] is True
        and summary["torch_version"] == "2.10.0+cu128"
        and all(graph.digest(value) for value in summary["input_hashes"].values())
        and hw["limit_w"] == 700
        and all(stack.number(summary[k]) > 0 for k in stack.CADENCE),
        "Invalid CPU audit, runtime or hardware",
    )
    for rank in range(8):
        _, rows, _, _ = read_rank(run / f"metrics/rank-{rank:05d}.jsonl", rank, 8)
        bounds = dict(
            graph.read(root / "observations" / name / f"gpu-{rank:05d}.json")["bounds"]
        )
        for step, row in rows.items():
            (draw,) = row["microbatches"]
            if check_memory:
                used = row.get("peak_allocated_bytes")
                reserved = row.get("peak_reserved_bytes")
                require(
                    type(used) is int
                    and type(reserved) is int
                    and 0 < used <= reserved,
                    "Invalid rank memory peaks",
                )
            require(
                row["finite"] is True
                and math.isclose(
                    row["seconds"], bounds[step] - bounds[step - 1], abs_tol=1e-6
                )
                and stack.number(row["lr"]) > 0
                and draw["batch_idx"] == step - 201
                and stack.number(draw["grad_norm"])
                == stack.number(row["grad_norm"])
                >= 0
                and stack.number(draw["components"]["loss"])
                == stack.number(row["loss"]),
                "Invalid update or hardware clock",
            )
    norms = [m["grad_norm"] for draws in samples.values() for m in draws]
    result = dict(
        job=int(job),
        **details,
        **{k: summary[k] for k in stack.CADENCE},
        **workers,
        hardware=hw,
        mean_capped_norm=fmean(min(x, 10) for x in norms),
        peak_preclip_norm=max(norms),
    )
    return result, data, (node, config, dispatch, hashes, traffic)


def arm(root, plan, expected, run, attempt, key):
    return _arm(
        root,
        plan,
        expected,
        run,
        attempt,
        key,
        verify=_index_dispatch,
        check_memory="index_receiver_384" in plan,
    )


def _extract(root, control_job, candidate_job, *, stage, receipt, arm):
    """Require two verified clean jobs with the same normalized dispatch."""
    from scripts.openbind.profiling import compare_runs

    root = Path(root).resolve()
    plan = graph.read(root / "plan.json")
    expected = stage(root, plan)
    jobs = (control_job, candidate_job)
    by_side = dict(zip(SIDES, jobs, strict=True))
    require(
        all(type(j) is int and j > 0 for j in jobs)
        and control_job != candidate_job
        and (root / "submission/ids").read_text().splitlines()
        == [f"{side} {key} {by_side[side]}" for side, key, _ in plan["jobs"]]
        and not (root / "submission/profiles").exists(),
        "Wrong paired jobs or order",
    )
    arms = []
    for side, job in zip(SIDES, jobs, strict=True):
        attempt, run = receipt(root, side, KEY, str(job))
        arms.append(arm(root, plan, expected, run, attempt, KEY))
    (control, a, identity), (candidate, b, other) = arms
    require(identity == other, "Placement, dispatch, configuration or traffic differs")
    comparison = compare_runs.clean_pair(a, b)
    comparison.update(
        seconds_saved_per_update=comparison["baseline"] - comparison["candidate"],
        p95_saved_s=control["p95_max_rank_seconds"] - candidate["p95_max_rank_seconds"],
        all_updates_saved_s=control["all_updates_seconds"]
        - candidate["all_updates_seconds"],
        mean_abs_mean_loss_delta=fmean(abs(b[2][s] - v) for s, v in a[2].items()),
        mean_capped_norm_delta=candidate["mean_capped_norm"]
        - control["mean_capped_norm"],
    )
    return dict(
        crop=384,
        depth=12,
        world_size=8,
        matched_samples=1600,
        timed_updates=180,
        cpu_job=zip_compare.WIDE_JOB,
        baseline=control,
        candidate=candidate,
        comparison=comparison,
        **({"index_first": True} if plan.get("index_first") else {}),
    )


def extract(root, control_job, index_job):
    result = _extract(
        root, control_job, index_job, stage=stage, receipt=graph.receipt, arm=arm
    ) | dict(index_smoke_job=9157)
    if "receiver" in result["baseline"]:
        result["index_receiver_384"] = True
    return result


if __name__ == "__main__":
    try:
        if __package__:
            require(len(sys.argv) == 4, "Expected run, attempt and key")
            run, attempt = map(Path, sys.argv[1:3])
            root = attempt.parent.parent
            plan = graph.read(root / "plan.json")
            arm(root, plan, stage(root, plan), run, attempt, sys.argv[3])
        else:
            require(len(sys.argv) == 3, "Expected control and index jobs")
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
        sys.exit(f"ZIP index verification failed in {name} at line {tb.tb_lineno}")
