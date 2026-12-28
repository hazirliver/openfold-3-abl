"""Read the fixed 768 indexing screen from its private campaign directory.

Run PYTHONPATH=candidate/src python3 -B - CONTROL_JOB INDEX_JOB with this file
on stdin. The module form checks one completed worker before marking it verified.
Only first-batch call counts are observed. Exact split and RNG checks belong
to the pinned 9452 smoke, never the timed runs.
"""

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import fmean

if __package__ or __name__ == "__main__":
    from scripts.openbind.profiling import graph_depth as graph
    from scripts.openbind.profiling import rerun
else:
    import graph_depth as graph
    import rerun

require = graph.require
read = graph.read
SIDES = ("baseline", "candidate")
KEYS = ("candidate-control", "candidate-index")
SMOKE = "profiling/repeat-uYiwwCXy/candidate/runs/compare-turbo-768-9452"
# Canonical JSON digest of group-index-768-smoke.json including all 40 rows.
PROOF = "af0f7282669dc984f908ed0e199107540083cbaf0be4a55db593434e5e928abc"
RANK = "e7711fb52b642092e66f4dd38656efadcdfd5378f98826b81b54b43cf8e87484"
PATCH = "9127bef7aff57f22a4b245e76a6fe209d9bad0766f9dc6f460a5eed926e88c26"
SOURCE = rerun.EXPERIMENTS["group-index"]
LOSS = rerun.EXPERIMENTS["stack-compile"]


def side(key):
    return SIDES[KEYS.index(key)]


def fields():
    return dict(
        case="stack-index-pair",
        jobs=[[side(key), key, "off"] for key in KEYS],
        stack_index_reference=SMOKE,
        stack_index_rank_sha256=RANK,
        index_patch_sha256=rerun.INDEX_PATCH,
        index_verifier_sha256=rerun.INDEX_VERIFIER,
        patch_sha256=PATCH,
        changes={SOURCE: list(rerun.INDEX_FILES)},
    )


def _shared(plan):
    """Validate the treatment before projecting to the frozen 9310 receiver schema.

    Only the projection is passed to the existing common dispatch validators.
    Source checks always use the actual two snapshots and their actual delta.
    """
    expected = fields()
    require(
        all(plan.get(k) == v for k, v in expected.items())
        and "receiver_loop" not in plan
        and plan["manifests"]["baseline/core"] == rerun.PHASE_CORE
        and plan["manifests"]["candidate/core"] == rerun.STACK_INDEX_CORE,
        "Unexpected timed indexing plan or source",
    )
    common = {k: v for k, v in plan.items() if k not in expected}
    common.update(
        case="receiver-pair",
        jobs=[
            ["candidate", key, "off"] for key in ("candidate-sync", "candidate-receive")
        ],
        patch_sha256=rerun.STACK_PLACEMENT_PATCH,
        changes={LOSS: [rerun.CHUNK_BASE, rerun.CHUNK_SOURCE]},
        manifests=plan["manifests"]
        | {
            "baseline/core": rerun.STACK_CONTROL_CORE,
            "candidate/core": rerun.PHASE_CORE,
        },
    )
    rerun.validate_receiver_pair(common)
    return common


def validate_plan(plan):
    _shared(plan)


def stage(root, plan):
    validate_plan(plan)
    graph.sources(root, plan)
    require(rerun.sha(root / "candidate.patch") == PATCH, "Changed indexing delta")
    for i, name in enumerate(SIDES):
        src = root / name / "src"
        base = src / "scripts/openbind"
        tools = base / "profiling"
        require(
            rerun.sha(src / LOSS) == rerun.CHUNK_SOURCE
            and rerun.sha(src / SOURCE) == rerun.INDEX_FILES[i]
            and rerun.sha(base / "dispatch.py") == rerun.STACK_HOOKS
            and rerun.sha(tools / "compile_chunk.py") == rerun.CHUNK_SHA256
            and rerun.sha(tools / "queue_thread.py") == rerun.RECEIVER_SHA256
            and rerun.sha(tools / "receive_rank.py") == rerun.RECEIVE_RANK_SHA256
            and rerun.sha(tools / "verify_group_index.py") == rerun.INDEX_VERIFIER
            and rerun.sha(tools / "stack_index_pair_rank.py") == RANK
            and not any(
                (tools / f).exists()
                for f in (
                    "phase_clock.py",
                    "bmm_rank.py",
                    "residual_fast.py",
                    "kernel_window.py",
                )
            ),
            "Wrong timing helpers or optimizer",
        )


def _proof(plan, folder, calls):
    from scripts.openbind.profiling import suite

    totals = suite.stack_index_proofs(plan, folder, calls)
    prefix = dict(first=201, last=205, ranks=8, matched=40, index=totals)
    require(read(folder / "prefix.json") == prefix, "Unexpected prefix proof")
    proof = dict(
        job=9452,
        crop=768,
        matches=40,
        index=totals,
        first_calls=calls[rerun.INDEX_CALL],
        per_rank=[read(folder / f"rank-{r}/index-checks.json") for r in range(8)],
        verifier_sha256=plan["index_verifier_sha256"],
        patch_sha256=plan["patch_sha256"],
        core_sha256=plan["manifests"]["candidate/core"],
    )
    encoded = json.dumps(proof, sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(hashlib.sha256(encoded.encode()).hexdigest() == PROOF, "Changed 9452 proof")


def _prefix_rank(folder, run, rank, reference, heights):
    from scripts.openbind.check_audit import FIELDS
    from scripts.openbind.profiling import verify_pair_grad

    evidence = folder / f"rank-{rank}"
    grad = read(evidence / "update-checks.json")
    verify_pair_grad.validate(grad, rank)
    chunk = read(run / f"chunk-{rank:05d}.json")
    require(
        (evidence / "prefix").read_text().strip() == "205"
        and all(row["crop"] == 768 for row in grad)
        and [row["height"] for row in chunk] == heights[rank][:5],
        "Unmatched 9452 gradients or compiled shapes",
    )
    path = run / f"metrics/rank-{rank:05d}.jsonl.partial"
    start, *events = map(json.loads, path.read_text().splitlines())
    rows = [row for row in events if row["event"] == "update"]
    require(
        not path.is_symlink()
        and len(rows) == 5
        and start["event"] == "start"
        and start["step"] == 200
        and start["world_size"] == 8
        and start["rank"] == rank
        and all(
            start[k] == reference[0][k]
            for k in (
                "precision",
                "matmul_precision",
                "diffusion_samples",
                "torch_version",
                "turbo_backend",
            )
        ),
        "Wrong smoke rank or runtime",
    )
    for step, row in enumerate(rows, 201):
        (sample,) = row["microbatches"]
        expected = reference[1][step][rank]
        require(
            row["step"] == step
            and row["rank"] == rank
            and row["finite"] is True
            and math.isfinite(row["grad_norm"])
            and math.isfinite(row["loss"])
            and row["lr"] == reference[4][step]
            and all(
                sample[k] == expected[k] for k in (*FIELDS, "recycles", "batch_idx")
            ),
            "Unmatched smoke draws or learning rate",
        )


def references(stage_path):
    """Check both frozen campaigns and return the private 9310 inputs."""
    from scripts.openbind.profiling import compare_runs, pair_layout, suite
    from scripts.openbind.profiling import stack_placement as stack

    archive = Path(stage_path) / rerun.PHASE_PROBE_REFERENCE
    _, reference, identity = stack.arm(archive.parents[2], 9310)
    run = Path(stage_path) / SMOKE
    root = run.parents[2]
    plan = read(root / "plan.json")
    rerun.validate_stack_index(plan)
    graph.sources(root, plan)
    ledger = (root / "submission/ids").read_text().splitlines()
    folder = compare_runs.attempt(root, "candidate", "candidate-smoke")
    require(
        ledger == ["candidate candidate-smoke 9452"]
        and rerun.sha(root / "candidate.patch") == rerun.STACK_INDEX_PATCH
        and re.fullmatch(r"turbo-768-markers\.[a-zA-Z0-9]+", folder.name)
        and not folder.is_symlink()
        and compare_runs.run_path(folder) == run == run.resolve()
        and (folder / "partial-verified").is_file()
        and (folder / "id").read_text().strip() == "9452"
        and (folder / "config").read_text().split()
        == ["turbo", "768", "markers", "202", "204", "205", "0"],
        "Unverified indexing smoke",
    )
    calls = read(run / "dispatch.json")
    suite.check_prefetch((folder / "job.log").read_text(errors="replace"), 8, 8)
    suite.check_hybrid(plan, "candidate", calls)
    suite.check_chunks(plan, "candidate", calls, run, smoke=True)
    _proof(plan, folder, calls)
    calls.pop(rerun.INDEX_CALL)
    require(
        calls == identity[2]
        and pair_layout.validate(read(folder / "rank-0/pair-layout.json"), 768)
        == calls[rerun.NORM_CALL],
        "Unmatched first-batch smoke dispatch",
    )
    for rank in range(8):
        _prefix_rank(folder, run, rank, reference, identity[3])
    return reference, identity


def _dispatch(plan, key, run):
    from scripts.openbind.profiling import suite

    common = _shared(plan)
    path = run / "dispatch.json"
    calls = read(path)
    indexed = side(key) == "candidate"
    require(
        not path.is_symlink()
        and all(type(n) is int and n >= 0 for n in calls.values())
        and (
            calls.get(rerun.INDEX_CALL) == 8
            if indexed
            else rerun.INDEX_CALL not in calls
        )
        and not any(path.is_symlink() for path in run.glob("chunk-*.json")),
        "Unexpected first-batch indexing or compiled evidence",
    )
    calls.pop(rerun.INDEX_CALL, None)
    suite.compiler_stats(run, 8, False)
    suite.check_hybrid(common, "candidate", calls)
    heights = suite.check_chunks(common, "candidate", calls, run)
    return calls, heights


def _replay(run):
    folder = run / "replay/epoch-00002"
    paths = [folder / f"rank-{r:05d}.pt" for r in range(8)]
    require(
        not folder.is_symlink()
        and not folder.parent.is_symlink()
        and sorted(folder.iterdir()) == paths
        and all(
            p.is_file() and not p.is_symlink() and p.stat().st_size > 0 for p in paths
        ),
        "Missing or unexpected replay files",
    )
    return [rerun.sha(p) for p in paths]


def _ledger(root, jobs):
    require(
        all(type(n) is int for n in jobs)
        and 9452 < jobs[0] < jobs[1]
        and (root / "submission/ids").read_text().splitlines()
        == [f"{side(key)} {key} {n}" for key, n in zip(KEYS, jobs, strict=True)]
        and not (root / "submission/profiles").exists(),
        "Expected two new jobs in control then indexed order",
    )


def _arm(root, plan, key, job, reference, identity, *, pending=None):
    from scripts.openbind.profiling import compare_runs, receiver_pair, suite
    from scripts.openbind.profiling import stack_placement as stack
    from scripts.openbind.summarize import compare

    folder = compare_runs.attempt(root, side(key), key)
    run = compare_runs.run_path(folder)
    host = (folder / "node").read_text().strip()
    require(
        folder.parent == root / side(key)
        and re.fullmatch(r"turbo-768-off\.[a-zA-Z0-9]+", folder.name)
        and not folder.is_symlink()
        and run == root / side(key) / "runs" / f"compare-turbo-768-{job}"
        and run.resolve() == run
        and host
        and host != "auto"
        and "," not in host
        and (
            (folder / "verified").is_file()
            if pending is None
            else pending == (run, folder)
        )
        and (folder / "id").read_text().strip() == str(job)
        and (folder / "config").read_text().split()
        == ["turbo", "768", "off", "232", "238", "400", "0"]
        and not any(folder.glob("rank-*/*-checks.json"))
        and not any(folder.glob("rank-*/prefix"))
        and not (folder / "prefix.json").exists(),
        "Unexpected or unverified timing attempt",
    )
    suite.check_prefetch((folder / "job.log").read_text(errors="replace"), 8, 8)
    calls, heights = _dispatch(plan, key, run)
    data = compare_runs.load_run(run)
    summary, samples, _, timed, _ = data
    config = stack.runner(root, plan, run, summary["provenance"])
    valid, seconds, checkpoint = stack.training(run, folder, data)
    matched = compare(data, reference)
    require(
        (config, valid, calls, heights) == identity
        and all(matched["input_matches"].values())
        and all(matched["provenance_matches"].values())
        and matched["lr_matches"]
        and (matched["speedup"] or matched["cross_node_ratio"]),
        "Run identity, draws, rates, dispatch or compiled heights differ from 9310",
    )
    count = sum(m["valid_tokens"] for step in timed for m in samples[step])
    rate = count / summary["timed_seconds"]
    sensors = stack.telemetry(root, plan, key, summary, rate, seconds)
    result = dict(
        job=job,
        first_index_calls=8 if key == KEYS[1] else 0,
        timed_valid_tokens=count,
        valid_tokens_per_second=rate,
        checkpoint=checkpoint,
        telemetry=sensors["telemetry"],
        power=sensors["power"],
        **{k: stack.number(summary[k]) for k in stack.CADENCE},
        **receiver_pair.resources(folder, True),
        **receiver_pair.tails(data),
    )
    return result, data, host, _replay(run)


def _comparison(control, indexed):
    from scripts.openbind.summarize import compare

    first, a, host, replay = control
    second, b, other, saved = indexed
    paired = compare(b, a)
    require(
        host == other
        and paired["same_rank_placement"]
        and paired["cross_node_ratio"] is None
        and (paired["speedup"] or 0) > 0
        and replay == saved,
        "Mismatched rank placement or endpoint replay",
    )
    deltas = {s: b[2][s] - v for s, v in a[2].items()}
    worst = max(deltas, key=lambda s: abs(deltas[s]))
    rank_gaps = [
        y["components"]["loss"] - x["components"]["loss"]
        for x, y in zip(a[1][worst], b[1][worst], strict=True)
    ]
    norm_gaps = [
        abs(x["grad_norm"] - y["grad_norm"])
        for s in deltas
        for x, y in zip(a[1][s], b[1][s], strict=True)
    ]
    require(
        abs(deltas[worst]) == paired["max_abs_mean_loss_delta"],
        "Loss comparison mismatch",
    )
    return dict(
        matched_samples=1600,
        matched_rank_heights=1600,
        compiled_calls_per_run=51200,
        graphs_per_rank=1,
        matched_replay_ranks=len(replay),
        lr_updates=len(a[4]),
        speedup=paired["speedup"],
        throughput_pct=100 * (paired["speedup"] - 1),
        seconds_saved_per_update=first["seconds_per_update"]
        - second["seconds_per_update"],
        p95_saved_s=first["p95_max_rank_seconds"] - second["p95_max_rank_seconds"],
        all_updates_saved_s=first["all_updates_seconds"]
        - second["all_updates_seconds"],
        mean_abs_mean_loss_delta=fmean(map(abs, deltas.values())),
        max_abs_mean_loss_delta=abs(deltas[worst]),
        worst_step=worst,
        worst_mean_loss_delta=deltas[worst],
        worst_step_largest_rank_delta=max(rank_gaps, key=abs),
        max_abs_rank_preclip_delta=max(norm_gaps),
        mean_abs_rank_preclip_delta=fmean(norm_gaps),
        mean_capped_norm_delta=second["preclip"]["mean_capped"]
        - first["preclip"]["mean_capped"],
    )


def extract(root, control_job, index_job, *, pending=None):
    root = Path(root).resolve()
    plan = read(root / "plan.json")
    stage(root, plan)
    jobs = (control_job, index_job)
    _ledger(root, jobs)
    reference, identity = references(root.parents[1])
    arms = []
    for key, job in zip(KEYS, jobs, strict=True):
        current = pending is not None and pending[2] == key
        arms.append(
            _arm(
                root,
                plan,
                key,
                job,
                reference,
                identity,
                pending=pending[:2] if current else None,
            )
        )
        if current and key == KEYS[0]:
            return
    return dict(
        reference_job=9310,
        smoke_job=9452,
        depth=8,
        crop=768,
        world_size=8,
        updates=200,
        timed_updates=180,
        control=arms[0][0],
        indexed=arms[1][0],
        comparison=_comparison(*arms),
    )


def postcheck(run, folder, key):
    root = folder.parents[1]
    require(folder.parent == root / side(key), "Unexpected worker role")
    jobs = [
        int(line.split()[-1])
        for line in (root / "submission/ids").read_text().splitlines()
    ]
    extract(root, *jobs, pending=(run, folder, key))


if __name__ == "__main__":
    try:
        if __package__:
            run, folder, key = sys.argv[1:]
            postcheck(Path(run), Path(folder), key)
        else:
            control, index = map(int, sys.argv[1:])
            print(json.dumps(extract(Path.cwd(), control, index), allow_nan=False))
    except Exception as err:
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"Timed index check failed in {name} at line {tb.tb_lineno}")
