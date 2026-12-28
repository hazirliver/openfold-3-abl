# ruff: noqa: E501
"""Compare complete rounds on the same allocation. Standard library only."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
from pathlib import Path
from statistics import fmean, median
from xml.sax.saxutils import escape

if __package__:
    from scripts.openbind.profiling.compare_runs import (
        attempt,
        clean_pair,
        load_run,
        require,
    )
    from scripts.openbind.profiling.quality import ARMS, PANEL, endpoint
else:
    from compare_runs import attempt, clean_pair, load_run, require
    from quality import ARMS, PANEL, endpoint

LABELS = dict(zip(ARMS, ("Native", "Triton", "cuEq", "Candidate"), strict=True))
COLORS = dict(zip(ARMS, ("#425671", "#157b80", "#7452aa", "#ca551a"), strict=True))


LABELS.update(turboatt="TPF attention", turbomul="TPF multiply", turbo="TPF both")
COLORS.update(turboatt="#996b04", turbomul="#416cd0", turbo="#ba235b")


def compiler_stats(directory, world, compiled):
    paths = sorted(directory.glob("compiler-*.json"))
    if not compiled:
        require(not paths, "Unexpected compiled run")
        return None
    require(
        paths == [directory / f"compiler-{r:05d}.json" for r in range(world)],
        "Missing compiler evidence",
    )
    calls = json.loads((directory / "dispatch.json").read_text())
    require(
        all(
            calls.get(k, 0) > 0
            for k in ("TriangleAttention", "TriangleMultiplicativeUpdate")
        ),
        "Missing compiled triangle calls",
    )
    stats = [json.loads(p.read_text()) for p in paths]
    for row in stats:
        require(
            all(
                row["20"][key] > 0 and row["200"][key] >= row["20"][key]
                for key in ("graphs", "kernels")
            ),
            "No generated kernels or graphs",
        )
    return stats


def expected_prefetch(plan, arm):
    if plan.get("shared_prefetch"):
        return plan["shared_prefetch"]
    if arm == "candidate" and plan.get("experiment", "").startswith("prefetch-"):
        return int(plan["experiment"].split("-")[1])
    return None


def check_prefetch(log, depth, world):
    matches = re.findall(
        rf"OF3_PREFETCH rank=([0-9]+) workers=1 depth={depth} persistent=False\b",
        log,
    )
    require(
        len(matches) == log.count("OF3_PREFETCH")
        and set(matches) == ({str(i) for i in range(world)} if depth else set()),
        "Missing or inconsistent prefetch markers",
    )


def check_loop_coverage(clip, avg, state, world):
    require(
        world in (8, 16)
        and 0 <= clip["rank"] < world
        and clip["parameters"] == avg["parameters"] == 4147
        and clip["elements"] == avg["elements"] == 368293788
        and clip["reset"] == 1
        and avg["reductions"] == 3
        and avg["samples"] == world
        and min(avg["zero"], avg["sparse"], avg["full"]) >= 0
        and avg["zero"] + avg["sparse"] + avg["full"] == 4147
        and state["fields"] == state["updated"] == 4890,
        "Incomplete optimizer coverage",
    )


def merge_loop_checks(clipping, averaging, ema):
    """Keep a single per-update receipt only after all three live checks pass."""
    require(len(clipping) == len(averaging) == len(ema) == 5, "Missing optimizer check")
    # run_pair.sh exports the requested ranks. The prefix audit independently
    # checks the saved receipts against the real trainer and CPU rank counts.
    world = int(os.getenv("OF3_AUDIT_RANKS", "8"))
    merged = []
    for step, (clip, avg, state) in enumerate(zip(clipping, averaging, ema), 201):
        for row in (clip, avg, state):
            require(
                all(type(x) is int for x in row.values())
                and row["rank"] == clip["rank"]
                and row["step"] == step
                and row["exact"] == 1,
                "Unmatched optimizer checks",
            )
        check_loop_coverage(clip, avg, state, world)
        merged.append({**clip, **avg, **state})
    return merged


def check_suffix(log, world):
    ranks = re.findall(
        r"OF3_CKPT_SUFFIX rank=([0-9]+) tokens=384 blocks=48 checkpointed=32 retained=16\b",
        log,
    )
    require(
        log.count("OF3_CKPT_SUFFIX") == world
        and sorted(map(int, ranks)) == list(range(world)),
        "Missing or inconsistent checkpoint markers",
    )


def check_graph_loop(plan, arm, calls):
    """Pin first-batch graph and clipping dispatch in both smoke and clean runs."""
    if plan.get("experiment") != "graph-loop" or arm != "candidate":
        return
    if __package__:
        from scripts.openbind.profiling import rerun
    else:
        import rerun

    graph = "openfold3.core.model.structure.diffusion_module:_TokenReplay.run"
    clip = "openfold3.core.utils.grad_manager:PerSampleGradManager._foreach_rescale"
    depth = plan.get("shared_prefetch")
    require(
        plan.get("shared_readinto") is True
        and rerun.reader_depth(plan["experiment"], depth)
        and plan.get("loader_sha256") == rerun.READER_LOADERS[depth]
        and plan.get("reader_sha256") == rerun.READER_SHA256
        and plan.get("turbo_runtime") == 8399
        and plan["candidate_backend"] == "cueq"
        and plan["crop"] == 384
        and {graph, clip}.issubset(plan.get("expected_calls", []))
        and calls.get(graph) == 20
        and calls.get(clip, 0) > 0,
        "Unexpected graph or gradient dispatch",
    )


def _valid_stack_layout(plan, arm, calls, *, smoke=None, reference=False):
    """Check placement and dispatch separately for probes and clean screens."""
    if __package__:
        from scripts.openbind.profiling import rerun
    else:
        import rerun

    if "stack_index_check" in plan or (
        plan.get("experiment") == "stack-compile"
        and (
            plan.get("manifests", {}).get("candidate/core") == rerun.STACK_INDEX_CORE
            or rerun.EXPERIMENTS["group-index"] in plan.get("changes", {})
            or rerun.INDEX_CALL in calls
        )
    ):
        rerun.validate_stack_index(plan)
        return (
            arm == "candidate"
            and smoke is not False
            and not reference
            and all(type(v) is int and v >= 0 for v in calls.values())
            and not calls.get(rerun.CLIP_CALL, 0)
            and calls.get(rerun.INDEX_CALL, 0) > 0
            and calls[rerun.INDEX_CALL] % 2 == 0
        )
    if "stack16" in plan or plan.get("case") == "candidate-scale":
        rerun.validate_stack16(plan)
        return (
            arm == "candidate"
            and (smoke is None or smoke == (plan["case"] == "candidate-smoke"))
            and all(type(v) is int and v >= 0 for v in calls.values())
            and not calls.get(rerun.CLIP_CALL, 0)
        )
    if plan.get("experiment") == "stack-loop":
        rerun.validate_stack_screen(plan)
        active = arm in ("turbo", "candidate")
        return (
            arm in ("native", "turbo", "candidate")
            and (smoke is None or smoke is False)
            and all(type(v) is int and v >= 0 for v in calls.values())
            and calls.get(rerun.PREP_CALL) == int(active)
            and calls.get(rerun.CHUNK_CALL) == 32 * int(active)
            and calls.get(rerun.NORM_CALL) == 492 * int(active)
            and calls.get(rerun.GRAD_CALL) == 468 * int(active)
            and calls.get(rerun.CLIP_CALL, 0) == int(arm == "candidate")
        )
    if plan.get("case") in (
        "receiver-pair",
        "bmm-pair",
        "residual-pair",
        "gate-pair",
        "stack-adds-pair",
        "stack-head-pair",
        "stack-joint-pair",
    ):
        if plan["case"] == "stack-joint-pair":
            from scripts.openbind.profiling import stack_joint_pair

            stack_joint_pair.validate_plan(plan)
        elif plan["case"] == "stack-head-pair":
            from scripts.openbind.profiling import stack_head_pair

            stack_head_pair.validate_plan(plan)
        elif plan["case"] == "stack-adds-pair":
            from scripts.openbind.profiling import stack_adds_pair

            stack_adds_pair.validate_plan(plan)
        elif plan["case"] == "bmm-pair":
            rerun.validate_bmm_pair(plan)
        elif plan["case"] == "gate-pair":
            rerun.validate_gate_pair(plan)
        elif plan["case"] == "residual-pair":
            rerun.validate_residual_pair(plan)
        else:
            rerun.validate_receiver_pair(plan)
        return (
            arm == "candidate"
            and not smoke
            and all(type(v) is int and v >= 0 for v in calls.values())
            and calls.get(rerun.CLIP_CALL, 0)
            == int(plan.get("receiver_loop", False) and not reference)
        )
    if "stack_loop" in plan or (
        plan.get("experiment") == "stack-compile"
        and (
            plan.get("manifests", {}).get("candidate/core") == rerun.STACK_LOOP_CORE
            or not rerun.STACK_LOOP_CHANGES.keys().isdisjoint(plan.get("changes", {}))
        )
    ):
        rerun.validate_stack_loop(plan)
        return (
            arm == "candidate"
            and smoke is not False
            and type(calls.get(rerun.CLIP_CALL)) is int
            and calls[rerun.CLIP_CALL] == 1
        )
    if plan.get("experiment") in rerun.CHUNK_TRIALS and plan.get("expected_calls") != [
        rerun.PREP_CALL,
        rerun.CHUNK_CALL,
    ]:
        return False
    if plan.get("case") == "candidate-phases":
        rerun.validate_phase_probe(plan)
        return arm == "candidate" and not smoke
    if plan.get("case") == "candidate-placement":
        rerun.validate_stack_placement(plan)
        return (
            arm == "candidate"
            and not smoke
            and all(type(v) is int and v >= 0 for v in calls.values())
            and calls.get(rerun.CLIP_CALL, 0) == 0
        )
    return (plan.get("nodes"), plan.get("per_node"), plan.get("train_seed")) == (
        1,
        8,
        42,
    )


def check_chunks(plan, arm, calls, directory, *, smoke=False, reference=False):
    loop = plan.get("experiment") == "stack-loop"
    stack = loop or plan.get("experiment") == "stack-compile"
    if not stack and plan.get("experiment") != "loss-compile":
        return
    if __package__:
        from scripts.openbind.profiling import compile_chunk, rerun
    else:
        import compile_chunk
        import rerun

    active = arm == "candidate" or (loop and arm == "turbo")
    hooks = rerun.STACK_HOOKS if stack else rerun.CHUNK_HOOKS
    require(
        plan["chunk_sha256"] == rerun.CHUNK_SHA256
        and plan["chunk_dispatch_sha256"] == (rerun.LOOP_STACK_HOOKS if loop else hooks)
        and _valid_stack_layout(plan, arm, calls, smoke=smoke, reference=reference)
        and plan["crop"] == 768
        and plan["candidate_backend"] == ("turbo" if stack else "cueq")
        and plan["shared_prefetch"] == 8
        and plan["turbo_runtime"] == 8399
        and calls.get(rerun.PREP_CALL, 0) == int(active)
        and calls.get(rerun.CHUNK_CALL, 0) == 32 * int(active),
        "Wrong compiled chunk dispatch or workload",
    )
    files = sorted(directory.glob("chunk-*.json"))
    ranks = 16 if plan.get("stack16") else 8
    require(
        files
        == [directory / f"chunk-{r:05d}.json" for r in range(ranks if active else 0)]
        and (
            not (loop or ranks == 16 or plan.get("stack_index_check"))
            or all(p.is_file() and not p.is_symlink() for p in files)
        ),
        "Unexpected compiled chunk rank coverage",
    )
    heights = [
        compile_chunk.validate(json.loads(path.read_bytes()), rank, smoke=smoke)
        for rank, path in enumerate(files)
    ]
    if (
        loop
        or plan.get("case")
        in (
            "receiver-pair",
            "bmm-pair",
            "residual-pair",
            "gate-pair",
            "stack-adds-pair",
            "stack-head-pair",
            "stack-joint-pair",
        )
        or ranks == 16
    ):
        return heights


def receiver_evidence(plan, directory, *, reference=False):
    """Check the optimizer variant before comparing shared calls and 1,600 heights."""
    if __package__:
        from scripts.openbind.profiling import rerun
    else:
        import rerun

    if plan.get("case") == "stack-joint-pair":
        from scripts.openbind.profiling import stack_joint_pair

        stack_joint_pair.validate_plan(plan)
    elif plan.get("case") == "stack-head-pair":
        from scripts.openbind.profiling import stack_head_pair

        stack_head_pair.validate_plan(plan)
    elif plan.get("case") == "stack-adds-pair":
        from scripts.openbind.profiling import stack_adds_pair

        stack_adds_pair.validate_plan(plan)
    elif plan.get("case") == "bmm-pair":
        rerun.validate_bmm_pair(plan)
    elif plan.get("case") == "gate-pair":
        rerun.validate_gate_pair(plan)
    elif plan.get("case") == "residual-pair":
        rerun.validate_residual_pair(plan)
    else:
        rerun.validate_receiver_pair(plan)
    dispatch = directory / "dispatch.json"
    require(
        not dispatch.is_symlink()
        and not any(p.is_symlink() for p in directory.glob("chunk-*.json")),
        "Linked receiver evidence",
    )
    calls = json.loads(dispatch.read_bytes())
    compiler_stats(directory, 8, False)
    check_hybrid(plan, "candidate", calls, reference=reference)
    heights = check_chunks(plan, "candidate", calls, directory, reference=reference)
    if plan.get("receiver_loop"):
        # The 9310 archive lacks this observer. Both timed arms must call it once.
        calls.pop(rerun.CLIP_CALL, None)
    return calls, heights


def stack_index_proofs(plan, attempt, calls):
    """Reconcile all five index checks per rank with rank-zero dispatch."""
    from scripts.openbind.profiling import rerun, verify_group_index

    rerun.validate_stack_index(plan)
    paths = [attempt / f"rank-{rank}/index-checks.json" for rank in range(8)]
    require(
        rerun.sha(Path(verify_group_index.__file__)) == plan["index_verifier_sha256"]
        and sorted(attempt.glob("rank-*/index-checks.json")) == paths
        and all(
            p.is_file() and not p.is_symlink() and not p.parent.is_symlink()
            for p in paths
        ),
        "Missing or unexpected indexing evidence",
    )
    totals = {}
    for rank, path in enumerate(paths):
        rows = json.loads(path.read_bytes())
        counts = verify_group_index.validate(rows, rank)
        if rank == 0:
            require(
                type(calls.get(rerun.INDEX_CALL)) is int
                and rows[0]["helpers"] == calls[rerun.INDEX_CALL],
                "Ordered group dispatch differs from the first rank-zero check",
            )
        for name, value in counts.items():
            totals[name] = totals.get(name, 0) + value
    require(totals["helpers"] > totals["fallbacks"], "Only stock splits ran")
    return totals


def bmm_proofs(plan, attempt):
    """Verify the forty rank-updates independently of the gradient receipts."""
    from scripts.openbind.profiling import bmm_pack_trial, check_bmm_pack, rerun

    rerun.validate_bmm_probe(plan)
    require(
        rerun.sha(Path(bmm_pack_trial.__file__)) == plan["bmm_trial_sha256"]
        and rerun.sha(Path(check_bmm_pack.__file__)) == plan["bmm_pack_sha256"],
        "Changed packing helpers",
    )
    return _kernel_proofs(attempt, "bmm", bmm_pack_trial.validate)


def head_proofs(plan, attempt):
    """Check the measured direct-store implementation on the complete prefix."""
    from scripts.openbind.profiling import rerun

    rerun.validate_head(plan)
    joint = "head_joint_sha256" in plan
    rerun.head_files(attempt.parent / "src/scripts/openbind/profiling", joint)
    if joint:
        from scripts.openbind.profiling import verify_head_joint as trial
    else:
        from scripts.openbind.profiling import verify_head_projection as trial
    rerun.head_files(Path(trial.__file__).parent, joint)
    proofs = _kernel_proofs(attempt, "head", trial.validate)
    for i, row in enumerate(proofs):
        trial.validate(row, crop=768, rank=i // 5, step=201 + i % 5)
    require(
        [p["recycles"] for p in proofs] == [1, 3, 1, 2, 1] * 8,
        "Unexpected projection replay schedule",
    )
    return proofs


def adds_proofs(plan, attempt):
    from scripts.openbind.profiling import rerun, verify_bias_adds

    rerun.validate_adds(plan)
    control = "adds_control_sha256" in plan
    rerun.adds_files(attempt.parent / "src/scripts/openbind/profiling", control)
    rerun.adds_files(Path(verify_bias_adds.__file__).parent, control)
    if control:
        from scripts.openbind.profiling import verify_adds_control

        validate = verify_adds_control.validate
    else:
        validate = verify_bias_adds.validate
    proofs = _kernel_proofs(attempt, "adds", validate)
    for i, row in enumerate(proofs):
        validate(row, crop=768, rank=i // 5, step=201 + i % 5)
    return proofs


def gate_trial_proofs(plan, attempt):
    from scripts.openbind.profiling import gate_trial, rerun

    rerun.validate_gate_trial(plan)
    rerun.check_gate_trial_files(attempt.parent / "src/scripts/openbind/profiling")
    require(
        rerun.sha(Path(gate_trial.__file__)) == plan["gate_trial_sha256"],
        "Changed gate trial validator",
    )
    proofs = _kernel_proofs(attempt, "gate-parity", gate_trial.validate)
    require(
        [p["recycles"] for p in proofs] == [1, 3, 1, 2, 1] * 8,
        "Wrong gate replay schedule",
    )
    return proofs


def gate_proofs(plan, attempt):
    """Observe layout deviations without classifying them as eligible for fusion."""
    from scripts.openbind.profiling import gate_observer, rerun

    rerun.validate_gate_probe(plan)
    require(
        rerun.sha(Path(gate_observer.__file__)) == plan["gate_observer_sha256"],
        "Changed gate observer",
    )
    proofs = _kernel_proofs(attempt, "gate", gate_observer.validate)
    require(
        [p["recycles"] for p in proofs] == [1, 3, 1, 2, 1] * 8
        and all(p["device"] == "cuda" for p in proofs),
        "Unexpected gate schedule or device",
    )
    return proofs


def aux_overlap_proofs(plan, attempt):
    from scripts.openbind.profiling import rerun
    from scripts.openbind.profiling import verify_aux_overlap as trial

    rerun.validate_aux_overlap(plan)
    rerun.aux_overlap_file(attempt.parent / "src/scripts/openbind/profiling")
    rerun.aux_overlap_file(Path(trial.__file__).parent)
    proofs = _kernel_proofs(attempt, "overlap", trial.validate)
    for i, row in enumerate(proofs):
        trial.validate(row, crop=768, rank=i // 5, step=201 + i % 5)
    return proofs


def tpf_joint_proofs(plan, attempt):
    """Check the shared binary receipt and each live forward and backward."""
    from scripts.openbind.profiling import (
        hopper_checks,
        rerun,
        tpf_joint_build,
        tpf_joint_route,
    )

    rerun.validate_tpf_joint(plan)
    path = attempt / "joint-build.json"
    require(path.is_file() and not path.is_symlink(), "Missing joint CUDA build")
    tpf_joint_build.validate(
        json.loads(path.read_bytes(), object_pairs_hook=hopper_checks.unique),
        plan["tpf_joint_text"],
    )
    proofs = _kernel_proofs(attempt, "joint", tpf_joint_route.validate)
    require(
        [p["recycles"] for p in proofs] == [1, 3, 1, 2, 1] * 8,
        "Wrong joint attention schedule",
    )
    return proofs


def slot_proofs(plan, attempt):
    from scripts.openbind.profiling import rerun, tpf_slot_observer

    rerun.validate_slot_probe(plan)
    require(
        rerun.sha(Path(tpf_slot_observer.__file__)) == plan["slot_observer_sha256"],
        "Changed attention observer",
    )
    validate = tpf_slot_observer.validate
    if "slot_inputs_sha256" in plan:
        from scripts.openbind.profiling import tpf_slot_inputs

        require(
            rerun.sha(Path(tpf_slot_inputs.__file__)) == plan["slot_inputs_sha256"],
            "Changed packed input observer",
        )
        validate = tpf_slot_inputs.validate
    proofs = _kernel_proofs(attempt, "slot", validate)
    require(
        [proof["recycles"] for proof in proofs] == [1, 3, 1, 2, 1] * 8,
        "Wrong attention replay schedule",
    )
    return proofs


def slot_window_proofs(plan, attempt, run):
    """Validate all 352 attention and reduction records. Includes warmup."""
    from scripts.openbind.profiling import rerun, slot_collectives, tpf_slot_observer

    rerun.validate_phase_probe(plan)
    files = [attempt / f"rank-{r}/slot-window-checks.json" for r in range(8)]
    require(
        rerun.sha(Path(tpf_slot_observer.__file__)) == plan["slot_window_sha256"]
        and rerun.sha(Path(slot_collectives.__file__))
        == plan["slot_collectives_sha256"]
        and not attempt.is_symlink()
        and sorted(attempt.glob("rank-*/slot-*.json")) == files
        and all(
            f.is_file() and not f.is_symlink() and not f.parent.is_symlink()
            for f in files
        ),
        "Missing or changed memory diagnostics",
    )
    ranks = []
    for rank, path in enumerate(files):
        rows = json.loads(path.read_bytes())
        metrics = run / "metrics" / f"rank-{rank:05d}.jsonl.partial"
        updates = [
            m
            for m in map(json.loads, metrics.read_bytes().splitlines())
            if m["event"] == "update"
        ]
        require(
            not metrics.is_symlink()
            and type(rows) is list
            and len(rows) == len(updates) == 44,
            "Missing slot window steps",
        )
        checks, reductions = [], []
        for step, (row, update) in enumerate(zip(rows, updates, strict=True), 201):
            require(
                type(row) is dict
                and row.keys() == {"rank", "step", "proof", "collectives"}
                and type(row["rank"]) is type(row["step"]) is int
                and row["rank"] == rank == update["rank"]
                and row["step"] == step == update["step"]
                and len(update["microbatches"]) == 1,
                "Mismatched rank or step for memory observations",
            )
            check = tpf_slot_observer.validate(row["proof"])
            collective = slot_collectives.validate(row["collectives"])
            require(
                check["recycles"] == update["microbatches"][0]["recycles"]
                and check["total_bytes"] == collective["total_bytes"]
                and all(
                    collective[key] <= check[key] <= update[key]
                    for key in ("peak_allocated_bytes", "peak_reserved_bytes")
                ),
                "Memory observations disagree with logged update",
            )
            checks.append(check)
            reductions.append(collective)
        ranks.append(
            dict(
                rank=rank,
                updates=len(rows),
                retained_bytes=max(c["retained_bytes"] for c in checks),
                verified_slots=sum(c["verified_outputs"] for c in checks),
                rng_checks=sum(c["rng_checks"] for c in checks),
                reductions=sum(c["reductions"] for c in reductions),
                attention_samples=sum(c["memory_samples"] for c in checks),
                reduction_samples=sum(c["memory_samples"] for c in reductions),
                min_free_bytes=min(c["min_free_bytes"] for c in checks),
                min_reduction_free_bytes=min(c["min_free_bytes"] for c in reductions),
                min_flat_free_bytes=min(
                    c[f"sum3_{edge}_free_bytes"]
                    for c in reductions
                    for edge in ("pre", "post")
                ),
                peak_allocated_bytes=max(c["peak_allocated_bytes"] for c in checks),
                peak_reserved_bytes=max(c["peak_reserved_bytes"] for c in checks),
                retries=sum(c["alloc_retries"] for c in checks + reductions),
                ooms=sum(c["ooms"] for c in checks + reductions),
                input_checks=sum(c["input_content_checks"] for c in checks),
            )
        )
    return ranks


def residual_proofs(plan, attempt):
    from scripts.openbind.profiling import rerun, residual_trial

    rerun.validate_residual_probe(plan)
    trial = Path(residual_trial.__file__)
    require(
        rerun.sha(trial) == plan["residual_trial_sha256"]
        and rerun.sha(trial.with_name("residual_bf16.py"))
        == plan["residual_bf16_sha256"],
        "Changed residual helpers",
    )
    proofs = _kernel_proofs(attempt, "residual", residual_trial.validate)
    require(
        [proof["recycles"] for proof in proofs] == [1, 3, 1, 2, 1] * 8,
        "Wrong residual recycle schedule",
    )
    return proofs


def _kernel_proofs(attempt, name, validate):
    files = [attempt / f"rank-{r}/{name}-checks.json" for r in range(8)]
    require(
        not attempt.is_symlink()
        and sorted(attempt.glob("rank-*/bmm-*.json"))
        + sorted(attempt.glob("rank-*/residual-*.json"))
        + sorted(attempt.glob("rank-*/gate-*.json"))
        + sorted(attempt.glob("rank-*/adds-*.json"))
        + sorted(attempt.glob("rank-*/head-*.json"))
        + sorted(attempt.glob("rank-*/slot-*.json"))
        + sorted(attempt.glob("rank-*/joint-*.json"))
        + sorted(attempt.glob("rank-*/overlap-*.json"))
        == files
        and all(
            p.is_file() and not p.is_symlink() and not p.parent.is_symlink()
            for p in files
        ),
        "Missing or changed kernel receipts",
    )
    proofs = []
    for rank, file in enumerate(files):
        rows = json.loads(file.read_bytes())
        require(type(rows) is list and len(rows) == 5, "Wrong kernel check window")
        for step, row in enumerate(rows, 201):
            require(
                type(row) is dict
                and set(row) == {"step", "rank", "proof"}
                and type(row["step"]) is type(row["rank"]) is int
                and (row["step"], row["rank"]) == (step, rank),
                "Wrong kernel check step or rank",
            )
            proofs.append(validate(row["proof"], crop=768))
    return proofs


def stack_chunk_coverage(heights):
    """Compare every [rank][update] after validating each compiled receipt."""
    require(
        heights.keys() == {"native", "turbo", "candidate"}
        and heights["native"] == []
        and heights["turbo"] == heights["candidate"]
        and len(heights["turbo"]) == 8
        and all(len(rank) == 200 for rank in heights["turbo"]),
        "Mismatched stack-loop compiled heights or rank coverage",
    )
    # compile_chunk.validate requires 32 calls and one graph at every step.
    ordered = heights["turbo"]
    updates = sum(map(len, ordered))
    return dict(
        rank_updates=updates,
        compiled_calls=32 * updates,
        graphs_per_rank=1,
        heights_sha256=hashlib.sha256(json.dumps(ordered).encode()).hexdigest(),
    )


def check_hybrid(plan, arm, calls, *, reference=False):
    stack = plan.get("experiment") in ("stack-compile", "stack-loop")
    norm = stack or plan.get("experiment") in ("pair-norm", "pair-bf16", "pair-grad")
    bias = plan.get("experiment") in ("bias-copy", "bias-sdpa")
    if norm or bias:
        if __package__:
            from scripts.openbind.profiling import rerun
        else:
            import rerun

    if bias:
        name = plan["experiment"]
        call, digest, observer = rerun.BIAS_ROUTES[name]
        other = rerun.BIAS_CALL if call == rerun.SDPA_CALL else rerun.SDPA_CALL
        require(
            plan.get("expected_calls") == [call]
            and plan.get(name.replace("-", "_") + "_sha256") == digest
            and plan.get("bias_observer_sha256") == observer
            and plan.get("hybrid_sha256") == rerun.HYBRID_SHA256
            and plan.get("shared_prefetch") == 8
            and plan.get("loader_sha256") == rerun.READER_LOADERS[8]
            and not plan.get("shared_readinto")
            and plan.get("turbo_runtime") == 8399
            and plan.get("crop") == 768
            and (plan.get("nodes"), plan.get("per_node"), plan.get("train_seed"))
            == (1, 8, 42)
            and calls.get(other, 0) == 0
            and calls.get(call, 0) == (48 if arm == "candidate" else 0),
            "Unexpected broadcast bias dispatch",
        )
    if norm:
        variant = (
            rerun.GRAD_CALL if stack else rerun.BF16_CALLS.get(plan.get("experiment"))
        )
        active = arm == "candidate" or (stack and arm == "turbo")
        if stack:
            require(
                arm in ("native", "turbo", "candidate")
                and plan.get("stack_norm_sha256") == rerun.STACK_NORM
                and not plan.get("shared_readinto")
                and not plan.get("compile_triangles")
                and type(calls.get(rerun.NORM_CALL)) is int
                and type(calls.get(rerun.GRAD_CALL)) is int
                and (
                    arm != "native"
                    or not any(
                        value
                        for key, value in calls.items()
                        if key.startswith(("turbo_", "_cueq_triangle_"))
                    )
                ),
                "Missing shared normalization observations",
            )
        for key in rerun.BF16_CALLS.values():
            require(
                (key in plan.get("expected_calls", []))
                == (not stack and variant == key)
                and calls.get(key, 0) == (468 if key == variant and active else 0),
                "Unexpected BF16 normalization route",
            )
        require(
            plan.get("direct_sha256") == (rerun.DIRECT_SHA256 if variant else None)
            and plan.get("grad_sha256")
            == (rerun.GRAD_SHA256 if variant == rerun.GRAD_CALL else None)
            and plan.get("hybrid_sha256") == rerun.HYBRID_SHA256
            and plan.get("norm_sha256") == rerun.NORM_SHA256
            and plan.get("shared_prefetch") == 8
            and plan.get("loader_sha256") == rerun.READER_LOADERS[8]
            and plan.get("turbo_runtime") == 8399
            and plan.get("crop") in rerun.NORM_REFERENCES
            and _valid_stack_layout(plan, arm, calls, reference=reference)
            and (stack or rerun.NORM_CALL in plan.get("expected_calls", []))
            # The seed-42 prefix has 164 width-128 blocks including recomputation.
            and calls.get(rerun.NORM_CALL, 0) == (492 if active else 0),
            "Unexpected pair normalization dispatch",
        )
    if (norm or bias) and arm in ("candidate", "turbo"):
        require(
            calls.get("turbo_attention") == calls.get("turbo_trimul") == 360
            and calls.get("turbo_trimul_fallback") == 16,
            "Expected the original hybrid control",
        )
    if (not (norm or bias) and plan.get("experiment") != "hybrid-attn") or arm not in (
        "candidate",
        "turbo",
    ):
        return
    hybrid = norm or bias or arm == "candidate"
    require(
        plan["candidate_backend"] == "turbo"
        and calls.get("turbo_attention", 0) > 0
        and calls.get("turbo_trimul", 0) > 0
        and calls.get("_cueq_triangle_mult", 0) == 0
        and calls.get("_cueq_triangle_attn", 0) == (16 if hybrid else 0)
        and calls.get("turbo_attention_fallback", 0) == (0 if hybrid else 16),
        "Unexpected confidence attention dispatch",
    )


def timings(root, plan):
    if plan.get("experiment") == "stack-loop":
        if __package__:
            from scripts.openbind.profiling import rerun
        else:
            import rerun

        rerun.validate_stack_screen(plan)
    data = {arm: [] for arm in plan.get("arms", ARMS)}
    world = plan.get("nodes", 1) * plan.get("per_node", 8)
    anchor = None
    for i in range(1, plan["pairs"] + 1):
        heights = {}
        for arm in data:
            directory = endpoint(root, arm, i)
            depth = expected_prefetch(plan, arm)
            suffix = plan.get("experiment") == "ckpt-suffix"
            if expected_prefetch(plan, "candidate") or suffix:
                side = "candidate" if arm == "candidate" else "baseline"
                log = attempt(root, side, f"{arm}-{i}") / "job.log"
                text = log.read_text(errors="replace")
                check_prefetch(text, depth, world)
                if suffix:
                    check_suffix(text, world if arm == "candidate" else 0)
            run = load_run(directory)
            summary, samples, losses, timed, _ = run
            backend = plan["candidate_backend"] if arm == "candidate" else arm
            calls = json.loads((directory / "dispatch.json").read_text())
            heights[arm] = check_chunks(plan, arm, calls, directory)
            check_hybrid(plan, arm, calls)
            check_graph_loop(plan, arm, calls)
            if arm == "candidate":
                for key in plan.get("expected_calls", []):
                    require(calls.get(key, 0) > 0, f"Missing candidate call {key}")
            flags = summary["requested_backends"]
            turbo = backend if backend.startswith("turbo") else None
            require(
                summary.get("turbo_backend") == turbo, "Wrong TurboPairFormer route"
            )
            expected = (
                {f"use_{backend}_triangle_kernels"}
                if backend in ("triton", "cueq")
                else set()
            )
            require({k for k, v in flags.items() if v} == expected, "Wrong backend")
            require(
                summary["start_step"] == 200
                and summary["end_step"] == 400
                and set(losses) == set(range(201, 401)),
                "Incomplete continuation",
            )
            require(
                all(
                    len(batch) == world
                    and all(s["tokens"] == plan["crop"] for s in batch)
                    for batch in samples.values()
                ),
                "Unexpected crop or batch",
            )
            if arm == "native":
                native = run
                if anchor is None:
                    anchor = run
                clean_pair(anchor, native, world)
            pair = clean_pair(native, run, world)
            values = [losses[s] for s in sorted(losses)]
            require(all(map(math.isfinite, values)), "Non-finite loss")
            data[arm].append(
                dict(
                    compiler=compiler_stats(
                        directory,
                        world,
                        arm == "candidate" and plan.get("compile_triangles"),
                    ),
                    first=summary["first_update_seconds"],
                    warmup=summary["warmup_seconds"],
                    total=summary["all_updates_seconds"],
                    seconds=summary["seconds_per_update"],
                    speed=1 + pair["throughput_pct"] / 100,
                    tokens=sum(s["valid_tokens"] for t in timed for s in samples[t])
                    / summary["timed_seconds"],
                    peak=summary["peak_allocated_bytes"] / 2**30,
                    loss=values,
                    max_loss_delta=pair["max_loss_delta"],
                    grad_norm=summary["mean_preclip_grad_norm"],
                    checkpoint=json.loads((directory / "verified.json").read_text())[
                        "sha256"
                    ],
                    dispatch=calls,
                    **({"prefetch": depth} if depth else {}),
                    **(
                        {"retained_blocks": 16 if arm == "candidate" else 0}
                        if suffix
                        else {}
                    ),
                )
            )
        if plan.get("experiment") == "stack-loop":
            coverage = stack_chunk_coverage(heights)
            for arm in ("turbo", "candidate"):
                data[arm][-1]["chunk_coverage"] = coverage.copy()
    return data


def check_loss_deltas(data):
    for arm, rounds in data.items():
        for i, row in enumerate(rounds):
            paired = data["native"][i]["loss"]
            require(
                len(paired) == len(row["loss"]) == 200
                and all(map(math.isfinite, row["loss"])),
                "Invalid training losses",
            )
            expected = max(abs(a - b) for a, b in zip(paired, row["loss"], strict=True))
            require(
                math.isclose(expected, row["max_loss_delta"], abs_tol=1e-12),
                f"Wrong maximum loss delta for {arm} round {i + 1}",
            )


def interval(diffs):
    rng = random.Random(42)
    means = sorted(fmean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
    return [means[49], means[1949]]


def quality(root, plan, data):
    """Average seeds within target before computing paired target deltas."""
    scores = {arm: {} for arm in data}
    common = None
    for arm in data:
        for seed in plan["seeds"]:
            r = json.loads(
                (root / "quality" / arm / str(seed) / "scores.json").read_text()
            )
            require(
                (r["arm"], r["seed"], r["checkpoint"])
                == (arm, seed, data[arm][0]["checkpoint"]),
                "Wrong endpoint",
            )
            rows = r["targets"]
            require(
                rows.keys() == PANEL
                and all({"gdt_ts", "rmsd"} <= row.keys() for row in rows.values()),
                "Incomplete panel",
            )
            weights = r["weights"]
            signature = (
                weights,
                r["dataset"],
                r["torch"],
                {k: set(v) for k, v in rows.items()},
            )
            if common is None:
                common = signature
            require(signature == common, "Unmatched evaluator or eligible metrics")
            for target, row in rows.items():
                for key, val in row.items():
                    require(math.isfinite(val), "Invalid measurement")
                    scores[arm].setdefault(key, {}).setdefault(target, []).append(val)
    result = {}
    for key in sorted(scores["native"]):
        targets = sorted(scores["native"][key])
        avg = {a: [fmean(scores[a][key][t]) for t in targets] for a in data}
        result[key] = {"targets": targets, "arms": {}}
        for arm, vals in avg.items():
            diff = [x - y for x, y in zip(vals, avg["native"], strict=True)]
            result[key]["arms"][arm] = dict(
                mean=fmean(vals),
                delta=fmean(diff),
                ci95=interval(diff) if len(diff) > 1 else None,
            )
    eligible = {k: w for k, w in weights.items() if k in result}
    require(sum(eligible.values()) > 0, "No selection metrics")
    overall = {
        a: fmean(
            [result[k]["arms"][a]["mean"] for k in eligible],
            weights=list(eligible.values()),
        )
        for a in data
    }
    return dict(metrics=result, selection=overall, weights=eligible)


def bars(path, title, sections, arms, labels=LABELS):
    height = 70 + len(sections) * (52 + 30 * len(arms))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 {height}" width="920" height="{height}">',
        '<rect width="100%" height="100%" fill="#f5f7fb"/><g font-family="sans-serif" fill="#1a2e46" font-size="16">',
    ]

    def label(x, y, value, size=16):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}">{escape(value)}</text>')

    label(24, 36, title, 23)
    y = 71
    for name, values in sections:
        label(24, y, name, 18)
        scale = 580 / max(max(values.values()), 1e-12)
        for arm in arms:
            y += 30
            label(32, y, labels[arm])
            v = values[arm]
            parts.append(
                f'<rect x="158" y="{y - 15}" height="18" rx="3" width="{max(0, v) * scale:.2f}" fill="{COLORS[arm]}"/>'
            )
            label(756, y, f"{v:.5g}")
        y += 52
    path.write_text("\n".join(parts + ["</g></svg>"]))


def loss_plot(path, data, labels=LABELS):
    # Ten-update block means keep the four curves readable.
    series = {
        a: [
            fmean(x for row in rows for x in row["loss"][i : i + 10])
            for i in range(0, 200, 10)
        ]
        for a, rows in data.items()
    }
    low = min(map(min, series.values()))
    high = max(map(max, series.values()))
    span = max(high - low, 1e-6)
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 380" width="920" height="380">',
        '<rect width="100%" height="100%" fill="#f5f7fb"/><g font-family="sans-serif" fill="#1a2e46">',
        '<text x="22" y="32" font-size="21">Training loss · ten-update means across rounds</text>',
    ]
    for i in range(5):
        y = 90 + 60 * i
        lines.append(
            f'<path d="M90 {y}H890" stroke="#d0d9e2"/><text x="16" y="{y + 5}">{high - span * i / 4:.4f}</text>'
        )
    for i in (0, 4, 9, 14, 19):
        lines.append(f'<text x="{75 + i * 42}" y="358">{210 + i * 10}</text>')
    for i, (arm, series_values) in enumerate(series.items()):
        points = " ".join(
            f"{90 + j * 42},{90 + 240 * (high - x) / span:.2f}"
            for j, x in enumerate(series_values)
        )
        lines.append(
            f'<text x="{30 + i * (880 // len(data))}" y="64" font-size="14" fill="{COLORS[arm]}">{labels[arm]}</text><polyline fill="none" stroke="{COLORS[arm]}" stroke-width="2.5" points="{points}"/>'
        )
    path.write_text("\n".join(lines + ["</g></svg>"]))


def html_report(root, lines, filename="comparison.html"):
    """Render only the report's small set of Markdown constructs."""
    body = [
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>OpenFold3 comparison</title><style>body{margin:3% auto;max-width:950px;font:16px/1.5 system-ui;color:#1a2e46;overflow-wrap:anywhere;padding:0 1em}svg{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:.45em;text-align:right;border-bottom:1px solid #cbd5e1}td:first-child,th:first-child{text-align:left}th{background:#e7edf4}tr:nth-child(4n+1){background:#f5f7fb}div{overflow:auto}</style>",
    ]
    table = False
    for line in [*lines, ""]:
        if table and not line.startswith("|"):
            body.append("</table></div>")
            table = False
        if line.startswith("|---"):
            continue
        if line.startswith("|"):
            tag = "td" if table else "th"
            if not table:
                body.append("<div><table>")
                table = True
            body.append(
                "<tr>"
                + "".join(
                    f"<{tag}>{escape(cell.strip())}</{tag}>"
                    for cell in line.strip("|").split("|")
                )
                + "</tr>"
            )
        elif line.startswith("!["):
            body.append((root / line.split("](")[1][:-1]).read_text())
        elif line:
            tag = (
                "h1"
                if line.startswith("# ")
                else "h2"
                if line.startswith("## ")
                else "p"
            )
            body.append(
                f"<{tag}>{escape(line.lstrip('# ').replace(chr(96), ''))}</{tag}>"
            )
    (root / filename).write_text("\n".join(body))


def historical(panel, dest):
    groups = []
    for block in "ABC":
        rows = [json.loads((panel / f"{block}{i}.json").read_text()) for i in (1, 2, 3)]
        require(
            all(r["crop"] == 384 and r["mode"] == "off" for r in rows), "Wrong control"
        )
        groups.append({r["backend"]: r for r in rows})
    arms = ARMS[:-1]

    def med(key):
        return {a: median(g[a][key] for g in groups) for a in arms}

    speed = {
        a: median(g["native"]["timed_seconds"] / g[a]["timed_seconds"] for g in groups)
        for a in arms
    }
    bars(
        dest,
        "Recorded controls   /   384 tokens   /   3 rounds   /   8 × H100",
        [
            ("Paired throughput relative to native · higher is better", speed),
            ("Seconds per update · lower is better", med("seconds_per_update")),
            ("Valid tokens per second · higher is better", med("tokens_per_second")),
            ("Peak allocation per GPU in GiB · lower is better", med("peak")),
        ],
        arms,
    )


def candidate_label(plan):
    name = plan.get("name", "")
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,13}", name):
        return name
    return "torch.compile" if plan.get("compile_triangles") else "Candidate"


def arm_labels(plan):
    labels = dict(LABELS, candidate=candidate_label(plan))
    if plan.get("experiment") in (
        "pair-norm",
        "pair-bf16",
        "pair-grad",
        "bias-copy",
        "bias-sdpa",
    ):
        labels["turbo"] = "Hybrid attention"
    if plan.get("experiment") == "stack-compile":
        labels.update(
            turbo="Hybrid + ordered BF16",
            candidate="Hybrid + ordered BF16 + compiled loss",
        )
    if plan.get("experiment") == "stack-loop":
        labels.update(turbo="Compiled stack", candidate="Grad + EMA")
    return labels


def head_to_head(root, data, q, labels):
    """Ratios use the same round for both sides, including reversed schedules."""
    lines = [
        "",
        "## Candidate versus each implementation",
        "",
        "Higher throughput favors the candidate. Negative memory deltas mean it allocated less. Speed and memory use medians of paired rounds. Quality uses round 1 only. Four targets are a smoke check.",
        "",
        "| Compared with | Throughput change | Peak GiB change | Selection score change |",
        "|---|---:|---:|---:|",
    ]
    with (root / "candidate.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "candidate",
                "reference",
                "throughput_change_pct",
                "peak_gib_delta",
                "selection_delta",
            ]
        )
        for arm, rows in data.items():
            if arm == "candidate":
                continue
            pairs = list(zip(data["candidate"], rows, strict=True))
            speed = median(r["seconds"] / c["seconds"] - 1 for c, r in pairs)
            peak = median(c["peak"] - r["peak"] for c, r in pairs)
            score = q["selection"]["candidate"] - q["selection"][arm] if q else None
            value = f"{score:+.5f}" if q else "pending"
            lines.append(f"| {labels[arm]} | {speed:+.2%} | {peak:+.3f} | {value} |")
            writer.writerow([labels["candidate"], arm, speed * 100, peak, score])
    return lines


def curve_hashes(root, plan):
    files = ["steps.csv"]
    for _, key, _ in plan.get("profiles", []):
        for node in range(plan["nodes"]):
            files.append(f"views/{key}-{node * plan['per_node']}.json")
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files
    }


def report(root, plan, data, q=None):
    labels = arm_labels(plan)

    def med(key):
        return {a: median(r[key] for r in rows) for a, rows in data.items()}

    sections = [
        ("Paired throughput relative to native · higher is better", med("speed")),
        ("Seconds per update · lower is better", med("seconds")),
        ("Valid tokens per second · higher is better", med("tokens")),
        ("Peak allocation per GPU in GiB · lower is better", med("peak")),
    ]
    bars(
        root / "performance.svg",
        f"OpenFold3   /   {plan['crop']} tokens   /   {plan['pairs']} round(s)   /   {plan.get('nodes', 1)} × {plan.get('per_node', 8)} H100",
        sections,
        data,
        labels,
    )
    loss_plot(root / "loss.svg", data, labels)
    lines = [
        f"# OpenFold3 · {plan['crop']} tokens · {plan.get('nodes', 1)}×{plan.get('per_node', 8)} H100 · {plan['pairs']} matched round(s)",
        "",
        f"Native reference `{plan['reference']}`. Candidate uses {plan['candidate_backend']} dispatch. Updates 221–400 include input waits. Ratios use matched rounds. A single round is exploratory.",
        "",
        "![Performance](performance.svg)",
        "",
        "| Arm | Round | s/update | Speed vs native | Tokens/s | Peak GiB | Max loss gap | Mean gradient norm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, rows in data.items():
        for i, r in enumerate(rows, 1):
            lines.append(
                f"| {labels[a]} | {i} | {r['seconds']:.4f} | {r['speed']:.4f}× | {r['tokens']:.1f} | {r['peak']:.2f} | {r['max_loss_delta']:.5g} | {r['grad_norm']:.4g} |"
            )
    if plan.get("shared_prefetch"):
        lines[2] += (
            f" All arms use ordered prefetch depth {plan['shared_prefetch']} verified on every rank."
        )
    if plan.get("shared_readinto"):
        lines[2] += " All arms use the same bounded archive reader."
    if plan.get("experiment") == "stack-loop":
        coverage = data["candidate"][0]["chunk_coverage"]
        lines[2] += (
            " Both TurboPairFormer arms use the same hybrid attention, ordered BF16"
            " normalization and compiled loss. The candidate batches gradient and EMA updates."
            f" Chunk heights matched for all {coverage['rank_updates']:,} rank and update pairs,"
            f" with {coverage['compiled_calls']:,} compiled calls each and one graph per rank."
        )
    lines[3:3] = head_to_head(root, data, q, labels)
    if plan.get("name") or plan.get("compile_triangles") or plan.get("expected_calls"):
        lines += [
            "",
            "## Candidate evidence",
            "",
            f"Candidate {labels['candidate']} · {len(plan['changes'])} changed files. The JSON plan contains before and after SHA-256 hashes.",
            "",
        ]
        lines.extend(f"Changed file `{path}`" for path in plan["changes"])
        for key in plan.get("expected_calls", []):
            counts = [r["dispatch"][key] for r in data["candidate"]]
            lines += [
                "",
                f"First-batch calls to {key} on rank zero by round were {counts}.",
            ]
    if plan.get("compile_triangles"):
        lines += [
            "",
            "## Native triangle forwards with torch.compile",
            "",
            "Default Inductor settings on attention and multiplication only. Cold times include compilation and normal training. Timed updates include any later compilation. Counts show the range across ranks after 20 updates and the maximum additional graphs through update 200.",
            "",
            "| Arm | Round | First update s | First 20 s | All 200 s | Graphs | Generated kernels | Later graphs |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm, rows in data.items():
            for i, r in enumerate(rows, 1):
                stats = r["compiler"]
                parts = []
                for key in ("graphs", "kernels"):
                    vals = [s["20"][key] for s in stats or []]
                    parts.append(f"{min(vals)}–{max(vals)}" if vals else "–")
                extra = max(
                    (s["200"]["graphs"] - s["20"]["graphs"] for s in stats or []),
                    default="–",
                )
                lines.append(
                    f"| {labels[arm]} | {i} | {r['first']:.2f} | {r['warmup']:.2f} | {r['total']:.2f} | {parts[0]} | {parts[1]} | {extra} |"
                )
    lines += ["", "![Loss](loss.svg)", "", "## Checkpoint quality", ""]
    if "turbo_runtime" in plan and (
        not plan.get("screen") or plan["candidate_backend"].startswith("turbo")
    ):
        lines[-2:] = [
            "## TurboPairFormer dispatch",
            "",
            f"Runtime {plan['turbo_runtime']} · Python 3.14 · TPF 0.1.3.post1. First training batch on rank zero, including recomputation. Counts show kernel calls / stock fallbacks.",
            "",
            "| Arm | Round | Attention | Multiplication |",
            "|---|---:|---:|---:|",
        ]
        for a, rows in data.items():
            for i, row in enumerate(rows, 1):
                calls = row["dispatch"]
                counts = [
                    f"{calls.get(name, 0)} / {calls.get(name + '_fallback', 0)}"
                    for name in ("turbo_attention", "turbo_trimul")
                ]
                lines.append(f"| {labels[a]} | {i} | {counts[0]} | {counts[1]} |")
        lines += ["", "## Checkpoint quality", ""]
    if not q:
        lines.append(
            "Validation pending or incomplete. Training loss cannot establish accuracy."
        )
    else:
        lines += [
            f"Smoke check only. Round 1 EMA, {len(plan['seeds'])} evaluation seed(s), five rollouts. Intervals resample eligible targets, excluding training variability. Four targets cannot establish equivalence.",
            "",
            "![Validation](quality.svg)",
            "",
            "| Metric | Targets | Arm | Mean | Δ vs native | Paired 95% interval |",
            "|---|---:|---|---:|---:|---|",
        ]
        sections = [
            ("OF3 fine-tuning selection score · higher is better", q["selection"])
        ]
        for k, m in q["metrics"].items():
            n = len(m["targets"])
            sections.append(
                (
                    f"{k} · n={n} · {'lower' if k == 'rmsd' else 'higher'} is better",
                    {a: v["mean"] for a, v in m["arms"].items()},
                )
            )
            for a, v in m["arms"].items():
                ci = (
                    ", ".join(f"{x:+.5f}" for x in v["ci95"])
                    if v["ci95"]
                    else "single target"
                )
                lines.append(
                    f"| {k} | {n} | {labels[a]} | {v['mean']:.5f} | {v['delta']:+.5f} | {ci} |"
                )
        bars(
            root / "quality.svg",
            "EMA validation   /   four-target smoke check",
            sections,
            data,
            labels,
        )
    payload = dict(plan=plan, timings=data, quality=q)
    if (root / "training.csv").exists():
        payload["training_sha256"] = hashlib.sha256(
            (root / "training.csv").read_bytes()
        ).hexdigest()
    if plan.get("observe"):
        from scripts.openbind.profiling import observations

        records = {}
        for side, key, job in [
            line.split() for line in (root / "submission/ids").read_text().splitlines()
        ]:
            if side == "analysis":
                continue
            backend = (
                plan["candidate_backend"] if side == "candidate" else key.split("-")[0]
            )
            folder = root / side / "runs" / f"compare-{backend}-{plan['crop']}-{job}"
            records[key] = json.loads((folder / "summary.json").read_text())
        payload["observation_sha256"] = observations.fingerprints(root)
        payload["observations"] = observations.inspect(root, plan, data, records)
        lines += observations.present(root, payload["observations"], labels, bars)
        if plan.get("curve_exports"):
            payload["curve_sha256"] = curve_hashes(root, plan)
    (root / "comparison.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    html_report(root, lines)
    (root / "comparison.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Experiment directory or panel exports for --preview"
    )
    parser.add_argument(
        "--preview", type=Path, help="Draw historical controls to this SVG and exit"
    )
    parser.add_argument("--quality", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.preview:
        historical(root, args.preview)
        raise SystemExit
    plan = json.loads((root / "plan.json").read_text())
    data = timings(root, plan)
    from scripts.openbind.profiling import training

    training.export(root, plan)
    report(root, plan, data, quality(root, plan, data) if args.quality else None)
