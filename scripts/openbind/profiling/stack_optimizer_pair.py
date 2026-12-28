"""Check the 768 compiled and batched optimizer runs with delivery on both.

From the campaign directory, feed this file on stdin to
PYTHONPATH=candidate/src python3 -BS - COMPILED_JOB BATCHED_JOB.
The module form checks each worker before its final verification marker.
"""

import json
import re
import sys
from pathlib import Path

if __package__ or __name__ == "__main__":
    from scripts.openbind.profiling import graph_depth as graph
    from scripts.openbind.profiling import rerun
else:
    import graph_depth as graph
    import rerun

require = graph.require
read = graph.read
SIDES = ("baseline", "candidate")
KEYS = ("candidate-compiled", "candidate-batched")
LOSS = rerun.EXPERIMENTS["stack-compile"]
PATCH = rerun.LOOP_SCREEN_PATCH
RANK = "ce2435d8f0c43f21cd95a261ded53d29e7e1da8755f4b89ddedd6460caa8f73b"
ENTRY = "stack_optimizer_pair_rank.py"


def side(key):
    return SIDES[KEYS.index(key)]


def fields():
    return dict(
        case="stack-optimizer-pair",
        jobs=[[side(key), key, "off"] for key in KEYS],
        stack_optimizer_rank_sha256=RANK,
        patch_sha256=PATCH,
        changes={k: list(v) for k, v in rerun.STACK_LOOP_CHANGES.items()},
    )


def _receiver(plan, key):
    """Project one verified source tree onto the legacy dispatch schema."""
    expected = fields()
    require(
        all(plan.get(k) == v for k, v in expected.items())
        and "receiver_loop" not in plan
        and plan.get("expected_calls") == [rerun.PREP_CALL, rerun.CHUNK_CALL]
        and plan["manifests"]["baseline/core"] == rerun.PHASE_CORE
        and plan["manifests"]["candidate/core"] == rerun.STACK_LOOP_CORE,
        "Wrong optimizer roles, dispatch or core",
    )
    common = {k: v for k, v in plan.items() if k not in expected}
    common.update(
        case="receiver-pair",
        jobs=[
            ["candidate", name, "off"]
            for name in ("candidate-sync", "candidate-receive")
        ],
        changes={LOSS: [rerun.CHUNK_BASE, rerun.CHUNK_SOURCE]},
        patch_sha256=rerun.STACK_PLACEMENT_PATCH,
        manifests=plan["manifests"]
        | {
            "baseline/core": rerun.STACK_CONTROL_CORE,
            "candidate/core": plan["manifests"][f"{side(key)}/core"],
        },
    )
    if key == KEYS[1]:
        common["changes"].update(rerun.STACK_LOOP_CHANGES)
        common.update(
            receiver_loop=True,
            patch_sha256=rerun.STACK_LOOP_PATCH,
            expected_calls=[*common["expected_calls"], rerun.CLIP_CALL],
        )
    rerun.validate_receiver_pair(common)
    return common


def validate_plan(plan):
    for key in KEYS:
        _receiver(plan, key)


def stage(root, plan):
    validate_plan(plan)
    graph.sources(root, plan)
    delta = root / "candidate.patch"
    require(not delta.is_symlink() and rerun.sha(delta) == PATCH, "Changed delta")
    for i, name in enumerate(SIDES):
        src = root / name / "src"
        tools = src / "scripts/openbind/profiling"
        require(
            rerun.sha(src / LOSS) == rerun.CHUNK_SOURCE
            and all(
                rerun.sha(src / path) == versions[i]
                for path, versions in rerun.STACK_LOOP_CHANGES.items()
            )
            and rerun.sha(tools.parent / "dispatch.py") == rerun.STACK_HOOKS
            and rerun.sha(tools / "compile_chunk.py") == rerun.CHUNK_SHA256
            and rerun.sha(tools / "queue_thread.py") == rerun.RECEIVER_SHA256
            and rerun.sha(tools / "receive_rank.py") == rerun.RECEIVE_RANK_SHA256
            and rerun.sha(tools / ENTRY) == RANK
            and not any(
                (tools / file).exists()
                for file in (
                    "stack_index_pair_rank.py",
                    "phase_clock.py",
                    "kernel_window.py",
                    "gate_rank.py",
                    "bmm_rank.py",
                    "residual_fast.py",
                )
            ),
            "Wrong optimizer or timing helpers",
        )


def references(stage_path):
    from scripts.openbind.profiling import stack_placement as stack

    archive = Path(stage_path) / rerun.PHASE_PROBE_REFERENCE
    _, reference, identity = stack.arm(archive.parents[2], stack.REFERENCE)
    require(
        rerun.CLIP_CALL not in identity[2] and rerun.INDEX_CALL not in identity[2],
        "Unexpected reference dispatch",
    )
    return reference, identity


def _arm(root, plan, key, job, reference, identity, pending):
    from scripts.openbind.profiling import compare_runs, receiver_pair, suite
    from scripts.openbind.profiling import stack_index_pair as paired
    from scripts.openbind.profiling import stack_placement as stack
    from scripts.openbind.summarize import compare

    base = root / side(key)
    folder = compare_runs.attempt(root, side(key), key)
    run = compare_runs.run_path(folder)
    host = (folder / "node").read_text().strip()
    script = folder / "job"
    require(
        folder.parent == base
        and re.fullmatch(r"turbo-768-off\.[a-zA-Z0-9]+", folder.name)
        and not folder.is_symlink()
        and run == base / "runs" / f"compare-turbo-768-{job}"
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
        and not script.is_symlink()
        and script.read_text().count(f"exec python scripts/openbind/profiling/{ENTRY}")
        == 1
        and rerun.sha(folder / "tools" / ENTRY) == RANK
        and not any(folder.glob("rank-*/*-checks.json"))
        and not any(folder.glob("rank-*/prefix"))
        and not (folder / "prefix.json").exists(),
        "Unexpected optimizer timing attempt",
    )
    suite.check_prefetch((folder / "job.log").read_text(errors="replace"), 8, 8)
    # receiver_evidence checks the role-specific integer clip count before
    # removing it from the batched receipt for comparison against 9310.
    calls, heights = suite.receiver_evidence(_receiver(plan, key), run)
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
        "Unmatched 9310 workload, rates, dispatch or compiled heights",
    )
    count = sum(m["valid_tokens"] for step in timed for m in samples[step])
    rate = count / summary["timed_seconds"]
    sensors = stack.telemetry(root, plan, key, summary, rate, seconds)
    result = dict(
        job=job,
        first_clip_calls=int(key == KEYS[1]),
        timed_valid_tokens=count,
        valid_tokens_per_second=rate,
        checkpoint=checkpoint,
        telemetry=sensors["telemetry"],
        power=sensors["power"],
        **{k: stack.number(summary[k]) for k in stack.CADENCE},
        **receiver_pair.resources(folder, True),
        **receiver_pair.tails(data),
    )
    return result, data, host, paired._replay(run)


def extract(root, control_job, batched_job, *, pending=None):
    from scripts.openbind.profiling import stack_index_pair as paired

    root = Path(root).resolve()
    plan = read(root / "plan.json")
    stage(root, plan)
    jobs = (control_job, batched_job)
    require(
        all(type(n) is int for n in jobs)
        and 9390 < control_job < batched_job
        and (root / "submission/ids").read_text().splitlines()
        == [f"{side(key)} {key} {n}" for key, n in zip(KEYS, jobs, strict=True)]
        and not (root / "submission/profiles").exists()
        and (pending is None or pending[2] in KEYS),
        "Expected compiled then batched optimizer jobs",
    )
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
                pending[:2] if current else None,
            )
        )
        if current and key == KEYS[0]:
            return
    return dict(
        reference_job=9310,
        crop=768,
        depth=8,
        world_size=8,
        updates=200,
        timed_updates=180,
        compiled=arms[0][0],
        batched=arms[1][0],
        comparison=paired._comparison(*arms),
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
            compiled, batched = map(int, sys.argv[1:])
            print(json.dumps(extract(Path.cwd(), compiled, batched), allow_nan=False))
    except Exception as err:
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"Optimizer check failed in {name} at line {tb.tb_lineno}")
