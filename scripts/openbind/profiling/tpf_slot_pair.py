"""Verify training with ordinary replay versus 60 saved attention results.

Use the staged reader on both sides of the comparison. It checks the archived
diagnostics, both source trees, receiver activity and every step of the trial.
Only the five-update diagnostic compares fresh kernel results and gradients.
"""

import hashlib
import json
import sys
from pathlib import Path

if __package__ or __name__ == "__main__":
    from scripts.openbind.profiling import graph_depth as graph
    from scripts.openbind.profiling import rerun
else:
    import graph_depth as graph
    import rerun

require = graph.require
KEYS = ("candidate-slot-original", "candidate-slot-restore")
ENTRY = "tpf_slot_pair_rank.py"
READER = "tpf_slot_pair.py"
RANK = "bea93e070ea59030685949d4b70aecaf50cdd1f31dfb4c2ba0c781f3de97aa89"
TIMING = "98077c40044b1c48e3cd46abc7f947a6fd05ce1212c4f1219725d673e59e2742"
OBSERVER = "e5ea5d8597a82b1d42e62d70cf455911698519bfe94ed39ef93b4896cfb405f3"
INDEX = "cbc7f8c480c0bfdc883dfbb21d130247fe3573194eac23e30efd53023a7c37c8"
RECEIVER = "3e7bad22da87bcca934e789ce612675203390cacbb7ccae7290a7662dea55aaa"
# Private diagnostic plans include manifests for all files in both snapshots.
# The final digest in each row covers every rank's full receipt in rank order.
DIAGNOSTICS = (
    (
        9668,
        "repeat-cK1sZRaT",
        "smoke",
        "slot-checks.json",
        205,
        "3667fc781151854807742aa66d73cced6935970016a53738585e9a39d9486080",
        "b60ea3c2e7fecd129c5e8b00598abab227293342eb44da3f362b0af5d79be1b8",
    ),
    (
        9672,
        "repeat-Iv6jUZ5d",
        "phases",
        "slot-window-checks.json",
        244,
        "2259e0ba720ed5a6eb2103226f6c836fa7a2158a77d2d8fc2e41954b28e451ef",
        "5f235678f8eaaba3057957481014cef0b374918e6721831de25596845321cb02",
    ),
)


def fields():
    return dict(
        case="tpf-slot-pair",
        jobs=[["candidate", key, "off"] for key in KEYS],
        slot_rank_sha256=RANK,
        slot_diagnostics=[9668, 9672],
        slot_files={
            READER: rerun.sha(Path(__file__)),
            ENTRY: RANK,
            "tpf_slot_observer.py": OBSERVER,
            "tpf_slot_timing.py": TIMING,
            "stack_index_pair.py": INDEX,
            "receiver_pair.py": RECEIVER,
        },
    )


def validate_plan(plan):
    expected = fields()
    require(
        type(plan) is dict
        and "receiver_loop" not in plan
        and all(
            type(plan.get(k)) is type(v) and plan[k] == v for k, v in expected.items()
        )
        and all(type(i) is int for i in plan["slot_diagnostics"])
        and plan.get("receiver_sha256") == rerun.RECEIVER_SHA256
        and plan.get("expected_calls") == [rerun.PREP_CALL, rerun.CHUNK_CALL],
        "Wrong slot pair, sources or optimizer",
    )
    common = {k: v for k, v in plan.items() if k not in expected}
    common.update(
        case="receiver-pair",
        jobs=[
            ["candidate", key, "off"] for key in ("candidate-sync", "candidate-receive")
        ],
    )
    rerun.validate_receiver_pair(common)


def stage(root, plan):
    root = Path(root)
    validate_plan(plan)
    graph.sources(root, plan)
    src = root / "candidate/src"
    delta = root / "candidate.patch"
    require(
        not delta.is_symlink()
        and rerun.sha(delta) == rerun.STACK_PLACEMENT_PATCH
        and rerun.sha(src / rerun.EXPERIMENTS["stack-compile"]) == rerun.CHUNK_SOURCE
        and rerun.sha(src / "scripts/openbind/dispatch.py") == rerun.STACK_HOOKS,
        "Changed graph or dispatch",
    )
    pinned = plan["slot_files"] | {
        "queue_thread.py": rerun.RECEIVER_SHA256,
        "receive_rank.py": rerun.RECEIVE_RANK_SHA256,
        "compile_chunk.py": rerun.CHUNK_SHA256,
    }
    for side in ("baseline", "candidate"):
        tools = root / side / "src/scripts/openbind/profiling"
        require(
            all(
                (tools / name).is_file() and rerun.sha(tools / name) == sha
                for name, sha in pinned.items()
            )
            and not any(
                (tools / name).exists()
                for name in (
                    "stack_head_pair_rank.py",
                    "stack_adds_pair_rank.py",
                    "stack_optimizer_pair_rank.py",
                    "stack_index_pair_rank.py",
                    "phase_clock.py",
                    "kernel_window.py",
                    "slot_collectives.py",
                    "tpf_slot_vjp.py",
                    "tpf_joint_route.py",
                    "gate_rank.py",
                    "bmm_rank.py",
                )
            ),
            "Unexpected slot or profiling helpers",
        )


def diagnostics(stage_dir):
    for job, folder, mode, name, last, manifest, digest in DIAGNOSTICS:
        root = stage_dir / "profiling" / folder
        key = f"candidate-{mode}"
        base = root / "candidate"
        attempt = Path((base / "plan" / key).read_text().strip())
        run = base / "runs" / f"compare-turbo-768-{job}"
        require(
            root.resolve(strict=True) == root
            and attempt.parent == base
            and attempt.resolve(strict=True) == attempt
            and run.resolve(strict=True) == run
            and rerun.sha(root / "plan.json") == manifest
            and (root / "submission/ids").read_text().split()
            == ["candidate", key, str(job)]
            and (attempt / "id").read_text().strip() == str(job)
            and (attempt / "partial-verified").is_file()
            and (attempt / "run").read_text().strip() == str(run)
            and graph.read(attempt / "prefix.json")
            == dict(first=201, last=last, ranks=8, matched=(last - 200) * 8),
            "Unverified slot diagnostic",
        )
        plan = graph.read(root / "plan.json")
        graph.sources(root, plan)
        paths = [attempt / f"rank-{r}" / name for r in range(8)]
        require(
            all(p.is_file() and p.resolve() == p for p in paths)
            and hashlib.sha256(
                "".join(rerun.sha(p) for p in paths).encode()
            ).hexdigest()
            == digest,
            "Changed diagnostic rank evidence",
        )


def preflight(root, stage_dir):
    plan = graph.read(Path(root) / "plan.json")
    stage(root, plan)
    diagnostics(Path(stage_dir).resolve())
    return plan


def coverage(folder, mode, draws=None):
    from scripts.openbind.profiling import tpf_slot_pair_rank as worker

    folder = Path(folder)
    trial = mode == "restore"
    files = [folder / f"rank-{r}/slot-counts.json" for r in range(8)] if trial else []
    require(
        mode in ("original", "restore")
        and not folder.is_symlink()
        and sorted(folder.glob("rank-*/slot-*.json")) == files
        and all(p.is_file() and p.resolve() == p for p in files)
        and not any(folder.glob("rank-*/*-checks.json"))
        and not any(folder.glob("rank-*/prefix"))
        and not (folder / "prefix.json").exists(),
        "Incorrect slot evidence",
    )
    if not trial:
        # This path has no tracker. Coverage comes from the verified draw stream.
        if draws is None:
            return None
        require(
            list(draws) == list(range(201, 401))
            and all(len(batch) == 8 for batch in draws.values()),
            "Incomplete control stream",
        )
        return dict(
            ranks=8,
            updates=len(draws),
            rank_updates=sum(len(batch) for batch in draws.values()),
            restored=0,
            copy_count=0,
        )
    ranks = []
    for rank, p in enumerate(files):
        rows = graph.read(p)
        ranks.append(worker.validate(rows, rank))
        if draws is not None:
            require(
                list(draws) == list(range(201, 401))
                and [row["proof"]["recycles"] for row in rows]
                == [step[rank]["recycles"] for step in draws.values()],
                "Slot counts disagree with ordered draws",
            )
    return dict(
        ranks=len(ranks),
        updates=200,
        rank_updates=sum(x["updates"] for x in ranks),
        **{k: sum(x[k] for x in ranks) for k in worker.SUM},
        **{k: min(x[k] for x in ranks) for k in worker.MIN},
        **{k: max(x[k] for x in ranks) for k in worker.MAX},
    )


def _arm(root, plan, key, job, reference, identity):
    from scripts.openbind.profiling import compare_runs, receiver_pair, stack_index_pair

    result, data, host = receiver_pair.arm(root, plan, key, job, reference, identity)
    folder = compare_runs.attempt(root, "candidate", key)
    script = folder / "job"
    require(
        not script.is_symlink()
        and script.read_text().count(f"exec python scripts/openbind/profiling/{ENTRY}")
        == 1
        and rerun.sha(folder / "tools" / ENTRY) == RANK
        and result["receiver"]["warmup"]["deliveries"] == 160
        and result["receiver"]["timed"]["deliveries"] == 1440,
        "Unexpected receiver count or entry point",
    )
    result["coverage"] = coverage(folder, key.removeprefix("candidate-slot-"), data[1])
    return result, data, host, stack_index_pair._replay(compare_runs.run_path(folder))


def extract(root, original_job, restore_job):
    from scripts.openbind.profiling import stack_index_pair, stack_placement

    root = Path(root).resolve()
    jobs = original_job, restore_job
    require(
        all(type(n) is int for n in jobs)
        and 9672 < original_job < restore_job
        and (root / "submission/ids").read_text().splitlines()
        == [f"candidate {key} {job}" for key, job in zip(KEYS, jobs, strict=True)]
        and not (root / "submission/profiles").exists(),
        "Expected original then restore",
    )
    stage_dir = root.parents[1]
    plan = preflight(root, stage_dir)
    archive = stage_dir / rerun.PHASE_PROBE_REFERENCE
    _, reference, identity = stack_placement.arm(
        archive.parents[2], stack_placement.REFERENCE
    )
    arms = [
        _arm(root, plan, key, job, reference, identity)
        for key, job in zip(KEYS, jobs, strict=True)
    ]
    return dict(
        reference_job=stack_placement.REFERENCE,
        smoke_job=9668,
        window_job=9672,
        depth=8,
        crop=768,
        world_size=8,
        updates=200,
        timed_updates=180,
        original=arms[0][0],
        restore=arms[1][0],
        comparison=stack_index_pair._comparison(*arms),
    )


if __name__ == "__main__":
    try:
        a, b = map(int, sys.argv[1:])
        print(json.dumps(extract(Path.cwd(), a, b), allow_nan=False))
    except Exception:
        sys.exit("Slot pair verification failed")
