"""Read-only checks for three alternating S01 graph-loop depth pairs."""

import hashlib
import json
import math
import re
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import rerun
else:
    import rerun


GRAPH = "openfold3.core.model.structure.diffusion_module:_TokenReplay.run"
CLIP = "openfold3.core.utils.grad_manager:PerSampleGradManager._foreach_rescale"
DEPTHS = {"baseline": 8, "candidate": 12}
JOBS = [
    [side, f"clean-{i}", "off"]
    for i in (1, 2, 3)
    for side in (DEPTHS if i != 2 else reversed(DEPTHS))
]
# BASE with the bounded reader and the exact grad-foreach, grad-runs,
# ema-foreach and rollout-graph sources of smoke 9156 (patch 273d6fc0).
# Pin the complete core, including files identical between the two sides.
CORE = {
    "baseline": "8d337dac950dc6785b1cc9aca23252205c694d25c674bd17e2ab34cfdeb6e881",
    "candidate": "f0036bbbc4c7fe15d919603d9d59ec73bdac05f5d4a5164e1a5569a36121c5f4",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def validate_plan(plan):
    """Fail before launch if the clean comparison has changed."""
    expected = dict(
        case="S01",
        backend="cueq",
        crop=384,
        rank=0,
        first=233,
        last=237,
        stop=244,
        reference=rerun.BASE,
        candidate_head=rerun.BASE,
        experiment="prefetch-12",
        reference_prefetch=8,
        nodes=1,
        per_node=8,
        train_seed=42,
        turbo_runtime=8399,
        shared_graph_loop=True,
        shared_readinto=True,
        reader_sha256=rerun.READER_SHA256,
        jobs=JOBS,
        changes={
            rerun.EXPERIMENTS["prefetch-8"]: [
                rerun.READER_LOADERS[d] for d in DEPTHS.values()
            ]
        },
    )
    require(
        isinstance(plan, dict)
        and all(
            type(plan.get(k)) is type(v) and plan[k] == v for k, v in expected.items()
        )
        and "zip_stream" not in plan
        and "zip_parity_sha256" not in plan
        and plan.get("expected_calls") in ([CLIP, GRAPH], [GRAPH, CLIP])
        and not any(
            plan.get(k)
            for k in (
                "shared_prefetch",
                "observe",
                "profiles",
                "compile_triangles",
                "expandable",
            )
        ),
        "Expected three alternating S01 graph-loop pairs at depths 8 and 12",
    )
    manifests = plan.get("manifests")
    require(
        isinstance(manifests, dict)
        and len(manifests) == 4
        and all(manifests.get(f"{s}/core") == CORE[s] for s in DEPTHS)
        and digest(manifests.get("baseline/helpers"))
        and manifests["baseline/helpers"] == manifests.get("candidate/helpers")
        and digest(plan.get("launcher_sha256")),
        "Unexpected graph-loop source manifests",
    )


def sources(root, plan):
    require(
        rerun.sha(root / "run_pair.sh") == plan["launcher_sha256"], "Launcher changed"
    )
    for side in DEPTHS:
        base = root / side
        expected = {}
        for name in ("core", "helpers"):
            path = base / "preflight" / name
            require(
                rerun.sha(path) == plan["manifests"][f"{side}/{name}"],
                "Source manifest changed",
            )
            for line in path.read_text().splitlines():
                value, key = line.split("  ", 1)
                require(digest(value) and key not in expected, "Invalid source entry")
                expected[key] = value
        src = base / "src"
        actual = {}
        for path in src.rglob("*"):
            require(not path.is_symlink(), "Unexpected source link")
            if path.is_file() and "__pycache__" not in path.parts:
                actual[str(path.relative_to(src))] = rerun.sha(path)
        require(actual == expected, "Staged sources differ from their manifests")


def read(path):
    return json.loads(path.read_bytes())


def receipt_paths(root, side, key, job):
    """Check clean attempt identity. The caller must verify its dispatch."""
    # Absolute plan pointers may refer to the original host. Use local names.
    folder = root / side
    name = Path((folder / "plan" / key).read_text().splitlines()[-1]).name
    require(re.fullmatch(r"cueq-384-off\.[a-zA-Z0-9]+", name), "Invalid attempt")
    attempt = folder / name
    run = folder / "runs" / f"compare-cueq-384-{job}"
    require(
        (attempt / "id").read_text().strip() == job
        and (attempt / "config").read_text().split()
        == ["cueq", "384", "off", "232", "238", "400", "0"]
        and (attempt / "verified").is_file()
        and Path((attempt / "run").read_text().strip()).name == run.name
        and (run / "runtime-8399.sha256").is_file(),
        "Unexpected clean attempt or missing verification",
    )
    return attempt, run


def receipt(root, side, key, job):
    attempt, run = receipt_paths(root, side, key, job)
    calls = read(run / "dispatch.json")
    require(
        all(
            type(calls.get(k)) is int and calls[k] == v
            for k, v in {
                GRAPH: 20,
                CLIP: 1,
                "_cueq_triangle_attn": 376,
                "_cueq_triangle_mult": 328,
            }.items()
        ),
        "Unexpected first-batch dispatch",
    )
    return attempt, run


def audit(attempt, run, data, *, world=8):
    summary, samples, losses, _, lr = data
    require(
        type(world) is int
        and world in (8, 16)
        and summary["complete"]
        and summary["finite"]
        and summary["start_step"] == 200
        and summary["end_step"] == 400
        and summary["crops"] == world * 200
        and summary["distinct_devices"] == world
        and summary["diffusion_samples"] == 32
        and summary["precision"] == "bf16-mixed"
        and summary["matmul_precision"] == "high"
        and "H100" in summary["device"]
        and summary["turbo_backend"] is None
        and {k for k, v in summary["requested_backends"].items() if v}
        == {"use_cueq_triangle_kernels"}
        and all(math.isfinite(v) for v in losses.values())
        and all(
            len(batch) == world and all(m["tokens"] == 384 for m in batch)
            for batch in samples.values()
        ),
        "Unexpected training configuration or incomplete continuation",
    )
    saved = read(run / "summary.json")
    require(
        all(
            math.isclose(saved[k], v) if type(v) is float else saved[k] == v
            for k, v in summary.items()
        ),
        "Training summary disagrees with rank metrics",
    )
    checkpoint = read(run / "verified.json")
    require(
        checkpoint["global_step"] == 400
        and checkpoint["next_epoch"] == 2
        and checkpoint["lr"] == lr[400] > 0
        and digest(checkpoint["sha256"])
        and checkpoint["model_entries"] == checkpoint["ema_entries"] > 0
        and checkpoint["adam_slots"] > 0,
        "Incomplete checkpoint receipt",
    )
    cpu = read(attempt / "audit.json")
    epoch = cpu["epochs"][1]
    valid = [[m["valid_tokens"] for m in batch] for batch in samples.values()]
    hashes = dict(summary["input_hashes"])
    del hashes["recycles"]
    hashes["valid_tokens"] = hashlib.sha256(json.dumps(valid).encode()).hexdigest()
    require(
        cpu["matches"] == [dict(run=run.name, epoch=1, matched_samples=world * 200)]
        and epoch["epoch"] == 1
        and epoch["samples"] == world * 200
        and epoch["input_hashes"] == hashes,
        "Missing or inconsistent CPU audit",
    )
    return cpu["audit"], hashes


def validate(root, plan):
    """Rebuild all clean_pair results from rank metrics, anchored on depth 8."""
    # The dry-run path only needs validate_plan. Delay the comparison imports
    # until the staged worker has installed its own PYTHONPATH.
    validate_plan(plan)
    return validate_pairs(root, plan, DEPTHS)


def validate_pairs(root, plan, depths):
    """Audit an already scoped six-run comparison, anchored on the first control."""
    if __package__:
        from scripts.openbind.profiling import compare_runs, suite
    else:
        import compare_runs
        import suite

    root = Path(root)
    try:
        sources(root, plan)
        ledger = [s.split() for s in (root / "submission/ids").read_text().splitlines()]
        require(
            [r[:2] for r in ledger] == [j[:2] for j in JOBS] + [["analysis", "compare"]]
            and all(len(r) == 3 and re.fullmatch("[1-9][0-9]*", r[2]) for r in ledger)
            and len({r[2] for r in ledger}) == 7,
            "Unexpected submission order or repeated job",
        )
        runs = {}
        reference = None
        for side, key, job in ledger[:-1]:
            attempt, run = receipt(root, side, key, job)
            log = (attempt / "job.log").read_text(errors="replace")
            suite.check_prefetch(log, depths[side], 8)
            data = compare_runs.load_run(run)
            current = audit(attempt, run, data)
            if reference is None:
                reference = current
            require(current == reference, "CPU audit differs across rounds")
            runs[side, key] = data
        pairs = []
        for i in (1, 2, 3):
            a, b = (runs[s, f"clean-{i}"] for s in DEPTHS)
            if i != 1:
                compare_runs.clean_pair(runs["baseline", "clean-1"], a)
            pairs.append(compare_runs.clean_pair(a, b))
        return pairs
    except (
        OSError,
        KeyError,
        IndexError,
        TypeError,
        ArithmeticError,
        AttributeError,
    ) as exc:
        raise ValueError("Incomplete graph-loop depth receipts") from exc
