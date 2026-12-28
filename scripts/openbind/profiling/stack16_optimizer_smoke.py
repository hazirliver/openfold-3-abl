"""Build and verify a private five-update 2×8 optimizer smoke at 768.

From the campaign directory, pass this file to
PYTHONPATH=candidate/src python3 -BS - JOB on stdin.
The observer synchronizes and copies optimizer state.
Only correctness and coverage can be inferred from this prefix.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if not __package__ and __name__ != "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import rerun, stack16, suite
from scripts.openbind.profiling.graph_depth import read, require, sources

TOOLS = Path("scripts/openbind/profiling")
ENTRY = "stack16_optimizer_smoke.py"
PINS = {
    "trace_rank.py": "a1e40c21dd90947090617b9c5ce7fd4c4945c24e5b35044ec7e8dd18d5866c2a",
    "prefix.py": "0d341558aca8c6a33ba51077bbe947ca10d41957f13f908bc674eb595ff02eaa",
    "stack16.py": "ed9e2080df221e1a8d36184d70da53ef1593acf641d01d7976cda14c744a8c83",
    "verify_ema.py": "cd679837994d59b46e10b4c0dc71e1e344244e86804a7ebe9de54f5e48ece8a2",
    "verify_grad_foreach.py": (
        "35aaea30e6a26a951405e8073006c8e35c9d7b56169395e0e84c774e5b1a3ae0"
    ),
    "verify_grad_runs.py": (
        "8f5638dfe440658aab8580d45231194842637ad7e1d47ad791c7cb7db355f7b2"
    ),
    "verify_pair_grad.py": (
        "aa90a5dc6476b15f354162b8e666067ee04ef88360340bb3a9bf76befa196c37"
    ),
}
FIELDS = {
    "step",
    "rank",
    "exact",
    "parameters",
    "elements",
    "disabled",
    "missing",
    "clipped",
    "active",
    "reset",
    "samples",
    "reductions",
    "full",
    "zero",
    "sparse",
    "fields",
    "updated",
    "bytes",
}


def normalized(plan):
    """Require the exact optimizer stack before projecting to the stock 2×8 gate."""
    require(
        plan.get("stack16_optimizer_smoke") is True
        and plan.get("stack16") is True
        and plan.get("case") == "candidate-smoke"
        and all(
            plan["changes"].get(k) == v for k, v in rerun.STACK_LOOP_CHANGES.items()
        )
        and plan["manifests"].get("candidate/core") == rerun.STACK_LOOP_CORE
        and plan["patch_sha256"] == rerun.STACK_LOOP_PATCH
        and plan["expected_calls"]
        == [rerun.PREP_CALL, rerun.CHUNK_CALL, rerun.CLIP_CALL],
        "Unexpected optimizer smoke or sources",
    )
    single = dict(plan)
    del single["stack16_optimizer_smoke"]
    single.update(
        changes={
            k: v
            for k, v in plan["changes"].items()
            if k not in rerun.STACK_LOOP_CHANGES
        },
        manifests=plan["manifests"] | {"candidate/core": rerun.PHASE_CORE},
        patch_sha256=rerun.STACK_PLACEMENT_PATCH,
        expected_calls=plan["expected_calls"][:-1],
    )
    rerun.validate_stack16(single)
    return single


def validate_plan(plan):
    normalized(plan)


def projected(plan, calls):
    require(
        all(type(v) is int and v >= 0 for v in calls.values())
        and calls.get(rerun.CLIP_CALL) == 1,
        "Expected one first-batch batched clipping call",
    )
    return normalized(plan), {k: v for k, v in calls.items() if k != rerun.CLIP_CALL}


def _files(root, plan):
    validate_plan(plan)
    tools = root / "candidate/src" / TOOLS
    require(
        not (root / "candidate.patch").is_symlink()
        and rerun.sha(root / "candidate.patch") == rerun.STACK_LOOP_PATCH
        and rerun.sha(tools.parent / "dispatch.py") == rerun.STACK_HOOKS
        and rerun.sha(tools / "compile_chunk.py") == rerun.CHUNK_SHA256
        and all(rerun.sha(tools / name) == digest for name, digest in PINS.items())
        and rerun.sha(tools / ENTRY) == rerun.sha(rerun.HERE / ENTRY)
        and not (tools / "receive_rank.py").exists(),
        "Unexpected optimizer smoke helper or source",
    )


def stage(root, plan):
    _files(root, plan)
    sources(root, plan)


def _install(tools):
    from shutil import copyfile

    from scripts.openbind.profiling.zip16_receive_prepare import change

    require(not (tools / ENTRY).exists(), "Optimizer smoke already installed")
    copyfile(rerun.HERE / ENTRY, tools / ENTRY)
    change(
        tools / "trace_rank.py",
        {
            'if "stack_loop" in plan:\n'
            "        from scripts.openbind.profiling import rerun\n\n"
            "        rerun.validate_stack_loop(plan)": (
                'if "stack16_optimizer_smoke" in plan:\n'
                "        from scripts.openbind.profiling import "
                "stack16_optimizer_smoke\n\n"
                "        stack16_optimizer_smoke.validate_plan(plan)"
            ),
            "            or trainer.world_size != 8\n"
            "            or trainer.global_rank != rank\n"
            '            or not hasattr(state, "grad_probe")': (
                "            or trainer.world_size != 16\n"
                "            or trainer.global_rank != rank\n"
                '            or not hasattr(state, "grad_probe")'
            ),
        },
    )
    change(
        tools / "prefix.py",
        {
            "        rerun.validate_stack16(plan)": (
                "        from scripts.openbind.profiling import "
                "stack16_optimizer_smoke as smoke\n"
                "        smoke.validate_plan(plan)"
            ),
            "== rerun.STACK_PLACEMENT_PATCH": "== rerun.STACK_LOOP_PATCH",
            '    stack_loop = "stack_loop" in plan': (
                '    stack_loop = plan.get("stack16_optimizer_smoke") is True\n'
                "    require(scale and stack_loop and stop == 205, "
                '"Wrong optimizer prefix")'
            ),
            "\n    if stack_loop or stack_index:\n": (
                "\n    if (stack_loop or stack_index) and not scale:\n"
            ),
            '        suite.check_chunks(plan, "candidate", dispatch, run, smoke=True)\n'
            '    suite.check_hybrid(plan, "candidate", dispatch)': (
                "        stock, calls = smoke.projected(plan, dispatch)\n"
                '        suite.check_chunks(stock, "candidate", calls, run, '
                "smoke=True)\n"
                '    suite.check_hybrid(stock, "candidate", calls)'
            ),
            "\nif stack_loop or stack_index:\n    graph_depth.sources(root, plan)": (
                "\nif stack_loop:\n    smoke.stage(root, plan)\n"
                "    smoke.optimizer_checks(attempt)"
            ),
        },
    )


def adapt(root, plan):
    """Overlay only fresh, validated two-host candidate-smoke snapshots."""
    from shutil import copyfile
    from tempfile import TemporaryDirectory

    from scripts.openbind.profiling.zip16_receive_prepare import change

    root = Path(root)
    rerun.validate_stack16(plan)
    require(
        plan["case"] == "candidate-smoke"
        and rerun.sha(root / "candidate.patch") == rerun.STACK_PLACEMENT_PATCH
        and not root.is_symlink()
        and {p.name for p in root.iterdir()}
        == {"candidate", "baseline", "plan.json", "candidate.patch", "run_pair.sh"}
        and all(
            {p.name for p in (root / side).iterdir()} == {"src", "preflight", "runs"}
            and not any((root / side / "runs").iterdir())
            for side in ("baseline", "candidate")
        ),
        "Expected fresh 2×8 smoke snapshots",
    )
    sources(root, plan)
    # Reuse the original builder's pinned delta and the two changed optimizer
    # files only. In particular never copy its one-node launcher or rank guards.
    with TemporaryDirectory() as tmp:
        tree = Path(tmp)
        loop = rerun.prepare(
            tree,
            "suite",
            rerun.BASE,
            1,
            crop=768,
            candidate="turbo",
            turbo_runtime=8399,
            experiment="stack-compile",
            shared_prefetch=8,
            stack_loop=True,
        )
        rerun.validate_stack_loop(loop)
        for name in rerun.STACK_LOOP_CHANGES:
            copyfile(tree / "candidate/src" / name, root / "candidate/src" / name)
        for name in ("candidate.patch", "candidate/preflight/core"):
            copyfile(tree / name, root / name)
        plan.update(
            stack16_optimizer_smoke=True,
            patch_sha256=loop["patch_sha256"],
            changes=loop["changes"],
            expected_calls=loop["expected_calls"],
        )
        plan["manifests"]["candidate/core"] = loop["manifests"]["candidate/core"]
    for side in ("baseline", "candidate"):
        src = root / side / "src"
        _install(src / TOOLS)
        manifest = root / side / "preflight/helpers"
        paths = {s.split("  ", 1)[1] for s in manifest.read_text().splitlines()}
        paths.add(str(TOOLS / ENTRY))
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in paths})
        plan["manifests"][side + "/helpers"] = rerun.sha(manifest)
    launcher = root / "run_pair.sh"
    change(
        launcher,
        {
            " rerun.validate_stack16(p)": (
                " from scripts.openbind.profiling import stack16_optimizer_smoke\n"
                " stack16_optimizer_smoke.stage(Path.cwd(),p)"
            ),
            "!= rerun.STACK_PLACEMENT_PATCH:": "!= rerun.STACK_LOOP_PATCH:",
        },
    )
    plan["launcher_sha256"] = rerun.sha(launcher)
    stage(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def optimizer_checks(folder):
    """Independently check all nested receipts, including the last rank."""
    files = [folder / f"rank-{r}/update-checks.json" for r in stack16.RANKS]
    require(
        set(folder.glob("rank-*/update-checks.json")) == set(files)
        and not any(folder.glob("rank-*/receiver.json"))
        and not any(folder.glob("rank-*/optimizer-checks.json"))
        and all(
            p.is_file() and not p.is_symlink() and not p.parent.is_symlink()
            for p in files
        ),
        "Unexpected optimizer receipt files",
    )
    participation, totals = {}, {}
    counts = dict(updates=0, sums=0, ema_fields=0)
    for rank, path in enumerate(files):
        pairs = read(path)
        require(type(pairs) is list and len(pairs) == 5, "Missing optimizer updates")
        for step, pair in enumerate(pairs, 201):
            row = pair.get("optimizer")
            require(
                type(row) is dict
                and row.keys() == FIELDS
                and all(type(x) is int for x in row.values())
                and row["step"] == pair["step"] == step
                and row["rank"] == pair["rank"] == rank
                and row["exact"] == 1
                and row["active"] + row["disabled"] + row["missing"] == 4147
                and row["active"] > 0
                and row["missing"] >= 0
                and row["disabled"] in (0, 243)
                and row["clipped"] in (0, 1)
                and row["full"] <= row["active"] <= row["full"] + row["sparse"]
                and row["bytes"] == 2286125420,
                "Invalid optimizer comparison",
            )
            suite.check_loop_coverage(row, row, row, 16)
            stats = row["zero"], row["sparse"], row["full"]
            require(participation.setdefault(step, stats) == stats, "Disjoint SUMs")
            totals[step] = totals.get(step, 0) + row["active"]
            counts["updates"] += row["exact"]
            counts["sums"] += row["reductions"]
            counts["ema_fields"] += row["updated"]
    for step, (_, sparse, full) in participation.items():
        partial = totals[step] - 16 * full
        require(sparse <= partial <= 15 * sparse, "Invalid sparse participation")
    require(counts == dict(updates=80, sums=240, ema_fields=391200), "Short coverage")
    return counts


def extract(root, job):
    """Retain every original campaign, metrics, audit and schedule check."""
    root = Path(root).resolve()
    _files(root, read(root / "plan.json"))

    def chunks(plan, arm, calls, run, *, smoke):
        base, dispatch = projected(plan, calls)
        return suite.check_chunks(base, arm, dispatch, run, smoke=smoke)

    def hybrid(plan, arm, calls):
        base, dispatch = projected(plan, calls)
        suite.check_hybrid(base, arm, dispatch)

    # Scope the two different source pins and dispatch adapters to this
    # single-process reader. The shared rerun and suite gates remain untouched.
    gates = SimpleNamespace(**vars(rerun))
    gates.validate_stack16 = validate_plan
    gates.STACK_PLACEMENT_PATCH = rerun.STACK_LOOP_PATCH
    checks = SimpleNamespace(**vars(suite))
    checks.check_chunks, checks.check_hybrid = chunks, hybrid
    with patch.object(stack16, "rerun", gates), patch.object(stack16, "suite", checks):
        result = stack16.extract(root, job)
    folder = stack16.compare_runs.attempt(root, "candidate", "candidate-smoke")
    result["optimizer"] = optimizer_checks(folder)
    require(
        result["backward_checks"] == 12480
        and result["chunk_checks"] == result["matched_samples"] == 80
        and result["compiled_calls"] == 2560,
        "Incomplete pair or chunk coverage",
    )
    return result


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 2, "Expected job")
        print(json.dumps(extract(Path.cwd(), int(sys.argv[1])), allow_nan=False))
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(f"Smoke check failed in {tb.tb_frame.f_code.co_name}:{tb.tb_lineno}")
