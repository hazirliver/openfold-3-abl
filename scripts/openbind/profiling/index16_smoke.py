"""Apply the 9721 index delta privately to the 9367 correctness check.

The observer runs both paths on each of 80 inputs. Never use its time as a
throughput measurement. The offline reader also checks the 9367/9368 reference.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if not __package__ and __name__ != "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import index16_proof, rerun, stack16, suite
from scripts.openbind.profiling.graph_depth import read, require, sources

TOOLS = Path("scripts/openbind/profiling")
ENTRY = "index16_smoke.py"
TARGET = rerun.EXPERIMENTS["group-index"]
CHANGE = [
    rerun.INDEX_FILES[0],
    "bb5132ebfdf56bd14bcccee75d6823e67c80d8144d6aa7d0cb40d1f8f07b4a40",
]
BATCH = "64f73b221a1c4622b9f97410c9d3029194b9303fa147692a4cc9f4d0ab336beb"
CORE = "8dee4ec3bfe5a5cbf1271c0b1040e1dc08829bf60d391d469aeadcd95cdc5a17"
DELTA = "88216772aca8b610c6b00d5799c2c0060368806ba4f8a2c1106c234d1ade4280"
VERIFIER = "0ac560523b876daa33a663c7095a3f2b480af8fb93f7c0cb4e01c60a9257969e"
PROOF = "b564941e888415e382711933d734e01bac9105c9ef6a41097bcddfd95f148809"
EXTRA = (ENTRY, "index16_proof.py", "verify_index_batch.py", "stack16_delivery.py")


def normalized(plan):
    """Only the verified index changes can be removed to recover the stock plan."""
    require(
        plan.get("stack16_index") is True
        and plan.get("case") == "candidate-smoke"
        and plan["changes"].get(TARGET) == CHANGE
        and plan["manifests"].get("candidate/core") == CORE
        and plan["patch_sha256"] == DELTA
        and plan["expected_calls"]
        == [rerun.PREP_CALL, rerun.CHUNK_CALL, rerun.INDEX_CALL],
        "Unexpected index probe, optimizer or sources",
    )
    stock = dict(plan)
    del stock["stack16_index"]
    stock.update(
        changes={k: v for k, v in plan["changes"].items() if k != TARGET},
        manifests=plan["manifests"] | {"candidate/core": rerun.PHASE_CORE},
        patch_sha256=rerun.STACK_PLACEMENT_PATCH,
        expected_calls=plan["expected_calls"][:-1],
    )
    rerun.validate_stack16(stock)
    return stock


def validate_plan(plan):
    normalized(plan)


def projected(plan, calls):
    require(
        all(type(v) is int and v >= 0 for v in calls.values())
        and calls.get(rerun.INDEX_CALL, 0) > 0
        and calls[rerun.INDEX_CALL] % 2 == 0
        and not calls.get(rerun.CLIP_CALL, 0),
        "Expected ordered split pairs with the standard optimizer",
    )
    return normalized(plan), {k: v for k, v in calls.items() if k != rerun.INDEX_CALL}


def stage(root, plan):
    validate_plan(plan)
    sources(root, plan)
    tools = root / "candidate/src" / TOOLS
    require(
        not (root / "candidate.patch").is_symlink()
        and rerun.sha(root / "candidate.patch") == DELTA
        and rerun.sha(tools.parent / "dispatch.py") == rerun.STACK_HOOKS
        and rerun.sha(tools / "compile_chunk.py") == rerun.CHUNK_SHA256
        and rerun.sha(tools / "verify_index_batch.py") == VERIFIER
        and rerun.sha(tools / "index16_proof.py") == PROOF
        and rerun.sha(tools / ENTRY) == rerun.sha(rerun.HERE / ENTRY)
        and not (tools / "receive_rank.py").exists(),
        "Wrong indexing sources or observer",
    )


def _install(tools):
    from scripts.openbind.profiling.snapshot_edits import replace

    for name in EXTRA:
        require(not (tools / name).exists(), "Probe already installed")
        shutil.copyfile(rerun.HERE / name, tools / name)
    replace(
        tools / "trace_rank.py",
        "7c9e98be9e819504f3ae0a2c34021474307dcbb2bca1d7deabb14073f7634027",
        [
            (
                "import rerun, verify_group_index",
                "import index16_smoke, rerun, verify_index_batch as verify_group_index",
                1,
            ),
            (
                "rerun.validate_stack_index(plan)",
                "index16_smoke.validate_plan(plan)",
                1,
            ),
            (
                'or os.getenv("STOP") != "205"\n        or trainer.world_size != 8',
                'or os.getenv("STOP") != "205"\n        or trainer.world_size != 16',
                1,
            ),
            ("!= rerun.INDEX_VERIFIER", "!= index16_smoke.VERIFIER", 1),
            ('if "stack_index_check" in plan:', 'if "stack16_index" in plan:', 1),
            (
                'if hasattr(self, "index_checks"):\n                    '
                "from scripts.openbind.profiling import verify_group_index",
                'if hasattr(self, "index_checks"):\n                    '
                "from scripts.openbind.profiling import verify_index_batch "
                "as verify_group_index",
                1,
            ),
        ],
    )
    replace(
        tools / "prefix.py",
        "d6962ac6c359a9eb45658a318739c7ae834c90168edba8c0118da82fb43507c4",
        [
            (
                "        rerun.validate_stack16(plan)",
                "        from scripts.openbind.profiling "
                "import index16_smoke as smoke\n"
                "        smoke.validate_plan(plan)",
                1,
            ),
            ("== rerun.STACK_PLACEMENT_PATCH", "== smoke.DELTA", 1),
            (
                '        suite.check_chunks(plan, "candidate", dispatch, run, '
                "smoke=True)\n"
                '    suite.check_hybrid(plan, "candidate", dispatch)',
                "        stock, calls = smoke.projected(plan, dispatch)\n"
                '        suite.check_chunks(stock, "candidate", calls, run, '
                "smoke=True)\n"
                '    suite.check_hybrid(stock, "candidate", calls)',
                1,
            ),
            (
                "\nif stack_loop or stack_index:\n    graph_depth.sources(root, plan)",
                "\nsmoke.stage(root, plan)\n"
                "smoke.index16_proof.collect(attempt, dispatch[rerun.INDEX_CALL])",
                1,
            ),
        ],
    )


def _index_delta(root, plan):
    """Use the candidate tree already built by the unmodified 16-rank planner."""
    path = rerun.HERE / "group-index-batch.patch"
    require(rerun.sha(path) == BATCH, "Wrong 9721 index patch")
    src = root / "candidate/src"
    files = {
        str(p.relative_to(src)): rerun.sha(p) for p in src.rglob("*") if p.is_file()
    }
    updated = rerun.apply_experiment(
        src, files, "group-index", overlay="group-index-batch"
    )
    require([files[TARGET], updated[TARGET]] == CHANGE, "Unexpected index change")
    core = root / "candidate/preflight/core"
    records = {
        name: digest
        for digest, name in (
            line.split("  ", 1) for line in core.read_text().splitlines()
        )
    }
    records[TARGET] = updated[TARGET]
    rerun.manifest(core, records)
    diff = subprocess.run(
        [
            "git",
            "diff",
            "--no-index",
            "--binary",
            "--no-ext-diff",
            "--no-textconv",
            "--no-renames",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "baseline/src/openfold3",
            "candidate/src/openfold3",
        ],
        cwd=root,
        stdout=subprocess.PIPE,
    )
    require(diff.returncode == 1 and diff.stdout, "Missing index delta")
    (root / "candidate.patch").write_bytes(diff.stdout)
    plan["manifests"]["candidate/core"] = rerun.sha(core)
    plan.update(
        stack16_index=True,
        patch_sha256=rerun.sha(root / "candidate.patch"),
        changes=plan["changes"] | {TARGET: CHANGE.copy()},
        expected_calls=[*plan["expected_calls"], rerun.INDEX_CALL],
    )
    validate_plan(plan)


def adapt(root, plan):
    from scripts.openbind.profiling.snapshot_edits import replace

    root = Path(root)
    rerun.validate_stack16(plan)
    require(
        plan["case"] == "candidate-smoke"
        and root.resolve(strict=True) == root
        and {p.name for p in root.iterdir()}
        == {"candidate", "baseline", "plan.json", "candidate.patch", "run_pair.sh"}
        and all(
            {p.name for p in (root / side).iterdir()} == {"src", "preflight", "runs"}
            and not any((root / side / "runs").iterdir())
            for side in ("baseline", "candidate")
        )
        and not (root / "candidate.patch").is_symlink()
        and rerun.sha(root / "candidate.patch") == rerun.STACK_PLACEMENT_PATCH,
        "Expected a new 2x8 smoke",
    )
    sources(root, plan)
    _index_delta(root, plan)
    for side in ("baseline", "candidate"):
        src = root / side / "src"
        _install(src / TOOLS)
        manifest = root / side / "preflight/helpers"
        names = {s.split("  ", 1)[1] for s in manifest.read_text().splitlines()}
        names.update(str(TOOLS / name) for name in EXTRA)
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in names})
        plan["manifests"][side + "/helpers"] = rerun.sha(manifest)
    launcher = root / "run_pair.sh"
    replace(
        launcher,
        "03a52f8b713db5442311384ca4f3ad877cfba0589f830117ec5677721fc9912f",
        [
            (
                " rerun.validate_stack16(p)",
                " from scripts.openbind.profiling import index16_smoke as smoke\n"
                " smoke.validate_plan(p)",
                1,
            ),
            ("!= rerun.STACK_PLACEMENT_PATCH:", "!= smoke.DELTA:", 1),
            (
                "  stack16.schedule(stage)\n  if p['case']=='candidate-scale':",
                "  from scripts.openbind.profiling import stack16_delivery\n"
                "  smoke.stage(root, p)\n"
                "  stack16_delivery._reference(root)\n"
                "  if p['case']=='candidate-scale':",
                1,
            ),
        ],
    )
    plan["launcher_sha256"] = rerun.sha(launcher)
    stage(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def extract(root, job):
    """Retain every original campaign, metrics, audit and schedule check."""
    root = Path(root).resolve()
    stage(root, read(root / "plan.json"))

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
    gates.STACK_PLACEMENT_PATCH = DELTA
    checks = SimpleNamespace(**vars(suite))
    checks.check_chunks, checks.check_hybrid = chunks, hybrid
    with patch.object(stack16, "rerun", gates), patch.object(stack16, "suite", checks):
        result = stack16.extract(root, job)
    folder = stack16.compare_runs.attempt(root, "candidate", "candidate-smoke")
    run = stack16.compare_runs.run_path(folder)
    first = read(run / "dispatch.json")[rerun.INDEX_CALL]
    require(
        result["backward_checks"] == 12480
        and result["chunk_checks"] == result["matched_samples"] == 80
        and result["compiled_calls"] == 2560
        and not any(folder.glob("rank-*/optimizer-checks.json"))
        and not any(folder.glob("rank-*/receiver.json")),
        "Incomplete stock-optimizer prefix",
    )
    return dict(result, first_calls=first, **index16_proof.collect(folder, first))


def compare_reference(root, job):
    """Recheck the original synchronous 9367/9368 pair without comparing time."""
    from scripts.openbind.profiling import stack16_delivery

    result = extract(root, job)
    evidence, prior, heights, config, _ = stack16_delivery._reference(root)
    folder = stack16.compare_runs.attempt(root, "candidate", "candidate-smoke")
    run = stack16.compare_runs.run_path(folder)
    stock, calls = projected(read(root / "plan.json"), read(run / "dispatch.json"))
    require(
        calls == prior
        and suite.check_chunks(stock, "candidate", calls, run, smoke=True)
        == [row[:5] for row in heights]
        and stack16.metrics(root, run, evidence, True)[0] == config,
        "Unmatched reference schedule, dispatch or chunk heights",
    )
    return dict(result, reference_jobs=[9367, 9368], matched_prefix_heights=80)


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 2, "Expected job ID")
        print(
            json.dumps(compare_reference(Path.cwd(), int(sys.argv[1])), allow_nan=False)
        )
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        sys.exit(
            f"Index smoke failed in {tb.tb_frame.f_code.co_name} at {tb.tb_lineno}"
        )
