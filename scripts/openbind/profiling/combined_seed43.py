"""Repeat the combined timing comparison on the audited seed-43 parent.

Start with the verified control-first concurrent pair. Apply the same core
as seed 42. Preserve the independent seed's draw, checkpoint, scheduler,
first-batch indexing and compiler proofs. Neither role collects timelines.
"""

import argparse
import json
import subprocess
from unittest.mock import patch

from scripts.openbind.profiling import combined_768_stage as combined
from scripts.openbind.profiling import index_optimizer_seed as indexing
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_overlap_seed_stage as seed
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

RANK = "4fed178eb73d9aa1b029cdd0afb4b489816842b501ddd0ec27122fcb328dfe66"
READER = "ee4ca574fbbb58d69bd2233035a3e2395bf826299849ffd1290cebfdf76dcc9f"
INNER = "c7a7547040b9c9ac01a0f8c8328459dd5aec33ab6345978271708dd2a0ac6d9f"
JOINT = "58c5d3b10f3ff13c54ea50fb89fd2fc668cbed50a7d555ba20343158a7c494b8"
EVIDENCE = "e587809f39a7e5de38ee9eb0c57b6486872e97c7de13643248fc28a9f110e9db"
PLAN = "7e85533f9c7ac864e0c02dddbfea5e33656488310e23694a5110870409e272eb"
HELPERS = "c6dc07dc17d1165b8ad091249eb6bdfee672f5d526aada86a46fe5faa8baafcd"
SNAPSHOT = "70cc20b610ba95e14ec8a3a0e0d0edd9776ef5e117d33212ef2565bd8108a535"


def _core(root, plan):
    src = root / "candidate/src"
    index = combined.optimizer.index.live
    for name in (*rerun.LOOP_PATCHES, "group-index-batch"):
        path = rerun.HERE / f"{name}.patch"
        require(path.resolve(strict=True) == path)
        if name == "group-index-batch":
            require(rerun.sha(path) == index.BATCH)
        subprocess.run(["git", "apply", str(path)], cwd=src, check=True)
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
    require(diff.returncode == 1 and diff.stdout)
    delta = root / "candidate.patch"
    delta.write_bytes(diff.stdout)
    manifest = root / "candidate/preflight/core"
    paths = [line.split("  ", 1)[1] for line in manifest.read_text().splitlines()]
    rerun.manifest(manifest, {key: rerun.sha(src / key) for key in paths})
    require(
        rerun.sha(manifest) == combined.smoke.CORE
        and rerun.sha(delta) == combined.smoke.PATCH
    )
    plan["manifests"]["candidate/core"] = combined.smoke.CORE
    plan["patch_sha256"] = combined.smoke.PATCH
    plan["changes"].update(rerun.STACK_LOOP_CHANGES)
    plan["changes"][rerun.EXPERIMENTS["group-index"]] = [
        rerun.INDEX_FILES[0],
        index.TARGET,
    ]
    plan["expected_calls"].append(rerun.CLIP_CALL)
    plan.update(receiver_loop=True, optimizer_prefix_job=10110)


def _side(root, side):
    src = root / side / "src"
    tools = src / seed.seed.TOOLS
    rank, helper = combined._worker(tools, rank_pin=RANK, specialize=indexing._worker)
    common = [
        (
            "expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL]",
            "expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL, rerun.CLIP_CALL]",
            1,
        ),
        ('"receiver_loop" not in plan', 'plan.get("receiver_loop") is True', 1),
    ]
    calls = '    calls = _read(run / "dispatch.json")'
    replace(
        tools / "stack_seed_evidence.py",
        EVIDENCE,
        [
            *common,
            (
                calls,
                calls
                + """
    from scripts.openbind.profiling import combined_optimizer as worker
    worker.counts(calls, True)
    for name in (*worker.FIRST, rerun.INDEX_CALL, worker.BATCH_CALL, rerun.CLIP_CALL):
        del calls[name]""",
                1,
            ),
        ],
    )
    build = '    build = folder / "joint-build.json"'
    replace(
        tools / "stack_joint_pair.py",
        JOINT,
        [
            (
                f'RANK = "{RANK}"',
                f'''RANK = "{rank}"
FAST = "{combined.stack_adds_pair.FAST}"
OPTIMIZER = "{helper}"''',
                1,
            ),
            (build, combined.CHECK_FUSION + build, 1),
        ],
    )
    # The independent reader authenticates every other helper by digest.
    manifest = src.parent / "preflight/helpers"
    reader = tools / seed.READER
    core = {
        line.split("  ", 1)[1]
        for line in (src.parent / "preflight/core").read_text().splitlines()
    }
    paths = {
        str(p.relative_to(src)): rerun.sha(p)
        for p in src.rglob("*")
        if p.is_file() and p != reader and str(p.relative_to(src)) not in core
    }
    rerun.manifest(manifest, paths)
    replace(
        reader,
        READER,
        [
            *common,
            (RANK, rank, 1),
            (INNER, rerun.sha(manifest), 1),
            ("== rerun.STACK_PLACEMENT_PATCH,", f'== "{combined.smoke.PATCH}",', 1),
            (
                "    original.validate_plan(base)",
                f'''    loss = rerun.EXPERIMENTS["stack-compile"]
    index = rerun.EXPERIMENTS["group-index"]
    original_loss = {{loss: [rerun.CHUNK_BASE, rerun.CHUNK_SOURCE]}}
    layers = {{index: [rerun.INDEX_FILES[0], "{combined.optimizer.index.live.TARGET}"]}}
    require(
        base.pop("receiver_loop") is True
        and base.pop("optimizer_prefix_job") == 10110
        and plan["patch_sha256"] == "{combined.smoke.PATCH}"
        and plan["manifests"]["candidate/core"] == "{combined.smoke.CORE}"
        and plan["changes"] == original_loss | rerun.STACK_LOOP_CHANGES | layers,
        "Unexpected seed-43 combined core",
    )
    base.update(
        patch_sha256=rerun.STACK_PLACEMENT_PATCH, changes=original_loss,
        manifests=plan["manifests"] | {{"candidate/core": rerun.PHASE_CORE}},
        expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL],
    )
    original.validate_plan(base)''',
                1,
            ),
        ],
    )
    paths[str(reader.relative_to(src))] = rerun.sha(reader)
    rerun.manifest(manifest, paths)
    return rank, rerun.sha(manifest)


def adapt(root, plan):
    seed.verify(root)
    require(plan == seed.audit._load(root / "plan.json"))
    _core(root, plan)
    pins = {_side(root, side) for side in ("baseline", "candidate")}
    require(len(pins) == 1)
    rank, helpers = pins.pop()
    plan["joint_rank_sha256"] = rank
    for side in ("baseline", "candidate"):
        plan["manifests"][side + "/helpers"] = helpers
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def build(root):
    plan = adapt(root, seed.build(root))
    with patch.multiple(seed, PLAN=PLAN, HELPERS=HELPERS, SNAPSHOT=SNAPSHOT):
        seed.verify(root)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dry", "check", "submit"))
    parser.add_argument("worker")
    args = parser.parse_args()
    if args.mode != "dry":
        indexing.evidence()
    seed.dual.repeat.run_repeat(
        args.worker, args.mode, build, seed.dual.launcher, SNAPSHOT
    )


if __name__ == "__main__":
    main()
