"""Stage the indexed core for an original vs fused FP32 additions comparison.

Both jobs use one compiled candidate tree and the unmodified optimizer. Only
after authenticating the extra first-dispatch counts do we compare common
dispatch and heights with the original 9310 archive.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from scripts.openbind.profiling import index_adds_rank as rank
from scripts.openbind.profiling import index_adds_smoke as smoke
from scripts.openbind.profiling import index_batch_pair as index
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_adds_pair as base
from scripts.openbind.profiling import stack_adds_pair_prepare as original
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

SMOKE_JOB = 9968
PROOF = "cb320d04411625134e41a8ce4b70b8641b32eca529b4f3e1b97bb89f9fab9615"
READER = "stack_adds_pair.py"
PREP = "stack_adds_pair_prepare.py"
SETUP = "838a5d6403d10ff50ebe185bd715da0048ceb4985d3699745161f1cd078b6ed0"
SUITE = "93df09ee84044b7c7b19bcf3a42a50bbf9bf0ae757c063f42a505ad9365c27fd"
WORKER = "60166ff538b85d4d5096f11dbca6b41de79af9d3587fdb330d34a55672c82e98"
REPORT = "b11b9dcc04c5f462e2441cc51ce463407db9175600ad0b952771ad0fd12515ff"
HELPERS = "292d89bd0754732b1c5e6894b3485c9f43e0157e1168d5f800b60dc9ed1a2366"
PLAN = "2605c455151f112cd8f048fcafa36c8c42ec75dc60fc310958c296d297ace188"


def _reader(folder):
    common = """    # Only compare the shared calls and heights after checking the real
    # indexed core and exact patch against the 9721 smoke.
    index = rerun.EXPERIMENTS["group-index"]
    loss = rerun.EXPERIMENTS["stack-compile"]
    require(
        "receiver_loop" not in plan
        and plan["patch_sha256"] == rerun.STACK_INDEX_PATCH
        and plan["manifests"]["baseline/core"] == rerun.STACK_CONTROL_CORE
        and plan["manifests"]["candidate/core"] == rerun.STACK_INDEX_CORE
        and plan["changes"] == {
            index: list(rerun.INDEX_FILES),
            loss: [rerun.CHUNK_BASE, rerun.CHUNK_SOURCE],
        },
        "Changed index, optimizer or compiled source",
    )
    common.update(
        changes={loss: [rerun.CHUNK_BASE, rerun.CHUNK_SOURCE]},
        patch_sha256=rerun.STACK_PLACEMENT_PATCH,
        manifests=plan["manifests"] | {"candidate/core": rerun.PHASE_CORE},
    )
    rerun.validate_receiver_pair(common)
    return common"""
    checks = """    from scripts.openbind.profiling import stack_adds_pair_rank as rank

    result.update(rank.counts(read(compare_runs.run_path(folder) / "dispatch.json")))
    result["coverage"] = coverage"""
    replace(
        folder / READER,
        original.LOOP_READER,
        [
            (base.RANK, WORKER, 1),
            (
                "        adds_smoke_job=9513,",
                f"""        adds_smoke_job=9513,
        combined_smoke_job={SMOKE_JOB},
        index_smoke_job=9721,
        index_patch_sha256=rerun.INDEX_PATCH,
        index_verifier_sha256=rerun.INDEX_VERIFIER,""",
                1,
            ),
            ("    rerun.validate_receiver_pair(common)", common, 1),
            (
                "        and rerun.sha(tools / ENTRY)",
                """        and rerun.sha(src / rerun.EXPERIMENTS["group-index"])
        == rerun.INDEX_FILES[1]
        and rerun.sha(tools / "verify_group_index.py") == rerun.INDEX_VERIFIER
        and rerun.sha(tools / ENTRY)""",
                1,
            ),
            (
                "    _smoke(Path(stage_dir).resolve())",
                """    from scripts.openbind.profiling import stack_index_pair

    _smoke(Path(stage_dir).resolve())
    stack_index_pair.references(Path(stage_dir).resolve())""",
                1,
            ),
            ('    result["coverage"] = coverage', checks, 1),
            (
                "        smoke_job=9513,",
                """        smoke_job=9513,
        index_smoke_job=plan["index_smoke_job"],
        combined_smoke_job=plan["combined_smoke_job"],""",
                1,
            ),
            ("9513 < original_job", f"{SMOKE_JOB} < original_job", 1),
        ],
    )


def _prepare(folder):
    # Legacy 9518 reconstruction in the old driver would remove the new guards.
    text = (folder / PREP).read_text()
    start = text.index("    if loop:")
    end = text.index("def _delivery_reader(")
    replace(
        folder / PREP,
        SETUP,
        [
            (
                text[start:end],
                """    pair.require(not loop, "Expected standard optimizer")
    return reader, rank


""",
                1,
            ),
            (original.LOOP_READER, rerun.sha(folder / READER), 1),
            (
                "    delta = rerun.STACK_LOOP_PATCH if loop"
                " else rerun.STACK_PLACEMENT_PATCH",
                "    delta = rerun.STACK_INDEX_PATCH",
                1,
            ),
            (
                "    rerun.receiver_pair_plan(plan)",
                """    rerun._compiled_pair_plan(plan, "stack-adds-pair", pair.KEYS)""",
                1,
            ),
        ],
    )


def stage(root):
    folder = index.stage(Path(root))
    for source in [
        *rerun.adds_files(rerun.HERE, control=True),
        *(rerun.HERE / name for name in (READER, PREP, base.ENTRY, "adds_fast.py")),
    ]:
        target = folder / source.name
        require(
            source.resolve(strict=True) == source
            and not target.exists()
            and not target.is_symlink()
        )
        shutil.copyfile(source, target)
    require(rank.adapt(folder) == WORKER)
    require(rerun.sha(folder / "adds_fast.py") == base.FAST)
    _reader(folder)
    _prepare(folder)
    replace(
        folder / "rerun.py",
        smoke.RUNNER,
        [
            (
                "(zip_index_pair or stack_index_check) and side",
                "(zip_index_pair or stack_index_check or receiver_pair) and side",
                1,
            )
        ],
    )
    replace(
        folder / "suite.py",
        SUITE,
        [
            (
                "    compiler_stats(directory, 8, False)",
                """    if plan.get("case") == "stack-adds-pair":
        from scripts.openbind.profiling import stack_adds_pair_rank as worker

        if reference:
            extras = {rerun.INDEX_CALL, worker.BATCH_CALL, rerun.CLIP_CALL}
            require(
                extras.isdisjoint(calls),
                "Unexpected index or optimizer calls on 9310",
            )
        else:
            worker.counts(calls)
            del calls[rerun.INDEX_CALL], calls[worker.BATCH_CALL]
        plan = stack_adds_pair.validate_plan(plan)
    compiler_stats(directory, 8, False)""",
                1,
            ),
        ],
    )
    return folder


def command(folder, node):
    cmd = index.live.command(folder, node)
    i = cmd.index("--candidate-smoke")
    require(cmd[i + 1] == "--stack-index-check")
    cmd[i : i + 2] = ["--stack-adds-pair", "--pairs", "1"]
    return cmd


def evidence():
    index.prior()
    smoke.prior()
    path = (
        rerun.ROOT / "docs/research/profiling/hopper-20261225/index-adds-768-smoke.json"
    )
    require(path.resolve(strict=True) == path and rerun.sha(path) == PROOF)
    return smoke.validate(
        json.loads(path.read_bytes(), object_pairs_hook=unique), SMOKE_JOB
    )


def verify(plan):
    digest = hashlib.sha256((json.dumps(plan, indent=2) + "\n").encode()).hexdigest()
    require(
        digest == PLAN
        and plan["launcher_sha256"] == index.live.LAUNCH
        and plan["patch_sha256"] == index.live.PATCH
        and plan["manifests"]
        == {
            "candidate/core": index.live.CORE,
            "baseline/core": rerun.STACK_CONTROL_CORE,
            "candidate/helpers": HELPERS,
            "baseline/helpers": HELPERS,
        }
        and plan["adds_rank_sha256"] == WORKER
        and plan["adds_smoke_job"] == 9513
        and plan["combined_smoke_job"] == SMOKE_JOB
        and plan["index_smoke_job"] == 9721
        and plan["jobs"] == [["candidate", k, "off"] for k in base.KEYS]
        and "receiver_loop" not in plan
        and plan["stop"] == 400
    )


def launch(folder, node, action="dry"):
    require(
        action in ("dry", "check", "submit") and rerun.sha(folder / READER) == REPORT
    )
    evidence()
    cmd = command(folder, node)
    cwd = folder.parents[2]
    dry = subprocess.check_output(cmd, cwd=cwd, text=True)
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    verify(plan)
    if action == "dry":
        print(dry, end="")
    else:
        subprocess.run([*cmd, "--" + action], cwd=cwd, check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node")
    mode = cli.add_mutually_exclusive_group()
    for key in ("check", "submit"):
        mode.add_argument("--" + key, dest="action", action="store_const", const=key)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        launch(stage(Path(tmp).resolve() / "trial"), args.node, args.action or "dry")
