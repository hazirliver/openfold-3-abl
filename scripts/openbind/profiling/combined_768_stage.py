"""Build the 10013 workload with the 10057 compiler and timing roles.

All edits are confined to a fresh, pinned rehearsal tree. The two roles run
from one candidate snapshot. Keep the 9799 and 10110 smoke readers intact.
"""

import shutil
from pathlib import Path

from scripts.openbind.profiling import index_optimizer_pair as optimizer
from scripts.openbind.profiling import index_optimizer_smoke as smoke
from scripts.openbind.profiling import rerun, stack_adds_pair
from scripts.openbind.profiling import tpf_overlap_pair as overlap
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

RUNNER = "9d9f04951a030690c954cc944ea6958b2f011060fef07b529ae9d83dd882548f"
PREP = "838a5d6403d10ff50ebe185bd715da0048ceb4985d3699745161f1cd078b6ed0"
READER = "3e4cddfd5b8e35946c691687f5e4c5c07f89113cf3750d6059690ba7a9b4c311"
RANK = "00bcb6a458b00d849354c584009d730ce394032acae4e08ff538166c5d138551"
HELPER = "combined_optimizer.py"
CHECK_FUSION = """    from scripts.openbind.profiling import combined_optimizer

    paths = [folder / f"rank-{rank}/adds-counts.json" for rank in range(8)]
    require(sorted(folder.glob("rank-*/adds-counts.json")) == paths,
            "Incomplete fusion log")
    for rank, path in enumerate(paths):
        require(path.resolve(strict=True) == path, "Linked fusion log")
        combined_optimizer.validate(read(path), rank)
"""


def _core(folder):
    # Use the existing receiver-loop path to count the clip dispatch. The
    # extra group-index layer gives exactly the already-tested 10110 delta.
    live = optimizer.index.live
    overlay = folder / "group-index-batch.patch"
    require(
        overlay.resolve(strict=True) == overlay and rerun.sha(overlay) == live.BATCH
    )
    anchor = "expected.update(receiver_loop=True, patch_sha256=STACK_LOOP_PATCH)"
    replace(
        folder / "rerun.py",
        RUNNER,
        [
            (
                "receiver_loop=args.receiver_loop or args.stack_optimizer_pair,",
                "receiver_loop=args.receiver_loop or args.stack_optimizer_pair "
                "or args.stack_joint_pair,",
                1,
            ),
            (
                "        if (zip_index_pair or stack_index_check) "
                'and side == "candidate":',
                """        if receiver_loop and side == "candidate":
            tree = apply_experiment(
                src, tree, "group-index", overlay="group-index-batch"
            )
        if (zip_index_pair or stack_index_check) and side == "candidate":""",
                1,
            ),
            (
                anchor,
                f'''core = "{smoke.CORE}"
            expected.update(receiver_loop=True, patch_sha256="{smoke.PATCH}")
            expected["changes"][EXPERIMENTS["group-index"]] = [
                INDEX_FILES[0], "{live.TARGET}"
            ]''',
                1,
            ),
        ],
    )
    anchor = "delta = rerun.STACK_LOOP_PATCH if loop else rerun.STACK_PLACEMENT_PATCH"
    replace(
        folder / "stack_adds_pair_prepare.py",
        PREP,
        [
            (
                anchor,
                anchor
                + f'''
    joint = module.__name__.split(".")[-1] == "stack_joint_pair"
    if joint:
        module.require(staged.get("receiver_loop") is True, "Missing optimizer")
        delta = "{smoke.PATCH}"''',
                1,
            ),
            (
                '(loop or "receiver_loop" not in staged)',
                '(loop or joint or "receiver_loop" not in staged)',
                1,
            ),
        ],
    )


def _worker(folder, *, rank_pin=RANK, specialize=None):
    """Wrap both compiler roles with the same indexing and fusion observers."""
    for path in [*rerun.adds_files(rerun.HERE, True), rerun.HERE / "adds_fast.py"]:
        target = folder / path.name
        require(
            path.resolve(strict=True) == path
            and not target.exists()
            and not target.is_symlink()
        )
        shutil.copyfile(path, target)
    require(rerun.sha(folder / "adds_fast.py") == stack_adds_pair.FAST)
    # Keep the original coverage and teardown logic. The joint worker owns
    # role selection and the pilot already instruments the optimizer once.
    text = optimizer.rank.source()
    path = folder / HELPER
    with path.open("x") as out:
        out.write(text)
    require(rerun.sha(path) == optimizer.WORKER)
    pin = optimizer.WORKER
    if specialize is not None:
        pin = specialize(path)
        text = path.read_text()
    region = text[text.index("def role(path):") : text.index("    class Counts(")]
    observe = text[
        text.index("                if batched:\n") : text.index(
            "            _observe_index("
        )
    ]
    invoke = text[
        text.index("            receive_rank.run(") : text.index(
            "        _require(tracker is not None)"
        )
    ]
    replace(
        path,
        pin,
        [
            ("import os\nimport sys\n", "", 1),
            ("import adds_fast, queue_thread, receive_rank", "import adds_fast", 1),
            (
                "import stack_optimizer_pair as pair",
                "import stack_joint_pair as pair",
                1,
            ),
            (
                region,
                """def run(path, pilot_rank, metrics, dispatch, joint, role):
    folder, rank, _ = role(path)
    batched = True
    tools = Path(__file__).resolve().parent
    rerun.adds_files(tools, control=True)
    _require(Path(adds_fast.__file__).resolve() == tools / "adds_fast.py")
    _require(rerun.sha(tools / "adds_fast.py") == pair.FAST)
    _require(rerun.sha(Path(__file__)) == pair.OPTIMIZER)

""",
                1,
            ),
            (
                "self.expected == [rerun.PREP_CALL, rerun.CHUNK_CALL]",
                "self.expected == [rerun.PREP_CALL, rerun.CHUNK_CALL, rerun.CLIP_CALL]",
                1,
            ),
            (observe, "", 1),
            (invoke, "            joint(path, pilot_rank, metrics)\n", 1),
            (text[text.index('if __name__ == "__main__":') :], "", 1),
        ],
    )
    worker = folder / "stack_joint_pair_rank.py"
    replace(
        worker,
        rank_pin,
        [
            (
                'plan["expected_calls"] == [rerun.PREP_CALL, rerun.CHUNK_CALL]',
                'plan["expected_calls"] == [rerun.PREP_CALL, rerun.CHUNK_CALL, '
                "rerun.CLIP_CALL]",
                1,
            ),
            (
                "    from scripts.openbind import metrics, pilot_rank\n\n"
                "    run(path, pilot_rank, metrics)",
                """    from scripts.openbind import dispatch, metrics, pilot_rank
    from scripts.openbind.profiling import combined_optimizer

    combined_optimizer.run(path, pilot_rank, metrics, dispatch, run, role)""",
                1,
            ),
        ],
    )
    return rerun.sha(worker), rerun.sha(path)


def _evidence(folder, rank, helper):
    anchor = (
        "    calls = json.loads(dispatch.read_bytes())\n"
        "    compiler_stats(directory, 8, False)"
    )
    branch = 'rerun.EXPERIMENTS["group-index"] in plan.get("changes", {})'
    replace(
        folder / "suite.py",
        smoke.SUITE,
        [
            (branch, f'(plan.get("case") != "stack-joint-pair" and {branch})', 1),
            (
                anchor,
                """    calls = json.loads(dispatch.read_bytes())
    if not reference and plan["case"] == "stack-joint-pair":
        from scripts.openbind.profiling import combined_optimizer as worker
        worker.counts(calls, True)
        del calls[rerun.INDEX_CALL], calls[worker.BATCH_CALL]
    compiler_stats(directory, 8, False)""",
                1,
            ),
        ],
    )
    anchor = '    build = folder / "joint-build.json"'
    replace(
        folder / "stack_joint_pair.py",
        READER,
        [
            (
                f'RANK = "{RANK}"',
                f'''RANK = "{rank}"
FAST = "{stack_adds_pair.FAST}"
OPTIMIZER = "{helper}"''',
                1,
            ),
            (
                "rerun.tpf_joint_files(rerun.HERE),",
                f'''[*rerun.tpf_joint_files(rerun.HERE),
         *rerun.adds_files(rerun.HERE, True),
         rerun.HERE / "adds_fast.py", rerun.HERE / "{HELPER}"],''',
                1,
            ),
            (
                "joint_smoke_job=9799,",
                f"""joint_smoke_job=9799,
        optimizer_prefix_job=10110,
        indexed_optimizer_sha256=OPTIMIZER,
        adds_fast_sha256=FAST,
        index_patch_sha256="{optimizer.index.live.BATCH}",""",
                1,
            ),
            (
                'and "receiver_loop" not in plan',
                'and plan.get("receiver_loop") is True',
                1,
            ),
            (
                "and rerun.sha(delta) == rerun.STACK_PLACEMENT_PATCH",
                f'''and rerun.sha(delta) == "{smoke.PATCH}"
        and rerun.sha(tools / "{HELPER}") == OPTIMIZER
        and rerun.sha(tools / "adds_fast.py") == FAST
        and rerun.adds_files(tools, True)''',
                1,
            ),
            (
                anchor,
                CHECK_FUSION + anchor,
                1,
            ),
        ],
    )


def stage(root: Path):
    folder, prebuild = overlap.stage(root)
    require(prebuild == overlap.PREBUILD)
    _core(folder)
    _evidence(folder, *_worker(folder))
    return folder
