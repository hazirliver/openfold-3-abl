"""Stage the optimizer timing pair on the indexed, fused eight-GPU workload.

Use a new disposable checkout of the original optimizer experiment. Require
the identical compiled loss, depth-eight delivery, indexed inputs and fused
branch in both arms. Preserve the two-file optimizer patch and replay checks.
"""

import argparse
import hashlib
import inspect
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from scripts.openbind.profiling import index_batch_pair as index
from scripts.openbind.profiling import index_optimizer_rank as rank
from scripts.openbind.profiling import index_optimizer_smoke as smoke
from scripts.openbind.profiling import rerun, stack_adds_pair
from scripts.openbind.profiling import stack_optimizer_pair as original
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

READER = "stack_optimizer_pair.py"
PREP = "stack_optimizer_pair_prepare.py"
FILES = {
    READER: "ca6e9fe2654cd410bb4e88a821a3739e4052559eef5b87b7afcc6f5249e273ca",
    PREP: "352c6b0f3b777c50025ab0d9d4176f5ccf814a3c45f0996731cbecb81d186daf",
    original.ENTRY: original.RANK,
    "adds_fast.py": stack_adds_pair.FAST,
    **index.FILES,
}
WORKER = "9818a6aeefc700dadb9c74b4a4cdcd7b390349f1687102f8dd40670fb0536bbe"
JOB = 10011
PROOF = "419c907d651e645cb062f3a9419fde548fba2c42d50f9a3293e2fb56adadfcad"
PLAN = "6b760adfb4921c7ec0f55e9de02ea92157e5ddcde2b2318631c4befc8f68739b"
REPORT = "282973f9cc3b45ddbe5310479715b7cc223fb9f8baa61a03daa606936b61dfb1"
HELPERS = "b95ce494cd48da2eb914762c627927e76ed003a23c2c4be6682dcb0fa5eef527"


def _reader(folder):
    counts = (
        '    result.update(worker.counts(read(run / "dispatch.json"), key == KEYS[1]))'
    )
    coverage = (
        inspect.getsource(stack_adds_pair.coverage)
        .replace("stack_adds_pair_rank", "stack_optimizer_pair_rank")
        .replace("folder, mode", "folder")
        .replace("read(p), rank, mode", "read(p), rank")
    )
    anchor = "def references(stage_path):"
    replace(
        folder / READER,
        FILES[READER],
        [
            (original.RANK, WORKER, 1),
            (
                "        stack_optimizer_rank_sha256=RANK,",
                f"""        stack_optimizer_rank_sha256=RANK,
        index_smoke_job=9721,
        combined_smoke_job=9968,
        optimizer_smoke_job={JOB},
        adds_fast_sha256="{stack_adds_pair.FAST}",
        index_patch_sha256=rerun.INDEX_PATCH,
        **{{key + "_sha256": v[1] for key,v in rerun.adds_helpers(True).items()}},""",
                1,
            ),
            ("== rerun.PHASE_CORE", "== rerun.STACK_INDEX_CORE", 1),
            ("== rerun.STACK_LOOP_CORE", f'== "{smoke.CORE}"', 1),
            (
                '"candidate/core": plan["manifests"][f"{side(key)}/core"],',
                '"candidate/core": (rerun.STACK_LOOP_CORE if key == KEYS[1] '
                "else rerun.PHASE_CORE),",
                1,
            ),
            (
                "            and rerun.sha(tools / ENTRY) == RANK",
                "            and rerun.sha(tools / ENTRY) == RANK\n"
                '            and rerun.sha(src / rerun.EXPERIMENTS["group-index"])'
                " == rerun.INDEX_FILES[1]\n"
                '            and rerun.sha(tools / "adds_fast.py")'
                ' == plan["adds_fast_sha256"]\n'
                "            and rerun.adds_files(tools, control=True)",
                1,
            ),
            (anchor, coverage + "\n\n" + anchor, 1),
            (
                "    return result, data, host, paired._replay(run)",
                "    from scripts.openbind.profiling import "
                "stack_optimizer_pair_rank as worker\n"
                + counts
                + '\n    result["coverage"] = coverage(folder)\n'
                + "    return result, data, host, paired._replay(run)",
                1,
            ),
            ("9390 < control_job", f"{JOB} < control_job", 1),
            (
                "        reference_job=9310,",
                "        reference_job=9310,\n"
                "        index_smoke_job=9721, combined_smoke_job=9968,\n"
                '        optimizer_smoke_job=plan["optimizer_smoke_job"],',
                1,
            ),
        ],
    )


def _prepare(folder):
    helpers = (
        '    helpers = {f"scripts/openbind/profiling/{name}": '
        "HERE / name for name in EXTRA}"
    )
    # Update both manifests independently. The original reader then requires
    # the resulting patch to be identical to the old optimizer-only delta.
    both = """    change = HERE / "group-index.patch"
    pair.require(rerun.sha(change) == rerun.INDEX_PATCH, "Wrong index patch")
    key = rerun.EXPERIMENTS["group-index"]
    for side in pair.SIDES:
        base = root / side
        path = base / "preflight/core"
        entries = {name: digest for digest, name in (
            line.split("  ",1) for line in path.read_text().splitlines()
        )}
        pair.require(entries[key] == rerun.INDEX_FILES[0], "Unexpected index source")
        subprocess.run(["git", "apply", str(change)], cwd=base / "src", check=True)
        entries[key] = rerun.sha(base / "src" / key)
        pair.require(entries[key] == rerun.INDEX_FILES[1], "Unexpected patched index")
        rerun.manifest(path, entries)
        plan["manifests"][side+"/core"] = rerun.sha(path)
"""
    extra = """    helpers.update({
        "scripts/openbind/profiling/" + path.name: path
        for path in [*rerun.adds_files(HERE, True), HERE / "adds_fast.py"]
    })"""
    replace(folder / PREP, FILES[PREP], [(helpers, both + helpers + "\n" + extra, 1)])
    # Only the two timed arms have the extra indexing calls. Strip them
    # after checking role-specific counts. Keep the optimizer call for
    # the original receiver verifier and compare the rest with 9310.
    anchor = (
        "    calls = json.loads(dispatch.read_bytes())\n"
        "    compiler_stats(directory, 8, False)"
    )
    replace(
        folder / "suite.py",
        smoke.SUITE,
        [
            (
                anchor,
                """    calls = json.loads(dispatch.read_bytes())
    if not reference and plan["case"] == "receiver-pair":
        from scripts.openbind.profiling import stack_optimizer_pair_rank as worker
        worker.counts(calls, plan.get("receiver_loop", False))
        del calls[rerun.INDEX_CALL], calls[worker.BATCH_CALL]
    compiler_stats(directory, 8, False)""",
                1,
            )
        ],
    )


def stage(root):
    folder = index.live.stage(root)
    for name, pin in FILES.items():
        src, dst = rerun.HERE / name, folder / name
        require(
            src.resolve(strict=True) == src
            and rerun.sha(src) == pin
            and not dst.exists()
            and not dst.is_symlink()
        )
        shutil.copyfile(src, dst)
    for src in rerun.adds_files(rerun.HERE, True):
        dst = folder / src.name
        require(not dst.exists() and not dst.is_symlink())
        shutil.copyfile(src, dst)
    require(rank.adapt(folder) == WORKER)
    _reader(folder)
    _prepare(folder)
    require(rerun.sha(folder / READER) == REPORT)
    return folder


def command(folder, node):
    cmd = index.live.command(folder, node)
    i = cmd.index("--candidate-smoke")
    require(cmd[i + 1] == "--stack-index-check")
    cmd[i : i + 2] = ["--stack-optimizer-pair", "--pairs", "1"]
    return cmd


def evidence():
    smoke.prior()
    archive = rerun.ROOT / "docs/research/profiling/hopper-20261225"
    path = archive / "index-optimizer-768-smoke.json"
    require(path.resolve(strict=True) == path and rerun.sha(path) == PROOF)
    return smoke.validate(json.loads(path.read_bytes(), object_pairs_hook=unique), JOB)


def verify(plan):
    raw = (json.dumps(plan, indent=2) + "\n").encode()
    require(
        hashlib.sha256(raw).hexdigest() == PLAN
        and plan["manifests"]
        == {
            "baseline/core": index.live.CORE,
            "candidate/core": smoke.CORE,
            "baseline/helpers": HELPERS,
            "candidate/helpers": HELPERS,
        }
        and plan["jobs"] == original.fields()["jobs"]
        and plan["changes"] == rerun.STACK_LOOP_CHANGES
        and plan["patch_sha256"] == original.PATCH
        and plan["stack_optimizer_rank_sha256"] == WORKER
        and plan["optimizer_smoke_job"] == JOB
        and plan["stop"] == 400
    )


def launch(folder, node, action="dry"):
    require(
        action in ("dry", "check", "submit") and rerun.sha(folder / READER) == REPORT
    )
    cmd = command(folder, node)
    cwd = folder.parents[2]
    dry = subprocess.check_output(cmd, cwd=cwd, text=True)
    plan, end = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    verify(plan)
    require(
        "baseline candidate-compiled 100\ncandidate candidate-batched 101\n"
        in dry[end:]
    )
    if action == "dry":
        print(dry, end="")
    else:
        evidence()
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
