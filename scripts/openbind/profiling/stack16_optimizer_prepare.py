"""Build the two-host optimizer comparison from a fresh delivery snapshot.

Keep the compiled workload and the background handoff in both arms. Only the
two optimizer files differ. All changes are confined to the private trees.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import graph_depth, rerun
from scripts.openbind.profiling import stack16_delivery as delivery
from scripts.openbind.profiling.stack16_delivery_prepare import TOOLS

require = graph_depth.require
HERE = rerun.HERE
SOURCE = "3086c915c0bea14154f1235af51918f4dcd819557aa2189a1a16c6a4e87e88c1"
LAUNCH = "b0e2285f005f5e1c28ed01cc31260e97665a6c6907cd4897daac8a35e51d2c91"
PAIR_OUT = "6d9114be270d77576b1c966c5092bc1895480a70b3d608c847d52afaeaa28460"
LAUNCH_OUT = "ff60ddfba5c91a53a8efb90e405201a6de658f920d175976455917cc1661630c"
EXTRA = (
    "stack16_optimizer_smoke.py",
    "stack16_optimizer.py",
    "stack16_optimizer_rank.py",
)
ROLES = ("candidate-scale-compiled", "candidate-scale-batched")


def _stage_launcher(path, *, pair):
    old, new = (SOURCE, PAIR_OUT) if pair else (LAUNCH, LAUNCH_OUT)
    require(
        not path.is_symlink() and path.stat().st_nlink == 1 and rerun.sha(path) == old,
        "Unexpected two-host delivery launcher",
    )
    text = render(path.read_text(), pair)
    path.write_text(text)
    require(rerun.sha(path) == new, "Unexpected two-host optimizer launcher")
    subprocess.run(["bash", "-n", path], check=True)


def render(text, pair):
    """Pin the private launcher edits and bind each job to a distinct source."""

    def one(original, updated):
        nonlocal text
        require(text.count(original) == 1, "Unrecognized delivery anchor")
        text = text.replace(original, updated)

    if pair:
        one("rerun.STACK_PLACEMENT_PATCH", "rerun.LOOP_SCREEN_PATCH")
        one("candidate/plan/candidate-scale-sync", "baseline/plan/candidate-scale-sync")
        one("Two-host 768 delivery comparison", "Two-host 768 optimizer comparison")
    else:
        # Remove the stock-only dispatch check. The paired reader checks the
        # 16-rank smoke heights, plus CLIP=1 only on the batched source tree.
        start = text.index("    python - \"$run\" <<'SCALE'")
        stop = text.index("\nSCALE\n", start) + len("\nSCALE\n")
        one(text[start:stop], "")
        one(
            '    [[ $C == "$PAIR_ROOT/candidate" && -s $tools/compile_chunk.py ]]',
            "    [[ -s $tools/compile_chunk.py ]]\n"
            "    [[ $RUN_KEY == candidate-scale-sync"
            ' && $C == "$PAIR_ROOT/baseline" ||\n'
            "       $RUN_KEY == candidate-scale-receive"
            ' && $C == "$PAIR_ROOT/candidate" ]]',
        )
    for source, target in (
        ("stack16_delivery", "stack16_optimizer"),
        ("stack16-delivery", "stack16-optimizer"),
        *zip(delivery.KEYS, ROLES, strict=True),
    ):
        text = text.replace(source, target)
    return text


def _manifests(base, plan, name, additions=()):
    path = base / "preflight" / name
    keys = {line.split("  ", 1)[1] for line in path.read_text().splitlines()}
    keys.update(f"{TOOLS}/{filename}" for filename in additions)
    rerun.manifest(path, {k: rerun.sha(base / "src" / k) for k in keys})
    plan["manifests"][base.name + "/" + name] = rerun.sha(path)


def _core(root, plan):
    """Require the exact source hashes of 9490 and 9491, including the delta."""
    path = rerun.EXPERIMENTS["stack-compile"]
    base = root / "baseline/src"
    src = root / "candidate/src"
    require(
        plan["changes"] == {path: [rerun.CHUNK_BASE, rerun.CHUNK_SOURCE]}
        and rerun.sha(base / path) == rerun.CHUNK_BASE
        and rerun.sha(src / path) == rerun.CHUNK_SOURCE
        and not (base / path).is_symlink()
        and (base / path).stat().st_nlink == 1,
        "Unexpected compiled workload",
    )
    shutil.copyfile(src / path, base / path)
    tree = {
        str(p.relative_to(src)): rerun.sha(p) for p in src.rglob("*") if p.is_file()
    }
    for layer in rerun.LOOP_PATCHES:
        tree = rerun.apply_experiment(src, tree, layer)
    for tag, pin in (
        ("baseline", rerun.PHASE_CORE),
        ("candidate", rerun.STACK_LOOP_CORE),
    ):
        _manifests(root / tag, plan, "core")
        require(plan["manifests"][tag + "/core"] == pin, "Changed optimizer core")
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
        stdout=subprocess.PIPE,
        cwd=root,
    )
    require(diff.returncode == 1 and diff.stdout, "Missing optimizer changes")
    delta = root / "candidate.patch"
    require(delta.stat().st_nlink == 1 and not delta.is_symlink(), "Linked patch")
    delta.write_bytes(diff.stdout)
    require(rerun.sha(delta) == rerun.LOOP_SCREEN_PATCH, "Changed optimizer patch")


def adapt(root, plan, optimizer_smoke_reference):
    from scripts.openbind.profiling import stack16_optimizer as pair

    root = Path(root)
    require(
        root.resolve() == root
        and not (root / "submission").exists()
        and all(
            {p.name for p in (root / s).iterdir()} == {"src", "preflight", "runs"}
            and not any((root / s / "runs").iterdir())
            for s in ("baseline", "candidate")
        )
        and pair.KEYS == ROLES,
        "Expected an unused 16-rank delivery snapshot",
    )
    delivery.stage(root, plan)
    _core(root, plan)
    for side in ("baseline", "candidate"):
        tools = root / side / "src" / TOOLS
        for name in EXTRA:
            with (tools / name).open("xb") as out:
                out.write((HERE / name).read_bytes())
        _stage_launcher(tools / "launch.sh", pair=False)
        _manifests(root / side, plan, "helpers", EXTRA)
    _stage_launcher(root / "run_pair.sh", pair=True)
    del plan["stack16_delivery"], plan["delivery_rank_sha256"]
    plan.update(pair.fields(optimizer_smoke_reference), launcher_sha256=PAIR_OUT)
    pair.stage(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan
