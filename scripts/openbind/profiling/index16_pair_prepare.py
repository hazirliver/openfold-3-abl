"""Adapt fresh private 9551/9552 trees to compare index batching on 16 ranks."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import index16_pair as pair
from scripts.openbind.profiling import index16_smoke as smoke
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack16_delivery as delivery
from scripts.openbind.profiling import stack16_optimizer_prepare as base
from scripts.openbind.profiling.graph_depth import require

EXTRA = (
    "index16_pair.py",
    "index16_pair_rank.py",
    "index16_smoke.py",
    "index16_proof.py",
    "verify_index_batch.py",
)
PAIR_OUT = "067aa7dd2b49e853e8b9cc09209b8207d30a84b8ed2caf3f45299a696b246cf5"
LAUNCH_OUT = "8bfbe8e6c3bd4508c4ee451a49d6a7cd5820f51594b11d50251eaf57bf729ef6"


def render(text, launcher):
    """Reuse the tested two-tree assignment and both background receivers."""
    source = base.render(text, launcher)
    for old, new in (
        ("stack16_optimizer", "index16_pair"),
        ("stack16-optimizer", "stack16-index"),
        *zip(base.ROLES, pair.KEYS, strict=True),
    ):
        source = source.replace(old, new)
    if launcher:
        source = source.replace("rerun.LOOP_SCREEN_PATCH", "index16_pair.PATCH")
        source = source.replace("768 optimizer comparison", "768 indexing comparison")
    return source


def _launcher(path, launcher):
    before, after = (base.SOURCE, PAIR_OUT) if launcher else (base.LAUNCH, LAUNCH_OUT)
    require(
        path.resolve(strict=True) == path
        and path.stat().st_nlink == 1
        and rerun.sha(path) == before,
        "Changed delivery launcher",
    )
    path.write_text(render(path.read_text(), launcher))
    require(rerun.sha(path) == after, "Changed indexing launcher")
    subprocess.run(["bash", "-n", path], check=True)


def _core(root, plan):
    """Give both trees the same compiled loss, then apply only the 9721 delta."""
    base_src = root / "baseline/src"
    src = root / "candidate/src"
    loss = base_src / pair.LOSS
    require(
        plan["changes"] == {pair.LOSS: [rerun.CHUNK_BASE, rerun.CHUNK_SOURCE]}
        and loss.stat().st_nlink == 1
        and not loss.is_symlink()
        and rerun.sha(loss) == rerun.CHUNK_BASE
        and rerun.sha(src / pair.LOSS) == rerun.CHUNK_SOURCE
        and rerun.sha(rerun.HERE / "group-index-batch.patch") == smoke.BATCH,
        "Changed loss or index input",
    )
    shutil.copyfile(src / pair.LOSS, loss)
    tree = {
        str(p.relative_to(src)): rerun.sha(p) for p in src.rglob("*") if p.is_file()
    }
    updated = rerun.apply_experiment(
        src, tree, "group-index", overlay="group-index-batch"
    )
    require([tree[smoke.TARGET], updated[smoke.TARGET]] == smoke.CHANGE, "Wrong target")
    for name, pin in (("baseline", rerun.PHASE_CORE), ("candidate", smoke.CORE)):
        base._manifests(root / name, plan, "core")
        require(plan["manifests"][name + "/core"] == pin, "Changed stack core")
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
    delta = root / "candidate.patch"
    require(
        diff.returncode == 1
        and diff.stdout
        and delta.stat().st_nlink == 1
        and not delta.is_symlink(),
        "Wrong index delta or linked output",
    )
    delta.write_bytes(diff.stdout)
    require(rerun.sha(delta) == pair.PATCH, "Index patch differs from 9726")


def adapt(root, plan):
    root = Path(root)
    require(
        root.resolve(strict=True) == root
        and {p.name for p in root.iterdir()}
        == {"candidate", "baseline", "plan.json", "candidate.patch", "run_pair.sh"}
        and all(
            {p.name for p in (root / side).iterdir()} == {"src", "preflight", "runs"}
            and not any((root / side / "runs").iterdir())
            for side in pair.SIDES
        ),
        "Expected fresh, unlaunched delivery snapshots",
    )
    delivery.stage(root, plan)
    _core(root, plan)
    for side in pair.SIDES:
        tools = root / side / "src" / pair.TOOLS
        for name in EXTRA:
            with (tools / name).open("xb") as out:
                out.write((rerun.HERE / name).read_bytes())
        _launcher(tools / "launch.sh", False)
        base._manifests(root / side, plan, "helpers", EXTRA)
    _launcher(root / "run_pair.sh", True)
    del plan["stack16_delivery"], plan["delivery_rank_sha256"]
    plan.update(pair.fields(), launcher_sha256=PAIR_OUT)
    pair.stage(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan
