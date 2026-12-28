"""Adapt fresh private 9551/9552 trees to compare ordered additions on 16 ranks."""

import json
import subprocess
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import adds16_pair as pair
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack16_delivery as delivery
from scripts.openbind.profiling import stack16_optimizer_prepare as base
from scripts.openbind.profiling.graph_depth import require

ALIAS = {"adds16_callbacks.py": "stack_adds_pair_rank.py"}
EXTRA = (
    "adds16_pair.py",
    "adds16_pair_rank.py",
    "adds_fast.py",
    "adds16_smoke.py",
    "adds16_proof.py",
    *(name for name, _ in rerun.adds_helpers(True).values()),
    *ALIAS,
)
PAIR_OUT = "f846762661c55db5ad4aad200b761e653c90cdd8119b959be1d8e47f77b53187"
LAUNCH_OUT = "c697e765abd5e00a3a0343173bce08504604b71fdaa924e5511e1a5f911c48f9"


def render(text, launcher):
    """Keep a single compiled tree and give the first slot to the fused job."""
    for old, new in (
        ("stack16_delivery", "adds16_pair"),
        ("stack16-delivery", "stack16-adds"),
        *zip(delivery.KEYS, reversed(pair.KEYS), strict=True),
    ):
        text = text.replace(old, new)
    if launcher:
        text = text.replace(
            "768 delivery comparison", "768 ordered additions comparison"
        )
    return text


def _launcher(path, launcher):
    before, after = (base.SOURCE, PAIR_OUT) if launcher else (base.LAUNCH, LAUNCH_OUT)
    require(
        path.resolve(strict=True) == path
        and path.stat().st_nlink == 1
        and rerun.sha(path) == before,
        "Changed delivery launcher",
    )
    path.write_text(render(path.read_text(), launcher))
    require(rerun.sha(path) == after, "Changed additions launcher")
    subprocess.run(["bash", "-n", path], check=True)


def adapt(root, plan):
    root = Path(root)
    require(
        root.resolve(strict=True) == root
        and {p.name for p in root.iterdir()}
        == {"candidate", "baseline", "plan.json", "candidate.patch", "run_pair.sh"}
        and all(
            {p.name for p in (root / side).iterdir()} == {"src", "preflight", "runs"}
            and not any((root / side / "runs").iterdir())
            for side in ("baseline", "candidate")
        ),
        "Expected fresh, unlaunched delivery snapshots",
    )
    delivery.stage(root, plan)
    for side in ("baseline", "candidate"):
        tools = root / side / "src" / pair.TOOLS
        for name in EXTRA:
            with (tools / name).open("xb") as out:
                out.write((rerun.HERE / ALIAS.get(name, name)).read_bytes())
        _launcher(tools / "launch.sh", False)
        base._manifests(root / side, plan, "helpers", EXTRA)
    _launcher(root / "run_pair.sh", True)
    del plan["stack16_delivery"], plan["delivery_rank_sha256"]
    plan.update(pair.fields(), launcher_sha256=PAIR_OUT)
    pair.stage(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan
