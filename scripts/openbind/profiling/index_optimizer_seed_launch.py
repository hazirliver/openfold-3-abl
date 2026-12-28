"""Run the verified reversed seed-43 optimizer comparison on one idle worker.

Both training jobs use the same audited parent, worker and eight GPUs. The
second job depends on successful completion and verification of the first.
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from scripts.openbind.profiling import index_batch_seed as template
from scripts.openbind.profiling import index_optimizer_seed_stage as stage
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import stack_seed_pair_prepare as seed
from scripts.openbind.profiling import stack_seed_quality as quality
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

PLAN = "ae2cb6c9c10c1c3f691c679b1d4d29104ca78e2a6e241ceeaba3753802f87016"
SNAPSHOT = "ab04ef983f94e1bc91ee7045c3b04fa8b45abd4b9bea8cf1db66144fdf29fde0"
DRY_NODE = (
    '[[ $node == dry && $STAGE == "$PAIR_ROOT" && $(type -t sbatch) == function ]]'
)
LIVE_NODE = """if [[ $node == dry ]]; then
    [[ $STAGE == "$PAIR_ROOT" && $(type -t sbatch) == function ]]
else
    [[ $node =~ ^worker-([0-9]|10)$ && $(type -t sbatch) == file ]]
    [[ $PAIR_ROOT == "$STAGE"/profiling/repeat-???????? ]]
    [[ $PARENT == parent-cueq-384-9662 && $RUNTIME == 8399 ]]
    [[ $AUDIT_384 == audit-9634 && $AUDIT_768 == audit-9635 ]]
fi"""


def _side(root, name, old_launcher):
    src = root / name / "src"
    tools = src / seed.TOOLS
    path = root / name / "preflight/helpers"
    reader = tools / stage.READER
    entry = str(reader.relative_to(src))
    files = [s.split("  ", 1)[1] for s in audit._file(path).read_text().splitlines()]
    require(
        files.count(entry) == 1 and len(files) == len(set(files)), "Invalid manifest"
    )
    files.remove(entry)
    hashes = {k: rerun.sha(src / k) for k in files}
    rerun.manifest(path, hashes)
    old = rerun.sha(path)
    launch = tools / "launch.sh"
    seed.rewrite(launch, {DRY_NODE: LIVE_NODE})
    command = str(launch.relative_to(src))
    require(command in hashes, "Missing worker launcher")
    hashes[command] = rerun.sha(launch)
    rerun.manifest(path, hashes)
    seed.rewrite(
        reader, {old: rerun.sha(path), old_launcher: rerun.sha(root / "run_pair.sh")}
    )
    rerun.manifest(path, hashes | {entry: rerun.sha(reader)})
    return rerun.sha(path)


def _install(root):
    plan = stage.verify(root)
    launch = root / "run_pair.sh"
    seed.rewrite(
        launch,
        {
            "[[ $action == dry ]]\n": (
                "[[ $action == dry || ( $action == submit && "
                "$node =~ ^worker-([0-9]|10)$ ) ]]\n"
            )
        },
    )
    for side in stage.dry.pair.original.SIDES:
        plan["manifests"][side + "/helpers"] = _side(
            root, side, plan["launcher_sha256"]
        )
    plan["launcher_sha256"] = rerun.sha(launch)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")


def verify(root):
    path = root / "plan.json"
    require(
        audit._digest(path) == PLAN and quality.snapshot(root) == SNAPSHOT,
        "Changed seed-43 optimizer launch",
    )
    plan = audit._load(path)
    stage.dry.pair.original.graph.sources(root, plan)
    return plan


def build(root):
    stage.build(root)
    _install(root)
    return verify(root)


def launcher():
    source = template.launcher(template.PARENT, template.DIGEST, SNAPSHOT)
    source = replace_once(
        source, "import stack_index_seed_pair as s", "import stack_optimizer_pair as s"
    )
    return replace_once(
        source,
        "^(baseline candidate-control|candidate candidate-index)",
        "^(baseline candidate-compiled|candidate candidate-batched)",
    )


def run(worker, mode):
    require(
        mode in ("dry", "check", "submit")
        and re.fullmatch("worker-([0-9]|10)", worker),
        "Invalid mode or worker",
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        build(root)
        script = launcher()
        subprocess.run(["bash", "-n", "-c", script], check=True)
        command = ["bash", "-c", script, str(template.SCRIPT), mode, worker, str(root)]
        if mode == "dry":
            subprocess.run(
                command,
                env={"PATH": os.environ["PATH"], "PYTHONDONTWRITEBYTECODE": "1"},
                check=True,
                stdout=subprocess.PIPE,
            )
            verify(root)
            return stage.dry._ledger(root)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("dry", "check", "submit"))
    cli.add_argument("worker")
    args = cli.parse_args()
    result = run(args.worker, args.mode)
    if result:
        print(json.dumps(dict(plan=PLAN, snapshot=SNAPSHOT, simulated_jobs=result)))
