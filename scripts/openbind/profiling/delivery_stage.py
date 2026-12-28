"""Rehearse or launch a diagnostic repeat of the depth-12 10060/10061 pair.

Both roles get the same worker and receiver clocks. Timing from these jobs
is for attribution only. Keep all launch, parent, source and audit gates.
"""

import argparse
import json
import shutil
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import zip_index_retained as retained
from scripts.openbind.profiling import zip_index_retained_launch as launch
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

RANK = "3a565bb879990abd1255ea71886b557916d9537d21de7399f5f494346f4e1208"
READER = "a4e5dc375a4ae83a5227fabf5a3e05a25391be417c0bd8c23d2cf646b9c75e00"
PROBE = "0417372288d939cd44bdb9d41339882faa250ad03856c6141f73b8e6a438764c"
NAME = "delivery_probe.py"
BASE = retained.adapt


def _add(src):
    tools = src / retained.reuse.TOOLS
    source = rerun.HERE / NAME
    target = tools / NAME
    require(
        source.resolve(strict=True) == source
        and rerun.sha(source) == PROBE
        and not target.exists()
        and not target.is_symlink()
    )
    shutil.copyfile(source, target)
    worker = tools / retained.reuse.RANK
    replace(
        worker,
        RANK,
        [
            (
                "        with observe(attempt, rank, tools):",
                """        from scripts.openbind.profiling import delivery_probe

        zip_suffix.require(
            rerun.sha(Path(delivery_probe.__file__)) == plan["delivery_probe_sha256"],
            "Unexpected delivery instrumentation",
        )
        with observe(attempt, rank, tools), delivery_probe.instrument(
            worker, attempt / f"rank-{rank}"
        ):""",
                1,
            )
        ],
    )
    rank = rerun.sha(worker)
    replace(
        tools / retained.reuse.READER,
        READER,
        [
            (RANK, rank, 1),
            (
                "    common = dict(plan, jobs=graph.JOBS, changes={})",
                f'''    common = dict(plan, jobs=graph.JOBS, changes={{}})
    require(common.pop("delivery_probe_sha256", None) == "{PROBE}",
            "Expected the instrumented delivery diagnostic")''',
                1,
            ),
            (
                '        and rerun.sha(tools / "receive_rank.py")',
                """        and rerun.sha(tools / "delivery_probe.py")
        == plan["delivery_probe_sha256"]
        and rerun.sha(tools / "receive_rank.py")""",
                1,
            ),
        ],
    )
    manifest = src.parent / "preflight/helpers"
    keys = [line.split("  ", 1)[1] for line in manifest.read_text().splitlines()]
    keys.append(str(target.relative_to(src)))
    require(len(keys) == len(set(keys)))
    rerun.manifest(manifest, {key: rerun.sha(src / key) for key in keys})
    return rank, rerun.sha(manifest)


def adapt(root, plan):
    plan = BASE(root, plan)
    require(rerun.sha(root / "plan.json") == retained.PLAN)
    pins = {_add(root / side / "src") for side in retained.zip_suffix.SIDES}
    require(len(pins) == 1)
    rank, helpers = pins.pop()
    plan.update(suffix_gc_sha256=rank, delivery_probe_sha256=PROBE)
    for side in retained.zip_suffix.SIDES:
        plan["manifests"][side + "/helpers"] = helpers
    retained.zip_suffix.graph.sources(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    action = "check" if args.check else "submit" if args.submit else "dry"
    with patch.object(launch.pair, "adapt", adapt):
        launch.launch(args.worker, action)


if __name__ == "__main__":
    main()
