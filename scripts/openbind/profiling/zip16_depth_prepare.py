"""Locally adapt two disposable, bounded delivery snapshots for D16 then D12."""

import json
import shutil
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import rerun, zip16_receive, zip16_receive_prepare
from scripts.openbind.profiling.graph_depth import require

change = zip16_receive_prepare.change
TOOLS = zip16_receive_prepare.TOOLS


def instrument(queue):
    """The constructor still uses D12. Change only the real iterator's depth."""
    require(rerun.sha(queue) == zip16_receive.PINS[queue.name], "Changed D12 source")
    change(
        queue,
        {
            "loader at depth 12.": (
                "loader constructed at depth 12 with a checked iterator depth."
            ),
            "class _Check:": "DEPTH = 12\nCLOCK = None\n\n\nclass _Check:",
            'row["prefetch"] == 12': 'row["prefetch"] == DEPTH',
            "prefetch=12,": "prefetch=DEPTH,",
            "        return ready.data": (
                "        CLOCK(iterator, request, received)\n        return ready.data"
            ),
            "                    iterator = create()": (
                "                    require(CLOCK is not None and DEPTH in (12, 16))\n"
                "                    loader.prefetch_factor = DEPTH\n"
                "                    iterator = create()"
            ),
            "                        check.owns(iterator)": (
                "                        iterator._prefetch_factor == DEPTH\n"
                "                        and iterator._send_idx == DEPTH\n"
                "                        and iterator._rcvd_idx == 0\n"
                "                        and check.owns(iterator)"
            ),
        },
    )


def adapt(root, plan):
    """Run instead of the receive adapter, prior to any rehearsal or submission."""
    from scripts.openbind.profiling import lead_cpu
    from scripts.openbind.profiling import zip16_depth as pair

    zip16_receive_prepare.adapt(root, plan, bounded=True)
    for side in pair.SIDES:
        src = root / side / "src"
        tools = src / TOOLS
        old = tools / "zip16_receive_rank.py"
        require(
            old.stat().st_nlink == 1
            and not old.is_symlink()
            and rerun.sha(old) == plan["zip16_receive_rank_sha256"],
            "Unexpected staged rank entry",
        )
        old.unlink()
        instrument(tools / "queue_thread.py")
        change(
            tools / "launch.sh",
            {
                "if [[ -e $tools/zip16_receive_rank.py ]]": (
                    "if [[ -e $tools/zip16_depth_rank.py ]]"
                ),
                "-s $tools/zip16_receive.py": "-s $tools/zip16_depth.py",
                "profiling/zip16_receive_rank.py'": "profiling/zip16_depth_rank.py'",
                "python -m scripts.openbind.profiling.zip16_receive ": (
                    "python -m scripts.openbind.profiling.zip16_depth "
                ),
                "    from scripts.openbind.profiling import zip16_receive\n": (
                    "    from scripts.openbind.profiling import "
                    "zip16_depth as zip16_receive\n"
                ),
            },
        )
        manifest = root / side / "preflight/helpers"
        paths = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
        paths.remove(f"{TOOLS}/{old.name}")
        for name in (
            "zip16_depth.py",
            "zip16_depth_rank.py",
            "lead_cpu.py",
            lead_cpu.TRACE,
            pair.TIMINGS,
        ):
            original = (
                rerun.HERE
                if name.endswith(".py")
                else (rerun.ROOT / "docs/research/profiling/hopper-20261225")
            )
            require(not (tools / name).exists(), "Unexpected depth file")
            shutil.copyfile(original / name, tools / name)
            paths.add(f"{TOOLS}/{name}")
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in paths})
        plan["manifests"][side + "/helpers"] = rerun.sha(manifest)
    launcher = root / "run_pair.sh"
    change(
        launcher,
        {
            "from scripts.openbind.profiling import rerun, zip16_receive\n": (
                "from scripts.openbind.profiling import rerun, "
                "zip16_depth as zip16_receive\n"
            ),
            "Two-host delivery comparison": "Two-host receiver depth comparison",
        },
    )
    del plan["zip16_receive_rank_sha256"]
    plan.update(pair.MARKERS, launcher_sha256=rerun.sha(launcher))
    pair.stage(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan
