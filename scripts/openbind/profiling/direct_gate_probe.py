"""Factorial stack test retaining direct gradient stores without split reduction.

The first stack trial favored direct stores alone. Check the isolated stack
receipt before rehearsing the four-arm crossover with the exact BF16 gate.
Use worker-N to rehearse, --submit worker-N to run or --validate JOB on the
result of the --emit reader.
"""

import json
from pathlib import Path

from scripts.openbind.profiling import gate_stack_probe as base
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

NAME = "tpf-direct-gate"
LAYOUT = "74d32d40132b82f5d12436fbe2210af4daf49a8153c7708c8bd6c5cc99a9cc20"


def stage(root):
    evidence = rerun.ROOT / "docs/research/profiling/hopper-20261228/layout.json"
    require(evidence.resolve(strict=True) == evidence and rerun.sha(evidence) == LAYOUT)
    row = json.loads(evidence.read_bytes(), object_pairs_hook=unique)
    result = row["summary"]
    require(
        row["job_id"] == 10443
        and row["copies"]["trial"]["qkv"] == 0
        and result["direct"]["saved_ms"] > result["split"]["saved_ms"] > 0
        and result["direct"]["faster_pairs"] >= 10
    )
    folder = base.stage(Path(root))
    # The observation-only keep-one traversal must also disable the extra stream.
    layout = folder / "layout_stack.py"
    replace(
        layout,
        rerun.sha(layout),
        [
            ('arm in ("split", "split_keep1")', "False", 1),
        ],
    )
    gate = folder / "gate_stack.py"
    replace(
        gate,
        rerun.sha(gate),
        [
            ('"split"', '"direct"', 3),
            (
                "gate=GATE, retain=KEEP",
                "gate=GATE, retain=KEEP, split_enabled=False",
                1,
            ),
            ("direct split backward", "direct stores without a second stream", 1),
        ],
    )
    for name, count in (
        ("hopper_probe.sh", 1),
        ("hopper.sbatch", 1),
        ("hopper_checks.py", 2),
    ):
        dst = folder / name
        replace(dst, rerun.sha(dst), [(base.NAME, NAME, count)])
    return folder


_runner = base.base.base.combo.stack.build.joint._private_runner()
_runner.NAME = NAME
_runner.stage = stage
_runner.__doc__ = __doc__
main = _runner.main

if __name__ == "__main__":
    main()
