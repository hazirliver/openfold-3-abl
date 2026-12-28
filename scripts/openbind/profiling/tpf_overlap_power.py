"""Read board activity for the trial-first concurrent compilation pair, seed 42.

Save tpf-overlap-768-pair.json and tpf-overlap-768-pair-blocks.json, then pipe
--emit to PYTHONPATH=candidate/src python3 -BS - in that campaign. Compare
--candidate-digest on two independent exports before binding MATRIX. Use
--check and --report with the exported JSON on stdin.
"""

import hashlib
import inspect
import json
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_adds_power as prior
from scripts.openbind.profiling import tpf_dual_power as dual
from scripts.openbind.profiling import tpf_overlap_pair as pair
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.index_optimizer_power import run_cli

STEM = "tpf-overlap-768"
ROLES = pair.ROLES
MATRIX = "9897321f40c556e7bc25c97a723be24f9ffcdc1153e00bcdacf0e3b4a9b37e9a"


def _adapter():
    """Use the existing 8-rank window, board, cadence and block checks."""
    return patch.multiple(prior, STEM=STEM, ROLES=ROLES, timing=pair, MATRIX=MATRIX)


def _sources(root, pins):
    """Check the verified launch snapshot before loading any private imports."""

    def verify(path, stamp):
        require(
            path.resolve(strict=True) == path
            and path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == stamp
        )

    plan = root / "plan.json"
    verify(plan, pins["plan"])
    data = json.loads(plan.read_bytes(), object_pairs_hook=unique)
    manifest = root / "candidate/preflight/helpers"
    verify(manifest, pins["helpers"])
    require(
        data["manifests"]["candidate/helpers"] == pins["helpers"]
        and data["tpf_joint_text"] == pins["text"]
        and data["train_seed"] == 42
    )
    src = root / "candidate/src"
    names = set()
    for line in manifest.read_text().splitlines():
        stamp, name = line.split("  ", 1)
        verify(src / name, stamp)
        names.add(name)
    reader = "scripts/openbind/profiling/stack_joint_pair.py"
    require(reader in names)
    from scripts.openbind.profiling import compare_runs, stack_joint_pair

    require(Path(stack_joint_pair.__file__) == src / reader)
    attempt = compare_runs.attempt(root, "candidate", "candidate-joint-tiles")
    verify(attempt / "tools/prebuild.sh", pins["prebuild"])


def emit():
    with _adapter():
        record, blocks = prior._receipts()
    jobs = tuple(record[k]["job"] for k in ROLES)
    header = prior.base._header(record, blocks)
    code = f"""import hashlib, json, sys
from pathlib import Path
from bisect import bisect_left
JOBS={jobs!r}
ROLES={ROLES!r}
DRAWS={dual.DRAWS!r}
HEADER={header!r}
PINS={pair.snapshot()!r}
{inspect.getsource(require)}
{inspect.getsource(unique)}
{inspect.getsource(_sources)}
{inspect.getsource(dual.digest)}
{inspect.getsource(dual.power.cells)}
{inspect.getsource(dual.export)}
try:
    _sources(Path.cwd(),PINS)
    from scripts.openbind.profiling import observations
    from scripts.openbind.summarize import require
    result=export(Path.cwd(),JOBS,HEADER["timing"],HEADER["columns"],cells)
    print(json.dumps(HEADER | result, allow_nan=False))
except Exception:
    sys.exit("Failed to reconcile concurrent training power and timing")
"""
    compile(code, "overlap-power", "exec")
    return code


def check(data, *, candidate=False):
    with _adapter():
        return prior.check(data, candidate=candidate)


def report(data):
    check(data)
    with _adapter():
        record, blocks = prior._receipts()
    control, trial = (record[k]["job"] for k in ROLES)
    left, right, _, _ = dual.group_updates(data, ROLES, dual.DRAWS, None)
    lines = [
        "# H100 activity with concurrent compilation at 768 tokens",
        "",
        f"[Original {control} → tiles {trial}]({STEM}-pair.json) compares "
        "the installed operators with both custom operators on eight H100s. "
        "Tiles ran first with training seed 42. Updates 221–400 exclude startup "
        f"and warmup. Timed throughput changed by {blocks['throughput_pct']:+.2f}% "
        f"over [12 matched blocks]({STEM}-pair-blocks.json). GPU activity "
        f"changed by {right['active'] - left['active']:+.2f} percentage points "
        f"and mean power by {right['watts'] - left['watts']:+.1f} W/GPU "
        f"({100 * left['watts'] / 700:.1f}% → {100 * right['watts'] / 700:.1f}% "
        "of the 700 W limit).",
        "",
        "| Recycles | Wins | Mean rank s/update | Saved ms | GPU active % | "
        "W/GPU | 100% active, % | 100% active and ≥630 W, % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in (None, 0, 1, 2, 3):
        a, b, savings, _ = dual.group_updates(data, ROLES, dual.DRAWS, r)
        lines.append(
            f"| {'All' if r is None else r} "
            f"| {sum(x > 0 for x in savings)}/{len(savings)} "
            f"| {a['seconds']:.3f} → {b['seconds']:.3f} "
            f"| {1000 * (a['seconds'] - b['seconds']):+.1f} "
            f"| {a['active']:.2f} → {b['active']:.2f} "
            f"| {a['watts']:.1f} → {b['watts']:.1f} "
            f"| {a['full']:.1f} → {b['full']:.1f} "
            f"| {a['full_hot']:.2f} → {b['full_hot']:.2f} |"
        )
    lines += [
        "",
        "Wins count updates with lower mean rank time. Throughput uses the "
        "slowest cumulative rank. Activity includes collective waits. "
        f"[Board measurements]({STEM}-power.json) weight activity by time and "
        "divide counter energy by GPU seconds for watts. The last two columns "
        "give shares of samples. Both conditions must hold in the same sample "
        "for the last column. Roughly two-second polling can miss brief peaks. "
        "This window cannot measure the cost of compiling at startup.",
    ]
    return "\n".join(lines)


def main():
    run_cli(__doc__, emit, check, report, compact=True)


if __name__ == "__main__":
    main()
