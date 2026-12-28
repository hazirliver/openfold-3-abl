"""Install the seed-43 reader over a verified local optimizer rehearsal.

The original dry-only snapshot and its pins are preserved. This second
snapshot also permits only local simulation. Its extra checks run on
each completed arm before the worker creates the final verified marker.
"""

import argparse
import inspect
import json
import os
import subprocess
import tempfile
from pathlib import Path
from shutil import copyfile

from scripts.openbind.profiling import index_optimizer_seed as dry
from scripts.openbind.profiling import rerun, stack_seed_pair
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import stack_seed_pair_prepare as seed
from scripts.openbind.profiling import stack_seed_quality as quality
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

READER = "index_optimizer_seed_reader.py"
SOURCE = "a5262e2f1ab7718f6fdd9df2b5bcb1e5f5a9dad6eef3cf5e3ca836e51231a375"
PLAN = "088d7b1e3c39bd3fd3040a8c883177f45532cf0684a0cb6d7bbd60120875ebde"
SNAPSHOT = "904ac77f86adc6e33093b317b5edd9482adcf1cc500fdfb6d03b913396300347"
BRIDGE = """
def preflight(root, stage_dir):
    from scripts.openbind.profiling import index_optimizer_seed_reader as reader
    return reader.preflight(root, stage_dir)


def extract(root, compiled_job, batched_job, *, pending=None):
    from scripts.openbind.profiling import index_optimizer_seed_reader as reader
    return reader.extract(root, compiled_job, batched_job, pending=pending)


def postcheck(run, folder, key):
    from scripts.openbind.profiling import index_optimizer_seed_reader as reader
    return reader.postcheck(run, folder, key)


if __name__ == "__main__":
    from scripts.openbind.profiling import index_optimizer_seed_reader as reader
    reader.main()
"""


def _arm():
    """Keep the checked original worker, placement, telemetry and replay logic."""
    pair = dry.pair
    require(
        audit._digest(rerun.HERE / pair.READER) == pair.FILES[pair.READER],
        "Changed optimizer reader",
    )
    source = inspect.getsource(pair.original._arm)
    start, end = source.index("    # receiver_evidence"), source.index("    data = ")
    source = (
        source[:start]
        + "    from scripts.openbind.profiling import "
        + """index_optimizer_seed_reader as reader
    calls = identity[2]
    counts, heights = reader.dispatch(key, run, calls, identity[3])
"""
        + source[end:]
    )
    for old, new in (
        ("stack_placement as stack", "stack_seed_placement as stack"),
        ("Unmatched 9310 workload", "Unmatched seed-43 workload"),
        (
            "        first_clip_calls=",
            "        coverage=coverage(folder),\n"
            "        **counts,\n        first_clip_calls=",
        ),
    ):
        source = replace_once(source, old, new)
    return source


def _guard(path):
    # Keep the verified dry guard. Restore extraction with the per-seed checks.
    text, marker, _ = path.read_text().partition('\nif __name__ == "__main__":')
    require(marker, "Missing rehearsal boundary")
    anchor = "    graph.sources(root, plan)"
    text = replace_once(
        text,
        anchor,
        anchor
        + """
    from scripts.openbind.profiling import index_optimizer_seed_reader as reader
    reader.sources(root, plan)""",
    )
    text += "\n" + _arm() + "\n" + BRIDGE
    compile(text, path.name, "exec")
    path.write_text(text)


def _side(root, name):
    src = root / name / "src"
    tools = src / seed.TOOLS
    manifest = src.parent / "preflight/helpers"
    paths = [line.split("  ", 1)[1] for line in manifest.read_text().splitlines()]

    def new(filename):
        target = tools / filename
        require(
            not target.exists() and not target.is_symlink(), "Duplicate seed helper"
        )
        paths.append(str(seed.TOOLS / filename))
        return target

    for file in ("stack_seed_audit.py", "stack_seed_evidence.py"):
        copyfile(audit._file(rerun.HERE / file), new(file))
    # inputs and _schedule bind the eight-rank parent and learning rates.
    # The original seed helper imports the separate additions experiment.
    new("stack_seed_pair.py").write_text(
        "from scripts.openbind import check_audit\n"
        "from scripts.openbind.profiling import compare_runs, "
        "stack_seed_audit as audit\n"
        "from scripts.openbind.summarize import require\n\n"
        + inspect.getsource(stack_seed_pair.inputs)
        + "\n"
        + inspect.getsource(stack_seed_pair._schedule)
    )
    placement = new("stack_seed_placement.py")
    copyfile(tools / "stack_placement.py", placement)
    seed.rewrite(placement, seed.WORKER["stack_placement.py"])
    _guard(tools / dry.pair.READER)
    # Anchor every staged helper except the reader in the reader itself.
    rerun.manifest(manifest, {k: rerun.sha(src / k) for k in paths})
    reader = new(READER)
    require(audit._digest(rerun.HERE / READER) == SOURCE, "Changed seed reader")
    copyfile(rerun.HERE / READER, reader)
    seed.rewrite(
        reader,
        {
            "<HELPERS>": rerun.sha(manifest),
            "<LAUNCHER>": rerun.sha(root / "run_pair.sh"),
        },
    )
    rerun.manifest(manifest, {k: rerun.sha(src / k) for k in paths})
    return rerun.sha(manifest)


def _install(root):
    plan = dry.verify(root)
    preflight = "stack_optimizer_pair.preflight(Path.cwd(),stage)"
    seed.rewrite(
        root / "run_pair.sh", {"stack_optimizer_pair.references(stage)": preflight}
    )
    plan["launcher_sha256"] = rerun.sha(root / "run_pair.sh")
    for name in dry.pair.original.SIDES:
        plan["manifests"][name + "/helpers"] = _side(root, name)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")


def verify(root):
    path = root / "plan.json"
    require(
        audit._digest(path) == PLAN and quality.snapshot(root) == SNAPSHOT,
        "Unexpected seed-43 reader snapshot",
    )
    plan = audit._load(path)
    dry.pair.original.graph.sources(root, plan)
    return plan


def build(root):
    root = Path(root).absolute()
    dry.build(root)
    _install(root)
    return verify(root)


def rehearse(root):
    verify(root)
    subprocess.run(
        ["bash", "run_pair.sh", "dry"],
        cwd=root,
        check=True,
        env={"PATH": os.environ["PATH"], "PYTHONDONTWRITEBYTECODE": "1"},
        stdout=subprocess.PIPE,
    )
    verify(root)
    return dry._ledger(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dry"])
    parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        build(folder)
        print(
            json.dumps(
                dict(plan=PLAN, snapshot=SNAPSHOT, simulated_jobs=rehearse(folder)),
                indent=2,
            )
        )
