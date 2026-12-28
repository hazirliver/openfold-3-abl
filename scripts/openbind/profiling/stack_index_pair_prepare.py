"""Build two disposable timing snapshots from a fresh, unsubmitted 9452 smoke."""

import json
import shutil
import subprocess
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import stack_index_pair as pair
else:
    import stack_index_pair as pair

rerun = pair.rerun
HERE = Path(__file__).resolve().parent
EXTRA = (
    "queue_thread.py",
    "receive_rank.py",
    "receiver_pair.py",
    "stack_placement.py",
    "stack_index_pair.py",
    "stack_index_pair_rank.py",
)


def _replace(base, plan, name, additions):
    manifest = base / "preflight" / name
    records = {}
    for row in manifest.read_text().splitlines():
        digest, path = row.split("  ", 1)
        records[path] = digest
    for key, source in additions.items():
        target = base / "src" / key
        pair.require(
            (name == "core" and records.get(key) == rerun.CHUNK_BASE)
            or (name == "helpers" and not target.exists()),
            "Unexpected input to timing snapshot",
        )
        shutil.copyfile(source, target)
        records[key] = rerun.sha(target)
    rerun.manifest(manifest, records)
    plan["manifests"][f"{base.name}/{name}"] = rerun.sha(manifest)


def adapt(root, plan):
    """Run once immediately after prepare(..., stack_index_check=True)."""
    root = Path(root)
    rerun.validate_stack_index(plan)
    pair.require(
        pair.graph.read(root / "plan.json") == plan
        and {p.name for p in root.iterdir()}
        == {"baseline", "candidate", "candidate.patch", "plan.json", "run_pair.sh"}
        and all(
            {p.name for p in (root / side).iterdir()} == {"src", "preflight", "runs"}
            and not any((root / side / "runs").iterdir())
            for side in pair.SIDES
        )
        and rerun.sha(HERE / "group-index.patch") == rerun.INDEX_PATCH
        and rerun.sha(root / "candidate.patch") == rerun.STACK_INDEX_PATCH,
        "Expected a fresh indexing smoke",
    )
    pair.graph.sources(root, plan)
    # Only the verified compiled loss moves to the control. Leave the smoke
    # candidate's entire core unchanged, including the ordered group helper.
    loss = rerun.EXPERIMENTS["stack-compile"]
    _replace(root / "baseline", plan, "core", {loss: root / "candidate/src" / loss})
    helpers = {f"scripts/openbind/profiling/{name}": HERE / name for name in EXTRA}
    for side in pair.SIDES:
        _replace(root / side, plan, "helpers", helpers)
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
        cwd=root,
        stdout=subprocess.PIPE,
    )
    pair.require(diff.returncode == 1 and diff.stdout, "Missing ordered-index delta")
    (root / "candidate.patch").write_bytes(diff.stdout)
    del plan["stack_index_check"]
    plan.update(
        first=233,
        last=237,
        stop=400,
        observe=1,
        expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL],
        phase_probe_reference=rerun.PHASE_PROBE_REFERENCE,
        receiver_sha256=rerun.RECEIVER_SHA256,
        **pair.fields(),
    )
    pair.stage(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan
