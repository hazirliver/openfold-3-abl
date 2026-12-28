"""Read board activity for the control-first concurrent compilation pair, seed 43.

Save tpf-overlap-seed43-768-pair.json and the matching -pair-blocks.json.
Pipe --emit to PYTHONPATH=candidate/src python3 -BS - in that campaign.
Compare --candidate-digest on two independent exports before binding MATRIX.
Use --check and --report with the exported JSON on stdin.
"""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import tpf_overlap_power as prior
from scripts.openbind.profiling import tpf_overlap_seed as timing
from scripts.openbind.profiling import tpf_overlap_seed_stage as stage
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_seed_stage import replace_once

STEM = "tpf-overlap-seed43-768"
ROLES = prior.ROLES
MATRIX = "11fe666bd1b0c0a5bc8b17afa562f5da045d263ad253944a19615b582d710fda"


def _sources(root, pins):
    """Authenticate the seed reader and trial-only wrapper before export."""

    def verify(path, stamp):
        require(
            path.resolve(strict=True) == path
            and path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == stamp
        )

    plan = root / "plan.json"
    verify(plan, pins["plan"])
    data = json.loads(plan.read_bytes(), object_pairs_hook=unique)
    verify(root / "run_pair.sh", data["launcher_sha256"])
    src = root / "candidate/src"
    manifest = root / "candidate/preflight/helpers"
    verify(manifest, pins["helpers"])
    require(data["manifests"]["candidate/helpers"] == pins["helpers"])
    names = set()
    for line in manifest.read_text().splitlines():
        stamp, name = line.split("  ", 1)
        verify(src / name, stamp)
        names.add(name)
    require(pins["reader"] in names)
    from scripts.openbind.profiling import compare_runs, stack_dual_seed_pair

    # extract() also validates both full source trees, the ledger and startup.
    require(Path(stack_dual_seed_pair.__file__) == src / pins["reader"])
    for i, key in enumerate(stack_dual_seed_pair.KEYS):
        attempt = compare_runs.attempt(root, "candidate", key)
        job = (attempt / "job").read_text()
        wrapper = attempt / "tools/prebuild.sh"
        require(
            job.count(pins["wrap"] + "srun -N") == i
            and job.count('source "$ATTEMPT/tools/prebuild.sh"') == i
            and "stack_dual_seed_pair.postcheck(" in job
        )
        if i:
            verify(wrapper, pins["prebuild"])
        else:
            require(not wrapper.exists() and not wrapper.is_symlink())


def _snapshot():
    return dict(
        plan=stage.PLAN,
        helpers=stage.HELPERS,
        reader=str(stage.seed.TOOLS / stage.READER),
        wrap=stage.overlap.WRAP,
        prebuild=stage.PREBUILD,
    )


@contextmanager
def _reader():
    """Use the audited draws for the export, matrix digest and recycle groups."""
    draws = prior.dual.DRAWS43
    require(draws == [int(x) for x in stage.audit.SCHEDULE[200:]])
    pair = SimpleNamespace(
        validate=lambda record, jobs: timing.validate(record, *jobs), snapshot=_snapshot
    )
    with (
        patch.object(prior.dual, "DRAWS", draws),
        patch.multiple(prior, STEM=STEM, MATRIX=MATRIX, pair=pair, _sources=_sources),
    ):
        yield


def emit():
    with _reader():
        code = prior.emit()
    return replace_once(
        code, "import stack_joint_pair as pair", "import stack_dual_seed_pair as pair"
    )


def check(data, *, candidate=False):
    with _reader():
        return prior.check(data, candidate=candidate)


def report(data):
    with _reader():
        text = prior.report(data)
    return replace_once(
        text,
        "Tiles ran first with training seed 42.",
        "The installed control ran first with training seed 43.",
    )


def main():
    prior.run_cli(__doc__, emit, check, report, compact=True)


if __name__ == "__main__":
    main()
