"""Stage the seed-42 checkpoint comparison for the indexed-first repeat.

Use EMPTY_DIR repeat-gPt0JyV5 TIMING.json with the full timing export.
Inside EMPTY_DIR, scripts/openbind/profiling/index_reverse_quality.sh accepts
dry|check|submit CAMPAIGN WORKER or read CAMPAIGN zip-eval-XXXXXXXX JOB.
"""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

from scripts.openbind.profiling import index_batch_quality as original
from scripts.openbind.profiling import index_batch_reverse as reverse
from scripts.openbind.profiling import rerun, stack_seed_audit
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

CAMPAIGN = "repeat-gPt0JyV5"
JOBS = (9874, 9873)  # Control, indexed throughout scoring and reporting.
TOOLS, NEW = original.TOOLS, "index_reverse_quality"
SCRIPT = TOOLS / (NEW + ".sh")
TEMPLATE = "ea5db269b6216b03e4e28df300551ef56ad32eaea5eefd078a273bcedc7f3641"


def _validate(report, jobs, *, seed43):
    require(seed43 is False and jobs == JOBS, "Unexpected indexing endpoints")
    return reverse.validate(report, jobs)


def _private_panel():
    """Give the pinned seed-42 generator a private namespace and timing reader."""
    path = stack_seed_audit._file(Path(original.__file__))
    require(rerun.sha(path) == TEMPLATE, "Changed indexing panel template")
    spec = spec_from_file_location("_reverse_index_panel", path)
    panel = module_from_spec(spec)
    spec.loader.exec_module(panel)
    panel.NEW, panel.SCRIPT, panel.PLAN = NEW, SCRIPT, reverse.PLAN
    # snapshot() still rebuilds both trees and checks the full plan, the
    # installed reader and the unchanged batch verifier against their pins.
    panel.timing = SimpleNamespace(
        **(
            vars(original.timing)
            | dict(
                stage=reverse.stage,
                launch=reverse.launch,
                validate=_validate,
                REPORT=reverse.REPORT,
                HELPERS=reverse.HELPERS,
            )
        )
    )
    base_driver, base_launcher = panel.driver, panel.launcher

    def driver(source, *, seed43):
        source = base_driver(source, seed43=seed43)
        for field in ("analysis_job", "LAST"):
            source = replace_once(source, f"{field}=JOBS[-1]", f"{field}=max(JOBS)")
        return source

    def launcher(source, stamp, *, seed43):
        source = base_launcher(source, stamp, seed43=seed43)
        # The submission ledger is chronological. pair.extract and the two
        # checkpoint lookups still take the control first.
        source = replace_once(
            source,
            r"baseline candidate-control 9490\ncandidate candidate-index 9491",
            r"candidate candidate-index 9491\nbaseline candidate-control 9490",
        )
        return replace_once(
            source,
            "Control 9490 then batched indexing 9491",
            "Batched indexing 9491 then control 9490",
        )

    panel.driver, panel.launcher = driver, launcher
    return panel


def stage(root, campaign, report):
    require(campaign == CAMPAIGN, "Wrong indexed-first campaign")
    return _private_panel().stage(root, campaign, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("campaign")
    cli.add_argument("timing", type=Path)
    args = cli.parse_args()
    print(
        stage(
            args.directory,
            args.campaign,
            stack_seed_audit._load(args.timing.absolute()),
        )
    )
