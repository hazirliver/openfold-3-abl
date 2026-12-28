"""Stage the 10 evaluations for the two-node ordered-additions comparison.

Use EMPTY_DIR CAMPAIGN TIMING.json. From EMPTY_DIR the generated script
accepts dry, check or submit with CAMPAIGN WORKER, or read CAMPAIGN EVAL JOB.
"""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from scripts.openbind.profiling import adds16_pair_check as timing
from scripts.openbind.profiling import adds16_pair_launch as pair
from scripts.openbind.profiling import adds16_pair_power as power
from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_pair_quality as original
from scripts.openbind.profiling import rerun, stack_seed_audit
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_seed_stage import replace_once

CAMPAIGN = "repeat-tXQccV6O"
JOBS = (9955, 9954)
TOOLS, NEW = original.TOOLS, "adds16_pair_quality"
SCRIPT = TOOLS / (NEW + ".sh")
SMOKE = pair.pair.SMOKE + "/candidate/runs/compare-turbo-768-9953"
TEMPLATE = "f7eb2e19fd6e7d8ab508cbe73b3683ed2420518d75a0b4ce021be3735d1bfb60"


def snapshot():
    pair.evidence()
    with tempfile.TemporaryDirectory() as tmp:
        tools = pair.stage(Path(tmp).resolve() / "pilot")
        require(rerun.sha(tools / "adds16_pair.py") == power.READER)
        output = subprocess.check_output(
            pair.command(tools, ["worker-1", "worker-6"]),
            cwd=tools.parents[2],
            text=True,
        )
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(output)
    pins(plan)
    return plan


def pins(plan):
    pair.verify(plan)
    digest = hashlib.sha256((json.dumps(plan, indent=2) + "\n").encode()).hexdigest()
    require(digest == power.PLAN)
    return dict(
        plan=digest,
        helpers=pair.HELPERS,
        launcher=pair.prep.PAIR_OUT,
        reader=power.READER,
    )


def qualification(report):
    timing.validate(report, JOBS)
    return JOBS


def validate(report, training, job):
    qualification(training)
    require(type(job) is int and job == report["quality_job"] and job > max(JOBS))
    card.panel(card.ADDS16, 768, report)
    return report


def _driver(source):
    # Preserve baseline and candidate as evaluator labels. Both refer to
    # training runs in candidate/src, selected by different ledger entries.
    for old, new in (
        ("9887 < jobs[0] < jobs[1]", f"(name, jobs) == ({CAMPAIGN!r}, {JOBS!r})"),
        ('ROLES = ("control", "indexed")', 'ROLES = ("original", "fused")'),
        ("indexed minus control", "fused minus original"),
        (
            "slot = pair.SIDES.index(side)",
            'slot = tuple(panel.ARMS).index(side)\n    side = "candidate"',
        ),
        ("zip(pair.SIDES, jobs", "zip(panel.ARMS, jobs"),
        ("zip(pair.SIDES, CORE", 'zip(("baseline", "candidate"), CORE'),
        (
            "plan = pair.preflight(root, stage)",
            'pair.preflight(root, stage)\n    plan = pair.read(root / "plan.json")',
        ),
        (
            'plan["additions_smoke_reference"] == SMOKE',
            'plan["additions_smoke_reference"] == pair.SMOKE',
        ),
        ('arm["first_index_calls"] == 20 * i', 'arm["coverage"][role] == 153600'),
        ("analysis_job=jobs[-1]", "analysis_job=max(jobs)"),
        ('record["analysis_job"] == jobs[-1]', 'record["analysis_job"] == max(jobs)'),
    ):
        source = replace_once(source, old, new)
    return source


def _launcher(source):
    ledger = r"$'\n'"
    for old, new in (
        ("9887 < control && control < indexed", "9953 < indexed && indexed < control"),
        (
            '"baseline candidate-scale-control $control"'
            + ledger
            + '"candidate candidate-scale-indexed $indexed"',
            '"candidate candidate-scale-fused $indexed"'
            + ledger
            + '"candidate candidate-scale-original $control"',
        ),
        ("for job in 9887 ", "for job in 9953 9367 9368 "),
        (
            'result["additions_smoke_job"] != 9887',
            'result["additions_smoke_job"] != 9953',
        ),
        (
            'if pair.preflight(root, stage)["additions_smoke_reference"]'
            " != smoke: sys.exit(1)",
            'pair.preflight(root, stage)\nif pair.read(root/"plan.json")'
            '["additions_smoke_reference"] != pair.SMOKE: sys.exit(1)',
        ),
        ('zip(("control", "indexed"), jobs', 'zip(("original", "fused"), jobs'),
        (
            'if result[role]["first_index_calls"] != 20*i:',
            'if result[role]["coverage"][role] != 153600:',
        ),
        (
            "attempt(root, pair.SIDES[i], pair.KEYS[i])",
            'attempt(root, "candidate", pair.KEYS[i])',
        ),
    ):
        source = replace_once(source, old, new)
    return source


def _logical_roles(source):
    mapping = {"control": "original", "indexed": "fused"}
    return re.sub(r"\b(control|indexed)\b", lambda m: mapping[m[0]], source)


def _private_panel():
    """Reuse the private evaluator, file manifest and accounting checks."""
    path = stack_seed_audit._file(Path(original.__file__))
    require(rerun.sha(path) == TEMPLATE)
    spec = spec_from_file_location("_adds16_panel", path)
    panel = module_from_spec(spec)
    spec.loader.exec_module(panel)
    panel.NEW, panel.SCRIPT, panel.SMOKE = NEW, SCRIPT, SMOKE
    panel.qualification, panel.snapshot, panel.pins = qualification, snapshot, pins
    render = panel._render

    def adapt(source):
        source = render(source)
        if source.startswith("#!/bin/bash\n#SBATCH"):
            source = replace_once(
                source,
                "(( 9887 < control && control < indexed && indexed < SLURM_JOB_ID ))",
                f"[[ $name == {CAMPAIGN} && $control == {JOBS[0]} "
                f"&& $indexed == {JOBS[1]} ]]\n"
                "(( control < SLURM_JOB_ID ))",
            )
            return _logical_roles(source)
        for old, new in (
            ("index16_pair", "adds16_pair"),
            ("index_smoke", "additions_smoke"),
            ("indexing", "additions"),
            (rerun.PHASE_CORE, rerun.STACK_CONTROL_CORE),
            (original.index16_smoke.CORE, rerun.PHASE_CORE),
        ):
            source = source.replace(old, new)
        if source.startswith("#!"):
            return _logical_roles(_launcher(source))
        return _driver(source.replace("9887,", "9953,").replace("== 9887", "== 9953"))

    panel._render = adapt
    return panel


def stage(root, campaign, report):
    require(campaign == CAMPAIGN)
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
