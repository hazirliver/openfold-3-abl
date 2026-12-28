"""Stage the seed-43 two-host indexing EMA comparison for 9893 and 9892.

Use EMPTY_DIR repeat-ay26zoDj TIMING.json with the complete timing export.
From EMPTY_DIR run scripts/openbind/profiling/index16_seed_quality.sh with
dry|check|submit CAMPAIGN WORKER or read CAMPAIGN zip-eval-XXXXXXXX JOB.
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_pair_quality as original
from scripts.openbind.profiling import index16_seed_check as timing
from scripts.openbind.profiling import index16_seed_pair as pair
from scripts.openbind.profiling import rerun, stack_seed_audit
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_seed_stage import replace_once

CAMPAIGN = "repeat-ay26zoDj"
JOBS = (9893, 9892)  # Keep the control first, including in the exported deltas.
TOOLS, NEW = original.TOOLS, "index16_seed_quality"
SCRIPT = TOOLS / (NEW + ".sh")
TEMPLATE = "f7eb2e19fd6e7d8ab508cbe73b3683ed2420518d75a0b4ce021be3735d1bfb60"
READER = "28986cd945626ee7dd53163ec6bf8da19be989c38c52ecb52e3417d05f1f868f"
DELIVERY = "66d7f7e475487bf9ebd50676a036b671327c9d2495fbe21db33ce900d345fa0a"


def snapshot():
    """Rebuild the original private reader and plan locally in dry mode."""
    with tempfile.TemporaryDirectory() as tmp:
        tools = pair.stage(Path(tmp).resolve() / "pilot")
        for name, expected in (
            ("index16_pair.py", READER),
            ("stack16_delivery.py", DELIVERY),
        ):
            require(rerun.sha(stack_seed_audit._file(tools / name)) == expected)
        output = subprocess.check_output(
            pair.command(tools, ["worker-3", "worker-7"]),
            cwd=tools.parents[2],
            text=True,
        )
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(output)
    pair.verify(plan)
    return plan


def pins(plan):
    pair.verify(plan)
    return dict(
        plan=hashlib.sha256((json.dumps(plan, indent=2) + "\n").encode()).hexdigest(),
        helpers=pair.HELPERS,
        launcher=pair.PAIR_OUT,
        reader=READER,
    )


def qualification(report):
    timing.validate(report, JOBS)
    require(report["indexed"]["first_index_calls"] == 6)
    return JOBS


def validate(report, training, job):
    """Bind the anonymous export to the completed jobs and verified trial."""
    qualification(training)
    require(type(job) is int and job == report["quality_job"])
    card.panel(card.SEED_INDEX16, 768, report)
    return report


def _driver(source):
    for old, new in (
        ("9887 < jobs[0] < jobs[1]", f"(name, jobs) == ({CAMPAIGN!r}, {JOBS!r})"),
        (
            '(report["reference_job"], report["smoke_job"]) == (9368, 9367)',
            'report["smoke_job"] == 9695 and report["train_seed"] == 43\n'
            '        and report["same_pair_placement"] is True\n'
            '        and report["audit384_job"] == 8502\n'
            '        and plan["stack16_smoke_reference"] == pair.delivery.SMOKE\n'
            '        and plan["stack16_audit_sha256"] == '
            'pair.delivery.CPU["receipt_sha256"]',
        ),
        ('report["index_smoke_job"] == 9887', 'report["index_smoke_job"] == 9891'),
        ("== (8433, 8432)", "== (8529, 9673)"),
        ('report["schedule_job"] == 9007', 'report["schedule_job"] == 9130'),
        (
            'arm["first_index_calls"] == 20 * i',
            'arm["first_index_calls"] == 6 * i\n'
            '            and arm["first_batch_checks"] == 3 * i\n'
            '            and arm["first_index_splits"] == 6',
        ),
        ("analysis_job=jobs[-1]", "analysis_job=max(jobs)"),
        ('record["analysis_job"] == jobs[-1]', 'record["analysis_job"] == max(jobs)'),
        (
            "control = stage / pair.delivery.CONTROL",
            "plain = stage / pair.delivery.SMOKE",
        ),
        (
            'panel.digest(control.parents[2] / "plan.json")',
            'panel.digest(plain / "dispatch.json")',
        ),
        (
            'panel.digest(control / "verified.json")',
            'panel.digest(stage / pair.rerun.GRAPH_REFERENCE / "summary.json")',
        ),
        (
            "reference_job=9368,",
            "smoke_job=9695, parent_job=8529, audit384_job=8502, "
            "audit_job=9673, schedule_job=9130,",
        ),
        ("index_smoke_job=9887,", "index_smoke_job=9891,"),
        ("train_seed=42,", "train_seed=43,"),
    ):
        source = replace_once(source, old, new)
    return source


def _launcher(source):
    for name, pin in (
        ("stack16.py", pair.prefix.seed.reader.READER),
        ("stack16_delivery.py", DELIVERY),
        ("stack16_delivery_rank.py", pair.base.DELIVERY_RANK),
        ("queue_thread.py", pair.base.QUEUE),
    ):
        source = replace_once(source, pair.old.PINS[name], pin)
    control = '"baseline candidate-scale-control $control"'
    indexed = '"candidate candidate-scale-indexed $indexed"'
    sep = r"$'\n'"
    for old, new in (
        ("9887 < control && control < indexed", "9891 < indexed && indexed < control"),
        (control + sep + indexed, indexed + sep + control),
        ("for job in 9887 ", "for job in 9695 9891 "),
        ('result["index_smoke_job"] != 9887', 'result["index_smoke_job"] != 9891'),
        (
            'result["reference_job"] != 9368 or result["smoke_job"] != 9367',
            'result["train_seed"] != 43 or result["smoke_job"] != 9695',
        ),
        (
            'pin((stage/pair.delivery.CONTROL).parents[2]/"plan.json")',
            'pin(stage/pair.delivery.SMOKE/"dispatch.json")',
        ),
        (
            'pin(stage/pair.delivery.CONTROL/"verified.json")',
            'pin(stage/pair.rerun.GRAPH_REFERENCE/"summary.json")',
        ),
        (
            'if result[role]["first_index_calls"] != 20*i:',
            'if result[role]["first_index_calls"] != 6*i: sys.exit(1)\n'
            '    if result[role]["first_batch_checks"] != 3*i: sys.exit(1)\n'
            '    if result[role]["first_index_splits"] != 6:',
        ),
    ):
        source = replace_once(source, old, new)
    return source


def _private_panel():
    """Reuse the pinned readback, allocation checks and runner manifest."""
    path = stack_seed_audit._file(Path(original.__file__))
    require(rerun.sha(path) == TEMPLATE)
    spec = spec_from_file_location("_index16_seed_panel", path)
    panel = module_from_spec(spec)
    spec.loader.exec_module(panel)
    panel.NEW, panel.SCRIPT, panel.SMOKE = NEW, SCRIPT, pair.SMOKE
    panel.qualification, panel.snapshot, panel.pins = qualification, snapshot, pins
    render = panel._render

    def adapt(source):
        source = render(source)
        if source.startswith("#!/bin/bash\n#SBATCH"):
            return replace_once(
                source,
                "(( 9887 < control && control < indexed && indexed < SLURM_JOB_ID ))",
                f"[[ $name == {CAMPAIGN} && $control == {JOBS[0]} "
                f"&& $indexed == {JOBS[1]} ]]\n"
                "(( control < SLURM_JOB_ID ))",
            )
        return _launcher(source) if source.startswith("#!") else _driver(source)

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
