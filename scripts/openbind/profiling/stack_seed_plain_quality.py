"""Stage seed-43 ordered additions with the standard optimizer on both arms.

Use EMPTY_DIR CAMPAIGN TIMING.json with the complete training receipt.
From EMPTY_DIR run bash scripts/openbind/profiling/stack_seed_quality.sh with
dry|check|submit CAMPAIGN WORKER or read CAMPAIGN zip-eval-XXXXXXXX JOB.
"""

import argparse
import re
import subprocess
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from scripts.openbind.profiling import rerun, stack_seed_audit
from scripts.openbind.profiling import stack_seed_plain as training
from scripts.openbind.profiling import stack_seed_quality as quality
from scripts.openbind.profiling import stack_seed_softmax_quality as template
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

TOOLS, SCRIPT = template.TOOLS, template.SCRIPT
TEMPLATE = "3ca9c8606d864cc20e7001eca105a19ce67a0f966352251ed226c7a3dae87df6"


def qualification(report):
    jobs = tuple(report[k]["job"] for k in quality.ROLES)
    training.validate(report, *jobs)
    require(jobs[1] < 10**9, "Invalid job number")
    return jobs


def _driver(text):
    # Keep all 200-update addition, background delivery and replay checks.
    flag = "        receiver_loop=True,\n"
    require(text.count(flag) == 2, "Changed optimizer workload")
    text = text.replace(flag, "")
    for old, new in (
        (
            f'SNAPSHOT = "{quality.SNAPSHOT}"',
            f'SNAPSHOT = "{training.SNAPSHOT}"\nPLAN = "{training.PLAN}"',
        ),
        (f'LOOP = "{quality.LOOP}"', f'COMPILED = "{rerun.PHASE_CORE}"'),
        ("== LOOP", "== COMPILED"),
        (quality.PATCH, rerun.STACK_PLACEMENT_PATCH),
        ("9635 < parent < jobs[0]", f"parent == {training.PARENT} < jobs[0]"),
        (
            "    identity = dict(",
            '    require("receiver_loop" not in plan '
            'and "receiver_loop" not in report,\n'
            '            "Expected the standard optimizer")\n'
            "    identity = dict(",
        ),
        (
            "        adds_smoke_job=9513,",
            f'        seed_receipt_sha256="{training.DIGEST}",\n'
            "        adds_smoke_job=9513,",
        ),
        ('matches(arm["first_clip_calls"], 1)', 'matches(arm["first_clip_calls"], 0)'),
        (
            "        and snapshot(root) == SNAPSHOT,",
            '        and panel.digest(root / "plan.json") == PLAN\n'
            "        and snapshot(root) == SNAPSHOT,",
        ),
        (
            '        request=panel.digest(out / "config"),',
            '        request=panel.digest(out / "config"),\n'
            '        timing=panel.digest(out / "timing.json"),',
        ),
        (
            "    check_workload(plan, report, jobs)",
            """    check_workload(plan, report, jobs)
    require(
        panel.zip_results.matches(panel.graph.read(out / "timing.json"), report),
        "Changed ordered addition timing export",
    )""",
        ),
    ):
        text = replace_once(text, old, new)
    compile(text, template.NAMES[1], "exec")
    return text


def _launcher(text):
    # The shared seed-43 launcher already checks the runner, the full timing
    # receipt and all 16 rank counters before re-exporting a completed panel.
    for old, new in (
        (quality.LOOP, rerun.PHASE_CORE),
        (quality.PATCH, rerun.STACK_PLACEMENT_PATCH),
        ("for job in 9310 9608 ", "for job in 9310 9513 "),
        ('record["receiver_loop"] is not True', '"receiver_loop" in record'),
        ("(jobs[0],9310,9608)", "(jobs[0],9310,9513)"),
        (
            f"{template.training.soft.SMOKE}/plan.json",
            "profiling/repeat-rXuW5CWZ/plan.json",
        ),
        ('arm["first_clip_calls"] != 1', 'arm["first_clip_calls"] != 0'),
        ('arm["coverage"][result[role+"_mode"]]', 'arm["coverage"][role]'),
        ("softmax jobs", "ordered addition jobs"),
    ):
        text = replace_once(text, old, new)
    return text


def _private_panel():
    path = stack_seed_audit._file(Path(template.__file__))
    require(rerun.sha(path) == TEMPLATE, "Changed seed-43 generator")
    spec = spec_from_file_location("_plain_seed_panel", path)
    panel = module_from_spec(spec)
    spec.loader.exec_module(panel)
    panel.PLAN = training.PLAN
    panel.qualification = qualification
    panel.driver = _driver
    launcher = panel.launcher
    panel.launcher = lambda *args: _launcher(launcher(*args))
    return panel


def build(root, campaign, report):
    panel = _private_panel()
    dry = panel.build(root, campaign, report)
    digest = dry.split()[-1]
    require(re.fullmatch("[0-9a-f]{64}", digest), "Missing runner digest")
    script = Path(root) / SCRIPT
    marker = "remote=$(cat <<'REMOTE'"
    script.write_text(
        replace_once(
            script.read_text(),
            marker,
            f"[[ $digest == {digest} && $snapshot == {training.SNAPSHOT} ]]\n" + marker,
        )
    )
    subprocess.run(["bash", "-n", script], check=True)
    return subprocess.check_output(
        ["bash", script, "dry", campaign, "worker-0"], text=True
    ).strip()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("campaign")
    cli.add_argument("timing", type=Path)
    args = cli.parse_args()
    print(
        build(
            args.directory,
            args.campaign,
            stack_seed_audit._load(args.timing.absolute()),
        )
    )
