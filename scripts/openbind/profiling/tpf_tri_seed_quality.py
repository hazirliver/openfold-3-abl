"""Build the local checkpoint comparison for the seed-43 projection pair.

Use EMPTY_DIR CAMPAIGN TIMING.json with the full timing reader output. Inside
EMPTY_DIR, run bash scripts/openbind/profiling/tpf_tri_seed_quality.sh with
dry|check|submit CAMPAIGN WORKER or read CAMPAIGN zip-eval-XXXXXXXX JOB.
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from shutil import copyfile

from scripts.openbind.profiling import rerun, stack_seed_audit
from scripts.openbind.profiling import stack_seed_softmax_quality as template
from scripts.openbind.profiling import tpf_tri_seed as training
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.profiling.tpf_tri_quality import dispatch_counts
from scripts.openbind.summarize import require

OLD, NEW = "stack_seed_quality", "tpf_tri_seed_quality"
TOOLS = template.TOOLS
SCRIPT = TOOLS / (NEW + ".sh")
JOBS = (9729, 9730)
SMOKE = "profiling/" + training.trial.UPSTREAM


def qualification(report):
    training.validate(report, *JOBS)
    return JOBS


def adapt(text):
    """Only operate on the privately copied, hash-checked panel."""
    for old, new in (
        (OLD, NEW),
        ("stack_seed_pair", "stack_tri_seed_pair"),
        ("candidate-adds-", "candidate-joint-"),
        ("fused", "tiles"),
        (training.quality.LOOP, rerun.PHASE_CORE),
        (training.quality.PATCH, rerun.STACK_PLACEMENT_PATCH),
    ):
        text = text.replace(old, new)
    return text


def driver(text):
    # The original seed reader checks the audit, both checkpoint byte streams
    # and the common baseline evaluator. Replace its optimizer and dispatch.
    counts = {
        role: dict(
            ranks=8,
            updates=200,
            rank_updates=1600,
            **dispatch_counts(200, 317, role),
        )
        for role in ("original", "tiles")
    }
    coverage = text[
        text.index("        coverage = dict(") : text.index(
            "        require(\n            panel.zip_results.matches(arm"
        )
    ]
    for old, new in (
        (training.quality.SNAPSHOT, training.SNAPSHOT),
        ("ordered addition checkpoints", "triangle projection checkpoints"),
        ("9635 < parent < jobs[0]", f"parent == {training.PARENT} < jobs[0]"),
        ('case="stack-adds-pair"', 'case="stack-joint-pair"'),
        ("adds_smoke_job=9513", "joint_smoke_job=9712"),
        (coverage, f"        coverage = {counts!r}[role]\n"),
        (
            'panel.zip_results.matches(arm["first_clip_calls"], 1)',
            '"first_clip_calls" not in arm',
        ),
        ("Wrong optimizer, additions", "Wrong optimizer, projection"),
        ("profiling/repeat-rXuW5CWZ/plan.json", f"{SMOKE}/plan.json"),
        (
            "        and snapshot(root) == SNAPSHOT,",
            f'        and panel.digest(root / "plan.json") == "{training.PLAN}"\n'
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
        "receiver_loop" not in report
        and panel.zip_results.matches(panel.graph.read(out / "timing.json"), report),
        "Changed projection timing export",
    )""",
        ),
    ):
        text = replace_once(text, old, new)
    text = text.replace("        receiver_loop=True,\n", "")
    text = text.replace("smoke_job=9513", "smoke_job=9712")
    text = text.replace("adds_rank_sha256", "joint_rank_sha256")
    text = adapt(text).replace("LOOP", "CANDIDATE")
    compile(text, NEW + ".py", "exec")
    return text


def launcher(text, campaign, jobs, stamp):
    # Retain the seed panel's placement, scheduler accounting, anonymous
    # re-export and runner manifest checks. Pin each build and rank receipt.
    text = template.launcher(text, "@CAMPAIGN@", jobs, stamp)
    for old, new in (
        (template.PLAN, training.PLAN),
        (training.prior.soft.SMOKE, SMOKE),
        (
            "not 9635 < p < int(sys.argv[2])",
            f"not p == {training.PARENT} < int(sys.argv[2])",
        ),
        (
            f"not parent == {training.prior.PARENT} < jobs[0]",
            f"not parent == {training.PARENT} < jobs[0]",
        ),
        ("for job in 9310 9608", "for job in 9310 9712"),
        ("(jobs[0],9310,9608)", "(jobs[0],9310,9712)"),
        ('record["receiver_loop"] is not True', '"receiver_loop" in record'),
        (
            'arm["first_clip_calls"] != 1 or '
            'arm["coverage"][result[role+"_mode"]] != 76800',
            '"first_clip_calls" in arm or arm["coverage"]["joint_forward"] != i*596544',
        ),
        (
            '        pin(attempt/f"rank-{rank}/adds-counts.json")',
            """        pin(attempt/f"rank-{rank}/joint-counts.json")
        pin(attempt/f"rank-{rank}/receiver.json")
    pin(attempt/"joint-build.json")
    pin(attempt/"tools/tpf_joint_timing.py")""",
        ),
        ("== 54 ]]", "== 74 ]]"),
        ("softmax jobs", "triangle projection jobs"),
    ):
        text = replace_once(text, old, new)
    return adapt(text).replace("@CAMPAIGN@", campaign)


def build(root, campaign, report):
    root = Path(root).absolute()
    require(
        root.resolve(strict=True) == root
        and not any(root.iterdir())
        and re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", campaign)
        and campaign != training.trial.UPSTREAM,
        "Expected an empty directory and the timing campaign",
    )
    jobs = qualification(report)
    stamp = stack_seed_audit._hash(report, canonical=True)
    tools = root / TOOLS
    tools.mkdir(parents=True)
    files = [TOOLS / name.replace(OLD, NEW) for name in template.NAMES]
    manifest = ""
    for name, dst in zip(template.NAMES, files, strict=True):
        copyfile(rerun.HERE / name, root / dst)
        manifest += f"{rerun.sha(root / dst)}  {name}\n"
    require(
        hashlib.sha256(manifest.encode()).hexdigest() == template.PANEL,
        "Changed seed-43 quality panel",
    )
    timing = Path("timing.json")
    (root / timing).write_text(json.dumps(report, sort_keys=True, allow_nan=False))
    script, reader, worker = (root / dst for dst in files[:3])
    reader.write_text(driver(reader.read_text()))
    worker.write_text(adapt(worker.read_text()))
    # Match the shell's file order and fail locally on any later change.
    rows = "".join(
        f"{rerun.sha(root / p)}  {p}\n"
        for p in (files[1], *files[3:], files[2], timing)
    )
    digest = hashlib.sha256(rows.encode()).hexdigest()
    text = launcher(script.read_text(), campaign, jobs, stamp)
    marker = "remote=$(cat <<'REMOTE'"
    script.write_text(
        replace_once(text, marker, f"[[ $digest == {digest} ]]\n" + marker)
    )
    subprocess.run(["bash", "-n", script], check=True)
    return subprocess.check_output(
        ["bash", script, "dry", campaign, "worker-0"], text=True
    ).strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("campaign")
    parser.add_argument("timing", type=Path)
    args = parser.parse_args()
    print(
        build(
            args.directory,
            args.campaign,
            stack_seed_audit._load(args.timing.absolute()),
        )
    )
