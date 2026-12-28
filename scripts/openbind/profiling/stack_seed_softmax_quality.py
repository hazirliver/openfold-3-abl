"""Build the ten-evaluation seed-43 softmax panel in a fresh local directory.

Use EMPTY_DIR CAMPAIGN TIMING.json with the original anonymous timing export.
From that directory run bash scripts/openbind/profiling/stack_seed_quality.sh
with dry|check|submit CAMPAIGN WORKER or read CAMPAIGN zip-eval-XXXXXXXX JOB.
Both endpoints use the same baseline evaluator and five evaluation seeds.
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from shutil import copyfile

from scripts.openbind.profiling import rerun, stack_seed_audit
from scripts.openbind.profiling import stack_seed_softmax as training
from scripts.openbind.profiling import zip_seed_freeze_quality as checks
from scripts.openbind.profiling.stack_seed_stage import replace_once

require = training.require
TOOLS = training.seed.TOOLS
SCRIPT = TOOLS / "stack_seed_quality.sh"
NAMES = (
    SCRIPT.name,
    "stack_seed_quality.py",
    "stack_seed_quality.sbatch",
    "zip_quality.py",
    "zip_results.py",
    "zip_compare.py",
    "zip_replay.py",
)
PANEL = "d13cc6ffdfe177b1b05780bf72ae28d5b44741b7a9c85974d5f7289c40c8f755"
GUARDS = "35fea01bc3eb46317186549ba9a483ff364aff201ba742757260abcf6b9ee211"
PLAN = "a737d1be9daed372f0a8f3958a763e9077ce57f54d3d796d2859275557dc0a86"


def qualification(report):
    jobs = tuple(report[role]["job"] for role in training.quality.ROLES)
    training.validate(report, *jobs)
    require(
        all(0 < j < 10**9 for j in jobs) and training.PARENT < jobs[0] < jobs[1],
        "Invalid softmax pair order",
    )
    return jobs


def driver(text):
    # The timing reader replays both 200-update dispatch and audit validations.
    # Keep the original 1e-12 tolerance for cross-version floating point sums.
    coverage = text[
        text.index("            original=0,") : text.index(
            "        require(\n            panel.zip_results.matches(arm"
        )
    ]
    for old, new in (
        (
            f'SNAPSHOT = "{training.quality.SNAPSHOT}"',
            f'SNAPSHOT = "{training.SNAPSHOT}"\nPLAN = "{PLAN}"',
        ),
        ("ordered addition checkpoints", "softmax checkpoints"),
        ("9635 < parent < jobs[0]", f"parent == {training.PARENT} < jobs[0]"),
        (
            "        crop=768,\n    )",
            '        crop=768,\n        original_mode="ordered",\n'
            '        fused_mode="softmax",\n    )',
        ),
        (
            "        adds_smoke_job=9513,",
            "        stack_softmax_pair=True,\n        adds_smoke_job=9608,",
        ),
        (
            "        smoke_job=9513,\n        depth=8,",
            "        smoke_job=9608,\n        depth=8,",
        ),
        (
            "        smoke_job=9513,",
            '        smoke_job=9608,\n        original_mode="ordered",\n'
            '        fused_mode="softmax",',
        ),
        (
            coverage,
            """            ordered=76800 if role == "original" else 0,
            softmax=76800 if role == "fused" else 0,
            strided_launches=76800 if role == "fused" else 0,
            backwards=38400 if role == "fused" else 0,
        )
""",
        ),
        ("profiling/repeat-rXuW5CWZ/plan.json", f"{training.soft.SMOKE}/plan.json"),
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
        "Changed softmax timing export",
    )""",
        ),
    ):
        text = replace_once(text, old, new)
    compile(text, NAMES[1], "exec")
    return text


def launcher(text, campaign, jobs, stamp):
    require(
        stack_seed_audit._hash([checks._ARGS, checks._READ], canonical=True) == GUARDS,
        "Changed accounting or readback checks",
    )
    args = checks._ARGS.split("order=")[0].replace("@CAMPAIGN@", campaign)
    files = next(s for s in text.splitlines() if s.startswith("files=("))
    files = files[:-1] + " timing.json)"
    read = checks._READ.replace(
        "    files=(@FILES@)", f"    tools={TOOLS}\n    {files}"
    )
    read = read.replace("$campaign/candidate/src", "$campaign/baseline/src")
    read = read.replace(
        "zip_freeze_quality.py", "-m scripts.openbind.profiling.stack_seed_quality"
    )
    read = read.replace(
        "from zip_results", "from scripts.openbind.profiling.zip_results"
    )
    read = replace_once(
        read,
        '$(< config) == "$campaign"',
        '$(< config) == "$campaign $original $fused"',
    )
    text = text.replace("sha256sum --quiet -c", "sha256sum --status -c")
    old = text[text.index("[[ $#") : text.index("action=$1")]
    for key, value in (
        ("repeat-XXXXXXXX worker-N ORIGINAL_JOB FUSED_JOB", "repeat-XXXXXXXX worker-N"),
        (old, args),
        (
            "original=$6\nfused=$7\nsnapshot=$8",
            f"original={jobs[0]}\nfused={jobs[1]}\nsnapshot=$7\n"
            f"[[ $campaign == {campaign} ]]",
        ),
        ('for job in 9634 9635 "$parent"', 'for job in 9310 9608 9634 9635 "$parent"'),
        (
            "phase=placement\nidle_worker\nphase=verification",
            "phase=placement\nif [[ $action != read ]]; then idle_worker; fi\n"
            "phase=verification",
        ),
        ("  candidate.patch\nPINS", f"  candidate.patch\n{PLAN}  plan.json\nPINS"),
        ("import hashlib, sys", "import hashlib, json, sys"),
        ("not 9635 < parent < jobs[0]", f"not parent == {training.PARENT} < jobs[0]"),
        (
            "result = pair.extract(root, *jobs)",
            """result = pair.extract(root, *jobs)
raw = json.dumps(result, allow_nan=False, sort_keys=True, separators=(",",":"))
"""
            + f'if hashlib.sha256(raw.encode()).hexdigest() != "{stamp}": sys.exit(1)',
        ),
        ("(jobs[0],9310,9513)", "(jobs[0],9310,9608)"),
        ("profiling/repeat-rXuW5CWZ/plan.json", f"{training.soft.SMOKE}/plan.json"),
        (
            'arm["coverage"][role] != 76800',
            'arm["coverage"][result[role+"_mode"]] != 76800',
        ),
        (
            '    pin(run/"verified.json")',
            """    if i:
        if path.samefile(first): sys.exit(1)
    else:
        first = path
    for rank in range(8):
        pin(attempt/f"rank-{rank}/adds-counts.json")
    pin(run/"verified.json")""",
        ),
        ("== 38 ]]\n", "== 54 ]]\n" + read),
        ("ordered addition jobs", "softmax jobs"),
        (
            'printf \'%s/%s, 1 H100, 10 evaluations, runner %s\\n\' "$4" "$5"',
            f"[[ $action == read ]] || printf '{jobs[0]}/{jobs[1]}, "
            "1 H100, 10 evaluations, runner %s\\n'",
        ),
        ('"$digest" "$4" "$5" "$snapshot")', '"$digest" "${4:-}" "$snapshot")'),
        (
            "if [[ $action == check ]]; then\n    ssh",
            "if [[ $action != submit ]]; then\n    ssh",
        ),
    ):
        text = replace_once(text, key, value)
    return text.replace(
        "stack_seed_quality.sbatch)", "stack_seed_quality.sbatch timing.json)"
    )


def build(root, campaign, report):
    root = Path(root).absolute()
    require(
        root.resolve(strict=True) == root
        and not any(root.iterdir())
        and re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", campaign),
        "Expected empty directory and one campaign",
    )
    jobs = qualification(report)
    stamp = stack_seed_audit._hash(report, canonical=True)
    folder = root / TOOLS
    folder.mkdir(parents=True)
    for name in NAMES:
        copyfile(rerun.HERE / name, folder / name)
    manifest = "".join(f"{rerun.sha(folder / n)}  {n}\n" for n in NAMES)
    require(
        hashlib.sha256(manifest.encode()).hexdigest() == PANEL, "Changed quality panel"
    )
    (root / "timing.json").write_text(
        json.dumps(report, sort_keys=True, allow_nan=False)
    )
    src = folder / NAMES[1]
    src.write_text(driver(src.read_text()))
    script = root / SCRIPT
    script.write_text(launcher(script.read_text(), campaign, jobs, stamp))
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
