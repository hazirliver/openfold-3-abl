"""Stage the seed-43 dual checkpoint panel from the full timing reader export.

Pass EMPTY_DIR CAMPAIGN TIMING.json. In EMPTY_DIR the generated
scripts/openbind/profiling/tpf_dual_seed_quality.sh accepts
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
from scripts.openbind.profiling import stack_seed_softmax_quality as base
from scripts.openbind.profiling import tpf_dual_seed as training
from scripts.openbind.profiling import tpf_tri_seed_quality as template
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

TOOLS, NEW = template.TOOLS, "tpf_dual_seed_quality"
SCRIPT = TOOLS / (NEW + ".sh")
SMOKE = "profiling/" + training.trial.UPSTREAM
TEMPLATE = "ef07786715ef10b57e5687b7897e64c5659907b489fc18f2b60531398f372cfc"
BASE = "3ca9c8606d864cc20e7001eca105a19ce67a0f966352251ed226c7a3dae87df6"


def qualification(report):
    require(
        type(report) is dict
        and all(
            type(report.get(k)) is dict and "job" in report[k]
            for k in ("original", "tiles")
        ),
        "Expected a complete timing export",
    )
    jobs = tuple(report[role]["job"] for role in ("original", "tiles"))
    require(
        all(type(j) is int for j in jobs) and 9835 < jobs[0] < jobs[1] < 10**9,
        "Expected control then trial after the first checkpoint comparison",
    )
    training.validate(report, *jobs)
    return jobs


def _coverage():
    return {
        role: dict(
            ranks=8,
            updates=200,
            rank_updates=1600,
            **training.dispatch_counts(200, 317, role),
        )
        for role in ("original", "tiles")
    }


def adapt(text):
    for old, new in (
        (template.NEW, NEW),
        (Path(template.training.READER).stem, Path(training.READER).stem),
        (template.SMOKE, SMOKE),
        (template.training.SNAPSHOT, training.SNAPSHOT),
        (template.training.PLAN, training.PLAN),
        ("triangle projection", "dual"),
        (f"== {template.training.PARENT} <", f"== {training.PARENT} <"),
        ("9635 < original", "9835 < original"),
        ("9635 < jobs[0]", "9835 < jobs[0]"),
    ):
        text = text.replace(old, new)
    return re.sub(r"\b9712\b", str(training.trial.SMOKE), text)


def driver(text):
    text = adapt(template.driver(text))
    (line,) = (s for s in text.splitlines() if s.startswith("        coverage = "))
    for old, new in (
        (line, f"        coverage = {_coverage()!r}[role]"),
        ("Wrong optimizer, projection", "Wrong optimizer, dual dispatch"),
        ("Changed projection timing", "Changed dual timing"),
        (
            '    script = attempt / "job"',
            """    script = attempt / "job"
    trial = key == KEYS[1]
    require(
        script.read_text().count("prebuild.sh") == int(trial)
        and (trial or (
            not os.path.lexists(attempt / "tools/prebuild.sh")
            and not any(attempt.glob("joint-*"))
            and not any(attempt.glob("rank-*/joint-*"))
        )),
        "Unexpected dual build or instrumentation",
    )""",
        ),
        (
            "        script=panel.digest(script),",
            """        script=panel.digest(script),
        prebuild=panel.digest(attempt / "tools/prebuild.sh") if trial else None,
        build=panel.digest(attempt / "joint-build.json") if trial else None,
        timer=panel.digest(attempt / "joint-seconds.json") if trial else None,""",
        ),
    ):
        text = replace_once(text, old, new)
    compile(text, NEW + ".py", "exec")
    return text


def launcher(text, campaign, jobs, stamp):
    text = adapt(template.launcher(text, "@CAMPAIGN@", jobs, stamp))
    for old, new in (
        (
            'arm["coverage"]["joint_forward"] != i*596544',
            f'arm["coverage"] != {_coverage()!r}[role]',
        ),
        (
            """    for rank in range(8):
        pin(attempt/f"rank-{rank}/joint-counts.json")
        pin(attempt/f"rank-{rank}/receiver.json")
    pin(attempt/"joint-build.json")
    pin(attempt/"tools/tpf_joint_timing.py")""",
            """    prebuild = attempt/"tools/prebuild.sh"
    if i:
        pin(prebuild)
        pin(attempt/"joint-build.json")
        pin(attempt/"joint-seconds.json")
        for rank in range(8):
            pin(attempt/f"rank-{rank}/joint-counts.json")
    elif (prebuild.exists() or prebuild.is_symlink() or any(attempt.glob("joint-*"))
          or any(attempt.glob("rank-*/joint-*"))):
        sys.exit(1)
    for rank in range(8):
        pin(attempt/f"rank-{rank}/receiver.json")
    pin(attempt/"tools/tpf_joint_timing.py")
    pin(attempt/"tools/tpf_attn_timing.py")""",
        ),
        # Drop nine custom control receipts. Bind both attention helpers and
        # the trial's additional timer and prebuild script after pair.extract.
        ("== 74 ]]", "== 69 ]]"),
    ):
        text = replace_once(text, old, new)
    return text.replace("@CAMPAIGN@", campaign)


def build(root, campaign, report):
    root = Path(root).absolute()
    require(
        root.resolve(strict=True) == root
        and not any(root.iterdir())
        and re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", campaign)
        and campaign != training.trial.UPSTREAM
        and training.trial.SMOKE == 9799
        and rerun.sha(stack_seed_audit._file(Path(template.__file__))) == TEMPLATE
        and rerun.sha(stack_seed_audit._file(Path(base.__file__))) == BASE,
        "Expected an empty directory, timing campaign and pinned seed panel",
    )
    jobs = qualification(report)
    stamp = stack_seed_audit._hash(report, canonical=True)
    (root / TOOLS).mkdir(parents=True)
    files = []
    manifest = ""
    for name in base.NAMES:
        path = TOOLS / name.replace(template.OLD, NEW)
        files.append(path)
        copyfile(stack_seed_audit._file(rerun.HERE / name), root / path)
        manifest += f"{rerun.sha(root / path)}  {name}\n"
    require(
        hashlib.sha256(manifest.encode()).hexdigest() == base.PANEL,
        "Changed seed-43 checkpoint panel",
    )
    timing = Path("timing.json")
    (root / timing).write_text(json.dumps(report, sort_keys=True, allow_nan=False))
    script, reader, worker = (root / dst for dst in files[:3])
    reader.write_text(driver(reader.read_text()))
    worker.write_text(adapt(template.adapt(worker.read_text())))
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
