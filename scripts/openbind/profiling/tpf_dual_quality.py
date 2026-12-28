"""Stage the dual 768-token checkpoint panel using logical original/tiles order.

Use EMPTY_DIR CAMPAIGN TIMING.json with the full, validated timing export.
In EMPTY_DIR the generated scripts/openbind/profiling/tpf_dual_quality.sh
accepts dry|check|submit CAMPAIGN WORKER or read CAMPAIGN zip-eval-XXXXXXXX JOB.
"""

import argparse
import hashlib
import inspect
import json
import re
import subprocess
import tempfile
from pathlib import Path
from shutil import copyfile

from scripts.openbind.profiling import rerun, stack_seed_audit
from scripts.openbind.profiling import tpf_dual_pair as timing
from scripts.openbind.profiling import tpf_tri_quality as template
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

TOOLS, OLD, NEW = template.TOOLS, template.OLD, "tpf_dual_quality"
SCRIPT = TOOLS / (NEW + ".sh")
TEMPLATE = "b03de84c2c5dba68cad0100bd7c9e24a3ead6f2570a6af94fe95f48a9b182a67"
PREBUILD = "40bef25e6fd9d6ba116e4fd2ba7f9a93004f7e044f4531905469877a7b9b63b9"
ATTN = timing.scratch.ATTN


def snapshot(trial):
    """Rebuild the timing plan and independently bind both sets of helpers."""
    pins = trial.snapshot()
    with tempfile.TemporaryDirectory() as tmp:
        folder, prebuild = timing.scratch.stage(Path(tmp) / "trial")
        names = (
            template.READER,
            template.RANK,
            template.TIMING,
            *timing.prefix.ADAPTERS,
            ATTN,
        )
        files = {
            name: rerun.sha(stack_seed_audit._file(folder / name)) for name in names
        }
    require(
        pins
        == dict(
            plan=timing.PLAN,
            helpers=timing.HELPERS,
            text=timing.prefix.pins(),
            prebuild=prebuild,
        )
        and files[template.TIMING] == timing.TIMING
        and timing.SMOKE == 9799
        and timing.UPSTREAM == "repeat-ybw8FkKv",
        "Changed dual timing snapshot",
    )
    return dict(**pins, files=files, upstream="profiling/" + timing.UPSTREAM)


def _counts(source):
    # Freeze the three numerical expectations into the worker. The installed
    # endpoint has no custom counters and contributes no synthetic call counts.
    expected = {k: timing.counts(*k) for k in ((20, 33), (180, 254), (200, 287))}
    return replace_once(
        source,
        inspect.getsource(template.dispatch_counts),
        f"""def dispatch_counts(updates, recycles, mode):
    if mode == "original" and (updates, recycles) == (200, 287):
        return dict(custom_build=0, custom_hooks=0)
    if mode != "tiles":
        raise ValueError("Unexpected dual timing role")
    return {expected!r}[(updates, recycles)]
""",
    )


def driver(source, pins):
    source = _counts(template.driver(source, pins))
    for old, new in (
        ("analysis_job=JOBS[-1]", "analysis_job=max(JOBS)"),
        ("LAST=JOBS[-1]", "LAST=max(JOBS)"),
        (
            '        and panel.digest(attempt / "tools/prebuild.sh") == PREBUILD',
            """        and script.read_text().count("prebuild.sh") == slot
        and (panel.digest(attempt / "tools/prebuild.sh") == PREBUILD if slot else
             not os.path.lexists(attempt / "tools/prebuild.sh")
             and not any(attempt.glob("joint-*"))
             and not any(attempt.glob("rank-*/joint-*")))""",
        ),
        (
            '        build=panel.digest(attempt / "joint-build.json"),',
            """        build=(panel.digest(attempt / "joint-build.json")
               if slot else None),
        timer=panel.digest(attempt / "joint-seconds.json") if slot else None,""",
        ),
        (
            "    target = dict(warmup=",
            """    if mode == "original":
        full = dict(ranks=8, updates=200, rank_updates=1600, **expected(200, 287))
        require(
            panel.zip_results.matches(arm["coverage"], full)
            and arm["receiver"]["warmup"]["deliveries"] == 160
            and arm["receiver"]["timed"]["deliveries"] == 1440,
            "Unexpected installed control receipts",
        )
        return full
    target = dict(warmup=""",
        ),
    ):
        source = replace_once(source, old, new)
    return source


def launcher(source, pins, stamp):
    source = _counts(template.launcher(source, pins, stamp))
    old = source[source.index("    prebuild = attempt/") : source.index("\nVERIFY\n")]
    attn = pins["files"][ATTN]
    for before, after in (
        (
            r"candidate candidate-joint-original 9573\n"
            "candidate candidate-joint-tiles 9574",
            r"candidate candidate-joint-tiles 9574\n"
            "candidate candidate-joint-original 9573",
        ),
        ("Original 9573 then tiles 9574", "Tiles 9574 then original 9573"),
        ("import hashlib, json, sys", "import hashlib, json, os, sys"),
        ("\nPINS\n", f"\n{attn}  {TOOLS / ATTN}\nPINS\n"),
        (
            old,
            f'''    other = attempt/"tools/{ATTN}"
    if pair.rerun.sha(other) != "{attn}": sys.exit(1)
    pin(other)
    prebuild = attempt/"tools/prebuild.sh"
    if i:
        if pair.rerun.sha(prebuild) != "{PREBUILD}": sys.exit(1)
        pin(prebuild)
        pin(attempt/"joint-build.json")
        pin(attempt/"joint-seconds.json")
        for rank in range(8):
            pin(attempt/f"rank-{{rank}}/joint-counts.json")
    elif (os.path.lexists(prebuild) or any(attempt.glob("joint-*"))
          or any(attempt.glob("rank-*/joint-*"))):
        sys.exit(1)
    for rank in range(8):
        pin(attempt/f"rank-{{rank}}/receiver.json")''',
        ),
        ("== 62 ]]", "== 55 ]]"),
    ):
        source = replace_once(source, before, after)
    return source


def stage(root, campaign, report, trial=None):
    """A supplied test double can generate only a disconnected rehearsal."""
    root = Path(root).absolute()
    require(
        root.resolve(strict=True) == root
        and not any(root.iterdir())
        and re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", campaign)
        and campaign != timing.UPSTREAM
        and rerun.sha(stack_seed_audit._file(Path(template.__file__))) == TEMPLATE,
        "Expected an empty directory, pinned panel and timing campaign",
    )
    rehearsal = trial is not None
    if not rehearsal:
        trial = timing
    jobs = tuple(report[k]["job"] for k in ("original", "tiles"))
    require(
        all(type(n) is int for n in jobs)
        and timing.SMOKE < jobs[1] < jobs[0]
        and trial.prior() is not False,
        "Expected the verified dual smoke, tiles, then installed control",
    )
    stamp = stack_seed_audit._hash(report, canonical=True)
    require(
        stack_seed_audit._hash(trial.validate(report, jobs), canonical=True) == stamp,
        "Changed timing report",
    )
    pins = snapshot(trial)
    (root / TOOLS).mkdir(parents=True)
    paths = [TOOLS / n.replace(OLD, NEW) for n in template.NAMES]
    manifest = ""
    for name, path in zip(template.NAMES, paths, strict=True):
        copyfile(stack_seed_audit._file(rerun.HERE / name), root / path)
        manifest += f"{rerun.sha(root / path)}  {name}\n"
    require(
        hashlib.sha256(manifest.encode()).hexdigest() == template.PANEL,
        "Changed checkpoint panel",
    )
    (root / "timing.json").write_text(
        json.dumps(report, sort_keys=True, allow_nan=False)
    )
    ids = {
        "9571": str(timing.SMOKE),
        "9573": str(jobs[0]),
        "9574": str(jobs[1]),
        "repeat-zFI9jDEl": campaign,
        "@CAMPAIGN@": campaign,
    }
    shell, reader, worker = [root / path for path in paths[:3]]
    original = shell.read_text()
    for path in (reader, worker, shell):
        source = path.read_text()
        if path == reader:
            source = driver(source, pins)
        if path == shell:
            source = launcher(source, pins, stamp)
            if rehearsal:
                source = source[: source.index("[[ ${OF3_HOST")] + "exit 2\n"
        for name, digest in pins["files"].items():
            if name == ATTN:
                continue
            (old,) = (
                s.split()[0]
                for s in original.splitlines()
                if s.endswith("  " + str(TOOLS / name))
            )
            source = source.replace(old, digest)
        source = source.replace(PREBUILD, pins["prebuild"])
        source = source.replace(OLD, NEW).replace(template.NEW, NEW)
        source = source.replace("stack-joint-eval", "tpf-dual-eval")
        source = re.sub(
            r"\b957[134]\b|repeat-zFI9jDEl|@CAMPAIGN@", lambda m: ids[m[0]], source
        )
        path.write_text(source)
    # The shell hashes the worker and every panel input in this order.
    rows = "".join(
        f"{rerun.sha(root / p)}  {p}\n"
        for p in (paths[1], *paths[3:], paths[2], Path("timing.json"))
    )
    digest = hashlib.sha256(rows.encode()).hexdigest()
    marker = "remote=$(cat <<'REMOTE'"
    shell.write_text(
        replace_once(shell.read_text(), marker, f"[[ $digest == {digest} ]]\n" + marker)
    )
    subprocess.run(["bash", "-n", shell], check=True)
    return subprocess.check_output(
        ["bash", shell, "dry", campaign, "worker-0"], text=True
    ).strip()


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
