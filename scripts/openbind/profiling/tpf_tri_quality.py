"""Build the original then tiles checkpoint panel locally.

Run this module with EMPTY_DIR CAMPAIGN TIMING.json using the complete staged
timing reader output. In EMPTY_DIR the generated script is
scripts/openbind/profiling/tpf_tri_quality.sh and accepts dry|check|submit
CAMPAIGN WORKER or read CAMPAIGN zip-eval-XXXXXXXX JOB. Building is local only.
"""

import argparse
import hashlib
import inspect
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from shutil import copyfile

from scripts.openbind.profiling import rerun, stack_seed_audit
from scripts.openbind.profiling import tpf_tri_prefix as prefix
from scripts.openbind.profiling import zip_seed_freeze_quality as checks
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

TOOLS = Path("scripts/openbind/profiling")
OLD, NEW = "stack_joint_quality", "tpf_tri_quality"
SCRIPT = TOOLS / (NEW + ".sh")
NAMES = (
    OLD + ".sh",
    OLD + ".py",
    OLD + ".sbatch",
    "stack_receive_quality.py",
    "zip_quality.py",
    "zip_results.py",
    "zip_compare.py",
    "zip_replay.py",
)
PANEL = "568c728cf68a58a366673c0c00e7e614706353e23e7c13075051406a56232254"
GUARDS = "add6ebdf7c9b790870fd70fbe53a5235f1738533e8c097e1b67ae07aab494eb1"
READER, RANK = "stack_joint_pair.py", "stack_joint_pair_rank.py"
TIMING = "tpf_joint_timing.py"


def dispatch_counts(updates, recycles, mode):
    """Expected dispatches across all ranks for one seed-42 window."""
    draws = 8 * updates
    passes = 8 * recycles + 2 * draws
    return dict(
        recycles=8 * recycles,
        forward=104 * passes,
        outgoing=52 * passes,
        backward=104 * draws,
        stock64_forward=16 * passes,
        stock64_outgoing=8 * passes,
        stock64_backward=16 * draws,
        joint_forward=104 * passes if mode == "tiles" else 0,
        checked_forward=0,
        input_tensors=0,
        output_tensors=0,
        saved_tensors=0,
        rng_checks=0,
    )


def snapshot(trial):
    """Reproduce plan and helper hashes with the timing checkout's own CLI."""
    text = prefix.pins()
    with tempfile.TemporaryDirectory() as tmp:
        folder = trial.stage(Path(tmp).resolve() / "trial")
        cmd = [
            sys.executable,
            "-BS",
            "rerun.py",
            "--stack-joint-pair",
            "--pairs",
            "1",
            "--experiment",
            "stack-compile",
            "--candidate-backend",
            "turbo",
            "--shared-prefetch",
            "8",
            "--turbo-runtime",
            "8399",
            "--crop",
            "768",
            "--node",
            "worker-0",
        ]
        dry = subprocess.check_output(cmd, cwd=folder, text=True)
        plan, _ = json.JSONDecoder(
            object_pairs_hook=stack_seed_audit._unique
        ).raw_decode(dry)
        files = {
            name: rerun.sha(stack_seed_audit._file(folder / name))
            for name in (READER, RANK, TIMING, *prefix.ADAPTERS)
        }
        require(
            plan["case"] == "stack-joint-pair"
            and plan["joint_smoke_job"] == trial.SMOKE
            and plan["tpf_joint_sha256"] == prefix.BUNDLE
            and plan["tpf_joint_text"] == text
            and plan["joint_rank_sha256"] == files[RANK]
            and plan["joint_timing_sha256"] == files[TIMING] == trial.TIMING
            and plan["manifests"]["baseline/helpers"]
            == plan["manifests"]["candidate/helpers"]
            == trial.HELPERS,
            "Changed timing snapshot",
        )
    digest = hashlib.sha256((json.dumps(plan, indent=2) + "\n").encode()).hexdigest()
    return dict(
        files=files,
        plan=digest,
        helpers=trial.HELPERS,
        text=text,
        upstream="profiling/" + trial.UPSTREAM,
    )


def driver(source, pins):
    start = source.index("# 9553")
    end = source.index("# SHA256 of the 200")
    source = source[:start] + f"TEXT = {pins['text']!r}\n" + source[end:]
    old = source[source.index("    def expected(") : source.index("    target =")]
    source = replace_once(
        source,
        old,
        "    def expected(updates, recycles):\n"
        "        return dispatch_counts(updates, recycles, mode)\n\n",
    )
    source = replace_once(
        source, "def windows(", inspect.getsource(dispatch_counts) + "\n\ndef windows("
    )
    for old, new in (
        (
            'and plan["joint_rank_sha256"] == ENTRY',
            f'and panel.digest(root / "plan.json") == "{pins["plan"]}"\n'
            f"        and str(pair.SMOKE) == {pins['upstream']!r}\n"
            "        and panel.zip_results.matches("
            'panel.graph.read(out / "timing.json"), report)\n'
            '        and plan["joint_rank_sha256"] == ENTRY',
        ),
        ("background_delivery=True)", "background_delivery=True, smoke_job=9571)"),
    ):
        source = replace_once(source, old, new)
    return source


def readback(source, files):
    """Rebuild the exact runner manifest, including the 9310 reference."""
    read = checks._READ.replace("@FILES@", files)
    base = source[
        source.index("ref=$STAGE/") : source.index("sha256sum --quiet -c runner.sha256")
    ]
    ref, anchors = base.split("\n", 1)
    for old, new in (
        ("    files=(", f"    tools={TOOLS}\n    files=("),
        ("    cmp -s runner.sha256", f"    {ref}\n    cmp -s runner.sha256"),
        ('"$proof")', '"$proof"; ' + anchors.split(" >>")[0] + ")"),
        ("$campaign/candidate/src", "$campaign/baseline/src"),
        ("zip_freeze_quality.py", f"-m scripts.openbind.profiling.{NEW}"),
        ("from zip_results", "from scripts.openbind.profiling.zip_results"),
    ):
        read = replace_once(read, old, new)
    return read


def launcher(source, pins, stamp):
    require(
        stack_seed_audit._hash(
            [checks._ARGS, checks._READ, checks._PENDING], canonical=True
        )
        == GUARDS,
        "Changed scheduler or readback checks",
    )
    args = source[source.index("[[ $#") : source.index("action=$1")]
    files = next(s for s in source.splitlines() if s.startswith("files=("))
    files = files[len("files=(") : -1] + " timing.json"
    read = readback(source, files)
    text = source[
        source.index("if pair.rerun.TPF_JOINT_TEXT") : source.index("counts = result")
    ]
    old = source[
        source.index("    coverage = result") : source.index(
            '    if result[role]["receiver"]'
        )
    ]
    for before, after in (
        (args, checks._ARGS.split("order=")[0]),
        (
            "\n}\nphase=placement\nidle_worker\n",
            "\n"
            + checks._PENDING
            + "}\nphase=placement\nif [[ $action != read ]]; then idle_worker; fi\n",
        ),
        (
            "\nPINS\n",
            f"\n{pins['helpers']}  ../preflight/helpers\n"
            f"{pins['plan']}  ../../plan.json\nPINS\n",
        ),
        ("import hashlib, sys", "import hashlib, json, sys"),
        (
            text,
            f"if str(pair.SMOKE) != {pins['upstream']!r}: sys.exit(1)\n"
            f"if pair.rerun.TPF_JOINT_TEXT != {pins['text']!r}: sys.exit(1)\n"
            "raw = json.dumps(result, allow_nan=False, sort_keys=True, "
            'separators=(",",":"))\n'
            f'if hashlib.sha256(raw.encode()).hexdigest() != "{stamp}": sys.exit(1)\n'
            + inspect.getsource(dispatch_counts),
        ),
        (
            old,
            """    if i:
        if path.samefile(original): sys.exit(1)
    else:
        original = path
    full = dict(ranks=8, updates=200, rank_updates=1600,
                **dispatch_counts(200, 287, role))
    if result[role]["coverage"] != full: sys.exit(1)
""",
        ),
        ('pin(root/"plan.json")', 'pin(root/"plan.json")\npin(root/"submission/ids")'),
        ("== 61 ]]\n", "== 62 ]]\n" + read),
        (
            "if [[ $action == check ]]; then\n    ssh",
            "if [[ $action != submit ]]; then\n    ssh",
        ),
        ('"$action" "$digest")', '"$action" "$digest" "${4:-}")'),
        ("printf '9573/9574,", "[[ $action == read ]] || printf '9573/9574,"),
    ):
        source = replace_once(source, before, after)
    return source.replace("sha256sum --quiet -c", "sha256sum --status -c").replace(
        "stack_joint_quality.sbatch)", "stack_joint_quality.sbatch timing.json)"
    )


def pin_runner(root):
    """Bind the locally approved scripts and full-precision timing to the launcher."""
    files = [
        TOOLS / name.replace(OLD, NEW) for name in (NAMES[1], *NAMES[3:], NAMES[2])
    ]
    files.append(Path("timing.json"))
    rows = "".join(f"{rerun.sha(root / path)}  {path}\n" for path in files)
    digest = hashlib.sha256(rows.encode()).hexdigest()
    script = root / SCRIPT
    marker = "remote=$(cat <<'REMOTE'"
    guard = f"[[ $digest == {digest} ]]\n"
    script.write_text(replace_once(script.read_text(), marker, guard + marker))


def stage(root, campaign, report, trial=None):
    """The optional test double can only create a disconnected rehearsal."""
    root = Path(root).absolute()
    require(
        root.resolve(strict=True) == root
        and not any(root.iterdir())
        and re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", campaign),
        "Expected an empty directory and one campaign",
    )
    synthetic = trial is not None
    if trial is None:
        from scripts.openbind.profiling import tpf_tri_pair as trial

    jobs = tuple(report[role]["job"] for role in ("original", "tiles"))
    require(
        all(type(j) is int for j in jobs)
        and trial.SMOKE < jobs[0] < jobs[1]
        and report["smoke_job"] == trial.SMOKE
        and campaign != trial.UPSTREAM,
        "Expected original then tiles after the projection smoke",
    )
    require(trial.prior() is not False, "Unverified projection smoke")
    stamp = stack_seed_audit._hash(report, canonical=True)
    require(
        stack_seed_audit._hash(trial.validate(report, jobs), canonical=True) == stamp,
        "Changed timing report",
    )
    pins = snapshot(trial)
    folder = root / TOOLS
    folder.mkdir(parents=True)
    for name in NAMES:
        copyfile(rerun.HERE / name, folder / name.replace(OLD, NEW))
    manifest = "".join(
        f"{rerun.sha(folder / n.replace(OLD, NEW))}  {n}\n" for n in NAMES
    )
    require(
        hashlib.sha256(manifest.encode()).hexdigest() == PANEL,
        "Changed checkpoint panel",
    )
    (root / "timing.json").write_text(
        json.dumps(report, sort_keys=True, allow_nan=False)
    )
    ids = {
        "9571": str(trial.SMOKE),
        "9573": str(jobs[0]),
        "9574": str(jobs[1]),
        "repeat-zFI9jDEl": campaign,
        "@CAMPAIGN@": campaign,
    }
    original = (root / SCRIPT).read_text()
    for name in NAMES[:3]:
        path = folder / name.replace(OLD, NEW)
        source = path.read_text()
        if name.endswith(".sh"):
            source = launcher(source, pins, stamp)
            if synthetic:
                source = source[: source.index("[[ ${OF3_HOST")] + "exit 2\n"
        elif name.endswith(".py"):
            source = driver(source, pins)
        for key, digest in pins["files"].items():
            (old,) = (
                line.split()[0]
                for line in original.splitlines()
                if line.endswith("  " + str(TOOLS / key))
            )
            source = source.replace(old, digest)
        source = source.replace(OLD, NEW).replace("stack-joint-eval", "tpf-tri-eval")
        path.write_text(
            re.sub(
                r"\b957[134]\b|repeat-zFI9jDEl|@CAMPAIGN@", lambda m: ids[m[0]], source
            )
        )
    pin_runner(root)
    subprocess.run(["bash", "-n", root / SCRIPT], check=True)
    return subprocess.check_output(
        ["bash", root / SCRIPT, "dry", campaign, "worker-0"], text=True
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
