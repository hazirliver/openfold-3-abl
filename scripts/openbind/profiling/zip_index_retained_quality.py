"""Build an isolated panel for one retained control and indexed trial.

Local only. Pass EMPTY_DIR CAMPAIGN CONTROL_JOB TRIAL_JOB. In that directory
use bash zip_index_retained_quality.sh dry|check|submit CAMPAIGN WORKER
CONTROL_JOB TRIAL_JOB or use read CAMPAIGN zip-eval-XXXXXXXX QUALITY_JOB.
"""

import argparse
import inspect
import re
import subprocess
from pathlib import Path

from scripts.openbind.profiling import rerun, zip_suffix, zip_suffix_quality
from scripts.openbind.profiling import zip_index_prefix as prefix
from scripts.openbind.profiling import zip_index_retained as pair
from scripts.openbind.profiling import zip_reuse_quality as original
from scripts.openbind.profiling import zip_seed_freeze_quality as shared
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.index_adds_quality import _manifest
from scripts.openbind.profiling.stack_seed_audit import _file
from scripts.openbind.profiling.stack_seed_stage import replace_once

NAME = "zip_index_retained_quality"
SCRIPT = NAME + ".sh"
FILES = (NAME + ".py", "zip_quality.py", "zip_results.py", NAME + ".sbatch")
TEMPLATES = "39ee012a5a7c1b214ce48565b68a971771b36f3af2fe99335b066dfd0900833f"
READER = "a4e5dc375a4ae83a5227fabf5a3e05a25391be417c0bd8c23d2cf646b9c75e00"
OVERLAY = "3a565bb879990abd1255ea71886b557916d9537d21de7399f5f494346f4e1208"


def driver(text, campaign, control, trial, receipt):
    # The default graph receipt expects a full replay. Use the retained
    # receipt for every endpoint lookup, including each fresh scoring process.
    edits = {
        original.READER: READER,
        original.OVERLAY: OVERLAY,
        original.PATCH: pair.PATCH,
        original.CONTROL: zip_suffix.CORE,
        original.TRIAL: pair.CORE,
        "zip_reuse_pair.py": "zip_suffix_gc_rank.py",
        'min(int(control), int(trial)) > META["reuse_smoke_job"]': (
            "(name, int(control), int(trial), digest) == "
            f"{(campaign, control, trial, pair.PLAN)!r}"
        ),
        "eager_reuse_384": "retained_index_384",
        "reuse_smoke_job=9604": "suffix_smoke_job=9034, retained_index_384=True",
        "reuse_receiver_384": "suffix_receiver_384",
        "reuse_gc": "suffix_gc",
        "retained_blocks=0": "retained_blocks=16",
        "attention=434": "attention=418",
        "attention=376": "attention=344",
        "multiply=328": "multiply=296",
        "first_batch_preparations=active": "first_index_calls=8 * active",
        "preparations=1600 * active": "first_batch_checks=4 * active",
        ', "reuse-counts"': "",
        "train_seed=42,": "train_seed=42, retained_blocks=16, index_smoke_job=10056,",
        "def main():": (
            f"from unittest.mock import patch\n\n{receipt}\n"
            '@patch.object(panel.graph, "receipt", receipt)\ndef main():'
        ),
    }
    for key, value in edits.items():
        text = replace_once(text, key, value)
    return text.replace("reuse", "index").replace("Reuse", "Index")


def launcher(text, campaign, control, trial, digest):
    args = text[text.index("[[ $#") : text.index('cd "$(dirname')]
    flags = text[text.index('if (r["cpu_job"]') : text.index("def pin(path)")]
    read = (
        shared._READ.replace("@FILES@", " ".join(FILES))
        .replace("$6", "$qid")
        .replace('$(< config) == "$campaign"', '$(< config) == "$config"')
        .replace("candidate/src", "baseline/src")
        .replace("zip_freeze_quality.py", FILES[0])
        .replace("    fields=", "    sha256sum --status -c verified\n    fields=")
    )
    pins = (
        f"[[ $campaign == {campaign} && $first == {control}"
        f" && $second == {trial} && $digest == {digest} ]]"
    )
    edits = {
        args: f"""if [[ ${{1:-}} == read ]]; then
    [[ $# == 4 && $3 =~ ^zip-eval-[a-zA-Z0-9]{{8}}$ && $4 =~ ^[1-9][0-9]*$ ]] || exit 2
    first={control} second={trial} qid=$4
else
    [[ $# == 5 && $1 =~ ^(dry|check|submit)$ && $3 =~ ^worker-([0-9]|10)$ ]] || exit 2
    first=$4 second=$5 qid=0
fi
action=$1 campaign=$2 worker=$3
""",
        "$overlay  zip_reuse_pair.py\n": "",
        "remote=$(cat": f"{pins} || exit 2\nremote=$(cat",
        "first=$8 second=$9": "first=$8 second=$9 qid=${10}\n" + pins,
        "zip_reuse_pair.py": (
            f"zip_suffix_gc_rank.py\n{pair.HELPERS}  ../preflight/helpers\n"
            f"{pair.PLAN}  ../../plan.json"
        ),
        original.CONTROL: zip_suffix.CORE,
        original.TRIAL: pair.CORE,
        "}\nphase=placement\nidle_worker": (
            shared._PENDING
            + "}\nphase=placement\nif [[ $action != read ]]; then idle_worker; fi"
        ),
        flags: """required = ("suffix_gc", "suffix_receiver_384", "retained_index_384")
if (r["cpu_job"],r["matched_samples"],r["suffix_smoke_job"]) != (9330,1600,9034):
    sys.exit(1)
if not all(r[k] is True for k in required): sys.exit(1)
""",
        'arm["preparations"]) != (job,0,1600*i)': (
            'arm["first_index_calls"],arm["first_batch_checks"]) != (job,16,8*i,4*i)'
        ),
        ',"reuse-counts"': "",
        "== 66 ]]": "== 50 ]]",
        "cd ..\nif [[ $action": "cd ..\n" + read + "if [[ $action",
        "printf '%s/%s, one": "[[ $action == read ]] || printf '%s/%s, one",
        '"$overlay" "$first" "$second")': '"$overlay" "$first" "$second" "$qid")',
        'if [[ $action == check ]]; then\n    "${login': (
            'if [[ $action != submit ]]; then\n    "${login'
        ),
    }
    for key, value in edits.items():
        text = replace_once(text, key, value)
    return text.replace("reuse", "index").replace("Reuse", "Index")


def build(root, campaign, control, trial):
    root = root.absolute()
    require(
        root.resolve(strict=True) == root
        and not any(root.iterdir())
        and re.fullmatch("repeat-[a-zA-Z0-9]{8}", campaign)
        and type(control) is type(trial) is int
        and 10056 < control < trial < 10**9
        and rerun.sha(_file(prefix.RESULTS / "zip-index-384-prefix.json"))
        == prefix.RECEIPT
    )
    sources = {
        name.replace(NAME, "zip_reuse_quality"): _file(
            rerun.HERE / name.replace(NAME, "zip_reuse_quality")
        ).read_bytes()
        for name in (SCRIPT, *FILES)
    }
    receipt = inspect.getsource(zip_suffix_quality.receipt)
    require(
        _manifest(
            sources
            | dict(
                receipt=receipt.encode(),
                read=shared._READ.encode(),
                pending=shared._PENDING.encode(),
            )
        )
        == TEMPLATES
    )
    script, code, quality, results, batch = (
        data.decode().replace("zip_reuse_quality", NAME) for data in sources.values()
    )
    code = driver(code, campaign, control, trial, receipt)
    batch = (
        batch.replace("9604", "10056")
        .replace("reuse", "index")
        .replace("Reuse", "Index")
    )
    files = dict(
        zip(FILES, (v.encode() for v in (code, quality, results, batch)), strict=True)
    )
    script = launcher(script, campaign, control, trial, _manifest(files))
    for name, data in (files | {SCRIPT: script.encode()}).items():
        with (root / name).open("xb") as stream:
            stream.write(data)
    return subprocess.check_output(
        ["bash", root / SCRIPT, "dry", campaign, "worker-0", str(control), str(trial)],
        text=True,
    ).strip()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("campaign")
    cli.add_argument("control", type=int)
    cli.add_argument("trial", type=int)
    args = cli.parse_args()
    print(build(args.directory, args.campaign, args.control, args.trial))
