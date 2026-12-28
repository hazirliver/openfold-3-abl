"""Generate an isolated two-checkpoint evaluator for a verified seed-43 pair.

Use this module with EMPTY_DIR CAMPAIGN TIMING.json, where TIMING.json is the
complete anonymous zip_receive.extract result. From EMPTY_DIR run
bash zip_freeze_quality.sh dry|check|submit CAMPAIGN WORKER. For the checked
aggregate use bash zip_freeze_quality.sh read CAMPAIGN zip-eval-XXXXXXXX JOB.
Building the evaluator is local only.
"""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from shutil import copyfile

from scripts.openbind.profiling import rerun, stack_seed_audit, zip_compare
from scripts.openbind.profiling import zip_seed_freeze as timing
from scripts.openbind.profiling.stack_seed_stage import replace_once

require = timing.require
SCRIPT = "zip_freeze_quality.sh"
DRIVER = "zip_freeze_quality.py"
BATCH = "zip_freeze_quality.sbatch"
FILES = (
    DRIVER,
    "zip_gc_quality.py",
    "zip_receive_quality.py",
    "zip_quality.py",
    "zip_results.py",
    BATCH,
)
ORIGINAL = "8197cbe8301341906f2123be347e8ea104d8308e68649b130c9ced99146b998c"


def qualification(report):
    cpu = json.loads(timing.proof())
    expected = dict(
        crop=384,
        depth=12,
        world_size=8,
        train_seed=43,
        parent_job=9662,
        audit_job=9634,
        cpu_job=9676,
        updates=200,
        timed_updates=180,
    )
    require(
        all(type(report.get(k)) is int and report[k] == v for k, v in expected.items())
        and report.get("gc_freeze_384") is True
        and report.get("comparison", {}).get("matched_samples") == 1600
        and report.get("candidate_traffic_per_run")
        == zip_compare.counts(cpu["stream"]),
        "Expected verified full seed-43 timing",
    )
    jobs = []
    for role in ("control", "scheduled"):
        arm = report[role]
        require(
            type(arm["job"]) is int
            and arm["gen2"]["explicit"] == 128
            and arm["gen2"]["residual"] == 0
            and arm["receiver"]["timed"]["deliveries"] == 1440
            and len(arm["gc_boundaries"]) == 8
            and all(len(rows) == 16 for rows in arm["gc_boundaries"]),
            "Incomplete freeze timing",
        )
        jobs.append(arm["job"])
    require(timing.JOB < jobs[0] < jobs[1], "Expected control before trial")
    return tuple(jobs)


def snapshot():
    """Use an independent reconstruction of the qualified timing sources."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        plan = timing.build(root)
        return dict(
            plan=rerun.sha(root / "plan.json"),
            helpers=plan["manifests"]["candidate/helpers"],
            reader=rerun.sha(root / "candidate/src" / timing.TOOLS / "zip_receive.py"),
            pair=plan["freeze_pair_sha256"],
        )


_ARGS = r"""[[ $# == 3 || $# == 4 ]] || exit 2
[[ $2 == @CAMPAIGN@ ]] || exit 2
if [[ $1 == read ]]; then
    [[ $# == 4 && $3 =~ ^zip-eval-[a-zA-Z0-9]{8}$ && $4 =~ ^[1-9][0-9]*$ ]]
else
    [[ $# == 3 && $1 =~ ^(dry|check|submit)$ && $3 =~ ^worker-([0-9]|10)$ ]]
fi
order=@CONTROL@/@TRIAL@
"""
_PENDING = r"""    local pending list hosts
    pending=$(squeue -ah -t PENDING -o '%n')
    while read -r list; do
        [[ $list == *worker* ]] || continue
        hosts=$(scontrol show hostnames "$list")
        if grep -Fxq "$worker" <<< "$hosts"; then return 1; fi
    done <<< "$pending"
"""
_READ = r"""if [[ $action == read ]]; then
    phase="read"
    [[ $worker =~ ^zip-eval-[a-zA-Z0-9]{8}$ && $6 =~ ^[1-9][0-9]*$ ]]
    [[ -O $worker && ! -L $worker ]]
    cd "$worker"
    [[ -f verified && ! -L verified && -f result.json && ! -L result.json ]]
    [[ ! -L id && $(< id) == "$6" && ! -L config && $(< config) == "$campaign" ]]
    fields=JobID,State,ExitCode,AllocCPUS,AllocNodes,TimelimitRaw,ReqMem,AllocTRES
    info=$(sacct -nXP -j "$6" -o "$fields")
    [[ $info == "$6|COMPLETED|0:0|8|1|39|96G|"* && $info != *$'\n'* ]]
    [[ $info =~ [\|,]gres/gpu=1(,|$) ]]
    files=(@FILES@)
    [[ $(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1) == "$digest" ]]
    [[ ! -L runner.sha256 ]]
    cmp -s runner.sha256 <(sha256sum "${files[@]}" config; printf '%s\n' "$proof")
    export PYTHONPATH="$STAGE/profiling/$campaign/candidate/src"
    python3 -BS zip_freeze_quality.py export | python3 -BS -c '
import json,sys
from zip_results import matches
verified=json.load(sys.stdin)
if (verified["quality_job"]!=int(sys.argv[1])
        or not matches(json.load(open("result.json")),verified)):
    sys.exit(1)
print(json.dumps(verified,allow_nan=False))' "$6"
    exit
fi
"""


def launcher(path, pins, stamp):
    source = path.read_text().replace("sha256sum --quiet -c", "sha256sum --status -c")
    args = source[source.index("[[ $#") : source.index("action=$1")]
    cases = source[source.index("case $campaign") : source.index("[[ -O pilot.env")]
    proof = 'if result["gc_freeze_384"] is not True'
    source = replace_once(source, args, _ARGS)
    source = replace_once(
        source,
        cases,
        r"""[[ $campaign == @CAMPAIGN@ ]]
control=@CONTROL@ frozen=@TRIAL@
ledger=$'candidate clean-1 @CONTROL@\ncandidate clean-2 @TRIAL@'
""",
    )
    source = replace_once(
        source,
        "\n}\nphase=placement\nidle_worker\n",
        "\n"
        + _PENDING
        + "}\nphase=placement\nif [[ $action != read ]]; then idle_worker; fi\n",
    )
    source = replace_once(source, "import hashlib,sys", "import hashlib,json,sys")
    source = replace_once(
        source,
        proof,
        'raw=json.dumps(result,allow_nan=False,sort_keys=True,separators=(",",":"))\n'
        f'if hashlib.sha256(raw.encode()).hexdigest() != "{stamp}": sys.exit(1)\n'
        + proof,
    )
    source = replace_once(
        source,
        "if [[ $action == check ]]; then\n    echo",
        _READ.replace("@FILES@", " ".join(FILES))
        + "if [[ $action == check ]]; then\n    echo",
    )
    source = replace_once(
        source,
        "if [[ $action == check ]]; then\n    ssh",
        "if [[ $action != submit ]]; then\n    ssh",
    )
    source = replace_once(
        source, '"$action" "$digest")', '"$action" "$digest" "${4:-}")'
    )
    source = replace_once(
        source, "printf '%s, 1 H100", "[[ $action == read ]] || printf '%s, 1 H100"
    )
    return replace_once(
        source,
        "  ../preflight/core\n",
        f"  ../preflight/core\n{pins['helpers']}  ../preflight/helpers\n"
        f"{pins['plan']}  ../../plan.json\n{timing.CPU_SHA}  {timing.PROOF}\n",
    )


def build(root, campaign, report):
    root = Path(root).absolute()
    require(
        root.resolve() == root
        and not any(root.iterdir())
        and re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", campaign),
        "Expected fresh private directory and one campaign",
    )
    control, trial = qualification(report)
    pins = snapshot()
    stamp = stack_seed_audit._hash(report, canonical=True)
    names = (SCRIPT, DRIVER, BATCH, *FILES[1:-1])
    for name in names:
        copyfile(rerun.HERE / name, root / name)
    manifest = "".join(f"{rerun.sha(root / n)}  {n}\n" for n in names)
    require(
        hashlib.sha256(manifest.encode()).hexdigest() == ORIGINAL,
        "Changed freeze evaluation source",
    )
    # Check training via the login interpreter. Inside the original evaluator
    # use its existing 1e-12 tolerance for cross-version floating-point sums.
    (root / "timing.json").write_text(
        json.dumps(report, sort_keys=True, allow_nan=False)
    )
    shared = {
        timing.freeze.PINS[timing.freeze.READER]: pins["reader"],
        rerun.sha(Path(timing.freeze.__file__)): pins["pair"],
    }
    timing.rewrite(
        root / DRIVER,
        {
            **shared,
            'CAMPAIGN = "repeat-GiGVCReJ"': f'CAMPAIGN = "{campaign}"',
            "JOBS = (9609, 9610)": f"JOBS = ({control}, {trial})",
            ', "repeat-eWy9Ooxl": (9650, 9649)': "",
            'plan.get("gc_freeze_384") is True': (
                f'panel.digest(root / "plan.json") == "{pins["plan"]}"\n'
                '        and plan.get("gc_freeze_384") is True'
            ),
            'and report["cpu_job"] == 9330,': (
                'and report["cpu_job"] == 9676\n'
                "        and panel.zip_results.matches("
                'panel.graph.read(out / "timing.json"), report),'
            ),
        },
    )
    timing.rewrite(
        root / "zip_receive_quality.py",
        {
            "cpu_job=9330,": "cpu_job=9676, parent_job=9662, audit_job=9634,",
            "train_seed=42,": "train_seed=43,",
        },
    )
    gate = "$name == repeat-GiGVCReJ || $name == repeat-eWy9Ooxl"
    timing.rewrite(root / BATCH, {gate: f"$name == {campaign}"})
    text = launcher(root / SCRIPT, pins, stamp)
    for old, new in {**shared, '["cpu_job"]!=9330': '["cpu_job"]!=9676'}.items():
        text = replace_once(text, old, new)
    for key, value in (("CAMPAIGN", campaign), ("CONTROL", control), ("TRIAL", trial)):
        text = text.replace(f"@{key}@", str(value))
    files = "files=(" + " ".join(FILES) + ")"
    require(text.count(files) == 3, "Unexpected panel file sets")
    (root / SCRIPT).write_text(text.replace(files, files[:-1] + " timing.json)"))
    subprocess.run(["bash", "-n", root / SCRIPT], check=True)
    return subprocess.check_output(
        ["bash", root / SCRIPT, "dry", campaign, "worker-0"], text=True
    ).strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("campaign")
    parser.add_argument("timing", type=Path)
    args = parser.parse_args()
    print(
        build(
            args.directory, args.campaign, stack_seed_audit._load(args.timing.resolve())
        )
    )
