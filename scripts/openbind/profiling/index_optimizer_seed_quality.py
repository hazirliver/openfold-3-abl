"""Stage the registered seed-43 panel from the checked optimizer timing file.

Pass EMPTY_DIR CAMPAIGN index-optimizer-seed43-768-pair.json. Staging only
rehearses the generated script locally. From EMPTY_DIR use
bash scripts/openbind/profiling/index_optimizer_seed_quality.sh
dry|check|submit CAMPAIGN WORKER or read CAMPAIGN zip-eval-XXXXXXXX JOB.
"""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_optimizer_quality as first
from scripts.openbind.profiling import index_optimizer_seed_check as seed_check
from scripts.openbind.profiling import index_optimizer_seed_launch as launch
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

TOOLS = first.TOOLS
NEW = "index_optimizer_seed_quality"
SCRIPT = TOOLS / (NEW + ".sh")
NAMES = (*first.NAMES, "index_optimizer_quality.py")
PANEL = "ba86e55ae7a8d5b92df62138aa5db801563529bf65eaa20d3eb0e31f1a1eee0b"
CAMPAIGN = "repeat-H11LoxFL"
JOBS = (10042, 10041)  # Compiled, batched. The batched arm ran first.
HEADER = dict(
    train_seed=43,
    reference_job=JOBS[0],
    dispatch_reference=9310,
    parent_job=9662,
    audit384_job=9634,
    audit_job=9635,
    trial_first=True,
)
DRAW = dict(
    first_index_groups=12,
    first_index_completed=1,
    first_index_splits=24,
    first_index_calls=24,
    first_batch_checks=12,
    timed_valid_tokens=820614,
)


def qualification(timing):
    spec = card.SEED_INDEX_OPTIMIZER
    require(
        spec.jobs == JOBS
        and spec.roles == first.template.original.ROLES == seed_check.ROLES
        and spec.parent == HEADER["parent_job"],
        "Unexpected seed-43 jobs, role order or parent",
    )
    seed_check.validate(timing, JOBS)
    return spec


def validate(result, timing, job):
    spec = qualification(timing)
    require(
        type(job) is int
        and type(result) is dict
        and result.get("quality_job") == job
        and all(
            type(result.get(k)) is type(v) and result[k] == timing[k] == v
            for k, v in (HEADER | first.SMOKES).items()
        ),
        "Unexpected seed-43 evaluator job or training references",
    )
    card.panel(spec, 768, result)
    return result


def _bindings(root):
    plan = audit._load(root / "plan.json")
    tools = root / "baseline/src" / TOOLS
    return {
        first.pair.PLAN: rerun.sha(root / "plan.json"),
        first.pair.REPORT: rerun.sha(tools / first.pair.READER),
        first.pair.WORKER: plan["stack_optimizer_rank_sha256"],
        first.pair.HELPERS: plan["manifests"]["baseline/helpers"],
        "parent-cueq-384-8051": f"parent-cueq-384-{plan['parent_job']}",
    }


def _pins():
    """Recreate the audited launch snapshot without submitting anything."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        plan = launch.build(root)
        manifests = plan["manifests"]
        require(
            plan["jobs"] == launch.stage.dry.ORDER
            and all(
                plan[k] == v
                for k, v in (launch.stage.dry.SCHEDULE | first.SMOKES).items()
            )
            and manifests["baseline/core"] == first.pair.index.live.CORE
            and manifests["candidate/core"] == first.pair.smoke.CORE
            and manifests["baseline/helpers"] == manifests["candidate/helpers"],
            "Changed seed-43 optimizer launch",
        )
        return _bindings(root)


def _guard(row, expected):
    return (
        f"all(type({row}.get(k)) is type(v) and {row}[k] == v "
        f"for k, v in {expected!r}.items())"
    )


def _launcher(text, stamp):
    text = first._launcher(text, stamp)
    # The ledger is chronological. The extractor and scoring code always
    # consume the compiled control first to preserve the sign of the deltas.
    for old, new in (
        ("Compiled 9490 then batched 9491", "Batched 9491 then compiled 9490"),
        (
            r"baseline candidate-compiled 9490\ncandidate candidate-batched 9491",
            r"candidate candidate-batched 9491\nbaseline candidate-compiled 9490",
        ),
        ("for job in 9310 9513", "for job in 9310 9513 9634 9635 9662"),
        ("export RUNTIME=8399", "export RUNTIME=8399 OF3_AUDIT_RANKS=8"),
        ('result["reference_job"] != 9310', "not " + _guard("result", HEADER)),
        (
            'if result[role]["first_index_calls"] != 8: sys.exit(1)\n'
            '    if result[role]["first_batch_checks"] != 4: sys.exit(1)',
            f"if not {_guard('result[role]', DRAW)}: sys.exit(1)",
        ),
    ):
        text = replace_once(text, old, new)
    return text


def _driver(text):
    text = first._driver(text)
    for old, new in (
        ('report["reference_job"] == 9310', _guard("report", HEADER)),
        (
            'arm["first_index_calls"] == 8 and arm["first_batch_checks"] == 4',
            _guard("arm", DRAW),
        ),
        ("analysis_job=JOBS[-1]", "analysis_job=max(JOBS)"),
        ("LAST=JOBS[-1]", "LAST=max(JOBS)"),
        # shared.export rechecks the complete manifest before returning its
        # seed-42 header. Restore the verified training schedule on export.
        (
            "            result = shared.export(out)",
            f"""            result = shared.export(out)
            (timing,) = record["training"]
            for field in {tuple(HEADER)!r}:
                result[field] = timing[field]""",
        ),
    ):
        text = replace_once(text, old, new)
    return text


def _bind(text, pins, *, shell=False):
    for old, new in pins.items():
        if old == first.pair.HELPERS and not shell:
            continue
        count = 2 if shell and old == "parent-cueq-384-8051" else 1
        require(text.count(old) == count, "Changed optimizer panel template")
        text = text.replace(old, new)
    text = text.replace(first.template.OLD, NEW).replace(first.template.NEW, NEW)
    text = text.replace(first.template.original.CAMPAIGN, CAMPAIGN)
    text = text.replace("@CAMPAIGN@", CAMPAIGN)
    return re.sub(r"\b949([01])\b", lambda m: str(JOBS[int(m[1])]), text)


def stage(root, campaign, timing):
    root = Path(root).absolute()
    require(
        campaign == CAMPAIGN
        and root.resolve(strict=True) == root
        and root.is_dir()
        and not any(root.iterdir()),
        "Expected the registered campaign and an empty staging directory",
    )
    qualification(timing)
    sources = {n: audit._file(rerun.HERE / n).read_bytes() for n in NAMES}
    require(first._manifest(sources) == PANEL, "Changed optimizer panel templates")
    pins = _pins()
    stamp = audit._hash(timing, canonical=True)
    shell = _bind(_launcher(sources[NAMES[0]].decode(), stamp), pins, shell=True)
    driver = _bind(_driver(sources[NAMES[1]].decode()), pins)
    batch = replace_once(
        _bind(sources[NAMES[2]].decode(), {}),
        "export PYTHONNOUSERSITE=1",
        "export OF3_AUDIT_RANKS=8 PYTHONNOUSERSITE=1",
    )
    files = {
        SCRIPT.with_suffix(".py"): driver.encode(),
        **{TOOLS / name: sources[name] for name in first.template.NAMES[3:]},
        SCRIPT.with_suffix(".sbatch"): batch.encode(),
        Path("timing.json"): json.dumps(
            timing, allow_nan=False, sort_keys=True
        ).encode(),
    }
    digest = first._manifest(files)
    marker = "remote=$(cat <<'REMOTE'"
    shell = replace_once(shell, marker, f"[[ $digest == {digest} ]]\n" + marker)
    (root / TOOLS).mkdir(parents=True)
    for name, data in files.items():
        (root / name).write_bytes(data)
    script = root / SCRIPT
    script.write_text(shell)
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
    print(stage(args.directory, args.campaign, audit._load(args.timing.absolute())))
