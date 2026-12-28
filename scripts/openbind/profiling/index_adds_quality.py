"""Stage the two 768 indexed-additions checkpoints on the baseline evaluator.

Pass EMPTY_DIR CAMPAIGN index-adds-768-pair.json. Inside EMPTY_DIR, use
bash scripts/openbind/profiling/index_adds_quality.sh dry|check|submit
CAMPAIGN WORKER, or read CAMPAIGN zip-eval-XXXXXXXX JOB.
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from scripts.openbind.profiling import index_adds_check as check
from scripts.openbind.profiling import index_adds_pair as pair
from scripts.openbind.profiling import index_batch_quality as template
from scripts.openbind.profiling import rerun, stack_seed_audit
from scripts.openbind.profiling import stack_adds_quality as original
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

TOOLS, NEW = template.TOOLS, "index_adds_quality"
SCRIPT = TOOLS / (NEW + ".sh")
NAMES = (
    template.NAMES[0],
    "stack_adds_quality.py",
    "stack_adds_quality.sbatch",
    *template.NAMES[3:],
    "index_batch_quality.py",
)
PANEL = "6957c34117a8140649e5a3b82f1491c1ac9d94e7e0357935342fdabac63bae7d"
RECEIVER = "2a4a3d247cce5e9f6f0986f218c31db7b62d80ac5a84e6034f0ee1a88f329a67"


def _driver(text, jobs):
    for old, new in (
        ("(9518, 9519)", repr(jobs)),
        (original.READER, pair.REPORT),
        (original.ENTRY, pair.WORKER),
        (
            '        and plan["turbo_runtime"] == 8399',
            f"""        and panel.digest(root / "plan.json") == "{pair.PLAN}"
        and panel.zip_results.matches(panel.graph.read(out / "timing.json"), report)
        and report["index_smoke_job"] == plan["index_smoke_job"] == 9721
        and report["combined_smoke_job"] == plan["combined_smoke_job"]
        and report["combined_smoke_job"] == {pair.SMOKE_JOB}
        and "receiver_loop" not in plan and "receiver_loop" not in report
        and plan["turbo_runtime"] == 8399""",
        ),
        (
            '            and arm["coverage"] == coverage',
            """            and panel.zip_results.matches(arm["coverage"], coverage)
            and arm["first_index_calls"] == 8 and arm["first_batch_checks"] == 4""",
        ),
        (
            "background_delivery=True)",
            "background_delivery=True, smoke_job=9513, "
            f"index_smoke_job=9721, combined_smoke_job={pair.SMOKE_JOB})",
        ),
    ):
        text = replace_once(text, old, new)
    return text


def _launcher(text, stamp, jobs):
    # Preserve the verified seed-42 scheduler, accounting and readback checks.
    text = template.launcher(text, stamp)
    for old, new in (
        ("Control 9490 then batched indexing 9491", "Original 9490 then fused 9491"),
        ("baseline candidate-control", "candidate candidate-adds-original"),
        ("candidate candidate-index", "candidate candidate-adds-fused"),
        ("for job in 9490", f"for job in 9310 9513 9721 {pair.SMOKE_JOB} 9490"),
        (rerun.PHASE_CORE, rerun.STACK_CONTROL_CORE),
        (template.original.READER, pair.REPORT),
        (template.original.ENTRY, pair.WORKER),
        (template.PLAN, pair.PLAN),
        (pair.index.HELPERS, pair.HELPERS),
        (pair.index.RECEIVER, RECEIVER),
        (
            f'pair.SMOKE != "{template.SMOKE}" or result["smoke_job"] != 9721',
            'result["smoke_job"] != 9513 or result["index_smoke_job"] != 9721'
            f' or result["combined_smoke_job"] != {pair.SMOKE_JOB}',
        ),
        ('("control",9490), ("indexed",9491)', '("original",9490), ("fused",9491)'),
        ("pair.SIDES[i]", '"candidate"'),
        ("!= 8*i", "!= 8"),
        ("!= 4*i", "!= 4"),
        ("stack_optimizer_pair as pair", "stack_adds_pair as pair"),
    ):
        text = replace_once(text, old, new)
    for old, new in (
        ("stack_index_pair_rank.py", "stack_adds_pair_rank.py"),
        ("stack_optimizer_pair", "stack_adds_pair"),
        (template.OLD, NEW),
        (template.NEW, NEW),
        ("Optimizer", "Addition"),
        ("optimizer", "addition"),
    ):
        text = text.replace(old, new)
    return re.sub(r"\b949([01])\b", lambda m: str(jobs[int(m[1])]), text)


def _manifest(sources):
    rows = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in sources.items()
    )
    return hashlib.sha256(rows.encode()).hexdigest()


def qualification(report):
    """Bind the CLI and local readback to the registered pair, in order."""
    spec = check.card.INDEX_ADDS
    require(spec.roles == check.ROLES, "Unexpected additions role order")
    check.validate(report, spec.jobs)
    return spec


def validate(result, timing, job):
    spec = qualification(timing)
    require(
        type(job) is int and result.get("quality_job") == job,
        "Unexpected evaluator job",
    )
    check.card.panel(spec, 768, result)
    return result


def stage(root, campaign, report):
    root = Path(root).absolute()
    require(
        root.resolve(strict=True) == root
        and root.is_dir()
        and not any(root.iterdir())
        and re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", campaign)
        and len(set(campaign[7:])) > 1
        and campaign
        not in (
            original.CAMPAIGN,
            template.original.CAMPAIGN,
            pair.index.UPSTREAM,
            Path(pair.base.SMOKE).name,
            Path(rerun.PHASE_PROBE_REFERENCE).parts[1],
        ),
        "Expected a new completed timing campaign and an empty directory",
    )
    jobs = tuple(report[k]["job"] for k in check.ROLES)
    check.validate(report, jobs)
    pair.evidence()
    sources = {n: stack_seed_audit._file(rerun.HERE / n).read_bytes() for n in NAMES}
    require(_manifest(sources) == PANEL, "Changed panel template")
    stamp = stack_seed_audit._hash(report, canonical=True)
    shell = _launcher(sources[NAMES[0]].decode(), stamp, jobs)
    driver = _driver(sources[NAMES[1]].decode(), jobs)
    batch = sources[NAMES[2]].decode()

    def bind(text):
        text = text.replace("stack_adds_quality", NEW)
        for name in (original.CAMPAIGN, template.original.CAMPAIGN, "@CAMPAIGN@"):
            text = text.replace(name, campaign)
        return text

    files = {
        SCRIPT.with_suffix(".py"): bind(driver).encode(),
        **{TOOLS / name: sources[name] for name in NAMES[3:-1]},
        SCRIPT.with_suffix(".sbatch"): bind(batch).encode(),
        Path("timing.json"): json.dumps(
            report, sort_keys=True, allow_nan=False
        ).encode(),
    }
    digest = _manifest(files)
    marker = "remote=$(cat <<'REMOTE'"
    shell = replace_once(bind(shell), marker, f"[[ $digest == {digest} ]]\n" + marker)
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
    report = stack_seed_audit._load(args.timing.absolute())
    qualification(report)
    print(
        stage(
            args.directory,
            args.campaign,
            report,
        )
    )
