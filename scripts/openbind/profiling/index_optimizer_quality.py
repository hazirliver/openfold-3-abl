"""Stage the indexed and fused 768 optimizer panel for the registered jobs.

Pass EMPTY_DIR CAMPAIGN index-optimizer-768-pair.json. Inside EMPTY_DIR use
bash scripts/openbind/profiling/index_optimizer_quality.sh dry|check|submit
CAMPAIGN WORKER, or read CAMPAIGN zip-eval-XXXXXXXX JOB.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_batch_quality as template
from scripts.openbind.profiling import index_optimizer_pair as pair
from scripts.openbind.profiling import rerun, stack_seed_audit
from scripts.openbind.profiling.index_adds_quality import _manifest
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

TOOLS = template.TOOLS
NEW = "index_optimizer_quality"
SCRIPT = TOOLS / (NEW + ".sh")
NAMES = (*template.NAMES, "index_batch_quality.py", "index_adds_quality.py")
PANEL = "67d027ab1c622c1ba58056205b3dbbe0453bdeea785c8547a987704268d0c69d"
JOBS = (10012, 10013)
CAMPAIGN = "repeat-ruUrHbsv"
SMOKES = dict(index_smoke_job=9721, combined_smoke_job=9968, optimizer_smoke_job=10011)
COVERAGE = dict(
    ranks=8,
    updates=200,
    rank_updates=1600,
    forward=38400,
    recompute=38400,
    original=0,
    strided=0,
    contiguous=0,
    fused=76800,
)


def _driver(text):
    """Recheck both training receipts and both checkpoint hashes on export."""
    for old, new in (
        (template.original.CORE, pair.index.live.CORE),
        (template.original.READER, pair.REPORT),
        (template.original.ENTRY, pair.WORKER),
        (
            '        and plan["turbo_runtime"] == 8399',
            f"""        and panel.digest(root / "plan.json") == "{pair.PLAN}"
        and panel.zip_results.matches(panel.graph.read(out / "timing.json"), report)
        and all(report[k] == plan[k] == v for k, v in {SMOKES!r}.items())
        and plan["manifests"]["candidate/core"] == "{pair.smoke.CORE}"
        and plan["turbo_runtime"] == 8399""",
        ),
        (
            '            and arm["first_clip_calls"] == slot',
            f"""            and arm["first_clip_calls"] == slot
            and arm["first_index_calls"] == 8 and arm["first_batch_checks"] == 4
            and panel.zip_results.matches(arm["coverage"], {COVERAGE!r})""",
        ),
        (
            "background_delivery=True)",
            f"background_delivery=True, **{SMOKES!r})",
        ),
    ):
        text = replace_once(text, old, new)
    return text


def _launcher(text, stamp):
    """Reuse the seed-42 readback and scheduler guards with two indexed trees."""
    text = template.launcher(text, stamp)
    # The optimizer comparison still imports the original indexing reader.
    # Pin it explicitly alongside the batched index verifier and fusion route.
    pins = "".join(
        f"{pair.FILES[name]}  {TOOLS}/{name}\n"
        for name in ("stack_index_pair.py", "adds_fast.py")
    )
    for old, new in (
        ("Control 9490 then batched indexing 9491", "Compiled 9490 then batched 9491"),
        ("baseline candidate-control", "baseline candidate-compiled"),
        ("candidate candidate-index", "candidate candidate-batched"),
        ("for job in 9490", "for job in 9310 9513 9721 9968 10011 9490"),
        (pair.index.live.CORE, pair.smoke.CORE),
        (template.original.CORE, pair.index.live.CORE),
        (template.original.READER, pair.REPORT),
        (template.original.ENTRY, pair.WORKER),
        (pair.index.live.VERIFIER, pins + pair.index.live.VERIFIER),
        (template.PLAN, pair.PLAN),
        (pair.index.HELPERS, pair.HELPERS),
        (
            f'pair.SMOKE != "{template.SMOKE}" or result["smoke_job"] != 9721',
            f"any(result[k] != v for k,v in {SMOKES!r}.items())",
        ),
        ('("control",9490), ("indexed",9491)', '("compiled",9490), ("batched",9491)'),
        ("!= 8*i", "!= 8"),
        (
            "!= 4*i: sys.exit(1)",
            f"""!= 4: sys.exit(1)
    if result[role]["first_clip_calls"] != i: sys.exit(1)
    if result[role]["coverage"] != {COVERAGE!r}: sys.exit(1)""",
        ),
    ):
        text = replace_once(text, old, new)
    return text.replace(pair.index.RANK, pair.original.ENTRY)


def qualification(report):
    from scripts.openbind.profiling import index_optimizer_check as check

    spec = card.INDEX_OPTIMIZER
    require(
        spec.jobs == JOBS and spec.roles == template.original.ROLES,
        "Unexpected indexed optimizer jobs or role order",
    )
    check.validate(report, JOBS)
    return spec


def validate(result, timing, job):
    spec = qualification(timing)
    require(
        type(job) is int
        and type(result) is dict
        and result.get("quality_job") == job
        and all(
            type(result.get(k)) is int and result[k] == v for k, v in SMOKES.items()
        ),
        "Unexpected evaluator job or smoke references",
    )
    card.panel(spec, 768, result)
    return result


def stage(root, campaign, report):
    root = Path(root).absolute()
    require(
        campaign == CAMPAIGN
        and root.resolve(strict=True) == root
        and root.is_dir()
        and not any(root.iterdir()),
        "Expected the registered campaign and an empty staging directory",
    )
    qualification(report)
    pair.evidence()
    sources = {n: stack_seed_audit._file(rerun.HERE / n).read_bytes() for n in NAMES}
    require(_manifest(sources) == PANEL, "Changed optimizer panel templates")
    stamp = stack_seed_audit._hash(report, canonical=True)

    def bind(text):
        text = text.replace(template.OLD, NEW).replace(template.NEW, NEW)
        text = text.replace(template.original.CAMPAIGN, campaign)
        text = text.replace("@CAMPAIGN@", campaign)
        return re.sub(r"\b949([01])\b", lambda m: str(JOBS[int(m[1])]), text)

    shell = bind(_launcher(sources[NAMES[0]].decode(), stamp))
    files = {
        SCRIPT.with_suffix(".py"): bind(_driver(sources[NAMES[1]].decode())).encode(),
        **{TOOLS / name: sources[name] for name in template.NAMES[3:]},
        SCRIPT.with_suffix(".sbatch"): bind(sources[NAMES[2]].decode()).encode(),
        Path("timing.json"): json.dumps(
            report, allow_nan=False, sort_keys=True
        ).encode(),
    }
    digest = _manifest(files)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("campaign")
    parser.add_argument("timing", type=Path)
    args = parser.parse_args()
    print(
        stage(
            args.directory,
            args.campaign,
            stack_seed_audit._load(args.timing.absolute()),
        )
    )
