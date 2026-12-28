"""Stage a one-GPU comparison of the two 16-rank indexing checkpoints.

Use EMPTY_DIR CAMPAIGN TIMING.json with the full numeric timing export. From
EMPTY_DIR, scripts/openbind/profiling/index16_pair_quality.sh accepts
dry|check|submit CAMPAIGN WORKER or read CAMPAIGN zip-eval-XXXXXXXX JOB.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from scripts.openbind.profiling import index16_smoke, rerun, stack_seed_audit
from scripts.openbind.profiling import stack16_optimizer_quality as template
from scripts.openbind.profiling import zip_seed_freeze_quality as checks
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

TOOLS = Path("scripts/openbind/profiling")
OLD, NEW = "stack16_optimizer_quality", "index16_pair_quality"
SCRIPT = TOOLS / (NEW + ".sh")
NAMES = (
    OLD + ".sh",
    OLD + ".py",
    OLD + ".sbatch",
    "zip_quality.py",
    "zip_results.py",
    "zip_compare.py",
    "zip_replay.py",
)
PANEL = "cd747afb137c1c0f913e72e7cd9e546c992205129f44dd5e68ae87b1d76eb7cd"
GUARDS = "add6ebdf7c9b790870fd70fbe53a5235f1738533e8c097e1b67ae07aab494eb1"
SMOKE = "profiling/repeat-84Xpdw2z/candidate/runs/compare-turbo-768-9887"


def qualification(report):
    """Reject a mismatched request before constructing any scheduler inputs."""
    header = dict(
        crop=768,
        depth=8,
        world_size=16,
        nodes=2,
        per_node=8,
        parent_job=8433,
        audit_job=8432,
        schedule_job=9007,
        smoke_job=9367,
        reference_job=9368,
        index_smoke_job=9887,
        updates=200,
        timed_updates=180,
        matched_samples=3200,
        matched_prefix_heights=80,
        matched_chunk_heights=3200,
        compiled_calls_per_arm=102400,
        graphs_per_rank=1,
    )
    comparison = report["comparison"]
    require(
        all(type(report.get(k)) is int and report[k] == v for k, v in header.items())
        and report["background_delivery"] is True
        and comparison["matched_replay_ranks"] == 16
        and comparison["lr_updates"] == 200,
        "Expected a verified two-host indexing pair",
    )
    jobs = []
    for i, role in enumerate(("control", "indexed")):
        arm = report[role]
        require(
            type(arm["job"]) is int
            and type(arm["first_index_calls"]) is int
            and arm["first_index_calls"] == 20 * i
            and arm["checkpoint_step"] == 400
            and arm["preclip"]["count"] == 3200
            and arm["receiver"]["warmup"]["deliveries"] == 320
            and arm["receiver"]["timed"]["deliveries"] == 2880,
            "Unexpected indexing role",
        )
        jobs.append(arm["job"])
    require(9887 < jobs[0] < jobs[1] < 10**9, "Wrong two-host submission order")
    return tuple(jobs)


def snapshot():
    """Rebuild the pinned pair locally without cluster access."""
    from scripts.openbind.profiling import index16_pair_launch

    output = subprocess.check_output(
        [
            sys.executable,
            "-BS",
            "-m",
            index16_pair_launch.__name__,
            "worker-1",
            "worker-6",
        ],
        cwd=rerun.ROOT,
        text=True,
    )
    plan, _ = json.JSONDecoder(object_pairs_hook=stack_seed_audit._unique).raw_decode(
        output
    )
    index16_pair_launch.verify(plan)
    return plan


def pins(plan):
    manifests = plan["manifests"]
    require(
        plan["case"] == "stack16-index"
        and plan["stack16_index_pair"] is True
        and plan["index_smoke_reference"] == SMOKE
        and plan["train_seed"] == 42
        and manifests["baseline/core"] == rerun.PHASE_CORE
        and manifests["candidate/core"] == index16_smoke.CORE
        and manifests["baseline/helpers"] == manifests["candidate/helpers"],
        "Unexpected timing plan",
    )
    result = dict(
        plan=hashlib.sha256((json.dumps(plan, indent=2) + "\n").encode()).hexdigest(),
        helpers=manifests["candidate/helpers"],
        launcher=plan["launcher_sha256"],
        reader=stack_seed_audit._digest(rerun.HERE / "index16_pair.py"),
    )
    require(
        all(re.fullmatch("[0-9a-f]{64}", v) for v in result.values()),
        "Wrong source pins",
    )
    return result


def driver(source, hashes):
    source = replace_once(source, template.READER, hashes["reader"])
    source = replace_once(
        source,
        'and report["optimizer_smoke_job"] == 9622',
        f'and panel.digest(root / "plan.json") == "{hashes["plan"]}"\n'
        "        and panel.zip_results.matches("
        'panel.graph.read(out / "timing.json"), report)\n'
        '        and report["optimizer_smoke_job"] == 9622',
    )
    return replace_once(
        source, 'arm["first_clip_calls"] == i', 'arm["first_index_calls"] == 20 * i'
    )


def readback(files):
    read = checks._READ
    for old, new in (
        ('$(< config) == "$campaign"', '$(< config) == "$campaign $control $indexed"'),
        ("    files=(@FILES@)", f"    tools={TOOLS}\n    files=({files})"),
        ("$campaign/candidate/src", "$campaign/baseline/src"),
        ("zip_freeze_quality.py", f"-m scripts.openbind.profiling.{NEW}"),
        ("from zip_results", "from scripts.openbind.profiling.zip_results"),
    ):
        read = replace_once(read, old, new)
    return read


def launcher(source, campaign, jobs, hashes, stamp):
    require(
        stack_seed_audit._hash(
            [checks._ARGS, checks._READ, checks._PENDING], canonical=True
        )
        == GUARDS,
        "Changed placement or readback checks",
    )
    args = source[source.index("[[ $#") : source.index("action=$1")]
    files = next(s for s in source.splitlines() if s.startswith("files=("))
    staged = files[:-1] + " timing.json)"
    source = source.replace(files, staged)
    oldpins = source[source.index(template.READER) : source.index("\nPINS\n")]
    proof = 'if result["optimizer_smoke_job"] != 9622'
    for old, new in (
        (args, checks._ARGS.split("order=")[0].replace("@CAMPAIGN@", campaign)),
        (
            "compiled=$6\nbatched=$7",
            f"compiled={jobs[0]}\nbatched={jobs[1]}\n[[ $campaign == {campaign} ]]",
        ),
        (
            "\n}\nphase=placement\nidle_worker\n",
            "\n"
            + checks._PENDING
            + "}\nphase=placement\nif [[ $action != read ]]; then idle_worker; fi\n",
        ),
        (
            oldpins,
            f"{hashes['reader']}  {TOOLS}/index16_pair.py\n"
            f"{hashes['helpers']}  ../preflight/helpers\n"
            f"{hashes['plan']}  ../../plan.json",
        ),
        (
            "6d9114be270d77576b1c966c5092bc1895480a70b3d608c847d52afaeaa28460",
            hashes["launcher"],
        ),
        ("import hashlib, sys", "import hashlib, json, sys"),
        (
            proof,
            'raw=json.dumps(result,allow_nan=False,sort_keys=True,separators=(",",":"))\n'
            f'if hashlib.sha256(raw.encode()).hexdigest() != "{stamp}": sys.exit(1)\n'
            + proof,
        ),
        (
            'if result[role]["first_clip_calls"] != i:',
            'if result[role]["first_index_calls"] != 20*i:',
        ),
        (
            '    if result[role]["job"] != job:',
            """    if i:
        if path.samefile(first): sys.exit(1)
    else:
        first=path
    if result[role]["job"] != job:""",
        ),
        ("== 23 ]]\n", "== 23 ]]\n" + readback(staged[len("files=(") : -1])),
        ('"$digest" "$4" "$5")', '"$digest" "${4:-}")'),
        (
            "if [[ $action == check ]]; then\n    ssh",
            "if [[ $action != submit ]]; then\n    ssh",
        ),
        ("printf '%s/%s, 1 H100", "[[ $action == read ]] || printf '%s/%s, 1 H100"),
        ('"$4" "$5" "$digest"', f'{jobs[0]} {jobs[1]} "$digest"'),
        ("worker-N COMPILED_JOB BATCHED_JOB", "worker-N"),
    ):
        source = replace_once(source, old, new)
    return source.replace("sha256sum --quiet -c", "sha256sum --status -c")


def _render(text):
    for old, new in (
        (OLD, NEW),
        ("stack16_optimizer", "index16_pair"),
        (template.SMOKE, SMOKE),
        ("optimizer_smoke", "index_smoke"),
        ("optimizer", "indexing"),
        (rerun.STACK_LOOP_CORE, index16_smoke.CORE),
    ):
        text = text.replace(old, new)
    rename = {"compiled": "control", "batched": "indexed", "9622": "9887"}
    return re.sub(r"\b(compiled|batched|9622)\b", lambda m: rename[m[0]], text)


def stage(root, campaign, report):
    root = Path(root).absolute()
    require(
        root.resolve(strict=True) == root
        and not any(root.iterdir())
        and re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", campaign)
        and campaign
        not in {
            Path(name).parts[1]
            for name in (
                SMOKE,
                template.pair.delivery.SMOKE,
                template.pair.delivery.CONTROL,
            )
        },
        "Expected an empty directory and new timing campaign",
    )
    jobs = qualification(report)
    stamp = stack_seed_audit._hash(report, canonical=True)
    sources = {n: stack_seed_audit._file(rerun.HERE / n).read_bytes() for n in NAMES}
    manifest = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {n}\n" for n, data in sources.items()
    )
    require(
        hashlib.sha256(manifest.encode()).hexdigest() == PANEL,
        "Changed evaluator template",
    )
    hashes = pins(snapshot())
    folder = root / TOOLS
    folder.mkdir(parents=True)
    for name, data in sources.items():
        path = folder / name.replace(OLD, NEW)
        if name not in NAMES[:3]:
            path.write_bytes(data)
            continue
        source = data.decode()
        if name.endswith(".sh"):
            source = launcher(source, campaign, jobs, hashes, stamp)
        elif name.endswith(".py"):
            source = driver(source, hashes)
        path.write_text(_render(source))
    (root / "timing.json").write_text(
        json.dumps(report, sort_keys=True, allow_nan=False)
    )
    files = [TOOLS / n.replace(OLD, NEW) for n in (NAMES[1], *NAMES[3:], NAMES[2])]
    rows = "".join(
        f"{rerun.sha(root / p)}  {p}\n" for p in (*files, Path("timing.json"))
    )
    digest = hashlib.sha256(rows.encode()).hexdigest()
    script = root / SCRIPT
    marker = "remote=$(cat <<'REMOTE'"
    script.write_text(
        replace_once(
            script.read_text(), marker, f"[[ $digest == {digest} ]]\n" + marker
        )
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
        stage(
            args.directory,
            args.campaign,
            stack_seed_audit._load(args.timing.absolute()),
        )
    )
