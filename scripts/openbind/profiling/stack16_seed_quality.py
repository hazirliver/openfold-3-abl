"""Build the paired seed-43 EMA gate from the two prefix runs and timing report.

Give stage-relative --scale-after, --optimizer-after and profiling/repeat-XXXXXXXX
paths, a local --training JSON from the pair reader, and one worker. The default
action is a local rehearsal. --check verifies the original draws, both smoke
runs, both timing arms and their archived sources before any allocation.
"""

import argparse
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path
from statistics import fmean

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack16_seed_pair as pair
from scripts.openbind.profiling.hopper_checks import finite, require, unique
from scripts.openbind.profiling.snapshot_edits import replace

DRIVER = "stack16_optimizer_quality.py"
SCRIPT = "stack16_optimizer_quality.sh"
BATCH = "stack16_optimizer_quality.sbatch"
_PINS = {
    DRIVER: "d756baac7d0ddd324d07bc541a9f8a47abf7f120917c1ad1d326aad08c9a3810",
    SCRIPT: "05c987396f47454c701d3653554b6e8e94b59c9fcf16f435f2a07dd79e6e2edc",
    BATCH: "18974c2caa6a6707942c127529c7368e1041de70a3d08b555f8dc49d938ad971",
    "zip_quality.py": (
        "4e1ce7704af9b3c5aba26e6900e43a2d6e467e9c4b1339193762ebcf9cfb972c"
    ),
    "zip_results.py": (
        "4d81ea8a1c92b60a662cb84b583ac282158775a1e4889405a0aab093b5c18b38"
    ),
    "zip_compare.py": (
        "03fd084df2b04f6cbf7d7fe161825f0b6704e60df95ef079f4d4179f2a8c9018"
    ),
    "zip_replay.py": "a91a81cd56c19d34a176f2796f2d5001a92f9500d39358df20230e43f4ff215b",
}
_SMOKE = "profiling/repeat-vHLscIJ6/candidate/runs/compare-turbo-768-9622"
_CASE = dict(
    crop=768,
    depth=8,
    world_size=16,
    nodes=2,
    per_node=8,
    train_seed=43,
    parent_job=8529,
    audit384_job=8502,
    audit_job=9673,
    schedule_job=9130,
    background_delivery=True,
)
_ROLES = ("compiled", "batched")


def _fields(data, **expected):
    require(
        type(data) is dict
        and all(
            type(data.get(k)) is type(v) and data[k] == v for k, v in expected.items()
        )
    )


def _prior(plain, optimizer, campaign, receipt, training):
    pair._references(plain, optimizer)
    require(
        type(campaign) is str
        and re.fullmatch(r"profiling/repeat-[A-Za-z0-9]{8}", campaign)
        and all(str(Path(p).parents[2]) != campaign for p in (plain, optimizer))
    )
    pair.audit.validate(receipt, 9673)
    first, last = (int(p.rsplit("-", 1)[1]) for p in (plain, optimizer))
    _fields(
        training,
        **_CASE,
        smoke_job=first,
        optimizer_smoke_job=last,
        updates=200,
        timed_updates=180,
        matched_samples=3200,
        matched_chunk_heights=3200,
        matched_prefix_heights=80,
        compiled_calls_per_arm=102400,
        graphs_per_rank=1,
        same_pair_placement=True,
    )
    require(training.keys().isdisjoint({"reference_job", "same_reference_placement"}))
    _fields(training["comparison"], matched_replay_ranks=16, lr_updates=200)
    jobs = []
    for i, role in enumerate(_ROLES):
        arm = training[role]
        _fields(
            arm,
            first_clip_calls=i,
            checkpoint_step=400,
            lr=0.0003,
            timed_updates=180,
            timed_crops=2880,
            timed_valid_tokens=receipt["timed_valid_tokens"],
        )
        _fields(arm["preclip"], count=3200)
        _fields(arm["receiver"]["warmup"], deliveries=320)
        _fields(arm["receiver"]["timed"], deliveries=2880)
        require(type(arm["job"]) is int)
        jobs.append(arm["job"])
    require(last < jobs[0] < jobs[1] < 10**9)
    return tuple(jobs), pair.audit.seed._hash(training, canonical=True)


def _reader(folder, name, jobs, plain, optimizer, receipt, training, digest):
    first, last = training["smoke_job"], training["optimizer_smoke_job"]
    audit = receipt["receipt_sha256"]
    # The login host verifies the exact prior digest before staging any bytes.
    # On the worker, allow the original cross-Python float summation tolerance.
    prior = json.dumps(training, sort_keys=True, separators=(",", ":"), allow_nan=False)
    replace(
        folder / DRIVER,
        _PINS[DRIVER],
        [
            (_SMOKE, optimizer, 1),
            (
                pair._INPUTS["stack16_optimizer.py"],
                rerun.sha(folder / "stack16_optimizer.py"),
                1,
            ),
            ("9622 < jobs[0] < jobs[1]", f"(name, jobs) == ({name!r}, {jobs!r})", 1),
            (
                "    report = pair.extract(root, *jobs)",
                "    report = pair.extract(root, *jobs)\n"
                f"    require(panel.zip_results.matches(report, json.loads({prior!r})),"
                ' "Changed seed-43 training report")',
                1,
            ),
            (
                '(report["reference_job"], report["smoke_job"]) == (9368, 9367)',
                f'report["smoke_job"] == {first} and report["train_seed"] == 43\n'
                '        and report["same_pair_placement"] is True\n'
                '        and report["audit384_job"] == 8502\n'
                f'        and plan["stack16_smoke_reference"] == {plain!r}\n'
                f'        and plan["stack16_audit_sha256"] == {audit!r}',
                1,
            ),
            (
                'report["optimizer_smoke_job"] == 9622',
                f'report["optimizer_smoke_job"] == {last}',
                1,
            ),
            ("== (8433, 8432)", "== (8529, 9673)", 1),
            ('report["schedule_job"] == 9007', 'report["schedule_job"] == 9130', 1),
            (
                "control = stage / pair.delivery.CONTROL",
                "plain = stage / pair.delivery.SMOKE",
                1,
            ),
            (
                'panel.digest(control.parents[2] / "plan.json"),',
                'panel.digest(plain / "dispatch.json"),',
                1,
            ),
            (
                'panel.digest(control / "verified.json"),',
                'panel.digest(stage / pair.rerun.GRAPH_REFERENCE / "summary.json"),',
                1,
            ),
            ("training=report,", f"training=report, training_sha256={digest!r},", 1),
            (
                "reference_job=9368,",
                f"smoke_job={first}, parent_job=8529, audit384_job=8502, "
                "audit_job=9673, schedule_job=9130,",
                1,
            ),
            ("optimizer_smoke_job=9622,", f"optimizer_smoke_job={last},", 1),
            ("train_seed=42,", "train_seed=43,", 1),
        ],
    )


def _launcher(folder, name, jobs, optimizer, training, digest):
    first, last = training["smoke_job"], training["optimizer_smoke_job"]
    old = {
        "stack16.py": pair.prefix.smoke.reader.SOURCE,
        "stack16_optimizer_smoke.py": pair.prefix.SOURCE,
        "queue_thread.py": (
            "a011849bb73d7e793413cfa547257ef70bc623de36db458540bcdf8d6f4fffe5"
        ),
        "launch.sh": "ff60ddfba5c91a53a8efb90e405201a6de658f920d175976455917cc1661630c",
        **{
            k: v
            for k, v in pair._INPUTS.items()
            if k.startswith("stack16_") and not k.endswith("_prepare.py")
        },
    }
    # The pair builder rewrites these two files when it creates the campaign.
    transformed = {"launch.sh": pair.LAUNCH_OUT, "queue_thread.py": pair.QUEUE}
    changes = []
    for file, pin in old.items():
        new = transformed[file] if file in transformed else rerun.sha(folder / file)
        suffix = f"  scripts/openbind/profiling/{file}"
        changes.append((pin + suffix, new + suffix, 1))
    # Pin the seed-specific helper copies before importing the archived reader.
    helpers = "".join(
        f"{rerun.sha(folder / file)}  scripts/openbind/profiling/{file}\n"
        for file in ("rerun.py", "prefix.py", "suite.py")
    )
    changes.append(("\nPINS\n", "\n" + helpers + "PINS\n", 1))
    a, b = jobs
    request = f"[[ $campaign == {name} && $compiled == {a} && $batched == {b} ]]"
    changes.extend(
        [
            (
                "6d9114be270d77576b1c966c5092bc1895480a70b3d608c847d52afaeaa28460",
                pair.PAIR_OUT,
                1,
            ),
            (_SMOKE, optimizer, 1),
            (
                "(( 9622 < $4 && $4 < $5 ))",
                f"[[ $2 == {name} && $4 == {a} && $5 == {b} ]]",
                1,
            ),
            ("^worker-[0-9]+$", "^worker-([0-9]|10)$", 1),
            ("(( 9622 < compiled && compiled < batched ))", request, 1),
            ("for job in 9622 ", f"for job in {first} {last} ", 1),
            ("import hashlib, sys", "import hashlib, json, sys", 1),
            (
                'result["optimizer_smoke_job"] != 9622',
                f'result["optimizer_smoke_job"] != {last}',
                1,
            ),
            (
                'if result["reference_job"] != 9368 or '
                'result["smoke_job"] != 9367: sys.exit(1)',
                'if result["train_seed"] != 43 or '
                f'result["smoke_job"] != {first}: sys.exit(1)\n'
                "raw = json.dumps(result,sort_keys=True,"
                'separators=(",",":"),allow_nan=False)\n'
                f"if hashlib.sha256(raw.encode()).hexdigest() != {digest!r}: "
                "sys.exit(1)",
                1,
            ),
            (
                'pin((stage/pair.delivery.CONTROL).parents[2]/"plan.json")',
                'pin(stage/pair.delivery.SMOKE/"dispatch.json")',
                1,
            ),
            (
                'pin(stage/pair.delivery.CONTROL/"verified.json")',
                'pin(stage/pair.rerun.GRAPH_REFERENCE/"summary.json")',
                1,
            ),
        ]
    )
    replace(folder / SCRIPT, _PINS[SCRIPT], changes)
    replace(
        folder / BATCH,
        _PINS[BATCH],
        [
            (
                "(( 9622 < compiled && compiled < batched && batched < SLURM_JOB_ID ))",
                request.replace("$campaign", "$name")
                + "\n(( batched < SLURM_JOB_ID ))",
                1,
            ),
        ],
    )


def stage(root, plain, optimizer, campaign, receipt, training):
    """Return disposable tools, bound to one pair and its complete timing report."""
    jobs, digest = _prior(plain, optimizer, campaign, receipt, training)
    folder = pair.stage(Path(root), plain, optimizer, receipt)
    for file, pin in _PINS.items():
        source = rerun.HERE / file
        require(source.resolve(strict=True) == source and rerun.sha(source) == pin)
        with (folder / file).open("xb") as out:
            out.write(source.read_bytes())
        require(rerun.sha(folder / file) == pin)
    name = Path(campaign).name
    _reader(folder, name, jobs, plain, optimizer, receipt, training, digest)
    _launcher(folder, name, jobs, optimizer, training, digest)
    return folder


def validate(report, training, job):
    """Check the anonymous export against the prior pair and evaluation job."""
    _fields(training, **_CASE, same_pair_placement=True)
    first, last = training["smoke_job"], training["optimizer_smoke_job"]
    a, b = [training[role]["job"] for role in _ROLES]
    require(
        all(type(n) is int for n in (first, last, a, b, job))
        and 9673 < first < last < a < b < job
    )
    header = dict(
        **_CASE,
        smoke_job=first,
        optimizer_smoke_job=last,
        quality_job=job,
        checkpoint_step=400,
        checkpoints=2,
        evaluations=10,
        targets=4,
        rollouts=5,
        seeds=list(range(5)),
    )
    _fields(report, **header)
    require(
        report.keys() == header.keys() | {"pairs"}
        and all(type(n) is int for n in report["seeds"])
        and type(report["pairs"]) is list
        and len(report["pairs"]) == 1
    )
    row = report["pairs"][0]
    _fields(row, round=1, compiled_job=a, batched_job=b)
    require(
        row.keys()
        == {"round", "compiled_job", "batched_job", "selection", "rmsd", "per_seed"}
        and type(row["per_seed"]) is list
        and len(row["per_seed"]) == 5
    )
    metrics = {"compiled", "batched", "delta"}
    for i, values in enumerate([*row["per_seed"], row["selection"], row["rmsd"]]):
        if i < 5:
            _fields(values, seed=i)
        require(
            values.keys() == (metrics | {"seed"} if i < 5 else metrics)
            and all(finite(values[k]) for k in metrics)
            and values["delta"] == values["batched"] - values["compiled"]
        )
    require(
        all(
            math.isclose(
                fmean(r[k] for r in row["per_seed"]),
                row["selection"][k],
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            for k in metrics
        )
    )
    return report


def _load(path):
    path = Path(path).absolute()
    require(path.resolve(strict=True) == path and path.is_file())
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def launch(
    plain,
    optimizer,
    campaign,
    worker,
    training,
    action="dry",
    receipt=pair.prefix.smoke.PILOT,
):
    require(
        action in ("dry", "check", "submit")
        and re.fullmatch(r"worker-([0-9]|10)", worker)
    )
    report = _load(training)
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(
            Path(tmp) / "panel", plain, optimizer, campaign, _load(receipt), report
        )
        subprocess.run(
            [
                "bash",
                folder / SCRIPT,
                action,
                Path(campaign).name,
                worker,
                *(str(report[role]["job"]) for role in _ROLES),
            ],
            check=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scale-after", required=True)
    cli.add_argument("--optimizer-after", required=True)
    cli.add_argument("--training", required=True, type=Path)
    cli.add_argument("campaign")
    cli.add_argument("worker")
    mode = cli.add_mutually_exclusive_group()
    for key in ("check", "submit"):
        mode.add_argument("--" + key, action="store_const", const=key, dest="action")
    args = cli.parse_args()
    launch(
        args.scale_after,
        args.optimizer_after,
        args.campaign,
        args.worker,
        args.training,
        args.action or "dry",
    )
