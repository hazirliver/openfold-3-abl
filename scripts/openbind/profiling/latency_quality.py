"""Run the frozen panel on one checked seed-42 integration endpoint.

Bind using the private training readbacks. Stage the resulting endpoint.json
with flat_bench.sh --panel. Only the verified score summary leaves the stage.
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

TRAIN = 10397
PLAN = "1331c1a0cc0b894f98dba98d05eeeaa340a344866fa1acf92dfadefeb664cbd0"
GATE = 10615
GATE_PLAN = "7b8b158e62bc6b3f4ff13ea81f6342353c2290370600b644ee541384f71ca95c"
SEEDS = list(range(5))
# suite.quality requires this key as its internal reference even with one arm.
SIDE = "baseline"


def require(condition):
    if not condition:
        raise ValueError("Integrated checkpoint panel mismatch")


def plan_for(training):
    require(type(training) is int and training in (TRAIN, GATE))
    return PLAN if training == TRAIN else GATE_PLAN


def binding(name, checkpoint, training=TRAIN):
    require(re.fullmatch(r"repeat-[A-Za-z0-9]{8}", name))
    require(re.fullmatch("[a-f0-9]{64}", checkpoint))
    return dict(
        campaign=name, plan=plan_for(training), checkpoint=checkpoint, job=training
    )


def bind(name, trial, controls, elapsed, *, prior=None):
    from scripts.openbind.profiling import campaign_summary as summary

    integrated = summary.read(trial)
    training = TRAIN if prior is None else GATE
    accounting = {10320: 2101, 10321: 2149, training: elapsed}
    if prior is not None:
        accounting[TRAIN] = 2067
    receipt = summary.integrated(
        integrated,
        summary.read(controls),
        accounting,
        gate_control=summary.read(prior) if prior is not None else None,
    )
    require(
        receipt["plan_sha256"] == plan_for(training)
        and integrated["measurements"]["job"] == training
        and integrated["measurements"]["checkpoint"]["step"] == 400
    )
    return binding(name, integrated["checkpoint_sha256"], training)


def validate(result, quality_job, checkpoint, training=TRAIN):
    plan_for(training)
    require(
        set(result)
        == {
            "quality_job",
            "training_job",
            "checkpoint_sha256",
            "checkpoint_step",
            "train_seed",
            "targets",
            "rollouts",
            "evaluations",
            "per_seed",
            "selection",
            "rmsd",
        }
        and type(result["quality_job"]) is int
        and result["quality_job"] == quality_job > training
        and type(result["training_job"]) is int
        and result["training_job"] == training
        and result["checkpoint_sha256"] == checkpoint
        and result["checkpoint_step"] == 400
        and result["train_seed"] == 42
        and result["targets"] == 4
        and result["rollouts"] == result["evaluations"] == 5
        and len(result["per_seed"]) == len(SEEDS)
    )
    for seed, row in enumerate(result["per_seed"]):
        require(
            set(row) == {"seed", "selection", "rmsd"}
            and type(row["seed"]) is int
            and row["seed"] == seed
        )
    for key in ("selection", "rmsd"):
        values = [row[key] for row in result["per_seed"]]
        require(
            all(type(x) is float and math.isfinite(x) for x in [*values, result[key]])
            and all(0 <= x <= 1 if key == "selection" else x >= 0 for x in values)
            and math.isclose(fmean(values), result[key], abs_tol=1e-12)
        )
    return result


def evaluate(action, seed, evaluator):
    from scripts.openbind.profiling import compare_runs
    from scripts.openbind.profiling import zip_quality as panel

    out = Path.cwd()
    config = panel.graph.read(out / "endpoint.json")
    training = config["job"]
    require(config == binding(config["campaign"], config["checkpoint"], training))
    root = panel.campaign(out, config["campaign"])
    attempt = compare_runs.attempt(root, "candidate", "candidate-joint-tiles")
    run = compare_runs.run_path(attempt)
    checkpoint = run / "checkpoints/last.ckpt"
    job = int(os.environ["SLURM_JOB_ID"])
    require(
        out.parents[1] == Path(os.environ["STAGE"])
        and evaluator == panel.campaign(out, evaluator.name)
        and Path(panel.quality.__file__).resolve()
        == evaluator / "baseline/src/scripts/openbind/profiling/quality.py"
        and panel.digest(root / "plan.json") == plan_for(training)
        and panel.digest(panel.quality.__file__) == panel.EVALUATOR
        and panel.digest(evaluator / "baseline/src/docs/research/baseline.py")
        == panel.CONFIG
        and run
        == run.resolve()
        == root / f"candidate/runs/compare-turbo-768-{training}"
        and (attempt / "verified").is_file()
        and (attempt / "id").read_text().strip() == str(training)
        and job > training
        and checkpoint.is_file()
        and checkpoint.resolve().parent == checkpoint.parent
        and panel.graph.read(run / "verified.json")["sha256"] == config["checkpoint"]
    )
    endpoint = dict(job=training, checkpoint=config["checkpoint"])
    record = dict(
        campaign=root.name,
        analysis_job=training,
        pairs=[{SIDE: endpoint}],
        runner=panel.digest(panel.__file__),
        driver=panel.digest(__file__),
    )
    manifest = out / "manifest.json"
    if action == "prepare":
        (out / "round-1").mkdir()
        with manifest.open("x") as stream:
            json.dump(record, stream, sort_keys=True)
        return
    require(panel.graph.read(manifest) == record)
    if action == "score":
        require(seed in SEEDS)
        with patch.object(panel, "endpoint", return_value=(run, endpoint)):
            panel.score(out, 1, SIDE, seed)
        return
    require(action == "export")
    with checkpoint.open("rb") as stream:
        require(
            hashlib.file_digest(stream, "sha256").hexdigest() == config["checkpoint"]
        )
    folders = [panel.folder(out, 1, SIDE, i) for i in SEEDS]
    for name in ("scores.json", "checked.json"):
        require(set(out.rglob(name)) == {folder / name for folder in folders})
    for idx, folder in enumerate(folders):
        receipt = folder / "checked.json"
        require(
            receipt.resolve() == receipt
            and panel.graph.read(receipt)
            == dict(panel.check(out, record, 1, SIDE, idx), quality_job=job)
        )

    def metrics(seeds):
        arm = panel.ARMS[SIDE]
        result = panel.suite.quality(
            out / "round-1", dict(seeds=seeds), {arm: [endpoint]}
        )
        return dict(
            selection=result["selection"][arm],
            rmsd=result["metrics"]["rmsd"]["arms"][arm]["mean"],
        )

    result = dict(
        quality_job=job,
        training_job=training,
        checkpoint_sha256=config["checkpoint"],
        checkpoint_step=400,
        train_seed=42,
        targets=len(panel.quality.PANEL),
        rollouts=5,
        evaluations=len(SEEDS),
        per_seed=[dict(seed=s, **metrics([s])) for s in SEEDS],
        **metrics(SEEDS),
    )
    return validate(result, job, config["checkpoint"], training)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(required=True, dest="action")
    config = subs.add_parser("bind")
    config.add_argument("name")
    config.add_argument("trial", type=Path)
    config.add_argument("controls", type=Path)
    config.add_argument("elapsed", type=int)
    config.add_argument("--prior", type=Path, help="10397 control for the gate trial")
    check = subs.add_parser("validate")
    check.add_argument("job", type=int)
    check.add_argument("trial", type=Path)
    for command in ("prepare", "score", "export"):
        sub = subs.add_parser(command)
        sub.add_argument("evaluator", type=Path)
        if command == "score":
            sub.add_argument("seed", type=int, choices=SEEDS)
    args = cli.parse_args()
    if args.action == "bind":
        result = bind(
            args.name, args.trial, args.controls, args.elapsed, prior=args.prior
        )
    elif args.action == "validate":
        from scripts.openbind.profiling import campaign_summary as summary

        trial = summary.read(args.trial)
        training = trial["measurements"]["job"]
        require(trial["plan_sha256"] == plan_for(training))
        result = validate(
            json.load(sys.stdin, object_pairs_hook=summary.unique),
            args.job,
            trial["checkpoint_sha256"],
            training,
        )
        result.pop("checkpoint_sha256")
    else:
        result = evaluate(args.action, getattr(args, "seed", None), args.evaluator)
    if result is not None:
        print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
