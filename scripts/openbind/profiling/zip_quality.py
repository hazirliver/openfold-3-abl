"""Score the six verified checkpoints of one completed ZIP comparison.

Run in a fresh sibling directory with this file and zip_results.py, using
PYTHONPATH=<campaign>/candidate/src. Prepare prints the queue. Run one score
per fresh process under the original quality.sbatch environment and runtime.
Export rechecks the original campaign and prints only aggregate numbers.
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

from scripts.openbind.profiling import graph_depth as graph
from scripts.openbind.profiling import quality, suite
from scripts.openbind.summarize import require

if __package__:
    from scripts.openbind.profiling import zip_results
else:
    import zip_results


ROUNDS = (1, 2, 3)
SEEDS = list(range(5))
# suite.quality uses this internal reference key. Both arms trained with cuEq.
ARMS = {"baseline": "native", "candidate": "candidate"}
QUEUE = [(i, side, s) for i in ROUNDS for s in SEEDS for side in ARMS]
EVALUATOR = "0d4666fd54291ded1ec0ade479717becc2457213ac180c1f59dc000a8ba868d6"
CONFIG = "6979c5d96d6437b758514d0d1089d786bbf67abbab6c39323530e560902d0c7b"
DATASET = "6b482ba7c49d3de04fb7e8b6422e72c8f5beecaa47f6da25978fee9bb9f3bbc7"
# Dataset, PyTorch version, full weights and metric eligibility of the
# graph-loop-readinto-prefetch-8-1x8 panel, independently of measured values.
SIGNATURE = "37ec2b7dc65137f2f56b67c8a15a1daf123eab1b707f6127df1448faa6bbbcf3"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def campaign(out, name):
    root = out.parent / name
    require(
        re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", name)
        and re.fullmatch(r"zip-eval-[a-zA-Z0-9]{8}", out.name)
        and root.resolve() == root,
        "Expected an independent campaign directory",
    )
    return root


def endpoint(root, i, side, job):
    attempt, run = graph.receipt(root, side, f"clean-{i}", str(job))
    checkpoint = run / "checkpoints/last.ckpt"
    require(
        Path((attempt / "run").read_text().strip()).resolve() == run
        and checkpoint.is_file()
        and checkpoint.resolve().parent == run / "checkpoints",
        "Missing or misdirected checkpoint",
    )
    return run, dict(job=job, checkpoint=graph.read(run / "verified.json")["sha256"])


def manifest(out, name, depth):
    root = campaign(out, name)
    report = zip_results.extract(root, depth)
    src = root / "candidate/src"
    require(
        digest(src / "scripts/openbind/profiling/quality.py") == EVALUATOR
        and digest(src / "docs/research/baseline.py") == CONFIG,
        "Changed evaluator or configuration",
    )
    pairs = [
        {s: endpoint(root, i, s, pair[s]["job"])[1] for s in ARMS}
        for i, pair in enumerate(report["pairs"], 1)
    ]
    return dict(
        campaign=name,
        depth=depth,
        analysis_job=report["analysis_job"],
        cpu_job=report["cpu_job"],
        pairs=pairs,
        plan=digest(root / "plan.json"),
        comparison=digest(root / "comparison.json"),
        runner=digest(__file__),
        reader=digest(zip_results.__file__),
    )


def prepare(out, root, depth):
    require(campaign(out, root.name) == root.resolve(), "Expected sibling campaign")
    record = manifest(out, root.name, depth)
    for i in ROUNDS:
        (out / f"round-{i}").mkdir()
    with (out / "manifest.json").open("x") as stream:
        json.dump(record, stream, sort_keys=True)
    return QUEUE


def folder(out, i, side, seed):
    path = out / f"round-{i}" / "quality" / ARMS[side] / str(seed)
    require(path.resolve() == path, "Unexpected output link")
    return path


def check(out, record, i, side, seed):
    path = folder(out, i, side, seed) / "scores.json"
    row = graph.read(path)
    expected = record["pairs"][i - 1][side]
    sig = dict(
        dataset=row["dataset"],
        torch=row["torch"],
        weights=row["weights"],
        keys={t: sorted(m) for t, m in row["targets"].items()},
    )
    require(
        not path.is_symlink()
        and set(row)
        == {"arm", "seed", "checkpoint", "weights", "dataset", "torch", "targets"}
        and row["arm"] == ARMS[side]
        and type(row["seed"]) is int
        and row["seed"] == seed
        and row["checkpoint"] == expected["checkpoint"]
        and hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()
        == SIGNATURE
        and all(
            type(v) is float and math.isfinite(v)
            for metrics in row["targets"].values()
            for v in metrics.values()
        ),
        "Unexpected checkpoint, seed or evaluation panel",
    )
    return dict(
        manifest=digest(out / "manifest.json"),
        score=digest(path),
        round=i,
        side=side,
        seed=seed,
        training_job=expected["job"],
    )


def score(out, i, side, seed):
    require((i, side, seed) in QUEUE, "Unexpected score request")
    record = graph.read(out / "manifest.json")
    root = campaign(out, record["campaign"])
    expected = record["pairs"][i - 1][side]
    run, actual = endpoint(root, i, side, expected["job"])
    stage = Path(os.environ["STAGE"])
    job = int(os.environ["SLURM_JOB_ID"])
    runtime = "runtime-8399.sha256"
    require(
        job > record["analysis_job"]
        and actual == expected
        and os.environ["RUNTIME"] == "8399"
        and os.environ["PYTHONHASHSEED"] == "42"
        and os.environ["OF3_TRIANGLE_BACKEND"] == "native"
        and os.environ["WANDB_MODE"] == "disabled"
        and (stage / "env" / runtime).read_bytes() == (run / runtime).read_bytes()
        and digest(stage / "pilot/train_pdb_subset.yaml") == DATASET
        and digest(quality.__file__) == EVALUATOR
        and digest(root / "candidate/src/docs/research/baseline.py") == CONFIG
        and digest(__file__) == record["runner"],
        "Wrong endpoint, evaluator or runtime",
    )
    path = folder(out, i, side, seed)
    path.mkdir(parents=True)
    # Only redirect the suite's round-one lookup to the audited clean-i run.
    # evaluate itself hashes the checkpoint bytes before loading the EMA.
    original = quality.endpoint
    try:
        quality.endpoint = lambda root, arm: run
        quality.evaluate(out / f"round-{i}", ARMS[side], seed)
    finally:
        quality.endpoint = original
    receipt = check(out, record, i, side, seed)
    with (path / "checked.json").open("x") as stream:
        json.dump(dict(receipt, quality_job=job), stream)


def values(bounded, decoder):
    return dict(bounded=bounded, decoder=decoder, delta=decoder - bounded)


def summarize(directory, i, pair):
    data = {ARMS[s]: [r] for s, r in pair.items()}
    combined = suite.quality(directory, dict(seeds=SEEDS), data)
    per_seed = []
    for seed in SEEDS:
        q = suite.quality(directory, dict(seeds=[seed]), data)["selection"]
        per_seed.append(dict(seed=seed, **values(q["native"], q["candidate"])))
    selection = values(*(combined["selection"][arm] for arm in ARMS.values()))
    require(
        all(
            math.isclose(fmean(r[k] for r in per_seed), v, abs_tol=1e-12)
            for k, v in selection.items()
        ),
        "Seed means disagree",
    )
    rmsd = combined["metrics"]["rmsd"]["arms"]
    return dict(
        round=i,
        bounded_job=pair["baseline"]["job"],
        decoder_job=pair["candidate"]["job"],
        selection=selection,
        rmsd=values(*(rmsd[arm]["mean"] for arm in ARMS.values())),
        per_seed=per_seed,
    )


def export(out):
    record = graph.read(out / "manifest.json")
    require(
        zip_results.matches(record, manifest(out, record["campaign"], record["depth"])),
        "Campaign or runner changed",
    )
    expected = {folder(out, *slot) for slot in QUEUE}
    jobs = set()
    for filename in ("checked.json", "scores.json"):
        require(
            set(out.rglob(filename)) == {p / filename for p in expected},
            "Missing or extra evidence",
        )
    for slot in QUEUE:
        path = folder(out, *slot) / "checked.json"
        row = graph.read(path)
        job = row.pop("quality_job")
        require(
            not path.is_symlink()
            and type(job) is int
            and job > record["analysis_job"]
            and zip_results.matches(row, check(out, record, *slot)),
            "Invalid evaluation receipt",
        )
        jobs.add(job)
    require(len(jobs) == 1, "Mixed quality jobs")
    pairs = [summarize(out / f"round-{i}", i, record["pairs"][i - 1]) for i in ROUNDS]
    return dict(
        depth=record["depth"],
        cpu_job=record["cpu_job"],
        analysis_job=record["analysis_job"],
        quality_job=jobs.pop(),
        train_seed=42,
        checkpoint_step=400,
        checkpoints=6,
        evaluations=len(QUEUE),
        targets=len(quality.PANEL),
        rollouts=5,
        seeds=SEEDS,
        pairs=pairs,
        variation={
            k: zip_results.variation([p["selection"][k] for p in pairs])
            for k in ("bounded", "decoder", "delta")
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("root", type=Path)
    prep.add_argument("depth", type=int, choices=(8, 12))
    one = commands.add_parser("score")
    one.add_argument("round", type=int, choices=ROUNDS)
    one.add_argument("side", choices=tuple(ARMS))
    one.add_argument("seed", type=int, choices=SEEDS)
    commands.add_parser("export")
    args = parser.parse_args()
    os.umask(0o077)
    out = Path.cwd()
    name = (
        args.root.name
        if args.action == "prepare"
        else graph.read(out / "manifest.json")["campaign"]
    )
    src = campaign(out, name) / "candidate/src"
    require(
        Path(quality.__file__).resolve()
        == src / "scripts/openbind/profiling/quality.py",
        "Set PYTHONPATH to the candidate snapshot",
    )
    if args.action == "prepare":
        for slot in prepare(out, args.root, args.depth):
            print(*slot)
    elif args.action == "score":
        score(out, args.round, args.side, args.seed)
    else:
        print(json.dumps(export(out), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"ZIP quality check failed in {name} at line {tb.tb_lineno}")
