"""Verify two delivered EMA endpoints and evaluate five paired seeds.

Use from a fresh zip-eval sibling with the campaign's candidate/src on
PYTHONPATH. The first physical job is depth 16. Report D16 minus D12.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from scripts.openbind.profiling import zip16_depth
from scripts.openbind.summarize import require

if __package__:
    from scripts.openbind.profiling import zip_quality as panel
else:
    import zip_quality as panel

READER = "9f2a438a255b80f3b4e643af372258c4cf6ee321233d72cbc888f4124a273a88"
QUEUE = [slot for slot in panel.QUEUE if slot[0] == 1]
META = dict(
    crop=384,
    nodes=2,
    per_node=8,
    world_size=16,
    matched_samples=3200,
    depth_order=[16, 12],
    reference_job=9516,
    cpu_job=9548,
    decoder_cpu_job=9372,
    zip16_bounded=True,
    zip16_depth_pair=True,
)


def binding(out):
    """Check the immutable submission selection before each scoring process."""
    config = out / "config"
    name, first, second, plan, sha16, sha12 = config.read_text().split()
    root = panel.campaign(out, name)
    src = root / "candidate/src"
    tools = src / "scripts/openbind/profiling"
    require(
        config.resolve() == config
        and name not in (zip16_depth.REFERENCE, zip16_depth.zip16_receive.REFERENCE)
        and all(re.fullmatch("[1-9][0-9]{0,9}", s) for s in (first, second))
        and META["cpu_job"] < int(first) < int(second)
        and not (root / "plan.json").is_symlink()
        and plan == panel.digest(root / "plan.json")
        and all(panel.graph.digest(v) for v in (sha16, sha12))
        and Path(zip16_depth.__file__).resolve() == tools / "zip16_depth.py"
        and panel.digest(zip16_depth.__file__) == READER
        and Path(panel.quality.__file__).resolve() == tools / "quality.py"
        and panel.digest(panel.quality.__file__) == panel.EVALUATOR
        and panel.digest(src / "docs/research/baseline.py") == panel.CONFIG,
        "Unexpected depth campaign, driver or evaluator",
    )
    return root, dict(
        campaign=name,
        analysis_job=int(second),  # Job-ID floor required by the shared score helper.
        pairs=[
            dict(
                baseline=dict(job=int(first), checkpoint=sha16),
                candidate=dict(job=int(second), checkpoint=sha12),
            )
        ],
        plan=plan,
        config=panel.digest(config),
        driver=panel.digest(__file__),
        runner=panel.digest(panel.__file__),
        reader=panel.digest(panel.zip_results.__file__),
        depth_reader=READER,
    )


def manifest(out):
    root, record = binding(out)
    pair = record["pairs"][0]
    # Recheck 9516, both source trees, 16 rank assignments, dispatch, audit,
    # ordered draws, resource receipts and actual queue depths via the pilot.
    report = zip16_depth.extract(
        root, pair["baseline"]["job"], pair["candidate"]["job"]
    )
    require(
        panel.zip_results.matches(META, {k: report[k] for k in META})
        and report["updates"] == 200
        and report["timed_updates"] == 180
        and report["comparison"]["baseline_depth"] == 12
        and report["comparison"]["candidate_depth"] == 16,
        "Unexpected training protocol",
    )
    files = []
    for side, depth in zip(panel.ARMS, META["depth_order"], strict=True):
        job = pair[side]["job"]
        arm = report[f"depth{depth}"]
        run, receipt = panel.endpoint(root, 1, side, job)
        path = run / "checkpoints/last.ckpt"
        require(
            (arm["depth"], arm["job"]) == (depth, job)
            and receipt == pair[side]
            and not (run / "verified.json").is_symlink()
            and run == root / side / f"runs/compare-cueq-384-{job}",
            "Wrong queue depth or checkpoint receipt",
        )
        with path.open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest()
                == receipt["checkpoint"],
                "Changed training checkpoint",
            )
        files.append(path)
    require(not files[0].samefile(files[1]), "Aliased checkpoints")
    record["training"] = json.loads(json.dumps(report, allow_nan=False))
    return record


def prepare(out):
    record = manifest(out)
    (out / "round-1").mkdir()
    with (out / "manifest.json").open("x") as stream:
        json.dump(record, stream, sort_keys=True, allow_nan=False)
    for _, side, seed in QUEUE:
        print(side, seed)


def score(out, side, seed):
    root, expected = binding(out)
    record = panel.graph.read(out / "manifest.json")
    require(
        type(seed) is int
        and (1, side, seed) in QUEUE
        and not (out / "manifest.json").is_symlink()
        and panel.zip_results.matches({k: record[k] for k in expected}, expected)
        and Path(os.environ["STAGE"]) == root.parents[1],
        "Unexpected evaluation request",
    )
    panel.score(out, 1, side, seed)


def export(out):
    record = panel.graph.read(out / "manifest.json")
    matches = panel.zip_results.matches
    require(
        not (out / "manifest.json").is_symlink() and matches(record, manifest(out)),
        "Changed training or scoring inputs",
    )
    for filename in ("checked.json", "scores.json"):
        require(
            set(out.rglob(filename))
            == {panel.folder(out, *slot) / filename for slot in QUEUE},
            "Missing or extra panel evidence",
        )
    jobs = set()
    for slot in QUEUE:
        path = panel.folder(out, *slot) / "checked.json"
        row = panel.graph.read(path)
        job = row.pop("quality_job")
        require(
            not path.is_symlink()
            and type(job) is int
            and job > record["analysis_job"]
            and matches(row, panel.check(out, record, *slot)),
            "Unverified score",
        )
        jobs.add(job)
    require(len(jobs) == 1, "Mixed evaluation jobs")
    result = panel.summarize(out / "round-1", 1, record["pairs"][0])
    # The archived evaluator uses submission order. Put the control first.
    result["depth12_job"] = result.pop("decoder_job")
    result["depth16_job"] = result.pop("bounded_job")
    for row in (result["selection"], result["rmsd"], *result["per_seed"]):
        row["depth12"] = row.pop("decoder")
        row["depth16"] = row.pop("bounded")
        row["delta"] = row["depth16"] - row["depth12"]
    return dict(
        **META,
        quality_job=jobs.pop(),
        train_seed=42,
        checkpoint_step=400,
        checkpoints=2,
        evaluations=len(QUEUE),
        targets=len(panel.quality.PANEL),
        rollouts=5,
        seeds=panel.SEEDS,
        pairs=[result],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare")
    one = commands.add_parser("score")
    one.add_argument("side", choices=tuple(panel.ARMS))
    one.add_argument("seed", type=int, choices=panel.SEEDS)
    commands.add_parser("export")
    args = parser.parse_args()
    os.umask(0o077)
    out = Path.cwd()
    if args.action == "prepare":
        prepare(out)
    elif args.action == "score":
        score(out, args.side, args.seed)
    else:
        print(json.dumps(export(out), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("Depth panel verification failed")
