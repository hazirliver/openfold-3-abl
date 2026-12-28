"""Extend a verified one-seed screen without changing its training directory.

The prepare and export commands run from a private profiling directory.
The check command runs locally against a previously collected suite.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path


def require(ok):
    if not ok:
        raise ValueError("Mismatched evaluation inputs or receipts")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eligible(plan):
    arms = plan["arms"]
    require(
        plan["case"] == "suite"
        and plan.get("matched_screen")
        and plan["turbo_runtime"] == 8399
        and plan["pairs"] == 1
        and plan["seeds"] == [0]
        and len(set(arms)) == len(arms)
        and {"native", plan["candidate_backend"], "candidate"} <= set(arms)
        and set(arms) <= {"native", "turbo", "cueq", "candidate"}
    )
    return arms


def prepare(root, digest):
    """Create sibling output with read-only access patterns for original runs."""
    require(re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", root.name))
    root = root.resolve()
    require(sha(root / "comparison.json") == digest)
    report = read(root / "comparison.json")
    plan = report["plan"]
    require(read(root / "plan.json") == plan)
    arms = eligible(plan)
    require(set(report["quality"]["selection"]) == set(arms))
    for arm in arms:
        score = read(root / "quality" / arm / "0/scores.json")
        require(score["checkpoint"] == report["timings"][arm][0]["checkpoint"])
    batch = root / "baseline/src/scripts/openbind/profiling/quality.sbatch"
    original = batch.read_text()
    tail = 'python "$tools/suite.py" "$PAIR_ROOT" --quality'
    require(original.rstrip().endswith(tail) and original.count(tail) == 1)
    # Keep the original evaluator, Slurm requests and checkpoint hash checks.
    # Never run the full suite writer against the linked training directories.
    script = original.replace(tail, 'touch "$PAIR_ROOT/verified"')
    out = Path(tempfile.mkdtemp(prefix="seeds-", dir=root.parent))
    for side in ("candidate", "baseline"):
        (out / side).symlink_to(root / side, target_is_directory=True)
    (out / "plan.json").write_text(json.dumps(dict(plan, seeds=[1, 2, 3, 4])))
    (out / "source.sha256").write_text(digest)
    (out / "quality.sbatch").write_text(script)
    return out


def export(out):
    require(re.fullmatch("seeds-[a-zA-Z0-9_-]{8}", out.name))
    require((out / "verified").is_file())
    plan = read(out / "plan.json")
    require(plan["seeds"] == [1, 2, 3, 4])
    arms = eligible(dict(plan, seeds=[0]))
    return dict(
        source=(out / "source.sha256").read_text(),
        job=int((out / "id").read_text()),
        scores=[
            read(out / "quality" / arm / str(seed) / "scores.json")
            for seed in plan["seeds"]
            for arm in arms
        ],
    )


def analyze(root, payload):
    from scripts.openbind.profiling import suite

    report = read(root / "comparison.json")
    plan, data = report["plan"], report["timings"]
    arms = eligible(plan)
    require(
        set(payload) == {"source", "job", "scores"}
        and payload["source"] == sha(root / "comparison.json")
        and type(payload["job"]) is int
        and payload["job"] > 0
        and suite.quality(root, plan, data) == report["quality"]
    )
    backend = plan["candidate_backend"]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        incoming = iter(payload["scores"])
        for seed in range(5):
            for arm in arms:
                original = read(root / "quality" / arm / "0/scores.json")
                row = original if not seed else next(incoming)
                require(
                    set(row) == set(original)
                    and row["seed"] == seed
                    and row["arm"] == arm
                    and row["checkpoint"] == data[arm][0]["checkpoint"]
                )
                path = work / "quality" / arm / str(seed)
                path.mkdir(parents=True)
                (path / "scores.json").write_text(json.dumps(row, allow_nan=False))
        require(list(incoming) == [])
        combined = suite.quality(work, dict(plan, seeds=list(range(5))), data)
        rows = []
        for seed in range(5):
            q = suite.quality(work, dict(plan, seeds=[seed]), data)["selection"]
            rows.append(dict(seed=seed, selection=q, delta=q["candidate"] - q[backend]))
    selection = combined["selection"]
    return dict(
        **payload,
        per_seed=rows,
        combined=combined,
        backend=backend,
        delta=selection["candidate"] - selection[backend],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "export", "check"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--digest")
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "prepare":
        print(prepare(args.directory, args.digest).name)
    elif args.command == "export":
        print(json.dumps(export(args.directory), allow_nan=False))
    else:
        if not __package__:
            sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        print(
            json.dumps(
                analyze(args.directory, json.load(sys.stdin)), indent=2, allow_nan=False
            )
        )


if __name__ == "__main__":
    main()
