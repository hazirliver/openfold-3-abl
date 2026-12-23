# ruff: noqa: E501
"""Snapshot reference and working-tree OpenFold3 code. Submit only with --submit."""

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import tarfile
import tempfile
from pathlib import Path
from shutil import copyfile, copytree

if __package__:
    from scripts.openbind.profiling.nsys_panel import CASES
else:
    from nsys_panel import CASES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = "3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569"
TOOLS = (
    "rank.sh",
    "launch.sh",
    "trace_rank.py",
    "prefix.py",
    "nsys_extract.py",
    "nsys_report.py",
    "compare_runs.py",
    "rerun.py",
    "nsys_panel.py",
)
PILOT = (
    "pilot.sbatch",
    "pilot_rank.py",
    "dispatch.py",
    "metrics.py",
    "replay.py",
    "summarize.py",
    "verify_checkpoint.py",
    "check_audit.py",
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(dest, ref):
    # Compare complete trees so tracked deletions are preserved.
    if ref:
        with tempfile.TemporaryFile() as stream:
            subprocess.run(
                ["git", "archive", ref, "openfold3", "pyproject.toml"],
                cwd=ROOT,
                stdout=stream,
                check=True,
            )
            stream.seek(0)
            with tarfile.open(fileobj=stream) as archive:
                if any(not (m.isfile() or m.isdir()) for m in archive):
                    raise ValueError("Reference contains a link or special file")
                archive.extractall(dest, filter="data")
    else:
        tracked = git("ls-files", "-z", "--", "openfold3", "pyproject.toml").split(
            b"\0"
        )
        others = git(
            "ls-files", "--others", "--exclude-standard", "-z", "--", "openfold3"
        ).split(b"\0")
        for entry in set(tracked + others) - {b""}:
            name = os.fsdecode(entry)
            src = ROOT / name
            if src.is_symlink() or not src.resolve().is_relative_to(ROOT):
                raise ValueError(f"Unsupported link: {name}")
            if not src.exists():
                continue
            if entry in others and src.suffix not in {
                ".py",
                ".cpp",
                ".cu",
                ".cuh",
                ".h",
                ".hpp",
            }:
                raise ValueError(
                    f"Review and git add new asset or move it outside openfold3: {name}"
                )
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(src, target)
    if not (dest / "openfold3/__init__.py").is_file():
        raise ValueError("Incomplete source tree")
    return {
        str(p.relative_to(dest)): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()
    }


def manifest(path, records):
    if any(any(c in name for c in "\r\n\\") for name in records):
        raise ValueError("Unsupported manifest path")
    path.write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(records.items()))
    )


def prepare(root, case, ref, pairs):
    backend, crop, rank, lo, hi = CASES[case]
    commit = (
        git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}")
        .decode()
        .strip()
    )
    plan = dict(
        case=case,
        backend=backend,
        crop=crop,
        rank=rank,
        first=lo,
        last=hi,
        stop=331 if case == "S06" else 244,
        reference=commit,
        candidate_head=git("rev-parse", "HEAD").decode().strip(),
        jobs=[],
    )
    trees = []
    for side in ("baseline", "candidate"):
        base = root / side
        src = base / "src"
        (base / "preflight").mkdir(parents=True)
        (base / "runs").mkdir()
        src.mkdir()
        tree = snapshot(src, commit if side == "baseline" else None)
        trees.append(tree)
        manifest(base / "preflight/core", tree)
        helpers = [
            ROOT / "docs/research/baseline.py",
            *(HERE.parent / p for p in PILOT),
            *(HERE / p for p in TOOLS),
        ]
        files = {}
        for file in helpers:
            name = str(file.relative_to(ROOT))
            target = src / name
            target.parent.mkdir(exist_ok=True, parents=True)
            copyfile(file, target)
            files[name] = sha(target)
        manifest(base / "preflight/helpers", files)
    a, b = trees
    plan["changes"] = {
        k: [a.get(k), b.get(k)]
        for k in sorted(a.keys() | b.keys())
        if a.get(k) != b.get(k)
    }
    if "pyproject.toml" in plan["changes"]:
        raise ValueError(
            "Dependency metadata changed. This comparison requires the same pinned environment."
        )
    for i in range(pairs):
        for side in (
            ("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")
        ):
            plan["jobs"].append([side, f"clean-{i + 1}", "off"])
    for side in ("baseline", "candidate"):
        plan["jobs"].append([side, case, "nsys"])
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    copyfile(HERE / "run_pair.sh", root / "run_pair.sh")
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    p.add_argument(
        "--base", default=BASE, help="Reference Git revision (default: original study)"
    )
    p.add_argument(
        "--pairs",
        type=int,
        choices=range(4),
        default=1,
        help="Clean pairs before the trace pair",
    )
    p.add_argument("--host", default=os.getenv("OF3_HOST"))
    p.add_argument("--stage", default=os.getenv("OF3_STAGE"))
    p.add_argument("--node", default="auto")
    action = p.add_mutually_exclusive_group()
    action.add_argument(
        "--check",
        action="store_true",
        help="Check remote inputs without staging or scheduling",
    )
    action.add_argument(
        "--submit", action="store_true", help="Stage, then queue jobs on Slurm"
    )
    p.add_argument(
        "--allow-identical",
        action="store_true",
        help="Allow deliberate repeatability checks",
    )
    args = p.parse_args()
    os.umask(0o077)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.node):
        p.error("Invalid node")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        plan = prepare(root, args.case, args.base, args.pairs)
        print(json.dumps(plan, indent=2), flush=True)
        with tempfile.TemporaryDirectory() as rehearsal:
            print("Local rehearsal with simulated job IDs", flush=True)
            dry = copytree(root, Path(rehearsal) / "trial", copy_function=os.link)
            subprocess.run(
                ["bash", str(dry / "run_pair.sh"), "dry"], cwd=dry, check=True
            )
        if not (args.submit or args.check):
            print("Local rehearsal only. No upload or job submission.")
            return
        if (
            not args.host
            or args.host.startswith("-")
            or not args.stage
            or not re.fullmatch(r"/[A-Za-z0-9_./-]+", args.stage)
        ):
            p.error("Set OF3_HOST and OF3_STAGE or supply --host and --stage")
        if args.submit and not plan["changes"] and not args.allow_identical:
            p.error(
                "No code changes. Use --allow-identical only to measure repeatability."
            )
        ssh = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            args.host,
        ]
        setup = (
            "set -euo pipefail; umask 077; cd "
            + shlex.quote(args.stage)
            + '; test -O pilot.env; set -a; source ./pilot.env >/dev/null; set +a; test "$PWD" = "$STAGE"; '
        )
        check = f"""test -s "$STAGE/env/runtime-$RUNTIME.tar"
test -s "$STAGE/env/runtime-$RUNTIME.sha256"
test -s "$STAGE/pilot.verified"
test -s "$STAGE/pilot.sha256"
test -s "$STAGE/pilot/train_pdb_subset.yaml"
test -s "$STAGE/runs/$PARENT/checkpoints/last.ckpt"
test -s "$STAGE/runs/$PARENT/verified.json"
test -s "$STAGE/runs/$CONTROL_A/metrics/rank-00000.jsonl"
audit=AUDIT_{plan["crop"]}
dir=${{!audit}}
[[ $dir == /* ]] || dir="$STAGE/$dir"
test -d "$dir"
command -v sbatch >/dev/null
printf 'Stage prerequisites present. Idle H100 nodes: '
sinfo -p main -N -h -t idle -o '%N %G' | awk '/h100.*:8/ {{print $1}}' | sort -u | wc -l
"""
        subprocess.run([*ssh, shlex.join(["bash", "-c", setup + check])], check=True)
        if args.check:
            return
        script = (
            setup
            + """mkdir -p "$STAGE/profiling"
dest=$(mktemp -d "$STAGE/profiling/repeat-XXXXXXXX")
echo "Private experiment: $dest"
cd "$dest"
tar -xzf -
exec bash run_pair.sh submit """
            + shlex.quote(args.node)
        )
        with tempfile.TemporaryFile() as stream:
            with tarfile.open(fileobj=stream, mode="w:gz", compresslevel=1) as archive:
                archive.add(root, arcname=".")
            stream.seek(0)
            subprocess.run(
                [*ssh, shlex.join(["bash", "-c", script])], stdin=stream, check=True
            )


if __name__ == "__main__":
    main()
