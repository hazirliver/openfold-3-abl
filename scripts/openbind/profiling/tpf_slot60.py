"""Rehearse or launch the 60-slot diagnostics with the archived checks intact.

Run as a module with inputs|window, worker-N, and optionally --check or --submit.
Only change the suffix length in an isolated copy of the 32-slot observer.
Use the same snapshot for an offline recheck of the five-update receipts.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun

OBSERVER = "e5ea5d8597a82b1d42e62d70cf455911698519bfe94ed39ef93b4896cfb405f3"
INPUTS = "eab56b7e8397a98f997ffb0c9458b4d56ff0968206171eb92258417d3340ab00"
PROBES = {
    "inputs": ["--candidate-smoke", "--slot-check", "--slot-inputs"],
    "window": ["--candidate-phases", "--slot-window"],
}


def require(ok):
    if not ok:
        raise ValueError("Unexpected 60-slot observer evidence")


def proof(root, job):
    """Read five partial updates using the original private campaign on PYTHONPATH."""
    from scripts.openbind.profiling import graph_depth as graph
    from scripts.openbind.profiling import (
        suite,
        tpf_slot_observer,
        verify_pair_grad,
    )

    plan = graph.read(root / "plan.json")
    rerun.validate_slot_probe(plan)
    key = "candidate-smoke"
    require(
        plan["slot_inputs_sha256"] == rerun.SLOT_INPUTS == INPUTS
        and rerun.sha(Path(tpf_slot_observer.__file__))
        == rerun.SLOT_OBSERVER
        == OBSERVER
        and rerun.sha(root / "candidate.patch") == plan["patch_sha256"]
        and (root / "submission/ids").read_text().split() == ["candidate", key, job]
    )
    graph.sources(root, plan)
    base = root / "candidate"
    attempt = Path((base / "plan" / key).read_text().splitlines()[-1])
    require(attempt.resolve() == attempt and attempt.parent == base)
    run = Path((attempt / "run").read_text().strip())
    require(
        run.resolve() == run == base / "runs" / f"compare-turbo-768-{job}"
        and (attempt / "id").read_text().strip() == job
        and (attempt / "partial-verified").is_file()
        and graph.read(attempt / "prefix.json")
        == dict(first=201, last=205, ranks=8, matched=40)
    )
    calls = graph.read(run / "dispatch.json")
    suite.check_hybrid(plan, "candidate", calls)
    suite.check_chunks(plan, "candidate", calls, run, smoke=True)
    for rank in range(8):
        verify_pair_grad.validate(
            graph.read(attempt / f"rank-{rank}/update-checks.json"), rank
        )
    return suite.slot_proofs(plan, attempt)


def rewrite(path, original, replacements, expected=None):
    require(not path.is_symlink() and rerun.sha(path) == original)
    text = path.read_text()
    for old, new, count in replacements:
        require(text.count(old) == count)
        text = text.replace(old, new)
    compile(text, path.name, "exec")
    if expected:
        require(hashlib.sha256(text.encode()).hexdigest() == expected)
    path.write_text(text)


def adapt(folder):
    rewrite(
        folder / "tpf_slot_observer.py",
        rerun.SLOT_OBSERVER,
        [
            ("Observe 32 real", "Observe 60 real", 1),
            ("FIRST, LIMIT = 32, 32", "FIRST, LIMIT = 18, 60", 1),
            ("blocks=16,", "blocks=30,", 2),
        ],
        OBSERVER,
    )
    rewrite(
        folder / "tpf_slot_inputs.py",
        rerun.SLOT_INPUTS,
        [
            (rerun.SLOT_OBSERVER, OBSERVER, 1),
            ("the 32 retained input sets", "the 60 retained input sets", 1),
        ],
        INPUTS,
    )
    rewrite(
        folder / "rerun.py",
        rerun.sha(Path(rerun.__file__)),
        [(rerun.SLOT_OBSERVER, OBSERVER, 1), (rerun.SLOT_INPUTS, INPUTS, 1)],
    )


def checkout(root):
    """Copy the phase probe and its pinned sources into a private checkout."""
    require(
        not root.exists()
        and rerun.git("rev-parse", "HEAD").decode().strip() == rerun.BASE
    )
    subprocess.run(
        [
            "git",
            "clone",
            "-q",
            "--shared",
            "--no-hardlinks",
            str(rerun.ROOT),
            str(root),
        ],
        check=True,
    )
    folder = root / rerun.HERE.relative_to(rerun.ROOT)
    for path in (
        rerun.ROOT / "docs/research/baseline.py",
        *(rerun.HERE.parent / p for p in rerun.PILOT),
        *(rerun.HERE / p for p in rerun.TOOLS),
        *rerun.HERE.glob("*.patch"),
        *(
            rerun.HERE / p
            for p in (
                "run_pair.sh",
                "phase_clock.py",
                "compile_chunk.py",
                "pair_norm.py",
                "pair_layout.py",
                "pair_norm_bf16.py",
                "pair_norm_grad.py",
                "verify_pair_grad.py",
                "queue_thread.py",
                "stack_placement.py",
                "slot_collectives.py",
                "tpf_slot_observer.py",
                "tpf_slot_inputs.py",
            )
        ),
    ):
        require(path.resolve(strict=True) == path)
        dst = root / path.relative_to(rerun.ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        require(not dst.exists() and not dst.is_symlink())
        shutil.copy(path, dst)
    return folder


def stage(root):
    folder = checkout(root)
    adapt(folder)
    return folder


# Check exported numeric receipts in the isolated observer's own interpreter.
CHECK = """
import json, sys
from pathlib import Path
from scripts.openbind.profiling import rerun, tpf_slot_inputs as obs
rows = json.load(sys.stdin)
if (rerun.SLOT_INPUTS != rerun.sha(Path(obs.__file__)) or
    rerun.SLOT_OBSERVER != rerun.sha(Path(obs.slots.__file__)) or
    obs.OBSERVER != rerun.SLOT_OBSERVER or
    [r["recycles"] for r in rows] != [1,3,1,2,1] * 8):
    raise ValueError("Unexpected replay identity")
for row in rows:
    obs.validate(row)
print(obs.slots.FORWARD)
"""


def collect(folder, rows, job):
    require(type(job) is int and job > 9662 and type(rows) is list and len(rows) == 40)
    kernel = subprocess.check_output(
        [sys.executable, "-BS", "-c", CHECK],
        cwd=folder.parents[2],
        input=json.dumps(rows, allow_nan=False),
        stderr=subprocess.PIPE,
        text=True,
    ).strip()
    require(re.fullmatch(r"[a-f0-9]{64}", kernel))
    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "no_grad",
            "forward",
            "recompute",
            "launches",
            "rng_checks",
            "verified_outputs",
            "verified_shadow",
            "verified_lse",
            "released",
            "early_stops",
            "alloc_retries",
            "ooms",
            "memory_samples",
            "input_content_checks",
            "input_released",
            "input_copies",
            "host_memory_samples",
            "verified_q",
            "verified_k",
            "verified_v",
            "verified_mask",
            "verified_bias",
        )
    }
    memory = {
        k: (min if k.startswith("min_") else max)(r[k] for r in rows)
        for k in (
            "peak_allocated_bytes",
            "peak_reserved_bytes",
            "min_free_bytes",
            "retained_bytes",
            "min_host_headroom_bytes",
            "input_retained_bytes",
        )
    }
    return dict(
        job=job,
        steps=list(range(201, 206)),
        world_size=8,
        matched_draws=40,
        trial_sha256=OBSERVER,
        inputs_sha256=INPUTS,
        kernel_sha256=kernel,
        per_rank_update=rows,
        totals=totals,
        memory=memory,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("probe", choices=[*PROBES, "collect", "proof"])
    cli.add_argument("target")
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    if args.probe in ("collect", "proof"):
        if args.check or args.submit or not re.fullmatch("[1-9][0-9]+", args.target):
            cli.error("Expected collect JOB or proof JOB")
        if args.probe == "proof":
            try:
                print(json.dumps(proof(Path.cwd(), args.target), allow_nan=False))
            except Exception as exc:
                frame = exc.__traceback__
                while frame.tb_next:
                    frame = frame.tb_next
                name = frame.tb_frame.f_code.co_name
                sys.exit(f"Invalid proof in {name} at {frame.tb_lineno}")
            return
    elif not re.fullmatch("worker-([0-9]|10)", args.target):
        cli.error("Expected worker-N")
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp) / "pilot")
        if args.probe == "collect":
            from scripts.openbind.profiling.hopper_checks import unique

            rows = json.load(sys.stdin, object_pairs_hook=unique)
            print(
                json.dumps(
                    collect(folder, rows, int(args.target)), indent=2, allow_nan=False
                )
            )
            return
        command = [
            sys.executable,
            "-BS",
            str(folder / "rerun.py"),
            *PROBES[args.probe],
            "--experiment",
            "stack-compile",
            "--candidate-backend",
            "turbo",
            "--shared-prefetch",
            "8",
            "--turbo-runtime",
            "8399",
            "--crop",
            "768",
            "--node",
            args.target,
        ]
        if args.check or args.submit:
            command.append("--check" if args.check else "--submit")
        subprocess.run(command, check=True, cwd=folder.parents[2])


if __name__ == "__main__":
    main()
