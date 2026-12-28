"""Rehearse or launch the detached 48-layer bias diagnostic on the 768 stack.

The default worker-N action is strictly local. --check verifies the stage
and placement and --submit launches only the five-update candidate smoke.
Run --emit in the local checkout and pipe the script to PYTHONPATH=candidate/src
python3 -BS - JOB inside the private campaign. Pipe that output to --collect JOB.
"""

import argparse
import inspect
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import bias_norm_live as live
from scripts.openbind.profiling import rerun, tpf_slot60
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

LIVE = "a2350586927e2ef4c74c112f3140b64976c471418b7af2c64ce7eaba216ea91b"
HELPERS = "d65eccc1cdb85c730d957954f9956f0de87706c477a745068c503c8921dc53f7"
PINS = {
    "rerun.py": "e68a662eea532628c841b3916f9f9dd9eef12e0b4e4e729c4b1469c3c25183a0",
    "prefix.py": "d6962ac6c359a9eb45658a318739c7ae834c90168edba8c0118da82fb43507c4",
    "suite.py": "93df09ee84044b7c7b19bcf3a42a50bbf9bf0ae757c063f42a505ad9365c27fd",
    "trace_rank.py": "7c9e98be9e819504f3ae0a2c34021474307dcbb2bca1d7deabb14073f7634027",
}
LAUNCH = "03a52f8b713db5442311384ca4f3ad877cfba0589f830117ec5677721fc9912f"
PLACEMENT = """        setup += (
            f'h={shlex.quote(args.node)}; '
            'pending=$(squeue -ah -t PENDING -w "$h" -o %i); '
            'idle=$(sinfo -p main -Nh -t idle -n "$h" -o "%N %G"); '
            '[[ -z "$pending" && "$idle" == "$h "*h100*:8* ]] || '
            "{ echo 'Placement unavailable' >&2; exit 1; }; "
        )
"""


def stage(root):
    """Use the gate observer's isolated runner, with distinct evidence names."""
    folder = tpf_slot60.checkout(Path(root))
    src = Path(live.__file__)
    require(
        src.resolve(strict=True) == src == rerun.HERE / "bias_norm_live.py"
        and rerun.sha(src) == LIVE
        and not (folder / src.name).exists()
    )
    shutil.copyfile(src, folder / src.name)
    before = "        if args.turbo_runtime:\n            setup += "
    changes = {
        "rerun.py": [
            (rerun.GATE_OBSERVER, LIVE, 1),
            ("GATE_OBSERVER", "BIAS_NORM_LIVE", 4),
            (before, PLACEMENT + before, 1),
        ],
        "prefix.py": [("gate_proofs", "bias_norm_proofs", 1)],
        "suite.py": [
            ("gate_proofs", "bias_norm_proofs", 1),
            ('"gate"', '"bias-norm"', 1),
            (
                '+ sorted(attempt.glob("rank-*/gate-*.json"))',
                '+ sorted(attempt.glob("rank-*/gate-*.json"))\n'
                '        + sorted(attempt.glob("rank-*/bias-norm-*.json"))',
                1,
            ),
        ],
        "trace_rank.py": [
            ("GATE_OBSERVER", "BIAS_NORM_LIVE", 1),
            ('"gate"', '"bias-norm"', 1),
        ],
    }
    for name, edits in changes.items():
        count = 2 if name == "prefix.py" else 4
        edits.append(("gate_observer", "bias_norm_live", count))
        replace(folder / name, PINS[name], edits)
    return folder


def launch(folder, node, action):
    require(
        action in ("dry", "check", "submit") and re.fullmatch("worker-([0-9]|10)", node)
    )
    command = [
        sys.executable,
        "-BS",
        str(folder / "rerun.py"),
        "--candidate-smoke",
        "--gate-check",
        "--experiment",
        "stack-compile",
        "--candidate-backend",
        "turbo",
        "--turbo-runtime",
        "8399",
        "--shared-prefetch",
        "8",
        "--crop",
        "768",
        "--node",
        node,
    ]
    cwd = folder.parents[2]
    dry = subprocess.check_output(command, cwd=cwd, text=True)
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    require(
        plan["jobs"] == [["candidate", "candidate-smoke", "markers"]]
        and plan["stop"] == 205
        and plan["bias_norm_live_sha256"] == LIVE
        and plan["launcher_sha256"] == LAUNCH
        and plan["manifests"]["candidate/helpers"] == HELPERS
        and "candidate candidate-smoke 100" in dry
    )
    if action == "dry":
        print(dry, end="")
    else:
        subprocess.run([*command, "--" + action], cwd=cwd, check=True)


def proof(root, job):
    """Re-read the staged sources and original receipts before any export."""
    from scripts.openbind.profiling import bias_norm_live as observer
    from scripts.openbind.profiling import graph_depth as graph
    from scripts.openbind.profiling import (
        pair_layout,
        rerun,
        suite,
        verify_pair_grad,
    )

    def read(path):
        require(path.resolve(strict=True) == path and path.is_file())
        return json.loads(path.read_bytes(), object_pairs_hook=unique)

    plan = read(root / "plan.json")
    rerun.validate_gate_probe(plan)
    key = "candidate-smoke"
    base = root / "candidate"
    require(
        job.isdecimal()
        and int(job) > 9677
        and Path(rerun.__file__).parent == base / "src/scripts/openbind/profiling"
        and plan["bias_norm_live_sha256"] == rerun.BIAS_NORM_LIVE == LIVE
        and rerun.sha(Path(observer.__file__)) == LIVE
        and plan["manifests"]["candidate/helpers"] == HELPERS
        and plan["launcher_sha256"] == LAUNCH
        and rerun.sha(root / "candidate.patch") == plan["patch_sha256"]
        and (root / "submission/ids").read_text().split() == ["candidate", key, job]
    )
    graph.sources(root, plan)
    attempt = Path((base / "plan" / key).read_text().splitlines()[-1])
    require(attempt.resolve() == attempt and attempt.parent == base)
    run = Path((attempt / "run").read_text().strip())
    require(
        run.resolve() == run == base / "runs" / f"compare-turbo-768-{job}"
        and (attempt / "id").read_text().strip() == job
        and (attempt / "partial-verified").is_file()
        and not (attempt / "partial-verified").is_symlink()
        and read(attempt / "prefix.json")
        == dict(first=201, last=205, ranks=8, matched=40)
    )
    calls = read(run / "dispatch.json")
    require(all(type(v) is int and v >= 0 for v in calls.values()))
    suite.check_hybrid(plan, "candidate", calls)
    suite.check_chunks(plan, "candidate", calls, run, smoke=True)
    layout = read(attempt / "rank-0/pair-layout.json")
    require(pair_layout.validate(layout, 768) == calls[rerun.NORM_CALL])
    require(
        sum(
            r["count"]
            for r in layout["records"]
            if r["edge"] == "in"
            and r["site"].endswith(".layer_norm")
            and r["dtype"] == "bfloat16"
        )
        == calls[rerun.GRAD_CALL]
    )
    compiled = grads = 0
    for rank in range(8):
        checks = read(attempt / f"rank-{rank}/update-checks.json")
        grads += verify_pair_grad.validate(checks, rank)
        require(checks[0]["crop"] == 768)
        compiled += sum(c["calls"] for c in read(run / f"chunk-{rank:05d}.json"))
        read(attempt / f"rank-{rank}/bias-norm-checks.json")
    rows = suite.bias_norm_proofs(plan, attempt)
    return dict(
        job=int(job),
        observer_sha256=LIVE,
        helpers_sha256=HELPERS,
        native_gradient_checks=grads,
        compiled_calls=compiled,
        per_rank_update=rows,
    )


def emit():
    return f"""
import sys, json
from pathlib import Path
LIVE = {LIVE!r}
HELPERS = {HELPERS!r}
LAUNCH = {LAUNCH!r}
{inspect.getsource(require)}
{inspect.getsource(unique)}
{inspect.getsource(proof)}
try:
    print(json.dumps(proof(Path.cwd(), sys.argv[1]),allow_nan=False))
except Exception as exc:
    tb = exc.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    sys.exit("Invalid proof in %s at %d" % (tb.tb_frame.f_code.co_name,tb.tb_lineno))
"""


def collect(data, job):
    """Keep valid numerical failures. Structural failures prevent export."""
    expected = dict(
        job=job,
        observer_sha256=LIVE,
        helpers_sha256=HELPERS,
        native_gradient_checks=6240,
        compiled_calls=1280,
    )
    require(
        type(job) is int
        and job > 9677
        and type(data) is dict
        and data.keys() == expected.keys() | {"per_rank_update"}
        and all(type(data[k]) is type(v) and data[k] == v for k, v in expected.items())
        and rerun.sha(Path(live.__file__)) == LIVE
    )
    rows = data["per_rank_update"]
    require(type(rows) is list and len(rows) == 40)
    for row, n in zip(rows, [1, 3, 1, 2, 1] * 8, strict=True):
        require(live.validate(row)["recycles"] == n)
    totals = {key: sum(r[key] for r in rows) for key in live.counts(1)}
    totals["outputs"] = totals["no_grad"] + totals["forward"] + totals["recompute"]
    errors = {
        field: {key: op(r[field][key] for r in rows) for key in live.LIMITS}
        for field, op in (("relative_l2", max), ("max_abs", max), ("different", sum))
    }
    return dict(
        **data,
        steps=list(range(201, 206)),
        world_size=8,
        matched_draws=40,
        crop=768,
        limits=live.LIMITS,
        totals=totals,
        **errors,
        passed=all(row["passed"] for row in rows),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node", nargs="?")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--emit", action="store_true")
    mode.add_argument("--collect", type=int)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    if args.emit or args.collect is not None:
        if args.node:
            cli.error("Evidence readers take no worker")
        if args.emit:
            print(emit())
        else:
            data = json.load(sys.stdin, object_pairs_hook=unique)
            print(json.dumps(collect(data, args.collect), allow_nan=False, indent=2))
        return
    if not args.node or not re.fullmatch("worker-([0-9]|10)", args.node):
        cli.error("Expected one worker-N")
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp) / "trial")
        launch(
            folder,
            args.node,
            "submit" if args.submit else "check" if args.check else "dry",
        )


if __name__ == "__main__":
    main()
