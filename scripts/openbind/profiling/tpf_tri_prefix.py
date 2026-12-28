"""Check private triangle projections against live calls for five 768 updates.

Rehearse with worker-N before --check worker-N or --submit worker-N. Pipe
--emit to PYTHONPATH=candidate/src python3 -BS - JOB in the campaign. Return
the resulting receipts to --collect JOB on the original host for validation.
"""

import argparse
import hashlib
import inspect
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import bias_norm_prefix, rerun, tpf_slot60
from scripts.openbind.profiling import tpf_tri_build as builder
from scripts.openbind.profiling import tpf_tri_build_probe as calibration
from scripts.openbind.profiling import tpf_tri_route as route
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

CAL = 9711
PROOF = "29f086603bdfa6f474b46aabee3168b70b060015157d0257bae39ecace49d190"
HELPERS = "e4302af8eaf583ac7294de9a5fc85bded9e36f85d6a906f8d77471ae92e467dc"
BUNDLE = "79afe018617cd3fc10ef7aa4437a145d7d4f3b4e65cecb88605381df5e9e627a"
FILES = (
    "hopper_checks.py",
    "tpf_tune_sr.py",
    "hopper_attention.py",
    "tpf_trimul_variant.py",
    "tpf_trimul.py",
    "tpf_trimul_input_variant.py",
    "tpf_trimul_joint.py",
    "tpf_tri_build.py",
    "tpf_tri_route.py",
)
ADAPTERS = {
    "tpf_joint_build.py": """import os
from scripts.openbind.profiling import tpf_tri_build as builder
validate = builder.validate

def build(*, expected):
    return builder.build(folder=os.environ["OF3_TPF_JOINT"], expected=expected)
""",
    "tpf_joint_route.py": """import os
from functools import lru_cache
from scripts.openbind.profiling import rerun, tpf_tri_build, tpf_tri_route
validate = tpf_tri_route.validate

@lru_cache(maxsize=1)
def modules():
    return tpf_tri_build.load(folder=os.environ["OF3_TPF_JOINT"],
                              expected=rerun.TPF_JOINT_TEXT)

def install(model, *, crop):
    return tpf_tri_route.install(model, *modules(), crop=crop, mode="shadow")
""",
}


def pins():
    path = rerun.ROOT / "docs/research/profiling/hopper-20261225/tpf-tri-build-768.json"
    require(path.resolve(strict=True) == path and rerun.sha(path) == PROOF)
    row = json.loads(path.read_bytes(), object_pairs_hook=unique)
    with tempfile.TemporaryDirectory() as tmp:
        folder = calibration.stage(Path(tmp) / "calibration")
        calibration.validate(folder, row, CAL)
    return row["text_sha256"]


def stage(root):
    """Only the scratch checkout receives the two shims and new manifest."""
    text = pins()
    folder = tpf_slot60.checkout(Path(root))
    for name in (*FILES, *ADAPTERS):
        dst = folder / name
        require(not dst.exists() and not dst.is_symlink())
        if name in ADAPTERS:
            compile(ADAPTERS[name], name, "exec")
            dst.write_text(ADAPTERS[name])
        else:
            src = rerun.HERE / name
            require(src.resolve(strict=True) == src)
            shutil.copyfile(src, dst)
    names = [*FILES, *ADAPTERS]
    index = "".join(f"{rerun.sha(folder / n)}  {n}\n" for n in names)
    require(hashlib.sha256(index.encode()).hexdigest() == BUNDLE)
    base = folder / "rerun.py"
    old = base.read_text()
    before = "        if args.turbo_runtime:\n            setup += "
    replace(
        base,
        bias_norm_prefix.PINS["rerun.py"],
        [
            (
                old[
                    old.index("TPF_JOINT_FILES = ") : old.index("def tpf_joint_files(")
                ],
                f"TPF_JOINT_FILES = {names!r}\nTPF_JOINT_BUNDLE = {BUNDLE!r}\n"
                f"TPF_JOINT_TEXT = {text!r}\n\n\n",
                1,
            ),
            (
                'set(TPF_JOINT_TEXT) != {"forward", "backward"}',
                'set(TPF_JOINT_TEXT) != {"input", "output"}',
                1,
            ),
            (before, bias_norm_prefix.PLACEMENT + before, 1),
        ],
    )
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
        "--tpf-joint-check",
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
        and plan["tpf_joint_sha256"] == BUNDLE
        and plan["tpf_joint_text"] == pins()
        and plan["launcher_sha256"] == bias_norm_prefix.LAUNCH
        and plan["manifests"]["candidate/helpers"] == HELPERS
        and "candidate candidate-smoke 100" in dry
    )
    if action == "dry":
        print(dry, end="")
    else:
        subprocess.run([*command, "--" + action], cwd=cwd, check=True)


def proof(root, job, TEXT, LAUNCH):
    """Validate the original candidate smoke, both source trees and rank records."""
    from scripts.openbind.profiling import graph_depth as graph
    from scripts.openbind.profiling import rerun, suite, verify_pair_grad

    def read(path):
        require(path.resolve(strict=True) == path and path.is_file())
        return json.loads(path.read_bytes(), object_pairs_hook=unique)

    plan = read(root / "plan.json")
    rerun.validate_tpf_joint(plan)
    key = "candidate-smoke"
    base = root / "candidate"
    require(
        job.isdecimal()
        and int(job) > CAL
        and Path(rerun.__file__).parent == base / "src/scripts/openbind/profiling"
        and plan["tpf_joint_sha256"] == rerun.TPF_JOINT_BUNDLE == BUNDLE
        and plan["tpf_joint_text"] == TEXT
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
    compiled = grads = 0
    for rank in range(8):
        checks = read(attempt / f"rank-{rank}/update-checks.json")
        grads += verify_pair_grad.validate(checks, rank)
        require(checks[0]["crop"] == 768)
        compiled += sum(c["calls"] for c in read(run / f"chunk-{rank:05d}.json"))
        read(attempt / f"rank-{rank}/joint-checks.json")
    rows = suite.tpf_joint_proofs(plan, attempt)
    return dict(
        job=int(job),
        build_job=CAL,
        bundle_sha256=BUNDLE,
        helpers_sha256=HELPERS,
        native_gradient_checks=grads,
        compiled_calls=compiled,
        per_rank_update=rows,
        build=read(attempt / "joint-build.json"),
    )


def emit():
    return f"""
import sys, json
from pathlib import Path
CAL = {CAL!r}
BUNDLE = {BUNDLE!r}
HELPERS = {HELPERS!r}
LAUNCH = {bias_norm_prefix.LAUNCH!r}
TEXT = {pins()!r}
{inspect.getsource(require)}
{inspect.getsource(unique)}
{inspect.getsource(proof)}
try:
    print(json.dumps(proof(Path.cwd(), sys.argv[1], TEXT, LAUNCH),allow_nan=False))
except Exception as exc:
    tb = exc.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    sys.exit("Invalid proof in %s at %d" % (tb.tb_frame.f_code.co_name,tb.tb_lineno))
"""


def collect(data, job):
    expected = dict(
        job=job,
        build_job=CAL,
        bundle_sha256=BUNDLE,
        helpers_sha256=HELPERS,
        native_gradient_checks=6240,
        compiled_calls=1280,
    )
    require(
        type(job) is int
        and job > CAL
        and type(data) is dict
        and data.keys() == expected.keys() | {"per_rank_update", "build"}
        and all(type(data[k]) is type(v) and data[k] == v for k, v in expected.items())
    )
    builder.validate(data["build"], pins())
    rows = data["per_rank_update"]
    require(type(rows) is list and len(rows) == 40)
    for row, n in zip(rows, [1, 3, 1, 2, 1] * 8, strict=True):
        require(route.validate(row)["recycles"] == n)
    totals = {k: sum(r[k] for r in rows) for k in route._counts(0, "shadow")}
    require(
        totals["checked_forward"] == 14976
        and totals["backward"] == 4160
        and totals["stock64_forward"] == 2304
        and totals["stock64_backward"] == 640
    )
    return dict(
        **data,
        steps=list(range(201, 206)),
        world_size=8,
        matched_draws=40,
        crop=768,
        totals=totals,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node", nargs="?")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--emit", action="store_true")
    mode.add_argument("--collect", type=int)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp) / "triangle")
        if args.emit or args.collect is not None:
            if args.node:
                cli.error("No worker expected for reading")
            if args.emit:
                print(emit())
            else:
                data = json.load(sys.stdin, object_pairs_hook=unique)
                print(
                    json.dumps(collect(data, args.collect), indent=2, allow_nan=False)
                )
            return
        if not args.node:
            cli.error("Expected worker-N")
        launch(
            folder,
            args.node,
            "submit" if args.submit else "check" if args.check else "dry",
        )


if __name__ == "__main__":
    main()
