"""Rehearse two Hopper changes in shadow mode for five stock benchmark updates.

Use worker-N for a local rehearsal before --check or --submit. Pipe --emit
to PYTHONPATH=candidate/src python3 -BS - JOB in the private campaign. Pipe
its anonymous receipts back to --collect JOB in the original checkout.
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

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_dual_build as builder
from scripts.openbind.profiling import tpf_dual_route as route
from scripts.openbind.profiling import tpf_stack_combo_probe as combo
from scripts.openbind.profiling import tpf_tri_prefix as prefix
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

CAL = {"attention": 9556, "multiplication": prefix.CAL}
BASE = "b011bf9d61400feda9a1e9ac756692f4018941defb8a3807eb0a7a950edd86b2"
BUNDLE = "53dc373c5793fb810d1c57c29bce46a739194214aac49f76b41a9a6a180b2f29"
HELPERS = "bbbbeddc3d1f7e86b86442b6f14bfad29ad629461a0442983e997ab2b3243573"
ADAPTERS = {
    "tpf_joint_build.py": "from scripts.openbind.profiling."
    "tpf_dual_build import build, validate, load\n",
    "tpf_joint_route.py": "from scripts.openbind.profiling."
    "tpf_dual_route import install, validate\n",
}


def pins():
    return {**combo.calibration()["text_sha256"], **prefix.pins()}


def stage(root):
    """Keep the verified 9712 pilot. Change only its private adapters and manifest."""
    folder = prefix.stage(root)
    names = [*prefix.FILES, *ADAPTERS]
    for src in rerun.tpf_joint_files(rerun.HERE):
        require(src.resolve(strict=True) == src)
        if src.name in prefix.FILES:
            require(rerun.sha(src) == rerun.sha(folder / src.name))
            continue
        name = src.name.replace("tpf_joint_", "tpf_attn_")
        dst = folder / name
        require(not dst.exists() and not dst.is_symlink())
        shutil.copyfile(src, dst)
        names.append(name)
    for name, code in ADAPTERS.items():
        path = folder / name
        require(path.read_text() == prefix.ADAPTERS[name])
        replace(path, rerun.sha(path), [(prefix.ADAPTERS[name], code, 1)])
    for kind in ("build", "route"):
        name = "tpf_dual_" + kind + ".py"
        src, dst = rerun.HERE / name, folder / name
        require(
            src.resolve(strict=True) == src
            and not dst.exists()
            and not dst.is_symlink()
        )
        shutil.copyfile(src, dst)
        replace(
            dst,
            rerun.sha(src),
            [
                (
                    f"import tpf_joint_{kind} as attention",
                    f"import tpf_attn_{kind} as attention",
                    1,
                )
            ],
        )
        names.append(name)
    index = "".join(f"{rerun.sha(folder / n)}  {n}\n" for n in names)
    require(
        len(names) == len(set(names))
        and hashlib.sha256(index.encode()).hexdigest() == BUNDLE
    )
    base = folder / "rerun.py"
    old = base.read_text()
    replace(
        base,
        BASE,
        [
            (
                old[
                    old.index("TPF_JOINT_FILES = ") : old.index("def tpf_joint_files(")
                ],
                f"TPF_JOINT_FILES = {names!r}\nTPF_JOINT_BUNDLE = {BUNDLE!r}\n"
                f"TPF_JOINT_TEXT = {pins()!r}\n\n\n",
                1,
            ),
            (
                'set(TPF_JOINT_TEXT) != {"input", "output"}',
                'set(TPF_JOINT_TEXT) != {"forward", "backward", "input", "output"}',
                1,
            ),
            (
                "len(set(TPF_JOINT_TEXT.values())) != 2",
                "len(set(TPF_JOINT_TEXT.values())) != 4",
                1,
            ),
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
        and plan["launcher_sha256"] == prefix.bias_norm_prefix.LAUNCH
        and plan["manifests"]["candidate/helpers"]
        == plan["manifests"]["baseline/helpers"]
        == HELPERS
        and "candidate candidate-smoke 100" in dry
    )
    if action == "dry":
        print(dry, end="")
    else:
        subprocess.run([*command, "--" + action], cwd=cwd, check=True)


def emit():
    """Reuse the stock 9712 rank, source, gradient and chunk checks."""
    proof = inspect.getsource(prefix.proof)
    require(proof.count("int(job) > CAL") == 1)
    proof = proof.replace("int(job) > CAL", "int(job) > max(CAL.values())")
    return f"""
import sys, json
from pathlib import Path
CAL = {CAL!r}
BUNDLE = {BUNDLE!r}
HELPERS = {HELPERS!r}
LAUNCH = {prefix.bias_norm_prefix.LAUNCH!r}
TEXT = {pins()!r}
{inspect.getsource(require)}
{inspect.getsource(unique)}
{proof}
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
        and job > max(CAL.values())
        and type(data) is dict
        and data.keys() == expected.keys() | {"per_rank_update", "build"}
        and json.dumps({k: data[k] for k in expected}, sort_keys=True)
        == json.dumps(expected, sort_keys=True)
    )
    builder.validate(data["build"], pins())
    rows = data["per_rank_update"]
    require(type(rows) is list and len(rows) == 40)
    for row, n in zip(rows, [1, 3, 1, 2, 1] * 8, strict=True):
        require(route.validate(row)["recycles"] == n)
    totals = {
        op: {
            k: sum(row[op][k] for row in rows)
            for k in rows[0][op]
            if k not in ("version", "crop", "recycles", "shadow", "joint")
        }
        for op in CAL
    }
    a, m = totals["attention"], totals["multiplication"]
    require(
        a["checked_forward"] == m["checked_forward"] == 14976
        and a["checked_backward"] == m["backward"] == 4160
        and a["stock16_forward"] == m["stock64_forward"] == 2304
        and a["stock16_backward"] == m["stock64_backward"] == 640
        and a["rng_checks"] == 19136
        and m["rng_checks"] == 14976
        and m["joint_forward"] == 0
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
        folder = stage(Path(tmp) / "dual")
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
