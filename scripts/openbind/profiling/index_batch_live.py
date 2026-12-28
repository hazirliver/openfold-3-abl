"""Check the 9720 integer optimization on the five-step 768 prefix only."""

import argparse
import inspect
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

from scripts.openbind.profiling import bias_norm_prefix as smoke
from scripts.openbind.profiling import index_batch_probe as probe
from scripts.openbind.profiling import rerun, tpf_slot60
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

BATCH = probe.BATCH
LAUNCH = smoke.LAUNCH
VERIFIER = "0ac560523b876daa33a663c7095a3f2b480af8fb93f7c0cb4e01c60a9257969e"
RECEIPT = "151b64109711274329d3cd49db859cd8bac82925758e9a670034b1af9cf18b10"
TARGET = "bb5132ebfdf56bd14bcccee75d6823e67c80d8144d6aa7d0cb40d1f8f07b4a40"
CORE = "8dee4ec3bfe5a5cbf1271c0b1040e1dc08829bf60d391d469aeadcd95cdc5a17"
PATCH = "88216772aca8b610c6b00d5799c2c0060368806ba4f8a2c1106c234d1ade4280"
HELPERS = "1ece1dbe3740e002d08203d4a9c9a6fe1a77343b3d1e327f3f9682541a39f251"


def prior():
    path = (
        rerun.ROOT
        / "docs/research/profiling/hopper-20261225/group-index-batch-768.json"
    )
    require(path.resolve(strict=True) == path and rerun.sha(path) == RECEIPT)
    with tempfile.TemporaryDirectory() as tmp:
        folder = probe.stage(Path(tmp).resolve() / "pilot")
        data = json.loads(path.read_bytes(), object_pairs_hook=unique)
        rows = probe.validate(folder, data, 9720)["records"]
    require([r["layout"] for r in rows] == ["sorted", "unsorted"])
    for r in rows:
        values = [s["wall_ms"] for s in r["samples"] if not s["warmup"]]
        gains = [1 - v["candidate"] / v["stock"] for v in values]
        require(len(gains) == 8 and min(gains) > 0)
        if r["layout"] == "sorted":
            require(median(gains) >= 0.40)


def stage(root):
    folder = tpf_slot60.checkout(root)
    check = rerun.HERE / "verify_index_batch.py"
    require(check.resolve(strict=True) == check and rerun.sha(check) == VERIFIER)
    require(
        rerun.sha(folder / probe.NEW) == probe.BATCH
        and rerun.sha(folder / probe.PATCH) == rerun.INDEX_PATCH
    )
    shutil.copyfile(folder / probe.NEW, folder / probe.PATCH)
    target = folder / "verify_group_index.py"
    require(
        target.resolve(strict=True) == target
        and rerun.sha(target) == rerun.INDEX_VERIFIER
    )
    shutil.copyfile(check, target)
    before = "        if args.turbo_runtime:\n            setup += "
    changes = [
        (rerun.INDEX_PATCH, probe.BATCH, 1),
        (rerun.INDEX_FILES[1], TARGET, 1),
        (rerun.INDEX_VERIFIER, VERIFIER, 1),
        (rerun.STACK_INDEX_CORE, CORE, 1),
        (rerun.STACK_INDEX_PATCH, PATCH, 1),
        (before, smoke.PLACEMENT + before, 1),
    ]
    replace(folder / "rerun.py", smoke.PINS["rerun.py"], changes)
    return folder


def command(folder, node):
    require(re.fullmatch("worker-([0-9]|10)", node))
    return [
        sys.executable,
        "-BS",
        str(folder / "rerun.py"),
        "--candidate-smoke",
        "--stack-index-check",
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


def launch(folder, node, action):
    require(action in ("dry", "check", "submit"))
    args = command(folder, node)
    cwd = folder.parents[2]
    dry = subprocess.check_output(args, cwd=cwd, text=True)
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    verify_plan(plan)
    require("candidate candidate-smoke 100" in dry)
    if action == "dry":
        print(dry, end="")
    else:
        subprocess.run([*args, "--" + action], cwd=cwd, check=True)


def verify_plan(plan):
    require(
        plan["manifests"]["candidate/core"] == CORE
        and plan["manifests"]["candidate/helpers"]
        == plan["manifests"]["baseline/helpers"]
        == HELPERS
        and plan["patch_sha256"] == PATCH
        and plan["index_verifier_sha256"] == VERIFIER
        and plan["index_patch_sha256"] == BATCH
        and plan["launcher_sha256"] == LAUNCH
        and plan["jobs"] == [["candidate", "candidate-smoke", "markers"]]
        and plan["stop"] == 205
        and plan["stack_index_check"] is True
    )


def extract(root, job):
    from scripts.openbind.profiling import graph_depth as graph
    from scripts.openbind.profiling import pair_layout, rerun, suite, verify_pair_grad
    from scripts.openbind.profiling import verify_group_index as check

    def read(path):
        require(path.resolve(strict=True) == path and path.is_file())
        return json.loads(path.read_bytes(), object_pairs_hook=unique)

    plan = read(root / "plan.json")
    verify_plan(plan)
    rerun.validate_stack_index(plan)
    base = root / "candidate"
    key = "candidate-smoke"
    require(
        Path(rerun.__file__).resolve().parent == base / "src/scripts/openbind/profiling"
        and rerun.sha(root / "candidate.patch") == PATCH
        and rerun.sha(Path(check.__file__)) == VERIFIER
        and (root / "submission/ids").read_text().split()
        == ["candidate", key, str(job)]
    )
    graph.sources(root, plan)
    attempt = Path((base / "plan" / key).read_text().strip())
    require(attempt.resolve(strict=True) == attempt and attempt.parent == base)
    run = base / "runs" / f"compare-turbo-768-{job}"
    marker = attempt / "partial-verified"
    require(
        marker.is_file()
        and not marker.is_symlink()
        and (attempt / "id").read_text().strip() == str(job)
        and (attempt / "run").read_text().strip() == str(run)
    )
    calls = read(run / "dispatch.json")
    require(all(type(x) is int and x >= 0 for x in calls.values()))
    suite.check_hybrid(plan, "candidate", calls)
    suite.check_chunks(plan, "candidate", calls, run, smoke=True)
    layout = read(attempt / "rank-0/pair-layout.json")
    require(pair_layout.validate(layout, 768) == calls[rerun.NORM_CALL])
    totals = suite.stack_index_proofs(plan, attempt, calls)
    require(
        read(attempt / "prefix.json")
        == dict(first=201, last=205, ranks=8, matched=40, index=totals)
    )
    rows = []
    grads = compiled = 0
    for rank in range(8):
        folder = attempt / f"rank-{rank}"
        rows.append(read(folder / "index-checks.json"))
        grads += verify_pair_grad.validate(read(folder / "update-checks.json"), rank)
        compiled += sum(r["calls"] for r in read(run / f"chunk-{rank:05d}.json"))
    return dict(
        job=job,
        crop=768,
        matches=40,
        index=totals,
        first_calls=calls[rerun.INDEX_CALL],
        per_rank=rows,
        compiled_calls=compiled,
        native_gradient_checks=grads,
    )


def emit():
    constants = ("HELPERS", "PATCH", "CORE", "BATCH", "LAUNCH", "VERIFIER")
    script = "\n".join(
        [
            "import json,sys\nfrom pathlib import Path",
            *(f"{k}={globals()[k]!r}" for k in constants),
            *(inspect.getsource(f) for f in (require, unique, verify_plan, extract)),
            """try:
    require(len(sys.argv)==2)
    print(json.dumps(extract(Path.cwd(),int(sys.argv[1])),allow_nan=False))
except Exception as exc:
    tb=exc.__traceback__
    while tb.tb_next:
        tb=tb.tb_next
    sys.exit("Proof failed in %s at %s" % (tb.tb_frame.f_code.co_name,tb.tb_lineno))
""",
        ]
    )
    compile(script, "batch-proof", "exec")
    return script


def validate(data, job):
    from scripts.openbind.profiling import verify_index_batch as verifier

    header = dict(
        job=job, crop=768, matches=40, compiled_calls=1280, native_gradient_checks=6240
    )
    require(
        type(job) is int
        and job > 9720
        and rerun.sha(Path(verifier.__file__)) == VERIFIER
        and type(data) is dict
        and data.keys() == header.keys() | {"per_rank", "first_calls", "index"}
        and all(type(data[k]) is int and data[k] == v for k, v in header.items())
        and type(data["per_rank"]) is list
        and len(data["per_rank"]) == 8
    )
    counts = [verifier.validate(row, rank) for rank, row in enumerate(data["per_rank"])]
    totals = {k: sum(r[k] for r in counts) for k in counts[0]}
    require(
        totals == data["index"]
        and all(type(v) is int for v in data["index"].values())
        and type(data["first_calls"]) is int
        and data["first_calls"] == data["per_rank"][0][0]["helpers"]
        and totals["helpers"] > totals["fallbacks"]
    )
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for key in ("check", "submit", "emit"):
        mode.add_argument("--" + key, action="store_true")
    mode.add_argument("--validate", type=int)
    cli.add_argument("node", nargs="?")
    args = cli.parse_args()
    if args.emit or args.validate is not None:
        require(args.node is None)
        if args.emit:
            print(emit())
        else:
            data = validate(
                json.load(sys.stdin, object_pairs_hook=unique), args.validate
            )
            print(json.dumps(data, indent=2, allow_nan=False))
        return
    if not args.node:
        cli.error("Expected worker-N")
    prior()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "trial")
        launch(
            folder,
            args.node,
            "submit" if args.submit else "check" if args.check else "dry",
        )


if __name__ == "__main__":
    main()
