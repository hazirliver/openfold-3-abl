"""Check the batched 384-token path in the cuEq 9157 five-draw fixture.

worker-N rehearses locally. --check uses the existing stage and verifies
placement. --submit requests eight H100s for at most 15 minutes.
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
from statistics import median

from scripts.openbind.profiling import index_batch_live as live
from scripts.openbind.profiling import index_batch_probe as probe
from scripts.openbind.profiling import (
    rerun,
    tpf_slot60,
    verify_index_batch,
    zip_index_watch,
)
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

RESULTS = rerun.ROOT / "docs/research/profiling/hopper-20261225"
SYNTHETIC = "1a13b9e05607a429bb6c3236bf23988bc0d9e6255667da546d400e25c69550eb"
ORIGINAL = "2c095f914a554aa7869f6566cd44d6e4e3d8df0ca25ba3cc3bd5e74851db7c9b"
# The published 9157 summary selected three of the five dispatch counters.
# Pin the complete dispatch.json bytes from its verified attempt as well.
DISPATCH = "29c724c39a04260fe3a69fe5ac221fd7e4f2446f74e623bb43cf4146b1e393fc"
JOB = 10056
RECEIPT = "d53964d7386a717cd99e30cac8d2c416e96bd8842e828933c6c67fb02ad0f311"


def prior():
    path = RESULTS / "group-index-batch-384.json"
    require(rerun.sha(path) == SYNTHETIC and path.resolve(strict=True) == path)
    with tempfile.TemporaryDirectory() as tmp:
        folder = probe.stage(Path(tmp).resolve() / "probe", crop=384)
        data = json.loads(path.read_bytes(), object_pairs_hook=unique)
        rows = probe.validate(folder, data, 10054, crop=384)["records"]
    for row in rows:
        ratios = [
            r["wall_ms"]["candidate"] / r["wall_ms"]["stock"]
            for r in row["samples"]
            if not r["warmup"]
        ]
        require(len(ratios) == 8 and max(ratios) < 1)
        if row["layout"] == "sorted":
            require(median(ratios) <= 0.60)


def stage(root):
    folder = tpf_slot60.checkout(root)
    source = rerun.HERE / "verify_index_batch.py"
    hook = folder / "verify_group_index.py"
    require(
        source.resolve(strict=True) == source and rerun.sha(source) == live.VERIFIER
    )
    require(
        rerun.sha(hook) == rerun.INDEX_VERIFIER
        and rerun.sha(folder / probe.PATCH) == rerun.INDEX_PATCH
    )
    require(rerun.sha(folder / probe.NEW) == probe.BATCH)
    shutil.copyfile(folder / probe.NEW, folder / probe.PATCH)
    shutil.copyfile(source, hook)
    replace(hook, live.VERIFIER, zip_index_watch.edits())
    before = "        if args.turbo_runtime:\n            setup += "
    replace(
        folder / "rerun.py",
        live.smoke.PINS["rerun.py"],
        [(before, live.smoke.PLACEMENT + before, 1)],
    )
    return folder


def command(folder, worker):
    require(type(worker) is str and re.fullmatch(r"worker-([0-9]|10)", worker))
    return [
        sys.executable,
        "-BS",
        str(folder / "rerun.py"),
        "--candidate-smoke",
        "--experiment",
        "group-index",
        "--candidate-backend",
        "cueq",
        "--turbo-runtime",
        "8399",
        "--shared-prefetch",
        "8",
        "--shared-readinto",
        "--node",
        worker,
    ]


PLAN = "c2190b98b43e2900fd28fe1a2e15a8aa88c2e1ce82a871aaa05b7531c6768827"
HOOK = "806cea8042cb5372f75e4259238b69fef87db5fcda6733c9aab373f2a7f17eed"


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def verify_plan(plan):
    require(hashlib.sha256(canonical(plan).encode()).hexdigest() == PLAN)
    require(
        plan["jobs"] == [["candidate", "candidate-smoke", "markers"]]
        and plan["crop"] == 384
        and plan["nodes"] == 1
        and plan["per_node"] == 8
        and plan["stop"] == 205
        and plan["turbo_runtime"] == 8399
        and plan["backend"] == plan["candidate_backend"] == "cueq"
    )


def launch(folder, worker, action):
    require(action in ("dry", "check", "submit"))
    args = command(folder, worker)
    require(rerun.sha(folder / "verify_group_index.py") == HOOK)
    dry = subprocess.check_output(args, cwd=folder.parents[2], text=True)
    plan, pos = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    verify_plan(plan)
    lines = dry[pos:].strip().splitlines()
    require(
        len(lines) == 4
        and lines[2].startswith("Candidate smoke check: ")
        and lines[2].endswith("/candidate/plan/candidate-smoke")
        and lines[:2] + lines[3:]
        == [
            "Local rehearsal with simulated job IDs",
            "candidate candidate-smoke 100",
            "Local rehearsal only. No upload or job submission.",
        ]
    )
    if action == "dry":
        print(dry[:pos], lines[1], sep="\n")
    else:
        subprocess.run([*args, "--" + action], cwd=folder.parents[2], check=True)


def extract(root, job):
    from scripts.openbind.profiling import graph_depth, rerun, verify_group_index

    def read(path):
        require(path.is_file() and path.resolve(strict=True) == path)
        return json.loads(path.read_bytes(), object_pairs_hook=unique)

    plan = read(root / "plan.json")
    verify_plan(plan)
    key = "candidate-smoke"
    base = root / "candidate"
    tools = base / "src/scripts/openbind/profiling"
    require(
        type(job) is int
        and job > 0
        and Path(rerun.__file__).resolve() == tools / "rerun.py"
        and Path(verify_group_index.__file__).resolve()
        == tools / "verify_group_index.py"
        and rerun.sha(tools / "verify_group_index.py") == HOOK
        and rerun.sha(root / "candidate.patch") == plan["patch_sha256"]
        and (root / "submission/ids").read_text().split()
        == ["candidate", key, str(job)]
    )
    graph_depth.sources(root, plan)
    attempt = Path((base / "plan" / key).read_text().strip())
    require(attempt.resolve(strict=True) == attempt and attempt.parent == base)
    run = base / "runs" / f"compare-cueq-384-{job}"
    marker = attempt / "partial-verified"
    require(
        marker.is_file()
        and not marker.is_symlink()
        and not (attempt / "verified").exists()
        and (attempt / "id").read_text().strip() == str(job)
        and (attempt / "run").read_text().strip() == str(run)
    )
    receipt = read(attempt / "prefix.json")
    require(
        canonical(receipt) == canonical(dict(first=201, last=205, ranks=8, matched=40))
    )
    calls = read(run / "dispatch.json")
    require(rerun.sha(run / "dispatch.json") == DISPATCH)
    out = dict(
        job=job, plan=PLAN, crop=384, matched=40, calls=calls, checks=[], intervals=[]
    )
    for name, key in (("update-checks", "checks"), ("index-times", "intervals")):
        paths = [attempt / f"rank-{r}/{name}.json" for r in range(8)]
        require(sorted(attempt.glob(f"rank-*/{name}.json")) == paths)
        for rank, path in enumerate(paths):
            rows = read(path)
            require(type(rows) is list and len(rows) == 5)
            if name == "update-checks":
                verify_group_index.validate(rows, rank)
            out[key].extend(rows)
    return out


def emit():
    code = "\n".join(
        [
            "import hashlib,json,sys\nfrom pathlib import Path",
            f"HOOK={HOOK!r}\nPLAN={PLAN!r}\nDISPATCH={DISPATCH!r}",
            *(
                inspect.getsource(f)
                for f in (require, unique, canonical, verify_plan, extract)
            ),
            """try:
    require(len(sys.argv)==2)
    print(json.dumps(extract(Path.cwd(),int(sys.argv[1])),allow_nan=False))
except Exception as exc:
    tb=exc.__traceback__
    while tb.tb_next:
        tb=tb.tb_next
    site=tb.tb_frame.f_code.co_name
    sys.exit("Index prefix failed in %s at %s" % (site,tb.tb_lineno))""",
        ]
    )
    compile(code, "index-prefix-reader", "exec")
    return code


def reference():
    path = RESULTS / "group-index-smoke.json"
    require(path.resolve(strict=True) == path and rerun.sha(path) == ORIGINAL)
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def validate(data, job):
    require(type(data) is dict and type(job) is int and job > 10054)
    ref = reference()
    calls = ref["calls"] | {"_attention": 818, "_combine_projections": 48}
    raw = (json.dumps(calls, sort_keys=True) + "\n").encode()
    require(hashlib.sha256(raw).hexdigest() == DISPATCH)
    fixed = dict(job=job, plan=PLAN, crop=384, matched=40, calls=calls)
    require(data.keys() == fixed.keys() | {"checks", "intervals"})
    require(canonical({k: data[k] for k in fixed}) == canonical(fixed))
    checks = data["checks"]
    intervals = data["intervals"]
    require(
        type(checks) is list
        and type(intervals) is list
        and len(checks) == len(intervals) == 40
    )
    for rank in range(8):
        verify_index_batch.validate(checks[rank * 5 : rank * 5 + 5], rank)
    for old, row, observed in zip(ref["checks"], checks, intervals, strict=True):
        require(old.items() <= row.items())
        # Prediction keys count once. Every accepted table also has a
        # matching target. With no fallback these exhaust both sets.
        require(
            row["batch_tables"] > 0
            and row["batch_tables"] + row["batch_groups"] <= row["groups"]
            and (row["batch_fallbacks"] or 2 * row["batch_tables"] == row["groups"])
        )
        step, rank = old["step"], old["rank"]
        flags = dict(rank=rank, step=step, unchanged=True, device="cuda")
        require(type(observed) is dict and observed.keys() == flags.keys() | {"rounds"})
        require(canonical({k: observed[k] for k in flags}) == canonical(flags))
        pairs = observed["rounds"]
        require(type(pairs) is list and len(pairs) == (0 if step == 201 else 2))
        for i, pair in enumerate(pairs):
            order = ["stock", "batched"]
            if (rank + step + i) % 2:
                order.reverse()
            require(
                type(pair) is dict
                and pair.keys() == {"order", "ns"}
                and pair["order"] == order
            )
            times = pair["ns"]
            require(
                type(times) is dict
                and list(times) == order
                and all(type(v) is int and 0 < v < 900 * 10**9 for v in times.values())
            )
    return data


def qualified():
    """Require the full verified prefix, including the retained dispatch gate."""
    path = RESULTS / "zip-index-384-prefix.json"
    require(path.resolve(strict=True) == path and rerun.sha(path) == RECEIPT)
    data = validate(json.loads(path.read_bytes(), object_pairs_hook=unique), JOB)
    first = data["checks"][0]
    require(
        first["rank"] == 0
        and first["step"] == 201
        and first["helpers"] == 8
        and first["batch_calls"] == 4
        and first["batch_fallbacks"] == 0
    )
    return data


def per_table(data):
    """Return count and paired µs saved per table by timing order."""
    tables = sum(r["batch_tables"] for r in data["checks"] if r["step"] > 201)
    result = []
    for name in ("stock", "batched"):
        saved = [
            p["ns"]["stock"] - p["ns"]["batched"]
            for r in data["intervals"]
            for p in r["rounds"]
            if p["order"][0] == name
        ]
        require(tables > 0 and len(saved) == 32)
        result.append(sum(saved) / tables / 1e3)
    return tables, result


def report(data, job):
    """Summarize order effects without treating rank-local times as update savings."""
    validate(data, job)
    checks = data["checks"]
    calls = sum(r["batch_calls"] for r in checks)
    fallback = sum(r["batch_fallbacks"] for r in checks)
    tables = sum(r["batch_tables"] for r in checks)
    kept = sum(r["batch_groups"] for r in checks)
    require(tables > 0 and calls + fallback > 0)
    lines = [
        "# Batched indexing on 40 audited 384-token draws",
        "",
        f"Job {job} replayed the [9157 fixture](group-index-smoke.json). "
        f"All {sum(r['indices'] for r in checks):,} integer indices and group "
        "orders matched the stock function across 40 draws. Inputs and RNG "
        "stayed unchanged. All five dispatch counts and all split decisions "
        "matched the earlier ordered-only replay.",
        "",
        f"Batched checks covered {kept:,}/{tables:,} tables "
        f"({100 * kept / tables:.2f}%). "
        f"Of {calls + fallback:,} decisions, {fallback:,} used per-table checks. "
        f"Stock mask splits ran {sum(r['fallbacks'] for r in checks):,} times.",
        "",
        "## Synchronized repeated calls",
        "",
        "Preserve the dispatch counts on step 201. Each remaining input gets "
        "one stock-first and one batched-first round. All times below are "
        "arithmetic means in ms per call. Saved time is paired. A win means "
        "both orders improved on the same rank and draw.",
        "",
        "| Step | Draws | Stock | Batched | Saved | Stock first saved "
        "| Batched first saved | Won twice |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    samples = [r for r in data["intervals"] if r["rounds"]]

    def mean(values):
        return sum(values) / len(values) / 1e6

    def saved(pair):
        return pair["ns"]["stock"] - pair["ns"]["batched"]

    for step in [202, 203, 204, 205, None]:
        draws = [r for r in samples if step is None or r["step"] == step]
        pairs = [p for r in draws for p in r["rounds"]]
        a, b = (mean([p["ns"][k] for p in pairs]) for k in ("stock", "batched"))

        x, y = (
            mean([saved(p) for p in pairs if p["order"][0] == k])
            for k in ("stock", "batched")
        )
        wins = sum(all(saved(p) > 0 for p in r["rounds"]) for r in draws)
        lines.append(
            f"| {step or 'All'} | {len(draws)} | {a:.2f} | {b:.2f} | "
            f"{a - b:.2f} | {x:.2f} | {y:.2f} | {wins} |"
        )
    timed_tables, rates = per_table(data)
    lines += [
        "",
        f"Across {timed_tables:,} timed tables, the paired saving was "
        f"{rates[0]:.2f} µs/table with stock first and {rates[1]:.2f} µs/table "
        "with batched first. Divide total time saved by all tables in that "
        "order, including fallbacks. Compare with the [delivery sensitivity]"
        "(zip-index-384-transfer.md).",
        "",
        "This cuEq prefix uses depth 8 and the bounded reader. The repeat runs "
        "reuse the same inputs and synchronize the device outside normal "
        "training. A speedup on these four updates cannot establish the "
        "fraction removed over the [180-update depth-12 window]"
        "(zip-index-384-refill.md). "
        "The retained training comparison must measure that separately.",
    ]
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker", nargs="?")
    group = cli.add_mutually_exclusive_group()
    for key in ("check", "submit", "emit"):
        group.add_argument("--" + key, action="store_true")
    group.add_argument("--validate", type=int)
    group.add_argument("--report", type=int)
    args = cli.parse_args()
    if bool(args.worker) == (
        args.emit or args.validate is not None or args.report is not None
    ):
        cli.error("Specify a single worker for dry, check or submit only")
    if args.emit:
        print(emit())
    elif args.report is not None:
        print(report(json.load(sys.stdin, object_pairs_hook=unique), args.report))
    elif args.validate is not None:
        value = json.load(sys.stdin, object_pairs_hook=unique)
        print(json.dumps(validate(value, args.validate), allow_nan=False, indent=2))
    else:
        prior()
        with tempfile.TemporaryDirectory() as tmp:
            folder = stage(Path(tmp).resolve() / "trial")
            launch(
                folder,
                args.worker,
                "submit" if args.submit else "check" if args.check else "dry",
            )


if __name__ == "__main__":
    main()
