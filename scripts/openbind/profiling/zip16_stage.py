"""Stage one matched depth-12 ZIP comparison on two eight-GPU hosts.

The two-host GPU reader uses rank-local counters from the sixteen-rank
CPU replay. Each window must match before a job can be marked verified.
"""

import json
from types import SimpleNamespace

if __package__:
    from scripts.openbind.profiling import zip16_proof, zip_compare
else:
    import zip16_proof
    import zip_compare

graph = zip_compare.graph
require = graph.require
sha = zip_compare.rerun.sha
PROOF = "docs/research/profiling/hopper-20261225/zip16-wide-12-parity.json"
JOB = 9372
MANIFEST = "dcb61df72dea21e144e60d3742840917b4f4a0542c2b15b07f1e4d2daad3a9af"
# Job 9372 passed the 16-rank replay and per-rank volume checks.
CPU_SHA = "563d374f3bb83e9f1392ffe2f3508a57e9d9ef05256d4d0d40db3aa92ba0acb0"
TOOLS = "scripts/openbind/profiling"
WORKER = "910f15c3b6713dbc7d3eba72b3b3f50e3151340e769f0028a5752a87bb9c5cf5"
# Same worker with only the job-order guard changed. Never use it for delivery.
FIRST_WORKER = "0b88b77ff8f2daf37a957eb87fa5209add2ccb3729c8ef8ae4c879bd10dddd68"
REPLAY = "6aff3c293ca216236464727b31e3b674b00c59092b12d303d3af13b301b4b61a"
HELPERS = zip_compare.WIDE_HELPERS | {
    f"{TOOLS}/zip_worker.py": WORKER,
    f"{TOOLS}/zip_replay.py": REPLAY,
}


def profile(*, first=False):
    require(graph.digest(CPU_SHA), "Missing qualified sixteen-rank CPU replay")
    return SimpleNamespace(
        experiment="zip-wide-12",
        depth=12,
        core=graph.CORE["candidate"],
        helpers=HELPERS | {f"{TOOLS}/zip_worker.py": FIRST_WORKER}
        if first
        else HELPERS,
        proof=PROOF,
        sha=CPU_SHA,
        job=JOB,
        manifest=MANIFEST,
    )


def proof(src):
    path = src / PROOF
    require(
        path.is_file() and not path.is_symlink() and sha(path) == profile().sha,
        "Missing or changed sixteen-rank replay",
    )
    receipt = graph.read(path)
    zip16_proof.validate(receipt, job=JOB, manifest=MANIFEST)
    return receipt


def check_helpers(src, *, first=False):
    for name, expected in profile(first=first).helpers.items():
        require(sha(src / name) == expected, "Unexpected 16-rank ZIP helper")
    return proof(src)


def validate_plan(plan):
    require(type(plan) is dict, "Missing 16-rank ZIP plan")
    first = "decoder_first" in plan
    if first:
        require(
            plan["decoder_first"] is True and type(plan.get("jobs")) is list,
            "Expected an explicit decoder-first pair",
        )
        # The original validator still checks the exact roles and every other
        # field, including absence of delivery, profiling and additional arms.
        plan = plan.copy()
        del plan["decoder_first"]
        plan["jobs"] = plan["jobs"][::-1]
    return zip_compare.check_plan(plan, profile(first=first), scale=True)


def decoder_first(root, plan):
    """Reverse a fresh 9392/9393 snapshot without changing the decoder code."""
    require(
        "decoder_first" not in plan
        and not (root / "submission").exists()
        and not any((root / s / "plan").exists() for s in zip_compare.SIDES),
        "Expected an unsubmitted synchronous ZIP comparison",
    )
    stage(root, plan)
    old = """        and plan["jobs"]
        == [["baseline", "clean-1", "off"], ["candidate", "clean-1", "off"]]"""
    new = """        and plan.get("decoder_first") is True
        and plan["jobs"]
        == [["candidate", "clean-1", "off"], ["baseline", "clean-1", "off"]]"""
    for side in zip_compare.SIDES:
        base = root / side
        worker = base / "src" / TOOLS / "zip_worker.py"
        manifest = base / "preflight/helpers"
        text = worker.read_text()
        before = manifest.read_text()
        entry = f"{WORKER}  {TOOLS}/zip_worker.py\n"
        require(
            text.count(old) == before.count(entry) == 1
            and not manifest.is_symlink()
            and worker.stat().st_nlink == manifest.stat().st_nlink == 1,
            "Expected a private copy of the pinned worker and manifest",
        )
        worker.write_text(text.replace(old, new))
        require(sha(worker) == FIRST_WORKER, "Unexpected decoder-first worker")
        manifest.write_text(before.replace(entry, entry.replace(WORKER, FIRST_WORKER)))
        plan["manifests"][side + "/helpers"] = sha(manifest)
    plan.update(decoder_first=True, jobs=plan["jobs"][::-1])
    stage(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def stage(root, plan):
    validate_plan(plan)
    graph.sources(root, plan)
    for side in zip_compare.SIDES:
        src = root / side / "src"
        tools = src / TOOLS
        require(
            (tools / "zip16_stage.py").is_file()
            and not any(tools.glob("zip_*_rank.py"))
            and not (tools / "zip16_receive_rank.py").exists()
            and not (tools / "queue_thread.py").exists()
            and not (tools / "stack16.py").exists(),
            "Unexpected two-host worker route",
        )
        # Each side must match the same complete proof digest.
        receipt = check_helpers(src, first=plan.get("decoder_first", False))
    return receipt


def workers(attempt, side, proof):
    windows = zip_compare.check_stream(
        attempt / "zip-stream",
        side,
        zip_compare.counts(proof["stream"]),
        proof16=proof,
    )
    return windows, zip_compare.rss(attempt, side, world=16)
