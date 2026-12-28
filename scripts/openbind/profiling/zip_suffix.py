"""Verify one 384-token retention pair with identical wide ZIP workers.

Run as a module with RUN ATTEMPT KEY before marking an attempt verified.
To extract anonymous results from a completed campaign, run
PYTHONPATH=candidate/src python3 -B - CONTROL_JOB SUFFIX_JOB < zip_suffix.py
in the campaign directory. Dispatch counts cover the first batch only.
Only --zip-suffix-receiver uses background delivery on both sides.
With --zip-suffix-gc both receivers use the same 12-update collection schedule.
Keep the job arguments in control, suffix order even with --suffix-first.
"""

import json
import re
import sys
from pathlib import Path

if __package__ or __name__ == "__main__":
    from scripts.openbind.profiling import zip_compare, zip_index
else:
    import zip_compare
    import zip_index

graph = zip_compare.graph
rerun = zip_compare.rerun
require = graph.require
SIDES, KEY, JOBS = zip_index.SIDES, zip_index.KEY, zip_index.JOBS
SOURCE = rerun.EXPERIMENTS["ckpt-suffix"]
# Job 9034's one-file delta over the common graph, optimizer and reader.
PATCH = "ac83414614ce1a3313b374cbf042ae9a23b61ab631b7036251117ecc6dfe2958"
CORE = "660c6c5a5466fc25f6563b5e33f3073105dfe3d28278925c41defe59cd2cb614"
FILES = [
    "cdb66c9553ef42b93835dec92f3e6dcf711dbf139a5a59aa1f2561216435af9f",
    "3e93843b4d1a1b1198ef8f534a5e1bf99d95403a5b91c0a6e1a51d1de426db91",
]
DISPATCH_SHA = "4d0035f1315ec7535bd2b4ba4ca39b5489a2c4c4d55b76c64bc6fbedaa9d6e8b"
SCHEDULE_FILES = (
    "zip_suffix_gc_rank.py",
    "zip_gc_clean_rank.py",
    "zip_receive_rank.py",
)


def validate_plan(plan, *, receiver=False):
    """Check the retention delta before applying the shared wide ZIP gates."""
    require(
        type(plan) is dict
        and type(receiver) is bool
        and plan.get("experiment") == "zip-wide-12"
        and plan.get("suffix_pair_384") is True
        and plan.get("suffix_rank_sha256") == rerun.ZIP_SUFFIX_RANK_SHA256
        and ("suffix_first" not in plan or (receiver and plan["suffix_first"] is True))
        and plan.get("jobs") == (JOBS[::-1] if plan.get("suffix_first") else JOBS)
        and plan.get("changes") == {SOURCE: FILES}
        and plan.get("patch_sha256") == PATCH
        and type(plan.get("manifests")) is dict
        and plan["manifests"].get("candidate/core") == CORE,
        "Expected one depth-12 retention pair",
    )
    common = dict(plan, jobs=graph.JOBS, changes={})
    if "suffix_gc_sha256" in plan or "suffix_counts_sha256" in plan:
        require(
            receiver
            and common.pop("suffix_gc_sha256", None) == rerun.ZIP_SUFFIX_GC_RANK_SHA256
            and common.pop("suffix_counts_sha256", None) == rerun.GC_COUNTS,
            "Expected one shared collection schedule with background delivery",
        )
    if receiver:
        common.pop("suffix_first", None)
        require(
            common.pop("suffix_receiver_384", None) is True
            and common.pop("suffix_receiver_rank_sha256", None)
            == rerun.ZIP_SUFFIX_RECEIVER_RANK_SHA256
            and common.pop("receiver_sha256", None) == rerun.ZIP_RECEIVER_SHA256,
            "Expected identical depth-12 receivers on both retention arms",
        )
    common["manifests"] = plan["manifests"] | {
        "candidate/core": graph.CORE["candidate"]
    }
    del common["suffix_pair_384"], common["suffix_rank_sha256"], common["patch_sha256"]
    return zip_compare.validate_plan(common)


def check_dependency(root, campaign, after):
    """Tie the second submission to the first job in the validated plan."""
    from scripts.openbind.profiling import compare_runs

    plan = graph.read(root / "plan.json")
    validate_plan(plan, receiver=True)
    first, second = (job[0] for job in plan["jobs"])
    ledger = root / "submission/ids"
    require(not ledger.is_symlink(), "Linked submission ledger")
    if campaign == root / first:
        require(after == "" and not ledger.exists(), "Unexpected first retention job")
        return
    require(
        campaign == root / second
        and type(after) is str
        and re.fullmatch(r"[1-9][0-9]*", after)
        and ledger.is_file()
        and ledger.read_text().splitlines() == [f"{first} {KEY} {after}"]
        and (compare_runs.attempt(root, first, KEY) / "id").read_text().strip()
        == after,
        "Wrong retention dependency",
    )


def check_receiver(tools, plan):
    require(
        rerun.sha(tools / "queue_thread.py") == plan["receiver_sha256"]
        and rerun.sha(tools / "receive_rank.py") == rerun.RECEIVE_RANK_SHA256
        and rerun.sha(tools / "zip_suffix_rank.py") == plan["suffix_rank_sha256"]
        and rerun.sha(tools / "zip_suffix_receiver_rank.py")
        == plan["suffix_receiver_rank_sha256"]
        and (tools / "receiver_pair.py").is_file(),
        "Changed retention receiver sources",
    )
    if "suffix_gc_sha256" in plan:
        # zip_receive_rank is an import of the pinned counts helper only.
        pins = (
            plan["suffix_gc_sha256"],
            plan["suffix_counts_sha256"],
            rerun.ZIP_RECEIVE_RANK_SHA256,
        )
        require(
            all(
                not (tools / name).is_symlink()
                and (tools / name).is_file()
                and rerun.sha(tools / name) == pin
                for name, pin in zip(SCHEDULE_FILES, pins, strict=True)
            ),
            "Changed scheduled collection sources",
        )


def stage(root, plan):
    """Verify both source trees and the shared 1,600-draw worker proof."""
    receiver = "suffix_receiver_384" in plan
    mode = validate_plan(plan, receiver=receiver)
    graph.sources(root, plan)
    delta = root / "candidate.patch"
    require(
        not delta.is_symlink() and rerun.sha(delta) == PATCH, "Unexpected suffix patch"
    )
    proofs = []
    for side, digest in zip(SIDES, FILES, strict=True):
        src = root / side / "src"
        tools = src / "scripts/openbind/profiling"
        if receiver:
            check_receiver(tools, plan)
        else:
            require(
                not any(
                    (tools / name).exists()
                    for name in (
                        "queue_thread.py",
                        "receive_rank.py",
                        "zip_suffix_receiver_rank.py",
                    )
                ),
                "Unexpected receiver on synchronous retention pair",
            )
        require(
            rerun.sha(src / SOURCE) == digest
            and rerun.sha(tools.parent / "dispatch.py") == DISPATCH_SHA
            and rerun.sha(tools / "zip_suffix_rank.py") == plan["suffix_rank_sha256"]
            and all(
                (tools / name).is_file()
                for name in (
                    "zip_suffix.py",
                    "zip_index.py",
                    "zip_receive.py",
                    "stack_placement.py",
                )
            )
            and (
                "suffix_gc_sha256" in plan
                or not any((tools / name).exists() for name in SCHEDULE_FILES)
            )
            and not any(
                (tools / name).exists()
                for name in (
                    "zip_gc_rank.py",
                    "zip_gc_schedule.py",
                    "zip_gc_scheduled_rank.py",
                    "zip_index_receiver_rank.py",
                    "zip_index_rank.py",
                    "zip_norm_rank.py",
                    "zip_norm.py",
                    "norm384_probe.py",
                    "compile_chunk.py",
                    "phase_clock.py",
                )
            ),
            "Unexpected retention pair sources",
        )
        proofs.append(zip_compare.check_helpers(src, mode.experiment))
    require(proofs[0] == proofs[1], "Wide ZIP proofs differ")
    return proofs[0]


def dispatch_counts(calls, side):
    """Each retained block removes one ordinary and two paired attention
    calls, plus two multiplication calls, from the single backward replay.
    Preserve the original receipt and compare the remaining counts exactly.
    """
    retained = 16 if side == "candidate" else 0
    common = {graph.GRAPH: 20, graph.CLIP: 1, "_combine_projections": 48}
    expected = {
        "_attention": 434 - retained,
        "_cueq_triangle_attn": 376 - 2 * retained,
        "_cueq_triangle_mult": 328 - 2 * retained,
    }
    require(
        side in SIDES
        and type(calls) is dict
        and all(type(v) is int for v in calls.values())
        and calls == common | expected,
        "Unexpected retention dispatch",
    )
    return {k: v for k, v in calls.items() if k not in expected}


def _verify(calls, side, log):
    from scripts.openbind.profiling import suite

    dispatch = dispatch_counts(calls, side)
    suite.check_suffix(log, 8 if side == "candidate" else 0)
    return dispatch, dict(
        retained_blocks=16 if side == "candidate" else 0,
        first_batch_attention=calls["_attention"],
        first_batch_cueq_attention=calls["_cueq_triangle_attn"],
        first_batch_cueq_multiply=calls["_cueq_triangle_mult"],
    )


def arm(root, plan, expected, run, attempt, key):
    receiver = "suffix_receiver_384" in plan
    validate_plan(plan, receiver=receiver)
    scheduled = "suffix_gc_sha256" in plan
    require(
        (receiver or not any(attempt.glob("rank-*/resource-check.json")))
        and (scheduled or not any(attempt.glob("rank-*/gc-counts.json")))
        and not any(
            any(attempt.glob(f"rank-*/{name}.json"))
            for name in ("update-checks", "pair-layout", "trainer-gc", "gc-schedule")
        ),
        "Unexpected observer receipts",
    )
    result, data, identity = zip_index._arm(
        root, plan, expected, run, attempt, key, verify=_verify, check_memory=True
    )
    result["clip_count"] = sum(
        draw["grad_norm"] > 10 for batch in data[1].values() for draw in batch
    )
    if scheduled:
        # The original counts reader selects scheduled draws via its second
        # key. Here both physical jobs keep clean-1 and both are scheduled.
        reader = zip_index.zip_receive
        counts = reader.clean_counts(
            attempt,
            {"gc_counts_sha256": plan["suffix_counts_sha256"]},
            reader.KEYS[1],
        )["gen2"]
        handoff = result["receiver"]
        require(
            counts["explicit"] == 8 * (180 // 12 + 1)
            and counts["total"] >= counts["explicit"]
            and counts["residual"] == 0
            # The receiver counts CPU tensors separately from deliveries.
            and all(
                handoff[window]["unpinned"] >= handoff[window]["deliveries"] == n
                for window, n in (("warmup", 160), ("timed", 1440))
            )
            and result["preclip"]["count"] == data[0]["crops"] == 1600
            and result["preclip"]["above_threshold"] == result["clip_count"],
            "Incomplete scheduled delivery or terminal collection drain",
        )
        result["gen2"] = counts
    return result, data, identity


def extract(root, control_job, suffix_job):
    metadata = dict(suffix_smoke_job=9034)

    def preflight(root, plan):
        proof = stage(root, plan)
        require(not (root / "submission/ids").is_symlink(), "Linked submission ledger")
        if plan.get("suffix_first"):
            metadata["suffix_first"] = True
        if "suffix_gc_sha256" in plan:
            metadata["suffix_gc"] = True
        return proof

    result = zip_index._extract(
        root,
        control_job,
        suffix_job,
        stage=preflight,
        receipt=graph.receipt_paths,
        arm=arm,
    )
    result.update(metadata)
    if "receiver" in result["baseline"]:
        result["suffix_receiver_384"] = True
    return result


if __name__ == "__main__":
    try:
        if __package__:
            require(len(sys.argv) == 4, "Expected run, attempt and key")
            run, attempt = map(Path, sys.argv[1:3])
            root = attempt.parent.parent
            plan = graph.read(root / "plan.json")
            arm(root, plan, stage(root, plan), run, attempt, sys.argv[3])
        else:
            require(len(sys.argv) == 3, "Expected control and suffix jobs")
            print(
                json.dumps(
                    extract(Path.cwd(), *map(int, sys.argv[1:])), allow_nan=False
                )
            )
    except Exception as err:
        tb = err.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"ZIP suffix verification failed in {name} at line {tb.tb_lineno}")
