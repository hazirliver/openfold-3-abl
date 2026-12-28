"""Read first-batch and per-update compiler evidence in the seed-43 snapshot.

9310 is a dispatch reference only. Each live run must independently reproduce
the ordered heights in epoch 1 of the eight-rank, 768-token CPU audit.
"""

import json
import re
from pathlib import Path

from scripts.openbind import check_audit
from scripts.openbind.profiling import compile_chunk, rerun, suite
from scripts.openbind.summarize import require

# Complete archived 9310 dispatch, including the non-TPF routes.
_ARCHIVE = {
    "_attention": 818,
    "_combine_projections": 16,
    "_cueq_triangle_attn": 16,
    "turbo_attention": 360,
    "turbo_trimul": 360,
    "turbo_trimul_fallback": 16,
    rerun.NORM_CALL: 492,
    rerun.GRAD_CALL: 468,
    rerun.PREP_CALL: 1,
    rerun.CHUNK_CALL: 32,
}


def project(calls):
    """Project the checked 9310 first batch onto three rather than one recycle."""
    require(
        type(calls) is dict
        and calls == _ARCHIVE
        and all(type(v) is int for v in calls.values()),
        "Unexpected 9310 dispatch",
    )
    # The two additional forward passes account for 48 attention calls and
    # 120 TPF calls of each kind per pass (also observed in 9213). Each has
    # three BF16 normalizations in each of 4 + 48 blocks. FP32 stays fixed.
    result = calls.copy()
    result["_attention"] += 2 * 48
    for key in ("turbo_attention", "turbo_trimul"):
        result[key] += 2 * 120
    for key in (rerun.GRAD_CALL, rerun.NORM_CALL):
        result[key] += 2 * 3 * (4 + 48)
    return result


def _plan(plan):
    expected = dict(
        train_seed=43,
        nodes=1,
        per_node=8,
        case="stack-adds-pair",
        receiver_loop=True,
        audit384_job=9634,
        audit_job=9635,
        experiment="stack-compile",
        candidate_backend="turbo",
        crop=768,
        shared_prefetch=8,
        turbo_runtime=8399,
        loader_sha256=rerun.READER_LOADERS[8],
        chunk_sha256=rerun.CHUNK_SHA256,
        chunk_dispatch_sha256=rerun.STACK_HOOKS,
        hybrid_sha256=rerun.HYBRID_SHA256,
        direct_sha256=rerun.DIRECT_SHA256,
        grad_sha256=rerun.GRAD_SHA256,
        norm_sha256=rerun.NORM_SHA256,
        stack_norm_sha256=rerun.STACK_NORM,
        expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL, rerun.CLIP_CALL],
    )
    require(
        type(plan) is dict
        and all(
            type(plan.get(k)) is type(v) and plan[k] == v for k, v in expected.items()
        )
        and type(plan.get("parent_job")) is int
        and plan["parent_job"] > 0
        and not plan.get("shared_readinto")
        and not plan.get("compile_triangles")
        and not plan.get("stack16"),
        "Unexpected seed-43 compiled workload",
    )


def _unique(pairs):
    row = dict(pairs)
    require(len(row) == len(pairs), "Duplicate receipt key")
    return row


def _read(path):
    require(path.is_file() and path.resolve() == path, "Missing or linked evidence")
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def _heights(stage):
    folder = stage / "audit-9635"
    files = [folder / f"rank-{rank:05d}.jsonl" for rank in range(8)]
    require(
        check_audit.RANKS == 8
        and sorted(folder.glob("rank-*")) == files
        and all(p.is_file() and p.resolve() == p for p in files),
        "Wrong CPU audit ranks",
    )
    # load_audit checks both epochs and the rank, batch and token identities.
    rows, _ = check_audit.load_audit(folder, 2)
    for path, rank in zip(files, rows, strict=True):
        for line, row in zip(path.read_text().splitlines(), rank, strict=True):
            require(
                json.loads(line, object_pairs_hook=_unique) == row
                and all(
                    type(row.get(k)) is int
                    for k in ("rank", "batch_idx", "epoch", "height", "tokens")
                )
                and row["tokens"] == 768
                and row["height"] > 0,
                "Invalid CPU shape evidence",
            )
    return [[r["height"] for r in rank[200:]] for rank in rows]


def _chunks(directory, expected):
    suite.compiler_stats(directory, 8, False)
    files = [directory / f"chunk-{rank:05d}.json" for rank in range(8)]
    require(sorted(directory.glob("chunk-*")) == files, "Wrong compiled rank coverage")
    return [
        compile_chunk.validate(
            _read(path),
            rank,
            smoke=False,
            heights=None if expected is None else expected[rank],
        )
        for rank, path in enumerate(files)
    ]


def receiver_evidence(plan, directory, *, reference=False):
    """Return actual dispatch without the checked clip counter, and rank heights.

    With reference=True return 9310's own counts and heights. Only project()
    of its counts is comparable to the two seed-43 arms.
    """
    _plan(plan)
    run = Path(directory).absolute()
    require(
        type(reference) is bool
        and run.resolve() == run
        and len(run.parents) >= 5
        and run.parent.name == "runs"
        and run.parents[1].name == "candidate"
        and run.parents[3].name == "profiling"
        and re.fullmatch(r"compare-turbo-768-[1-9][0-9]*", run.name),
        "Invalid compiled run path",
    )
    stage = run.parents[4]
    archive = stage / rerun.PHASE_PROBE_REFERENCE
    require(
        (run == archive) == reference,
        "Wrong compiled reference role",
    )
    original = _read(archive / "dispatch.json")
    projected = project(original)
    if reference:
        return original, _chunks(archive, None)
    calls = _read(run / "dispatch.json")
    require(
        type(calls) is dict
        and calls == projected | {rerun.CLIP_CALL: 1}
        and all(type(v) is int for v in calls.values()),
        "Wrong seed-43 optimizer or kernel dispatch",
    )
    del calls[rerun.CLIP_CALL]
    return calls, _chunks(run, _heights(stage))
