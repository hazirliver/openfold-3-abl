"""Collect the five-update batched indexing proof on sixteen ranks."""

import json
from pathlib import Path

from scripts.openbind.profiling import verify_index_batch


def _unique(items):
    row = dict(items)
    if len(row) != len(items):
        raise ValueError("Duplicate index receipt field")
    return row


def collect(attempt, first_calls):
    """Check the first rank-zero helper dispatch and return numeric rank order."""
    attempt = Path(attempt).absolute()
    ranks = [attempt / f"rank-{r}" for r in range(16)]
    files = [folder / "index-checks.json" for folder in ranks]
    if (
        any(p.is_symlink() for p in (attempt, *attempt.parents))
        or set(attempt.glob("rank-*")) != set(ranks)
        or any(p.is_symlink() or not p.is_dir() for p in ranks)
        or set(attempt.glob("rank-*/index-checks*")) != set(files)
        or any(
            p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1 for p in files
        )
    ):
        raise ValueError("Expected one independent index receipt per rank")

    per_rank = []
    counts = []
    for rank, path in enumerate(files):
        rows = json.loads(path.read_bytes(), object_pairs_hook=_unique)
        counts.append(verify_index_batch.validate(rows, rank))
        per_rank.append(rows)

    if type(first_calls) is not int or first_calls != per_rank[0][0]["helpers"]:
        raise ValueError("Index dispatch differs from rank zero on update 201")
    index = {key: sum(row[key] for row in counts) for key in counts[0]}
    if (
        index["calls"] != 80
        or index["helpers"] != index["reference_splits"]
        or index["helpers"] <= index["fallbacks"]
        or index["helpers"] != 2 * (index["batch_calls"] + index["batch_fallbacks"])
        or not 0
        < index["batch_calls"]
        <= index["batch_groups"]
        <= index["batch_tables"]
    ):
        raise ValueError("Incomplete batched indexing coverage")
    return dict(per_rank=per_rank, index=index)
