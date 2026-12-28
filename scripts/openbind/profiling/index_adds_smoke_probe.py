"""Run fused additions under the existing marker and 9513 live VJP hooks."""

import hashlib
import json
from inspect import unwrap
from pathlib import Path

from scripts.openbind.profiling import adds_fast, rerun, suite, verify_adds_control
from scripts.openbind.profiling.graph_depth import read, require

# Canonical per-rank integer receipts for the forty draws in 9721.
INDEX = "995de71caad7467ad2dd6e5664f29815e1423d5bb87ad26ecb73345a2fb81be1"
TOTALS = dict(
    rank_updates=40,
    forward=960,
    recompute=960,
    fused=1920,
    sampled=80,
    rng_checks=80,
    bf16_hooks=160,
    exact_tensors=1680,
)


def digest(rows):
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def sources(plan):
    rerun.validate_stack_index(plan)
    rerun.validate_adds(plan)
    tools = Path(__file__).resolve().parent
    rerun.adds_files(tools, control=True)
    require(
        rerun.sha(Path(__file__)) == plan["index_adds_sha256"]
        and Path(adds_fast.__file__).resolve() == tools / "adds_fast.py"
        and rerun.sha(tools / "adds_fast.py") == plan["adds_fast_sha256"],
        "Unexpected fusion smoke source",
    )


class Fusion:
    def __init__(self, model, plan):
        sources(plan)
        self.rows = []
        self.fast = adds_fast.install(model, "fused", crop=768)

    def bind(self):
        # The marker wraps the real fused branch. DispatchCounts temporarily
        # wraps that marker on rank zero. The 9513 verifier unwraps to stock.
        self.marker = self.fast.module._attention
        require(
            getattr(self.marker, "__wrapped__", None) is self.fast.timed
            and unwrap(self.marker) is self.fast.original,
            "Unexpected attention observer order",
        )

    def advance(self, step, rank, out):
        # At the next batch start both the VJP and first-dispatch wrappers
        # have been removed. No training operation has run for the new batch.
        if step == 201:
            return
        require(
            step == len(self.rows) + 202 <= 206
            and self.fast.module._attention is self.marker,
            "Wrong fused smoke boundary",
        )
        self.rows.append(dict(rank=rank, step=step - 1, proof=self.fast.receipt()))
        if step == 206:
            self.fast.module._attention = self.fast.timed
            self.fast.close()
            with (out / "fused-counts.json").open("x") as stream:
                json.dump(self.rows, stream, allow_nan=False)

    def remove(self):
        if self.fast.module._attention is getattr(self, "marker", None):
            self.fast.module._attention = self.fast.timed
        self.fast.remove()


def parity(rows):
    require(len(rows) == 40, "Expected all five updates per rank")
    for i, row in enumerate(rows):
        verify_adds_control.validate(row, rank=i // 5, step=201 + i % 5)
        require(
            row["eligible"] == 1
            and row["peak_allocated_bytes"] > 0
            and all(
                hook["enabled"] == 1 and hook["dtype"] == 2
                for edge in row["hooks"].values()
                for hook in edge
            ),
            "Live, stock and fused backward must match under BF16 autocast",
        )


def verify(plan, attempt):
    sources(plan)
    controls = suite.adds_proofs(plan, attempt)
    parity(controls)
    paths = [attempt / f"rank-{rank}/fused-counts.json" for rank in range(8)]
    require(
        sorted(attempt.glob("rank-*/fused-counts.json")) == paths
        and all(p.resolve(strict=True) == p and p.is_file() for p in paths),
        "Missing or linked fusion evidence",
    )
    for rank, path in enumerate(paths):
        rows = read(path)
        require(type(rows) is list and len(rows) == 5, "Wrong branch count window")
        for step, row in enumerate(rows, 201):
            require(
                row.keys() == {"rank", "step", "proof"}
                and type(row["rank"]) is type(row["step"]) is int
                and (row["rank"], row["step"]) == (rank, step),
                "Wrong fusion rank or step",
            )
            adds_fast.validate(row["proof"], "fused")
    require(
        digest([read(p.parent / "index-checks.json") for p in paths]) == INDEX,
        "Index decisions differ from 9721",
    )
    return dict(
        TOTALS, peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in controls)
    )
