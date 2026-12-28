"""One compiled 768 timing arm with receiver and ordered addition counts."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

if __package__ or __name__ == "__main__":
    from scripts.openbind.profiling import adds_fast
else:
    import adds_fast

MODES = ("original", "fused")


def _require(ok):
    if not ok:
        raise ValueError("Invalid ordered additions timing arm or coverage")


def validate(rows, rank, mode):
    """Verify every rank-local update using just the standard library."""
    _require(
        type(rank) is int
        and rank in range(8)
        and type(mode) is str
        and mode in MODES
        and type(rows) is list
        and len(rows) == 200
    )
    totals = dict.fromkeys(("forward", "recompute", *adds_fast.MODES), 0)
    for step, row in enumerate(rows, 201):
        _require(
            type(row) is dict
            and row.keys() == {"rank", "step", "proof"}
            and type(row["rank"]) is int
            and row["rank"] == rank
            and type(row["step"]) is int
            and row["step"] == step
        )
        proof = adds_fast.validate(row["proof"], mode)
        for key in totals:
            totals[key] += proof[key]
    return dict(updates=len(rows), **totals)


def role(path):
    from scripts.openbind.profiling import queue_thread, receive_rank, rerun
    from scripts.openbind.profiling import stack_adds_pair as pair

    env = os.environ
    root = Path(env["PAIR_ROOT"])
    base = root / "candidate"
    plan = json.loads((root / "plan.json").read_bytes())
    pair.validate_plan(plan)
    key = env["RUN_KEY"]
    folder = Path(env["ATTEMPT"])
    rank = int(env["SLURM_PROCID"])
    tools = base / "src/scripts/openbind/profiling"
    expected = dict(
        MODE="off",
        STOP="400",
        ARM="turbo",
        OF3_TRIANGLE_BACKEND="turbo",
        OF3_NODES="1",
        OF3_PER_NODE="8",
        OF3_TRAIN_SEED="42",
        OF3_AUDIT_RANKS="8",
        SLURM_NTASKS="8",
        SLURM_JOB_NUM_NODES="1",
        SLURM_LOCALID=str(rank),
        RUNTIME="8399",
        PARENT="parent-cueq-384-8051",
        TORCHINDUCTOR_COMPILE_THREADS="2",
        C=str(base),
        OF3_OBSERVE=str(root / "observations" / key),
    )
    _require(
        pair.KEYS == ("candidate-adds-original", "candidate-adds-fused")
        and key in pair.KEYS
        and rank in range(8)
        and all(env.get(k) == v for k, v in expected.items())
        and not any(env.get(k) for k in ("OF3_REPLAY", "OF3_OUTER_ONLY"))
        and folder.parent == base
        and not folder.is_symlink()
        and (base / "plan" / key).read_text().splitlines()[-1:] == [str(folder)]
        and path == Path((folder / "run").read_text().strip()) / "runner.yaml"
        and path.parent == base / "runs" / f"compare-turbo-768-{env['SLURM_JOB_ID']}"
        and Path(__file__).resolve() == tools / "stack_adds_pair_rank.py"
        and rerun.sha(Path(__file__)) == plan["adds_rank_sha256"]
        and rerun.sha(Path(adds_fast.__file__)) == plan["adds_fast_sha256"]
        and rerun.sha(Path(receive_rank.__file__)) == rerun.RECEIVE_RANK_SHA256
        and rerun.sha(Path(queue_thread.__file__)) == plan["receiver_sha256"]
        and plan["expected_calls"] == [rerun.PREP_CALL, rerun.CHUNK_CALL]
    )
    rerun.adds_files(tools, control=True)
    return folder, rank, MODES[pair.KEYS.index(key)]


def run(path, pilot_rank, metrics):
    from scripts.openbind.profiling import queue_thread, receive_rank

    folder, rank, mode = role(path)
    directory = folder / f"rank-{rank}"
    tracker = None
    rows = []

    class Metrics(metrics.UpdateMetrics):
        def on_train_start(self, trainer, pl_module):
            nonlocal tracker
            super().on_train_start(trainer, pl_module)
            # The pilot places UpdateMetrics ahead of the first dispatch counter.
            _require(tracker is None and trainer.global_step == 200)
            tracker = adds_fast.install(pl_module.model, mode, crop=768)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
            _require(
                tracker is not None
                and batch_idx == len(rows)
                and self.step == trainer.global_step == 201 + len(rows) <= 400
            )
            rows.append(dict(rank=rank, step=self.step, proof=tracker.receipt()))

    try:
        with patch.object(metrics, "UpdateMetrics", Metrics):
            receive_rank.run(
                path,
                rank,
                "candidate-receive",
                directory,
                metrics,
                pilot_rank,
                queue_thread,
            )
        _require(tracker is not None)
        tracker.close()
    finally:
        if tracker is not None:
            tracker.remove()
    validate(rows, rank, mode)
    with (directory / "adds-counts.json").open("x") as stream:
        json.dump(rows, stream, allow_nan=False)


def main(path):
    from scripts.openbind import metrics, pilot_rank

    run(path, pilot_rank, metrics)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
