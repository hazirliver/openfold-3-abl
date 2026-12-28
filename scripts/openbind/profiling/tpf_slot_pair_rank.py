"""Run the same ordered receiver for native or single-use attention replay."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import tpf_slot_timing as timing

MODES = ("original", "restore")
SUM = (
    "recycles",
    "no_grad",
    "forward",
    "restored",
    "copy_count",
    "native",
    "released",
    "memory_samples",
    "alloc_retries",
    "ooms",
    "early_stops",
)
MIN = ("min_free_bytes",)
MAX = ("retained_bytes", "peak_allocated_bytes", "peak_reserved_bytes")


def _require(ok):
    if not ok:
        raise ValueError("Invalid attention replay timing arm or coverage")


def validate(rows, rank):
    """Check all 200 restore receipts, including warmup, without importing torch."""
    _require(
        type(rank) is int
        and rank in range(8)
        and type(rows) is list
        and len(rows) == 200
    )
    proofs = []
    for step, row in enumerate(rows, 201):
        _require(
            type(row) is dict
            and row.keys() == {"rank", "step", "proof"}
            and type(row["rank"]) is type(row["step"]) is int
            and (row["rank"], row["step"]) == (rank, step)
        )
        proofs.append(timing.validate(row["proof"]))
    _require(len({p["total_bytes"] for p in proofs}) == 1)
    return dict(
        updates=len(proofs),
        **{k: sum(p[k] for p in proofs) for k in SUM},
        **{k: min(p[k] for p in proofs) for k in MIN},
        **{k: max(p[k] for p in proofs) for k in MAX},
    )


def role(path):
    from scripts.openbind.profiling import queue_thread, receive_rank, rerun
    from scripts.openbind.profiling import tpf_slot_pair as pair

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
        pair.KEYS == ("candidate-slot-original", "candidate-slot-restore")
        and plan["case"] == "tpf-slot-pair"
        and key in pair.KEYS
        and rank in range(8)
        and all(env.get(k) == v for k, v in expected.items())
        and not any(
            env.get(k) for k in ("OF3_REPLAY", "OF3_OUTER_ONLY", "OF3_TPF_JOINT")
        )
        and folder.parent == base
        and not folder.is_symlink()
        and (base / "plan" / key).read_text().splitlines()[-1:] == [str(folder)]
        and path == Path((folder / "run").read_text().strip()) / "runner.yaml"
        and path.parent == base / "runs" / f"compare-turbo-768-{env['SLURM_JOB_ID']}"
        and rerun.sha(Path(receive_rank.__file__)) == rerun.RECEIVE_RANK_SHA256
        and rerun.sha(Path(queue_thread.__file__)) == plan["receiver_sha256"]
        and plan["expected_calls"] == [rerun.PREP_CALL, rerun.CHUNK_CALL]
    )
    files = plan["slot_files"]
    loaded = {
        "tpf_slot_pair_rank.py": __file__,
        "tpf_slot_pair.py": pair.__file__,
        "tpf_slot_timing.py": timing.__file__,
        "tpf_slot_observer.py": timing.slots.__file__,
    }
    _require(
        loaded.keys() <= files.keys()
        and files["tpf_slot_pair_rank.py"] == plan["slot_rank_sha256"]
        and all(Path(p).resolve() == tools / name for name, p in loaded.items())
        and all(
            Path(name).name == name
            and (tools / name).is_file()
            and not (tools / name).is_symlink()
            and rerun.sha(tools / name) == digest
            for name, digest in files.items()
        )
    )
    return folder, rank, MODES[pair.KEYS.index(key)]


def run(path, pilot_rank, metrics):
    from scripts.openbind.profiling import queue_thread, receive_rank

    folder, rank, mode = role(path)
    directory = folder / f"rank-{rank}"

    def receive():
        receive_rank.run(
            path,
            rank,
            "candidate-receive",
            directory,
            metrics,
            pilot_rank,
            queue_thread,
        )

    if mode == "original":
        receive()
        return
    _require(mode == "restore")
    tracker = None
    rows = []

    def remove():
        nonlocal tracker
        if tracker is not None:
            tracker.remove()
            tracker = None

    class Metrics(metrics.UpdateMetrics):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            nonlocal tracker
            _require(
                len(rows) == batch_idx < 200
                and trainer.global_step == 200 + len(rows)
                and (tracker is None) == (batch_idx == 0)
            )
            super().on_train_batch_start(trainer, pl_module, batch, batch_idx)
            if tracker is None:
                tracker = timing.install(pl_module.model, crop=768)
            tracker.start_step(201 + batch_idx)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            _require(
                tracker is not None
                and len(self.microbatches) == 1
                and len(rows) == batch_idx
                and trainer.global_step == 201 + batch_idx
            )
            draw = self.microbatches[0]
            # Finish inside the measured update, before the base callback
            # records the boundary and releases the batch metadata.
            proof = tracker.finish_step(trainer.global_step)
            _require(
                draw["batch_idx"] == batch_idx
                and draw["tokens"] == 768
                and type(draw["recycles"]) is int
                and draw["recycles"] == proof["recycles"]
            )
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
            _require(self.step == trainer.global_step)
            rows.append(dict(rank=rank, step=self.step, proof=proof))

        def on_exception(self, trainer, pl_module, exception):
            remove()
            super().on_exception(trainer, pl_module, exception)

    try:
        with patch.object(metrics, "UpdateMetrics", Metrics):
            receive()
    finally:
        remove()
    validate(rows, rank)
    with (directory / "slot-counts.json").open("x") as stream:
        json.dump(rows, stream, allow_nan=False)


if __name__ == "__main__":
    from scripts.openbind import metrics, pilot_rank

    run(Path(sys.argv[1]), pilot_rank, metrics)
