"""Run one original or joint-tile 768 timing arm with the usual receiver."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

if __package__ or __name__ == "__main__":
    from scripts.openbind.profiling import tpf_joint_timing as timing
else:
    import tpf_joint_timing as timing

MODES = ("original", "tiles")
FIELDS = (
    "recycles",
    "forward",
    "backward",
    "stock16_forward",
    "stock16_backward",
    "joint_forward",
    "joint_backward",
)


def _require(ok):
    if not ok:
        raise ValueError("Invalid joint timing arm or coverage")


def validate(rows, rank, mode):
    """Validate each rank-local dispatch receipt, including all warmup draws."""
    _require(
        type(rank) is int
        and rank in range(8)
        and type(mode) is str
        and mode in MODES
        and type(rows) is list
        and len(rows) == 200
    )
    totals = dict.fromkeys(FIELDS, 0)
    for step, row in enumerate(rows, 201):
        _require(
            type(row) is dict
            and row.keys() == {"rank", "step", "proof"}
            and type(row["rank"]) is type(row["step"]) is int
            and (row["rank"], row["step"]) == (rank, step)
        )
        proof = timing.validate(row["proof"], joint=mode == "tiles")
        for key in totals:
            totals[key] += proof[key]
    return dict(updates=len(rows), **totals)


def role(path):
    from scripts.openbind.profiling import queue_thread, receive_rank, rerun
    from scripts.openbind.profiling import stack_joint_pair as pair
    from scripts.openbind.profiling import tpf_joint_build as build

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
        pair.KEYS == ("candidate-joint-original", "candidate-joint-tiles")
        and key in pair.KEYS
        and plan["case"] == "stack-joint-pair"
        and rank in range(8)
        and all(env.get(k) == v for k, v in expected.items())
        and not any(env.get(k) for k in ("OF3_REPLAY", "OF3_OUTER_ONLY"))
        and folder.parent == base
        and not folder.is_symlink()
        and (base / "plan" / key).read_text().splitlines()[-1:] == [str(folder)]
        and path == Path((folder / "run").read_text().strip()) / "runner.yaml"
        and path.parent == base / "runs" / f"compare-turbo-768-{env['SLURM_JOB_ID']}"
        and Path(__file__).resolve() == tools / "stack_joint_pair_rank.py"
        and rerun.sha(Path(__file__)) == plan["joint_rank_sha256"]
        and rerun.sha(Path(timing.__file__))
        == plan["joint_timing_sha256"]
        == rerun.sha(tools / "tpf_joint_timing.py")
        and rerun.sha(Path(receive_rank.__file__)) == rerun.RECEIVE_RANK_SHA256
        and rerun.sha(Path(queue_thread.__file__)) == plan["receiver_sha256"]
        and plan["expected_calls"] == [rerun.PREP_CALL, rerun.CHUNK_CALL]
        and plan["tpf_joint_sha256"] == rerun.TPF_JOINT_BUNDLE
        and plan["tpf_joint_text"] == rerun.TPF_JOINT_TEXT
        and env.get("OF3_TPF_JOINT")
    )
    rerun.tpf_joint_files(tools)
    # Bind the attempt's public evidence to the scratch pair. The shared
    # installer verifies each private ELF and its permissions before import.
    public = folder / "joint-build.json"
    private = build._private(None) / "build.json"
    _require(all(p.is_file() and not p.is_symlink() for p in (public, private)))
    receipt = build.validate(json.loads(public.read_bytes()), plan["tpf_joint_text"])
    _require(json.loads(private.read_bytes())["receipt"] == receipt)
    return folder, rank, MODES[pair.KEYS.index(key)]


def run(path, pilot_rank, metrics):
    from scripts.openbind.profiling import queue_thread, receive_rank

    folder, rank, mode = role(path)
    directory = folder / f"rank-{rank}"
    rows = []
    tracker = None

    def abort():
        nonlocal tracker
        if tracker is not None:
            tracker.remove()
            tracker = None

    class Metrics(metrics.UpdateMetrics):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            nonlocal tracker
            _require(
                tracker is None
                and len(rows) == batch_idx < 200
                and trainer.global_step == 200 + len(rows)
            )
            super().on_train_batch_start(trainer, pl_module, batch, batch_idx)
            tracker = timing.install(pl_module.model, crop=768, joint=mode == "tiles")

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            nonlocal tracker
            _require(tracker is not None and len(self.microbatches) == 1)
            draw = self.microbatches[0]
            proof = tracker.close()
            tracker = None
            _require(
                draw["batch_idx"] == batch_idx == len(rows)
                and draw["tokens"] == 768
                and type(draw["recycles"]) is int
                and draw["recycles"] == proof["recycles"]
            )
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
            _require(self.step == trainer.global_step == 201 + len(rows) <= 400)
            rows.append(dict(rank=rank, step=self.step, proof=proof))

        def on_exception(self, trainer, pl_module, exception):
            abort()
            super().on_exception(trainer, pl_module, exception)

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
        _require(tracker is None)
    finally:
        abort()
    validate(rows, rank, mode)
    with (directory / "joint-counts.json").open("x") as stream:
        json.dump(rows, stream, allow_nan=False)


def main(path):
    from scripts.openbind import metrics, pilot_rank

    run(path, pilot_rank, metrics)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
