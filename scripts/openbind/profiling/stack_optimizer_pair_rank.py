"""Timed 768 optimizer pair with the same compiled loss and background receiver."""

import os
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import queue_thread, receive_rank
from scripts.openbind.profiling import stack_optimizer_pair as pair

rerun = pair.rerun


def role(path):
    env = os.environ
    root = Path(env["PAIR_ROOT"])
    plan = pair.graph.read(root / "plan.json")
    pair.validate_plan(plan)
    key = env["RUN_KEY"]
    side = pair.side(key)
    folder = Path(env["ATTEMPT"])
    rank = int(env["SLURM_PROCID"])
    tools = root / side / "src/scripts/openbind/profiling"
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
        C=str(root / side),
        OF3_OBSERVE=str(root / "observations" / key),
    )
    pair.require(
        rank in range(8)
        and all(env.get(k) == v for k, v in expected.items())
        and not any(env.get(k) for k in ("OF3_REPLAY", "OF3_OUTER_ONLY"))
        and folder.parent == root / side
        and not folder.is_symlink()
        and path == Path((folder / "run").read_text().strip()) / "runner.yaml"
        and path.parent
        == root / side / "runs" / f"compare-turbo-768-{env['SLURM_JOB_ID']}"
        and Path(__file__).resolve() == tools / "stack_optimizer_pair_rank.py"
        and rerun.sha(Path(__file__)) == plan["stack_optimizer_rank_sha256"]
        and rerun.sha(Path(receive_rank.__file__)) == rerun.RECEIVE_RANK_SHA256
        and rerun.sha(Path(queue_thread.__file__)) == plan["receiver_sha256"]
        and plan["expected_calls"] == [rerun.PREP_CALL, rerun.CHUNK_CALL],
        "Unexpected timed optimizer worker",
    )
    return folder, rank, side == "candidate"


def run(path, pilot_rank, metrics, dispatch):
    folder, rank, batched = role(path)

    class Counts(dispatch.DispatchCounts):
        def on_train_start(self, trainer, pl_module):
            super().on_train_start(trainer, pl_module)
            module, target = rerun.CLIP_CALL.split(":")
            owner, name = target.split(".")
            manager = getattr(import_module(module), owner)
            pair.require(
                self.chunk_observer is not None
                and not self.chunk_smoke
                and not self.compiled
                and trainer.is_global_zero == (rank == 0)
                and type(pl_module.grad_manager) is manager
                and hasattr(manager, name) == batched
                and (not batched or callable(getattr(manager, name)))
                and hasattr(pl_module.grad_manager, name) == batched,
                "Unexpected compiled or optimizer route",
            )
            if rank == 0:
                pair.require(
                    self.expected == [rerun.PREP_CALL, rerun.CHUNK_CALL]
                    and self.stack is not None,
                    "Unexpected first-batch dispatch",
                )
                if batched:
                    # Use the normal counter's scope, teardown and dispatch.json.
                    self._instrument(manager, name, rerun.CLIP_CALL)
                    self.expected.append(rerun.CLIP_CALL)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if rank == 0 and batch_idx == 0:
                calls = self.counts.get(rerun.CLIP_CALL)
                pair.require(
                    self.stack is not None
                    and (
                        type(calls) is int and calls == 1
                        if batched
                        else rerun.CLIP_CALL not in self.counts
                    ),
                    "Unexpected first-batch rescale count",
                )
            return super().on_train_batch_end(
                trainer, pl_module, outputs, batch, batch_idx
            )

    with patch.object(dispatch, "DispatchCounts", Counts):
        receive_rank.run(
            path,
            rank,
            "candidate-receive",
            folder / f"rank-{rank}",
            metrics,
            pilot_rank,
            queue_thread,
        )


if __name__ == "__main__":
    from scripts.openbind import dispatch, metrics, pilot_rank

    run(Path(sys.argv[1]), pilot_rank, metrics, dispatch)
