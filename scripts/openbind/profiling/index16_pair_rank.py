"""Count the rank-zero index calls on two 16-rank runs with background delivery."""

import os
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index16_pair as pair
from scripts.openbind.profiling import queue_thread, receive_rank

rerun = pair.rerun
# Fixed first draw under the 8432 audit, verified against stock in 9887.
FIRST_CALLS = 20


def role(path):
    env = os.environ
    root, attempt = Path(env["PAIR_ROOT"]), Path(env["ATTEMPT"])
    pair.validate_plan(pair.read(root / "plan.json"))
    key, rank = env["RUN_KEY"], int(env["SLURM_PROCID"])
    base = root / pair.side(key)
    tools = base / "src" / pair.TOOLS
    pair.check_files(tools)
    expected = dict(
        MODE="off",
        STOP="400",
        ARM="turbo",
        OF3_TRIANGLE_BACKEND="turbo",
        OF3_NODES="2",
        OF3_PER_NODE="8",
        OF3_TRAIN_SEED="42",
        OF3_AUDIT_RANKS="16",
        SLURM_NTASKS="16",
        SLURM_JOB_NUM_NODES="2",
        SLURM_LOCALID=str(rank % 8),
        SLURM_NODEID=str(rank // 8),
        RUNTIME="8399",
        PARENT="parent-native-384-8433",
        TORCHINDUCTOR_COMPILE_THREADS="2",
        C=str(base),
        OF3_OBSERVE=str(root / "observations" / key),
    )
    pair.require(
        key in pair.KEYS
        and rank in pair.RANKS
        and all(env.get(k) == v for k, v in expected.items())
        and not any(env.get(k) for k in ("OF3_REPLAY", "OF3_OUTER_ONLY"))
        and attempt == pair.compare_runs.attempt(root, base.name, key)
        and attempt == attempt.resolve()
        and path == pair.compare_runs.run_path(attempt) / "runner.yaml"
        and path.parent == base / "runs" / f"compare-turbo-768-{env['SLURM_JOB_ID']}"
        and Path(__file__).resolve() == tools / pair.ENTRY
        and Path(receive_rank.__file__).resolve() == tools / "receive_rank.py"
        and Path(queue_thread.__file__).resolve() == tools / "queue_thread.py",
        "Unexpected 16-rank indexing role",
    )
    return attempt, rank, key == pair.KEYS[1]


def run(path, pilot_rank, metrics, dispatch):
    folder, rank, indexed = role(path)

    class Counts(dispatch.DispatchCounts):
        def on_train_start(self, trainer, pl_module):
            super().on_train_start(trainer, pl_module)
            module, target = rerun.CLIP_CALL.split(":")
            owner, name = target.split(".")
            manager = getattr(import_module(module), owner)
            module, helper = rerun.INDEX_CALL.split(":")
            source = import_module(module)
            pair.require(
                self.chunk_observer is not None
                and not self.chunk_smoke
                and not self.compiled
                and trainer.is_global_zero == (rank == 0)
                and type(pl_module.grad_manager) is manager
                and not hasattr(manager, name)
                and not hasattr(pl_module.grad_manager, name)
                and hasattr(source, helper) == indexed
                and (not indexed or callable(getattr(source, helper))),
                "Unexpected compiled, optimizer or indexing route",
            )
            if rank == 0:
                pair.require(
                    self.expected == [rerun.PREP_CALL, rerun.CHUNK_CALL]
                    and self.stack is not None,
                    "Unexpected first-batch dispatch",
                )
                if indexed:
                    # Use the normal counter's scope, teardown and dispatch.json.
                    self._instrument(source, helper, rerun.INDEX_CALL)
                    self.expected.append(rerun.INDEX_CALL)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if rank == 0 and batch_idx == 0:
                calls = self.counts.get(rerun.INDEX_CALL)
                pair.require(
                    self.stack is not None
                    and rerun.CLIP_CALL not in self.counts
                    and (
                        type(calls) is int and calls == FIRST_CALLS
                        if indexed
                        else rerun.INDEX_CALL not in self.counts
                    ),
                    "Unexpected first-batch indexing count",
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
