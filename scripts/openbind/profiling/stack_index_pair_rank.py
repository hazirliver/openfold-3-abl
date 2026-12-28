"""Timed 768 ordered-index screen. Both arms use the same background receiver."""

import os
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import queue_thread, receive_rank, rerun
from scripts.openbind.profiling import stack_index_pair as pair


def role(path):
    env = os.environ
    root = Path(env["PAIR_ROOT"])
    plan = pair.graph.read(root / "plan.json")
    pair.validate_plan(plan)
    side = pair.side(env["RUN_KEY"])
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
        OF3_OBSERVE=str(root / "observations" / env["RUN_KEY"]),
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
        and Path(__file__).resolve() == tools / "stack_index_pair_rank.py"
        and rerun.sha(Path(__file__)) == plan["stack_index_rank_sha256"]
        and rerun.sha(Path(receive_rank.__file__)) == rerun.RECEIVE_RANK_SHA256
        and rerun.sha(Path(queue_thread.__file__)) == plan["receiver_sha256"],
        "Unexpected timed index worker",
    )
    return folder, rank, side == "candidate"


def run(path, pilot_rank, metrics, dispatch):
    folder, rank, indexed = role(path)

    class Counts(dispatch.DispatchCounts):
        def on_train_start(self, trainer, pl_module):
            super().on_train_start(trainer, pl_module)
            module, name = rerun.INDEX_CALL.split(":")
            source = import_module(module)
            pair.require(
                self.chunk_observer is not None
                and not self.chunk_smoke
                and not self.compiled
                and hasattr(source, name) == indexed,
                "Unexpected compiled or indexing route",
            )
            if trainer.is_global_zero and indexed:
                # The standard first-batch observer owns teardown and the receipt.
                self._instrument(source, name, rerun.INDEX_CALL)
                self.expected.append(rerun.INDEX_CALL)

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
