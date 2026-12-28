"""Stage-only launcher for a matched pair of 16-rank 768 delivery runs."""

import os
import sys
from pathlib import Path

from scripts.openbind.profiling import queue_thread, receive_rank
from scripts.openbind.profiling import stack16_delivery as pair


def role(path):
    env = os.environ
    root, attempt = Path(env["PAIR_ROOT"]), Path(env["ATTEMPT"])
    pair.validate_plan(pair.read(root / "plan.json"))
    key, rank = env["RUN_KEY"], int(env["SLURM_PROCID"])
    tools = root / "candidate/src/scripts/openbind/profiling"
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
        C=str(root / "candidate"),
        OF3_OBSERVE=str(root / "observations" / key),
    )
    pair.require(
        key in pair.KEYS
        and rank in pair.RANKS
        and all(env.get(k) == v for k, v in expected.items())
        and not any(env.get(k) for k in ("OF3_REPLAY", "OF3_OUTER_ONLY"))
        and attempt == pair.compare_runs.attempt(root, "candidate", key)
        and attempt == attempt.resolve()
        and path == pair.compare_runs.run_path(attempt) / "runner.yaml"
        and path.parent
        == root / "candidate/runs" / f"compare-turbo-768-{env['SLURM_JOB_ID']}"
        and Path(__file__).resolve() == tools / pair.ENTRY
        and Path(receive_rank.__file__).resolve() == tools / "receive_rank.py"
        and Path(queue_thread.__file__).resolve() == tools / "queue_thread.py",
        "Unexpected 16-rank delivery role",
    )
    return attempt, rank, ("candidate-sync", "candidate-receive")[pair.KEYS.index(key)]


def run(path, pilot_rank, metrics):
    attempt, rank, key = role(path)
    receive_rank.run(
        path, rank, key, attempt / f"rank-{rank}", metrics, pilot_rank, queue_thread
    )


if __name__ == "__main__":
    from scripts.openbind import metrics, pilot_rank

    run(Path(sys.argv[1]), pilot_rank, metrics)
