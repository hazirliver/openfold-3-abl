"""Time ordered FP32 additions on two eight-GPU nodes with background delivery."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import adds_fast

MODES = ("original", "fused")


def validate(rows, rank, mode):
    """Check all rank-local branch counts without loading the staged callbacks."""
    if not (
        type(rank) is int
        and rank in range(16)
        and type(mode) is str
        and mode in MODES
        and type(rows) is list
        and len(rows) == 200
    ):
        raise ValueError("Invalid 16-rank addition timing window")
    totals = dict.fromkeys(("forward", "recompute", *adds_fast.MODES), 0)
    for step, row in enumerate(rows, 201):
        if not (
            type(row) is dict
            and row.keys() == {"rank", "step", "proof"}
            and type(row["rank"]) is type(row["step"]) is int
            and (row["rank"], row["step"]) == (rank, step)
        ):
            raise ValueError("Mismatched addition rank or step")
        proof = adds_fast.validate(row["proof"], mode)
        for key in totals:
            totals[key] += proof[key]
    return dict(updates=len(rows), **totals)


def role(path):
    from scripts.openbind.profiling import adds16_pair as pair
    from scripts.openbind.profiling import queue_thread, receive_rank

    env = os.environ
    root, attempt = Path(env["PAIR_ROOT"]), Path(env["ATTEMPT"])
    plan = pair.read(root / "plan.json")
    pair.validate_plan(plan)
    key, rank = env["RUN_KEY"], int(env["SLURM_PROCID"])
    base = root / "candidate"
    tools = base / "src/scripts/openbind/profiling"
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
        SLURM_PROCID=str(rank),
        SLURM_LOCALID=str(rank % 8),
        SLURM_NODEID=str(rank // 8),
        RUNTIME="8399",
        PARENT="parent-native-384-8433",
        TORCHINDUCTOR_COMPILE_THREADS="2",
        C=str(base),
        OF3_OBSERVE=str(root / "observations" / key),
    )
    pair.require(
        pair.KEYS == ("candidate-scale-original", "candidate-scale-fused")
        and key in pair.KEYS
        and rank in pair.RANKS
        and plan["expected_calls"] == [pair.rerun.PREP_CALL, pair.rerun.CHUNK_CALL]
        and "receiver_loop" not in plan
        and all(env.get(k) == v for k, v in expected.items())
        and not any(env.get(k) for k in ("OF3_REPLAY", "OF3_OUTER_ONLY"))
        and attempt == pair.compare_runs.attempt(root, "candidate", key)
        and attempt == attempt.resolve()
        and path == pair.compare_runs.run_path(attempt) / "runner.yaml"
        and path.parent == base / "runs" / f"compare-turbo-768-{env['SLURM_JOB_ID']}"
        and Path(__file__).resolve() == tools / pair.ENTRY
        and Path(adds_fast.__file__).resolve() == tools / "adds_fast.py"
        and Path(receive_rank.__file__).resolve() == tools / "receive_rank.py"
        and Path(queue_thread.__file__).resolve() == tools / "queue_thread.py",
        "Unexpected 16-rank addition timing role",
    )
    return attempt, rank, MODES[pair.KEYS.index(key)]


def run(path, pilot_rank, metrics):
    # The staged alias is the unchanged single-node worker. Keep its installation
    # order, timing hooks, cleanup and exclusive writes on both delivery arms.
    from scripts.openbind.profiling import adds16_callbacks as callbacks

    if (
        Path(callbacks.__file__).resolve()
        != Path(__file__).resolve().with_name("adds16_callbacks.py")
        or callbacks.adds_fast is not adds_fast
    ):
        raise ValueError("Unexpected addition callback source")
    with patch.multiple(callbacks, role=role, validate=validate):
        callbacks.run(path, pilot_rank, metrics)


if __name__ == "__main__":
    from scripts.openbind import metrics, pilot_rank

    run(Path(sys.argv[1]), pilot_rank, metrics)
