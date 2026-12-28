"""Training worker hook for the isolated clean ZIP comparison only."""

import json
import os
import re
from contextlib import contextmanager
from functools import partial, wraps
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import zip_replay


def _require(ok):
    if not ok:
        raise ValueError("Unexpected clean ZIP worker configuration")


def _config(path):
    """Cross-check the side and active attempt independently on each rank."""
    env = os.environ
    root = Path(env["PAIR_ROOT"])
    campaign = Path(env["C"])
    side = campaign.name
    attempt = Path(env["ATTEMPT"])
    key = env["RUN_KEY"]
    rank = int(env["SLURM_PROCID"])
    job = env["SLURM_JOB_ID"]
    _require(
        root.is_absolute()
        and side in ("baseline", "candidate")
        and campaign == root / side
        and not campaign.is_symlink()
        and Path(__file__).resolve().parents[3] == (campaign / "src").resolve()
        and attempt.parent == campaign
        and not attempt.is_symlink()
        and re.fullmatch(r"cueq-384-off\.[A-Za-z0-9]{8}", attempt.name)
        and re.fullmatch(r"clean-[123]", key)
        and re.fullmatch(r"[1-9][0-9]*", job)
        and path == campaign / "runs" / f"compare-cueq-384-{job}" / "runner.yaml"
        and rank == int(env["SLURM_LOCALID"]) in zip_replay.RANKS
        and env["SLURM_NTASKS"] == "8"
        and env["SLURM_JOB_NUM_NODES"] == "1"
        and env["OF3_TRIANGLE_BACKEND"] == "cueq"
        and env["OF3_SHARED_GRAPH_LOOP"] == "1"
        and env["OF3_TRAIN_SEED"] == "42"
        and env["RUNTIME"] == "8399"
        and env["MODE"] == "off"
        and env["STOP"] == "400"
    )
    plan = json.loads((root / "plan.json").read_bytes())
    ledger = (campaign / "plan" / key).read_text().splitlines()
    _require(
        plan.get("zip_stream") is True
        and plan.get("shared_graph_loop") is True
        and plan.get("shared_readinto") is True
        and plan.get("case") == "S01"
        and plan.get("backend") == "cueq"
        and plan.get("crop") == 384
        and plan.get("nodes") == 1
        and plan.get("per_node") == 8
        and plan.get("train_seed") == 42
        and plan.get("turbo_runtime") == 8399
        and plan["jobs"].count([side, key, "off"]) == 1
        and ledger
        and ledger[-1] == str(attempt)
        and (attempt / "config").read_text().split()
        == ["cueq", "384", "off", "232", "238", "400", "0"]
        and (attempt / "run").read_text().strip() == str(path.parent)
    )
    return attempt, side, rank


@contextmanager
def training(path):
    """Attach the picklable partial before Lightning creates its first iterator."""
    from openfold3.core.data.framework.data_module import DataModule

    attempt, side, rank = _config(path)
    receipts = attempt / "zip-stream"
    rss = attempt / "zip-rss"
    for folder in (receipts, rss):
        folder.mkdir(mode=0o700, exist_ok=True)
        _require(not folder.is_symlink())
    expected = [rss / f"{side}-{rank}.json"] + [
        receipts / f"{side}-{rank}-{n}.json" for n in (20, 44, 200)
    ]
    _require(all(not p.exists() and not p.is_symlink() for p in expected))
    started = False
    original = DataModule.train_dataloader

    @wraps(original)
    def train_dataloader(data):
        nonlocal started
        _require(
            not started
            and data.global_rank == rank
            and data.world_size == 8
            and data.data_seed == 42
            and data.epoch_len == 1600
        )
        loader = original(data)
        _require(
            loader.num_workers == loader.batch_size == 1
            and loader.prefetch_factor == 8
            and not loader.persistent_workers
            and loader.in_order
            and loader.multiprocessing_context.get_start_method() == "forkserver"
            and loader.generator is not None
            and callable(loader.worker_init_fn)
        )
        loader.worker_init_fn = partial(
            zip_replay.install,
            original=loader.worker_init_fn,
            folder=receipts,
            rss_folder=rss,
            side=side,
            rank=rank,
            stop=200,
        )
        started = True
        return loader

    with patch.object(DataModule, "train_dataloader", train_dataloader):
        yield
    _require(started and all(p.is_file() and not p.is_symlink() for p in expected))
