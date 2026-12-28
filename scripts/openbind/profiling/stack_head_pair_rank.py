"""Receiver timing for the original and direct-store BF16 Q/K/V layouts.

Patch each _prep_qkv once before DispatchCounts installs its first-batch
wrappers. Both arms verify the same phase, site and upstream metadata.
No tensor snapshots, numerical comparisons, timers or synchronizations.
"""

import json
import os
import sys
from contextlib import ExitStack
from functools import partial, wraps
from pathlib import Path
from unittest.mock import patch

MODES = ("original", "direct")
FAMILIES = ("msa",) * 8 + ("trunk",) * 96 + ("confidence",) * 8
FIELDS = (
    "recycles",
    "no_grad",
    "forward",
    "recompute",
    "msa",
    "trunk",
    "original",
    "direct",
    "confidence_fp32",
    "swapped",
    "head_major",
    "dense_upstream",
)


def _require(ok):
    if not ok:
        raise ValueError("Invalid head projection timing arm or coverage")


def _counts(mode, r):
    _require(mode in MODES and type(r) is int and r in range(4))
    passes = r + 2
    original = 104 * passes if mode == "original" else 0
    direct = 104 * passes - original
    return dict(
        recycles=r,
        no_grad=r * 104,
        forward=104,
        recompute=104,
        msa=8 * passes,
        trunk=96 * passes,
        original=original,
        direct=direct,
        confidence_fp32=16,
        swapped=3 * original,
        head_major=3 * direct,
        dense_upstream=312,
    )


def validate(rows, rank, mode):
    """Reconcile every update locally or from a standard-library reader."""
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
            and row["rank"] == rank
            and row["step"] == step
        )
        proof = row["proof"]
        _require(
            type(proof) is dict
            and all(type(v) is int for v in proof.values())
            and proof == _counts(mode, proof.get("recycles"))
        )
        for key in totals:
            totals[key] += proof[key]
    return dict(updates=len(rows), **totals)


class _Timing:
    def __init__(self, mode, guard, device, n):
        import torch

        _require(mode in MODES)
        self.torch, self.guard, self.mode, self.device = torch, guard, mode, device
        self.dense = (n * n * 128, n * 128, n * 32, 32, 1)
        self.swapped = (n * n * 128, n * 128, 32, 128, 1)
        self.shape = (1, n, 4, n, 32)
        self.hooks = ExitStack()
        self.handles = []
        self.updates = 0
        self.active = True
        self.reset()

    def reset(self):
        self.routes = dict(stock=0, direct=0)
        # One counter per phase and a three-bit gradient mask per site.
        self.visits = [[0, 0, 0, 0] for _ in FAMILIES]
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def incoming(self, site, bit, dy):
        v = self.visits[site]
        torch = self.torch
        _require(
            self.active
            and v[1] == v[2] == 1
            and not v[3] & bit
            and not torch.is_grad_enabled()
            and torch._C._current_graph_task_id() >= 0
            and dy.shape == self.shape
            and dy.dtype == torch.bfloat16
            and dy.device == self.device
            and dy.is_contiguous()
            and dy.storage_offset() == 0
            and not dy.requires_grad
            and not dy.is_neg()
        )
        v[3] |= bit

    def bind(self, site, family, mha):
        torch = self.torch
        stock = mha._prep_qkv
        original = self.mode == "original"
        confidence = family == "confidence"
        dtype = torch.float32 if confidence else torch.bfloat16
        stride = self.swapped if confidence or original else self.dense
        callbacks = tuple(partial(self.incoming, site, bit) for bit in (1, 2, 4))

        @wraps(stock)
        def timed(q_x, kv_x, apply_scale=True):
            grad = torch.is_grad_enabled()
            replay = torch._C._current_graph_task_id() >= 0
            v = self.visits[site]
            _require(
                self.active
                and mha.training
                and q_x is kv_x
                and apply_scale is False
                and q_x.device == self.device
                and q_x.dtype == dtype
            )
            if not grad:
                _require(not confidence and not replay and not v[1] and v[0] < 3)
                phase = 0
            else:
                phase = 2 if replay else 1
                _require(not v[phase] and v[1] == int(replay))
            if original:
                _require(confidence or self.guard.eligible(mha, q_x, kv_x, apply_scale))
                self.routes["stock"] += 1
                result = stock(q_x, kv_x, apply_scale=apply_scale)
            else:
                result = self.guard.route(
                    family, mha, stock, self.routes, q_x, kv_x, apply_scale
                )
            _require(
                len(result) == 3
                and all(
                    t.shape == self.shape
                    and t.dtype == dtype
                    and t.device == self.device
                    and t.stride() == stride
                    and t.storage_offset() == 0
                    and t.requires_grad == grad
                    for t in result
                )
            )
            v[phase] += 1
            if phase == 1 and not confidence:
                # RemovableHandle owns a weak reference only. Release all of
                # them after this backward, including on the abort path.
                for t, cb in zip(result, callbacks, strict=True):
                    self.handles.append(t.register_hook(cb))
            return result

        self.hooks.enter_context(patch.object(mha, "_prep_qkv", timed))

    def receipt(self, recycles):
        expected = _counts(self.mode, recycles)
        active = [recycles, 1, 1, 7]
        _require(
            self.active
            and self.updates < 200
            and all(v == active for v in self.visits[:104])
            and all(v == [0, 1, 1, 0] for v in self.visits[104:])
            and len(self.handles) == expected["dense_upstream"]
            and self.routes
            == dict(stock=expected["original"] + 16, direct=expected["direct"])
        )
        self.reset()
        self.updates += 1
        return expected

    def remove(self):
        self.active = False
        self.hooks.close()
        self.reset()

    def close(self):
        try:
            _require(
                self.active
                and self.updates == 200
                and not self.handles
                and not any(self.routes.values())
                and not any(any(v) for v in self.visits)
            )
        finally:
            self.remove()


def install(model, mode):
    import torch

    from scripts.openbind.profiling import head_eligibility as guard

    sites = guard.sites(model, crop=768)
    _require(tuple(f for f, _ in sites) == FAMILIES)
    tracker = _Timing(
        mode, guard, torch.device("cuda", torch.cuda.current_device()), 768
    )
    try:
        for i, (family, mha) in enumerate(sites):
            tracker.bind(i, family, mha)
    except BaseException:
        tracker.remove()
        raise
    return tracker


def role(path):
    from scripts.openbind.profiling import queue_thread, receive_rank, rerun
    from scripts.openbind.profiling import stack_head_pair as pair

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
        pair.KEYS == ("candidate-head-original", "candidate-head-direct")
        and key in pair.KEYS
        and rank in range(8)
        and all(env.get(k) == v for k, v in expected.items())
        and not any(env.get(k) for k in ("OF3_REPLAY", "OF3_OUTER_ONLY"))
        and folder.parent == base
        and not folder.is_symlink()
        and (base / "plan" / key).read_text().splitlines()[-1:] == [str(folder)]
        and path == Path((folder / "run").read_text().strip()) / "runner.yaml"
        and path.parent == base / "runs" / f"compare-turbo-768-{env['SLURM_JOB_ID']}"
        and Path(__file__).resolve() == tools / "stack_head_pair_rank.py"
        and rerun.sha(Path(__file__)) == plan["head_rank_sha256"]
        and rerun.sha(Path(receive_rank.__file__)) == rerun.RECEIVE_RANK_SHA256
        and rerun.sha(Path(queue_thread.__file__)) == plan["receiver_sha256"]
        and plan["expected_calls"] == [rerun.PREP_CALL, rerun.CHUNK_CALL]
    )
    rerun.head_files(tools, True)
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
            tracker = install(pl_module.model, mode)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            _require(tracker is not None and len(self.microbatches) == 1)
            draw = self.microbatches[0]
            _require(
                draw["batch_idx"] == batch_idx
                and draw["tokens"] == 768
                and type(draw["recycles"]) is int
                and draw["recycles"] in range(4)
            )
            receipt = tracker.receipt(draw["recycles"])
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
            _require(
                tracker is not None
                and batch_idx == len(rows)
                and self.step == trainer.global_step == 201 + len(rows) <= 400
            )
            rows.append(dict(rank=rank, step=self.step, proof=receipt))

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
    with (directory / "head-counts.json").open("x") as stream:
        json.dump(rows, stream, allow_nan=False)


def main(path):
    from scripts.openbind import metrics, pilot_rank

    run(path, pilot_rank, metrics)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
