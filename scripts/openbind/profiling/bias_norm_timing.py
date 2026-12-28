"""Time stock or direct LayerNorm at the 48 trunk attention bias inputs.

Only the selected route runs. Each layer has a distinct visit counter and a
hook on its training output. Hooks check the incoming gradient's metadata
without copying, reducing or retaining activation tensors.
"""

import hashlib
from contextlib import ExitStack
from functools import partial, wraps
from pathlib import Path
from unittest.mock import patch

MODES = ("original", "direct")
FIELDS = ("recycles", "no_grad", "forward", "recompute", "backward", *MODES)
SITES = 48
NORM = "7f2e0adcfc7471e588d3d8a4e6899c3f69a07528f3610709373f3188fd484ec8"
BF16 = "199808ca39f00dfc8b15c32b65bf154ee0a8d84cd3916ba10460af82d849acd2"
PAIR = "cdb66c9553ef42b93835dec92f3e6dcf711dbf139a5a59aa1f2561216435af9f"
ATTENTION = "f5047e2841ec7088d939eb63c436649ef78130f8ba17ee64f7808466b9016e2e"
STOCK = "e39b9599c1711a232b7a52767732920e45e069dc37850192090c1f59440b3d79"


def _require(ok):
    if not ok:
        raise ValueError("Unexpected attention bias normalization route or coverage")


def _counts(mode, recycles):
    _require(
        type(mode) is str
        and mode in MODES
        and type(recycles) is int
        and recycles in range(4)
    )
    calls = SITES * (recycles + 2)
    return dict(
        recycles=recycles,
        no_grad=SITES * recycles,
        forward=SITES,
        recompute=SITES,
        backward=SITES,
        original=calls if mode == "original" else 0,
        direct=calls if mode == "direct" else 0,
    )


def validate(rows, rank, mode):
    """Reconcile all 200 step receipts with the required phase and route counts."""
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
        entry = row["proof"]
        _require(
            type(entry) is dict
            and all(type(v) is int for v in entry.values())
            and entry == _counts(mode, entry.get("recycles"))
        )
        for field in FIELDS:
            totals[field] += entry[field]
    return dict(updates=len(rows), **totals)


class _Timing:
    def __init__(self, mode, direct, device, n):
        import torch

        _require(type(mode) is str and mode in MODES)
        self.torch, self.mode, self.direct, self.device = torch, mode, direct, device
        self.shape = (1, n, n, 128)
        self.hooks = ExitStack()
        self.handles = []
        self.updates = 0
        self.active = True
        self.reset()

    def reset(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.routes = dict.fromkeys(MODES, 0)
        # Per site, in order: no-grad recycle, forward, recompute, backward.
        self.visits = [[0, 0, 0, 0] for _ in range(SITES)]

    def incoming(self, site, dy):
        torch = self.torch
        visits = self.visits[site]
        _require(
            self.active
            and visits[1] == 1
            and visits[3] == 0
            and not torch.is_grad_enabled()
            and torch._C._current_graph_task_id() >= 0
            and dy.shape == self.shape
            and dy.dtype == torch.bfloat16
            and dy.device == self.device
            and dy.is_contiguous()
            and not dy.requires_grad
        )
        visits[3] += 1
        # Returning None leaves the gradient untouched.

    def bind(self, site, norm):
        torch = self.torch
        stock = norm.forward
        _require(getattr(stock, "__func__", None) is type(norm).forward)
        original = self.mode == "original"
        incoming = partial(self.incoming, site)

        @wraps(stock)
        def timed(x):
            grad = torch.is_grad_enabled()
            replay = torch._C._current_graph_task_id() >= 0
            v = self.visits[site]
            w, b = norm.weight, norm.bias
            _require(
                self.active
                and norm.training
                and norm.eps == 1e-5
                and x.shape == self.shape
                and x.dtype == torch.bfloat16
                and x.device == self.device
                and x.is_contiguous()
                and w.shape == b.shape == (128,)
                and w.dtype == b.dtype == torch.float32
                and w.device == b.device == self.device
                and w.requires_grad
                and b.requires_grad
                and w.is_contiguous()
                and b.is_contiguous()
            )
            if grad:
                phase = 2 if replay else 1
                _require(x.requires_grad and not v[phase] and v[1] == int(replay))
            else:
                phase = 0
                _require(not replay and not v[1] and v[0] < 3)
            if original:
                y = stock(x)
                self.routes["original"] += 1
            else:
                y = self.direct(x, w, b, norm.eps)
                self.routes["direct"] += 1
            _require(
                y.shape == self.shape
                and y.dtype == torch.bfloat16
                and y.device == self.device
                and y.is_contiguous()
                and x.data_ptr() != y.data_ptr()
                and y.requires_grad == grad
            )
            v[phase] += 1
            if phase == 1:
                self.handles.append(y.register_hook(incoming))
            return y

        self.hooks.enter_context(patch.object(norm, "forward", timed))

    def receipt(self, recycles):
        expected = _counts(self.mode, recycles)
        required = [recycles, 1, 1, 1]
        _require(
            self.active
            and self.updates < 200
            and len(self.handles) == SITES
            and all(v == required for v in self.visits)
            and all(self.routes[m] == expected[m] for m in MODES)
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

    from openfold3.core.model.latent import pairformer
    from openfold3.core.model.layers import attention_pair_bias
    from openfold3.core.model.primitives import normalization
    from scripts.openbind.profiling import pair_norm_bf16, pair_norm_grad

    for module, digest in (
        (pairformer, PAIR),
        (attention_pair_bias, ATTENTION),
        (normalization, STOCK),
        (pair_norm_bf16, BF16),
        (pair_norm_grad, NORM),
    ):
        path = Path(module.__file__)
        _require(
            path.resolve(strict=True) == path
            and hashlib.sha256(path.read_bytes()).hexdigest() == digest
        )
    device = torch.device("cuda", torch.cuda.current_device())
    stack = model.get_submodule("pairformer_stack")
    _require(
        type(stack) is pairformer.PairFormerStack
        and stack.training
        and len(stack.blocks) == SITES
        and stack.blocks_per_ckpt == 1
        and stack.use_reentrant is False
        and pair_norm_bf16._h100(device)
        and not getattr(
            pair_norm_grad._PairNormGrad.backward, "_pair_grad_observer", False
        )
    )
    tracker = _Timing(mode, pair_norm_grad.pair_norm_grad, device, 768)
    seen = set()
    try:
        for i, block in enumerate(stack.blocks):
            module = block.attn_pair_bias
            norm = module.layer_norm_z
            _require(
                type(block) is pairformer.PairFormerBlock
                and type(module) is attention_pair_bias.AttentionPairBias
                and type(norm) is normalization.LayerNorm
                and norm.training
                and norm.eps == 1e-5
                and norm.c_in == (128,)
                and id(norm) not in seen
            )
            seen.add(id(norm))
            tracker.bind(i, norm)
    except BaseException:
        tracker.remove()
        raise
    return tracker
