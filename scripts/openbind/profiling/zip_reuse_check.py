"""Five-update, smoke-only comparison of two independently staged loss modules.

Pass the live unmodified diffusion module and the pinned eager-reuse module to
install() before forward. Call close() after backward, outside the autograd engine.
Always remove() on abort. Only the original loss and its gradients reach training.
No imports of PyTorch or installation of hooks are needed to validate receipts.
"""

import math
import random
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

_FEATURES = ("token_mask", "num_atoms_per_token", "is_dna", "is_rna")
_GROUND = ("atom_positions", "atom_resolved_mask")


def _require(ok, reason):
    if not ok:
        raise ValueError(f"Invalid detached reuse check ({reason})")


def _scope(rank, step):
    _require(
        type(rank) is int
        and rank in range(8)
        and type(step) is int
        and step in range(201, 206),
        "rank or update",
    )


def validate(row, *, rank=None, step=None):
    """Validate one complete live and detached comparison using only integers."""
    _require(type(row) is dict and all(type(v) is int for v in row.values()), "types")
    rank = row.get("rank") if rank is None else rank
    step = row.get("step") if step is None else step
    _scope(rank, step)
    n = row.get("atoms", 0)
    _require(
        n > 0
        and row.get("fp32_autocast") in (0, 1)
        and row.get("backward_autocast") in (0, 1)
        and row.get("backward_fp32") in (0, row["backward_autocast"]),
        "shape or precision",
    )
    _require(
        row
        == dict(
            version=1,
            crop=384,
            rank=rank,
            step=step,
            atoms=n,
            calls=1,
            chunk_size=2,
            live_chunks=16,
            stock_chunks=16,
            chunks=16,
            live_recomputations=16,
            stock_recomputations=16,
            recomputations=16,
            preparations=1,
            upstream=1,
            fp32_autocast=row["fp32_autocast"],
            backward_autocast=row["backward_autocast"],
            backward_fp32=row["backward_fp32"],
            live_gradients=16,
            loss_elements=32,
            gradient_elements=32 * n * 3,
            rng_equal=1,
            exact=1,
        ),
        "receipt",
    )
    return row


def _rng(device):
    import numpy as np
    import torch

    kind, keys, offset, cached, value = np.random.get_state()
    return (
        random.getstate(),
        (kind, keys.tobytes(), offset, cached, value),
        torch.get_rng_state().numpy().tobytes(),
        torch.cuda.get_rng_state(device).numpy().tobytes()
        if device.type == "cuda"
        else None,
    )


def _policy(kind):
    import torch

    return torch.get_autocast_dtype(kind) if torch.is_autocast_enabled(kind) else None


@contextmanager
def _mirror(kind, policy):
    import torch

    # Some autocast constructors silently disable FP32. Restore the exact
    # observed dispatch state inside a scope which restores caller settings.
    with torch.autocast(kind, enabled=False):
        if policy is not None:
            torch.set_autocast_dtype(kind, policy)
            torch.set_autocast_enabled(kind, True)
        _require(_policy(kind) == policy, "replay precision")
        yield


def _same(a, b, label):
    import torch

    _require(
        (a.shape, a.dtype, a.device) == (b.shape, b.dtype, b.device)
        and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
        and torch.isfinite(a).all(),
        label,
    )


def _copy(kwargs):
    # Avoid retaining the full training batch or giving the candidate live storage.
    src = kwargs["batch"]
    batch = {k: src[k].detach().clone() for k in _FEATURES}
    batch["ground_truth"] = {
        k: src["ground_truth"][k].detach().clone() for k in _GROUND
    }
    return dict(
        eps=kwargs["eps"],
        batch=batch,
        loss_token_mask=kwargs["loss_token_mask"].detach().clone(),
    )


class _Chunks:
    """Observe each unique slice before its gradient merges with sibling losses."""

    def __init__(self):
        self.runs = []
        self.grads = {}
        self.handles = ExitStack()

    def forward(self, module, run, x, kwargs, *, reuse=False):
        checkpoint = module.checkpoint_section
        expected = module._reused_lddt_chunk if reuse else module.smooth_lddt_loss

        def section(fn, args, apply_ckpt, use_reentrant):
            i = len(self.runs)
            _require(
                i < 16
                and apply_ckpt is True
                and use_reentrant is False
                and fn.func is expected
                and len(args) == 1
                and args[0].is_set_to(x[:, 2 * i : 2 * i + 2]),
                "chunk dispatch",
            )
            self.runs.append(0)

            def observe(grad):
                _require(i not in self.grads, "duplicate slice gradient")
                self.grads[i] = grad.detach().clone()

            self.handles.callback(args[0].register_hook(observe).remove)

            def counted(*a, **kw):
                # Non-reentrant checkpoint replay can stop before the return.
                self.runs[i] += 1
                return fn(*a, **kw)

            return checkpoint(
                fn=counted, args=args, apply_ckpt=True, use_reentrant=False
            )

        with patch.object(module, "checkpoint_section", section):
            y = run(module.smooth_lddt_loss, x, kwargs, 2)
        _require(
            self.runs == [1] * 16 and y.shape == (1, 32) and y.requires_grad, "forward"
        )
        return y

    def finish(self, prefix):
        self.handles.close()
        _require(
            self.runs == [2] * 16 and self.grads.keys() == set(range(16)), "backward"
        )
        return {
            prefix + "chunks": len(self.runs),
            prefix + "recomputations": sum(self.runs) - len(self.runs),
        }


class _Check:
    def __init__(self, baseline, patched, rank, step):
        self.baseline, self.patched = baseline, patched
        self.rank, self.step = rank, step
        self.live = _Chunks()
        self.x = self.kwargs = self.dy = self.y = None
        self.closed = False
        run = baseline.run_low_mem_loss_fn

        @wraps(run)
        def capture(loss_fn, x, kwargs, chunk_size):
            if loss_fn is not baseline.smooth_lddt_loss:
                return run(loss_fn, x, kwargs, chunk_size)
            _require(self.x is None, "duplicate loss")
            return self._live(run, x, kwargs, chunk_size)

        capture._reuse_check = True
        self.live.handles.enter_context(
            patch.object(baseline, "run_low_mem_loss_fn", capture)
        )

    def _live(self, run, x, kwargs, chunk):
        import torch

        device = x.device
        _require(
            type(chunk) is int
            and chunk == 2
            and self.patched._can_reuse_lddt(x, kwargs, chunk)
            and kwargs["batch"]["token_mask"].shape == (1, 1, 384)
            and x.shape[-2] > 0
            and math.isfinite(kwargs["eps"])
            and kwargs["eps"] > 0
            and _policy(device.type) in (None, torch.float32),
            "ineligible live loss",
        )
        before = _rng(device)
        self.forward_amp = _policy(device.type)
        self.x = x.detach().clone()
        self.kwargs = _copy(kwargs)
        y = self.live.forward(self.baseline, run, x, kwargs)
        _require(y.dtype == torch.float32 and y.device == device, "live loss")
        self.y = y.detach().clone()

        def upstream(grad):
            _require(self.dy is None, "duplicate upstream")
            self.dy = grad.detach().clone()
            self.backward_amp = _policy(device.type)
            _require(
                self.backward_amp in (None, torch.float32, torch.bfloat16),
                "backward precision",
            )

        self.live.handles.callback(y.register_hook(upstream).remove)
        _require(before == _rng(device), "live forward RNG")
        return y

    def _replay(self, source, *, reuse):
        import torch

        device = self.x.device
        before = _rng(device)
        chunks = _Chunks()
        preps = 0
        with chunks.handles, torch.enable_grad():
            if reuse:
                original = source._prepare_lddt_reuse

                def prepare(*args, **kwargs):
                    nonlocal preps
                    preps += 1
                    return original(*args, **kwargs)

                chunks.handles.enter_context(
                    patch.object(source, "_prepare_lddt_reuse", prepare)
                )
            x = self.x.clone().requires_grad_()
            kwargs = _copy(self.kwargs)
            dy = self.dy.clone()
            batch = kwargs["batch"]
            inputs = (
                x,
                dy,
                kwargs["loss_token_mask"],
                *(batch[k] for k in _FEATURES),
                *batch["ground_truth"].values(),
            )
            versions = [v._version for v in inputs]
            with _mirror(device.type, self.forward_amp):
                y = chunks.forward(
                    source, source.run_low_mem_loss_fn, x, kwargs, reuse=reuse
                )
            with _mirror(device.type, self.backward_amp):
                (dx,) = torch.autograd.grad(y, x, dy)
            _require([v._version for v in inputs] == versions, "modified replay input")
        counts = chunks.finish("" if reuse else "stock_")
        _require(preps == int(reuse), "preparation count")
        _require(before == _rng(device), "replay RNG")
        _same(self.y, y.detach(), "loss bits")
        _same(
            torch.stack([self.live.grads[i] for i in range(16)]),
            torch.stack([chunks.grads[i] for i in range(16)]),
            "slice gradient bits",
        )
        return dx, counts, preps

    def close(self):
        """Remove all instrumentation first, then run two detached VJPs once."""
        import torch

        _require(not self.closed, "closed")
        try:
            live = self.live.finish("live_")
            _require(
                self.dy is not None
                and torch.isfinite(self.dy).all()
                and self.dy.ne(0).any(),
                "missing or degenerate upstream",
            )
            stock, reference, _ = self._replay(self.baseline, reuse=False)
            candidate, reused, preparations = self._replay(self.patched, reuse=True)
            _same(stock, candidate, "assembled gradient bits")
            return validate(
                dict(
                    version=1,
                    crop=384,
                    rank=self.rank,
                    step=self.step,
                    atoms=self.x.shape[-2],
                    calls=1,
                    chunk_size=2,
                    **live,
                    **reference,
                    **reused,
                    preparations=preparations,
                    upstream=1,
                    fp32_autocast=int(self.forward_amp == torch.float32),
                    backward_autocast=int(self.backward_amp is not None),
                    backward_fp32=int(self.backward_amp == torch.float32),
                    live_gradients=len(self.live.grads),
                    loss_elements=self.y.numel(),
                    gradient_elements=stock.numel(),
                    rng_equal=1,
                    exact=1,
                )
            )
        finally:
            self.remove()

    def remove(self):
        self.closed = True
        self.live.handles.close()
        self.live.grads.clear()
        self.x = self.kwargs = self.dy = self.y = None


def install(baseline, patched, *, rank, step):
    """Install one observer. The caller verifies both staged source digests."""
    _scope(rank, step)
    _require(
        not hasattr(baseline, "_prepare_lddt_reuse")
        and not getattr(baseline.run_low_mem_loss_fn, "_reuse_check", False)
        and not hasattr(patched, "_compiled_lddt_chunk")
        and all(
            callable(getattr(patched, k, None))
            for k in ("_prepare_lddt_reuse", "_reused_lddt_chunk", "_can_reuse_lddt")
        ),
        "modules",
    )
    return _Check(baseline, patched, rank, step)
