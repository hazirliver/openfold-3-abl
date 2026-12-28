"""Static row-dropout buffers for the detached PairFormer graph probe only.

Survey once with prepare(stack, data). Before each draw call plan.stage()
outside graph capture. Enclose the checkpointed forward and its backward
together in plan.override() for eager runs or capture. Keep the plan alive.
Graph replay itself needs only stage() followed by the two graph replays.
"""

from contextlib import ExitStack, contextmanager
from functools import partial
from types import FunctionType
from unittest.mock import patch


def _require(ok):
    if not ok:
        raise ValueError("Unexpected synthetic PairFormer dropout path")


def _sites(torch, stack):
    from openfold3.core.model.primitives.dropout import Dropout, DropoutRowwise

    _require(stack.training and stack.use_reentrant is False)
    sites = []
    for block in stack.blocks:
        row = block.pair_stack.ps_dropout_row_layer
        d = row.dropout
        _require(
            block.training
            and type(row) is DropoutRowwise
            and row.training
            and getattr(row.forward, "__func__", None) is Dropout.forward
            and row.batch_dim == [-3]
            and row.r == 0.25
            and type(d) is torch.nn.Dropout
            and d.training
            and d.p == 0.25
            and not d.inplace
            and "forward" not in vars(d)
            and not d._forward_hooks
            and not d._forward_pre_hooks
        )
        sites.append(d)
    _require(len(set(sites)) == len(sites))
    return tuple(sites)


def _outside(torch, device):
    _require(not torch.is_inference_mode_enabled())
    if device.type == "cuda":
        _require(
            torch.cuda.current_device() == device.index
            and not torch.cuda.is_current_stream_capturing()
        )


def _layout(t):
    return t.shape, t.stride(), t.dtype, t.device, t.requires_grad


def prepare(stack, data):
    """Learn the real per-call dtype and order without advancing either RNG."""
    import torch

    from openfold3.core.model.latent.pairformer import PairFormerStack
    from openfold3.core.utils import checkpointing
    from scripts.openbind.profiling import check_pair_groups

    device = data[0].device
    _outside(torch, device)
    gpu = device.type == "cuda"
    count, n, cs, cz = (48, 384, 384, 128) if gpu else (4, 8, 8, 4)
    _require(
        type(stack) is PairFormerStack
        and "forward" not in vars(stack)
        and len(stack.blocks) == count
        and not stack.clear_cache_between_blocks
        and device.type in ("cpu", "cuda")
        and tuple(x.shape for x in data)
        == ((1, n, cs), (1, n, n, cz), (1, n), (1, n, n))
        and all(x.dtype == torch.float32 and x.device == device for x in data)
        and tuple(x.requires_grad for x in data) == (True, True, False, False)
        and checkpointing.get_checkpoint_fn(False) is torch.utils.checkpoint.checkpoint
        and stack.forward.__func__.__globals__["checkpoint_blocks"]
        is checkpointing.checkpoint_blocks
    )
    sites = _sites(torch, stack)
    _require(
        tuple(
            m
            for m in stack.modules()
            if isinstance(m, torch.nn.modules.dropout._DropoutNd)
        )
        == sites
    )
    templates = []

    def record(layer, args):
        _require(len(templates) < 4 * count and sites[len(templates) // 4] is layer)
        (x,) = args
        _require(
            x.shape == (1, 1, n, cz)
            and x.device == device
            and x.dtype in (torch.bfloat16, torch.float32)
            and not x.requires_grad
            and x.is_contiguous()
            and torch.equal(x, torch.ones_like(x))
        )
        templates.append(x.detach())

    with (
        torch.random.fork_rng(devices=[device.index] if gpu else []),
        torch.enable_grad(),
        patch.object(stack, "blocks_per_ckpt", 1),
        ExitStack() as survey,
    ):
        for layer in sites:
            survey.callback(layer.register_forward_pre_hook(record).remove)
        check_pair_groups.forward(stack, data, "1")
        _require(len(templates) == 4 * count)
    return _Plan(torch, stack, sites, templates)


class _Plan:
    def __init__(self, torch, stack, sites, templates):
        self.torch, self.stack, self.sites = torch, stack, sites
        self.device = templates[0].device
        self.templates = tuple(templates)
        self.buffers = tuple(torch.empty_like(t) for t in templates)
        self._storage = self._signature()
        self.ready = self.active = False

    def _signature(self):
        # Detect accidental edits to the surveyed ones and storage replacement
        # before drawing any masks for a previously captured graph.
        return tuple(
            (x.data_ptr(), x._version, dst.data_ptr(), _layout(dst))
            for x, dst in zip(self.templates, self.buffers, strict=True)
        )

    def stage(self):
        """Generate the same small masks on the current stream in forward order."""
        t = self.torch
        self.ready = False
        _require(not self.active)
        _outside(t, self.device)
        _require(
            self._signature() == self._storage and _sites(t, self.stack) == self.sites
        )
        with (
            t.no_grad(),
            t.autocast("cuda", t.bfloat16, enabled=self.device.type == "cuda"),
        ):
            for i, (x, dst) in enumerate(
                zip(self.templates, self.buffers, strict=True)
            ):
                dst.copy_(self.sites[i // 4](x))
        self.ready = True

    @contextmanager
    def override(self):
        """One forward and its non-reentrant backward. No device or RNG queries."""
        stack = self.stack
        _require(
            self.ready
            and not self.active
            and "forward" not in vars(stack)
            and self.sites == _sites(self.torch, stack)
        )
        self.ready = False
        cycle = _Cycle(self)
        # Give just this instance's forward an isolated checkpoint dispatcher.
        # The imported checkpoint_blocks and global PyTorch functions stay intact.
        fn = stack.forward.__func__
        local = FunctionType(
            fn.__code__,
            dict(fn.__globals__, checkpoint_blocks=cycle.checkpoints),
            fn.__name__,
            fn.__defaults__,
            fn.__closure__,
        )
        local.__kwdefaults__ = fn.__kwdefaults__
        counts = {}
        self.active = True
        try:
            with ExitStack() as scope:
                scope.enter_context(patch.object(stack, "blocks_per_ckpt", 1))
                scope.enter_context(
                    patch.object(stack, "forward", local.__get__(stack))
                )
                for i, site in enumerate(self.sites):
                    scope.enter_context(
                        patch.object(site, "forward", partial(cycle.mask, i))
                    )
                yield counts
                counts.update(cycle.finish())
        finally:
            self.active = False
            cycle.closed = True


class _Cycle:
    def __init__(self, plan):
        self.plan = plan
        self.n = len(plan.sites)
        self.calls = []
        self.block = None
        self.closed = False

    def checkpoints(self, blocks, args, blocks_per_ckpt, use_reentrant):
        _require(
            not self.closed
            and not self.calls
            and blocks_per_ckpt == 1
            and use_reentrant is False
            and len(blocks) == self.n
        )
        for i, block in enumerate(blocks):
            _require(
                isinstance(block, partial) and block.func is self.plan.stack.blocks[i]
            )
            args = self.plan.torch.utils.checkpoint.checkpoint(
                partial(self.visit, i, block),
                *args,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        return args

    def visit(self, index, block, *args):
        step = len(self.calls)
        expected = step if step < self.n else 2 * self.n - 1 - step
        _require(not self.closed and self.block is None and index == expected)
        self.block = index
        self.calls.append(0)
        try:
            return block(*args)
        finally:
            # Non-reentrant checkpoint may stop as soon as saved tensors exist.
            self.block = None

    def mask(self, index, x):
        _require(not self.closed and self.block == index and self.calls[-1] < 4)
        slot = 4 * index + self.calls[-1]
        value = self.plan.buffers[slot]
        _require(_layout(x) == _layout(value))
        self.calls[-1] += 1
        return value

    def finish(self):
        n = self.n
        _require(
            self.block is None
            and len(self.calls) == 2 * n
            and self.calls[:n] == [4] * n
            and all(k in (3, 4) for k in self.calls[n:])
        )
        return dict(blocks=n, forward=4 * n, recompute=sum(self.calls[n:]))
