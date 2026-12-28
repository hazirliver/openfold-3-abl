"""Observe 32 real TPF forward/recompute pairs during one 768 training update.

The unmodified extension writes all three outputs on every visit. Save detached
references only from the gradient-bearing forward. Verify replay by physical
module, orientation, ordinal, graph phase, layout, RNG and exact result bytes.
Packed input contents are not compared. Synchronizing checks distort timing.
Memory peaks use the existing allocator counters without resetting them.
"""

import hashlib
import inspect
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from threading import get_ident
from unittest.mock import patch

ENTRY = "turbopairformer_triangle_forward_shadow_out"
FORWARD = "f17ba655a956f94468e70ddfa0b1bb8fad514386f2e43681d9d8e3b338b5b712"
ADAPTER = "203a8485e0ba928a8640673a00013de0be09d25b471cacfa572a520942561448"
ROUTER = "baae6dc307e1ccec1e6908bd2c4b345fe45084f4ef9b928bad9abe5e40e3ac91"
PAIR = "80a9399f6eff521f209ecf4fb0acc85dc647dc38b51278c6b149407ac0e3e019"
STACK = "cdb66c9553ef42b93835dec92f3e6dcf711dbf139a5a59aa1f2561216435af9f"
TRIANGLE = "7827662d7039453abc4085bf17d93107416edfd1d8a6a458664d7ae1fa052d19"
NAMES = ("tri_att_start", "tri_att_end")
FIRST, LIMIT = 32, 32
GIB = 2**30
HEADROOM = 8 * GIB


def require(ok, reason):
    if not ok:
        raise ValueError(f"TPF slot observer failed ({reason})")


def slot_bytes(n):
    # Two [1,N,N,4,32] BF16 arrays and [1,N,4,N] FP32 logsumexp.
    return n * n * 4 * (2 * 32 * 2 + 4)


def _validate(row, crop):
    require(type(row) is dict and all(type(v) is int for v in row.values()), "types")
    cycles = row.get("recycles", -1)
    calls = LIMIT * (cycles + 2)
    require(0 <= cycles <= 3, "cycles")
    expected = dict(
        version=1,
        crop=crop,
        first_block=FIRST,
        blocks=16,
        slots=LIMIT,
        recycles=cycles,
        no_grad=cycles * LIMIT,
        forward=LIMIT,
        recompute=LIMIT,
        launches=calls,
        rng_checks=calls,
        replay_rng_checks=LIMIT,
        verified_outputs=LIMIT,
        verified_shadow=LIMIT,
        verified_lse=LIMIT,
        retained_bytes=LIMIT * slot_bytes(crop),
        released=LIMIT,
        input_content_checks=0,
        memory_samples=2 + 4 * LIMIT,
        alloc_retries=0,
        ooms=0,
    )
    varying = {
        "early_stops",
        "total_bytes",
        "initial_free_bytes",
        "min_free_bytes",
        "final_free_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
        "full_allocated_bytes",
        "full_reserved_bytes",
    }
    require(row.keys() == expected.keys() | varying and row == row | expected, "counts")
    total = row["total_bytes"]
    require(
        0 <= row["early_stops"] <= LIMIT
        and 75 * GIB <= total <= 81 * GIB
        and HEADROOM <= row["min_free_bytes"] <= row["initial_free_bytes"] <= total
        and row["min_free_bytes"] <= row["final_free_bytes"] <= total
        and row["retained_bytes"]
        <= row["full_allocated_bytes"]
        <= row["full_reserved_bytes"]
        and row["full_allocated_bytes"] <= row["peak_allocated_bytes"]
        and row["full_reserved_bytes"] <= row["peak_reserved_bytes"]
        and row["peak_allocated_bytes"]
        <= row["peak_reserved_bytes"]
        <= total - HEADROOM,
        "memory or early stop",
    )
    return row


def validate(row, crop=768):
    """Verify one anonymous rank/update proof with the standard library."""
    require(type(crop) is int and crop == 768, "crop")
    return _validate(row, crop)


def _memory(device):
    import torch

    free, total = torch.cuda.mem_get_info(device)
    s = torch.cuda.memory_stats(device)
    return (
        free,
        total,
        s["allocated_bytes.all.current"],
        s["reserved_bytes.all.current"],
        s["allocated_bytes.all.peak"],
        s["reserved_bytes.all.peak"],
        s["num_alloc_retries"],
        s["num_ooms"],
    )


def _rng(device):
    import torch

    cpu = torch.get_rng_state()
    return (cpu,) if device.type == "cpu" else (cpu, torch.cuda.get_rng_state(device))


def _same_rng(a, b):
    import torch

    require(all(torch.equal(x, y) for x, y in zip(a, b, strict=True)), "RNG")


def _layout(args, n, device):
    import torch

    q = (1, n, 4, n, 32)
    y = (1, n, n, 4, 32)
    shapes = (q, q, q, (1, n, 1, 1, n), (1, 1, 4, n, n), y, q[:-1], y)
    for i, (value, shape) in enumerate(zip(args, shapes, strict=True)):
        require(
            value.shape == shape
            and value.is_contiguous()
            and value.device == device
            and value.dtype == (torch.float32 if i in (3, 6) else torch.bfloat16),
            "packed layout",
        )
    outputs = args[5:]
    require(
        len({t.untyped_storage().data_ptr() for t in outputs}) == 3
        and all(
            t.storage_offset() == 0
            and t.untyped_storage().nbytes() == t.numel() * t.element_size()
            for t in outputs
        ),
        "independent outputs",
    )
    return tuple(t.stride() for t in args)


class _Tracker:
    def __init__(self, crop, device, extension, memory):
        self.n, self.device = crop, device
        self.ext, self.measure = extension, memory
        self.launch = getattr(extension, ENTRY)
        self.hooks = ExitStack()
        self.closed = False
        self.saved = {}
        self.counts = Counter()
        self.bytes = self.peak = 0
        self.samples = []
        self._sample(LIMIT)

    def _sample(self, remaining=0):
        sample = self.measure(self.device)
        free, total, used, reserved, peak, capacity, retries, ooms = sample
        require(
            HEADROOM <= free <= total
            and 75 * GIB <= total <= 81 * GIB
            and self.bytes <= used <= reserved <= capacity <= total - HEADROOM
            and used <= peak <= capacity
            and used + remaining * slot_bytes(self.n) <= total - HEADROOM,
            "insufficient device headroom",
        )
        if self.samples:
            first = self.samples[0]
            require(
                (total, retries, ooms) == (first[1], *first[-2:]), "allocator pressure"
            )
        self.samples.append(sample)
        if len(self.saved) == LIMIT and not hasattr(self, "full"):
            self.full = used, reserved

    def _record(self, key, phase, args, strides, rng):
        import torch

        require(not torch.is_grad_enabled(), "unexpected autograd context")
        now = tuple(t.detach() for t in args[5:])
        size = sum(t.untyped_storage().nbytes() for t in now)
        require(size == slot_bytes(self.n), "size")
        if phase == "forward":
            require(key not in self.saved and len(self.saved) < LIMIT, "slot ownership")
            self.saved[key] = (now, tuple(t._version for t in now), strides, rng)
            self.bytes += size
            self.peak = max(self.peak, self.bytes)
            return
        require(key in self.saved, "replay identity")
        prior, versions, layout, old_rng = self.saved.pop(key)
        require(
            strides == layout and tuple(t._version for t in prior) == versions,
            "mutation",
        )
        _same_rng(old_rng, rng)
        self.counts["replay_rng_checks"] += 1
        for label, x, y in zip(("outputs", "lse", "shadow"), prior, now, strict=True):
            require(
                x.data_ptr() != y.data_ptr()
                and torch.equal(x.view(torch.uint8), y.view(torch.uint8)),
                "replay " + label,
            )
            self.counts["verified_" + label] += 1
        self.bytes -= size
        self.counts["released"] += 1

    def _visit(self, site, layer, original, x, kw):
        import torch
        from torch.utils.checkpoint import _StopRecomputationError

        counts = self.counts
        n = self.n
        reverse = bool(site % 2)
        require(
            not self.closed
            and layer.training
            and layer.mha.training
            and kw.get("transpose_bias", False) is reverse
            and kw.get("chunk_size") is None
            and not kw.get("inplace_safe")
            and x.shape == (1, n, n, 128)
            and x.device == self.device
            and x.dtype == torch.bfloat16
            and x.stride()[1:] == ((128, n * 128, 1) if reverse else (n * 128, 128, 1)),
            "orientation",
        )
        task = torch._C._current_graph_task_id()
        if not torch.is_grad_enabled():
            phase = "no_grad"
            require(
                task < 0
                and not counts["forward"]
                and counts[phase] < 3 * LIMIT
                and site == counts[phase] % LIMIT,
                "recycle order",
            )
        elif task < 0:
            phase = "forward"
            require(
                x.requires_grad
                and counts["no_grad"] % LIMIT == 0
                and site == counts[phase],
                "forward order",
            )
        else:
            phase = "recompute"
            # Checkpoints replay in reverse block order, start then end within each.
            block, direction = divmod(counts[phase], 2)
            require(
                x.requires_grad
                and counts["forward"] == LIMIT
                and site == LIMIT - 2 - 2 * block + direction,
                "replay order",
            )
        key = (site, id(layer), id(layer.mha), counts["no_grad"] // LIMIT)
        before = _rng(self.device)
        owner = get_ident()
        previous = counts["launches"]
        require(getattr(self.ext, ENTRY) is self.launch, "nested extension override")
        if phase != "no_grad":
            self._sample(LIMIT - len(self.saved) if phase == "forward" else 0)

        def observe(*args):
            require(
                get_ident() == owner and counts["launches"] == previous, "launch count"
            )
            strides = _layout(args, n, self.device)
            result = self.launch(*args)
            counts["launches"] += 1
            if phase != "no_grad":
                self._record(key, phase, args, strides, before)
            return result

        def finish():
            require(counts["launches"] == previous + 1, "missing TPF")
            _same_rng(before, _rng(self.device))
            counts["rng_checks"] += 1
            counts[phase] += 1
            if phase != "no_grad":
                self._sample()

        with patch.object(self.ext, ENTRY, observe):
            try:
                result = original(x, **kw)
            except _StopRecomputationError:
                require(phase == "recompute", "early stop outside replay")
                counts["early_stops"] += 1
                finish()
                raise
            finish()
            return result

    def bind(self, layer, site):
        original = layer.forward

        @wraps(original)
        def observed(x, **kw):
            return self._visit(site, layer, original, x, kw)

        self.hooks.enter_context(patch.object(layer, "forward", observed))

    def remove(self):
        self.closed = True
        self.saved.clear()
        self.bytes = 0
        self.hooks.close()

    def close(self):
        try:
            require(
                not self.closed
                and not self.saved
                and not self.bytes
                and hasattr(self, "full"),
                "incomplete",
            )
            self._sample()
            c = self.counts
            row = dict(
                version=1,
                crop=self.n,
                first_block=FIRST,
                blocks=16,
                slots=LIMIT,
                recycles=c["no_grad"] // LIMIT,
                retained_bytes=self.peak,
                input_content_checks=0,
                memory_samples=len(self.samples),
                total_bytes=self.samples[0][1],
                initial_free_bytes=self.samples[0][0],
                final_free_bytes=self.samples[-1][0],
                min_free_bytes=min(s[0] for s in self.samples),
                full_allocated_bytes=self.full[0],
                full_reserved_bytes=self.full[1],
                peak_allocated_bytes=max(s[4] for s in self.samples),
                peak_reserved_bytes=max(s[5] for s in self.samples),
                alloc_retries=self.samples[-1][-2] - self.samples[0][-2],
                ooms=self.samples[-1][-1] - self.samples[0][-1],
            )
            for key in (
                "forward",
                "recompute",
                "no_grad",
                "launches",
                "rng_checks",
                "replay_rng_checks",
                "verified_outputs",
                "verified_shadow",
                "verified_lse",
                "early_stops",
                "released",
            ):
                row[key] = c[key]
            return _validate(row, self.n)
        finally:
            self.remove()


def _pin(module, digest):
    require(
        hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == digest,
        "source",
    )


def install(model, crop=768):
    """Attach before one update. Call close at batch end and remove on abort."""
    import torch
    import turbopairformer as api
    from turbopairformer import _triangle_attention as adapter

    from openfold3.core.model.latent import base_blocks, pairformer
    from openfold3.core.model.layers import triangular_attention
    from scripts.openbind import turbo

    require(
        type(crop) is int
        and crop == 768
        and model.training
        and getattr(model, "_turbo_backend", None) == "turbo"
        and torch.__version__ == "2.10.0+cu128"
        and api.__version__ == "0.1.3.post1"
        and torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_name() == "NVIDIA H100 80GB HBM3"
        and torch.get_float32_matmul_precision() == "high"
        and adapter.distributed_execution_flag("TURBOPAIRFORMER_SR_SHADOW"),
        "runtime",
    )
    for module, digest in (
        (adapter, ADAPTER),
        (turbo, ROUTER),
        (pairformer, STACK),
        (base_blocks, PAIR),
        (triangular_attention, TRIANGLE),
    ):
        _pin(module, digest)
    extension = adapter._forward_extension()
    _pin(extension, FORWARD)
    stack = model.get_submodule("pairformer_stack")
    require(
        type(stack) is pairformer.PairFormerStack
        and stack.training
        and len(stack.blocks) == 48
        and stack.blocks_per_ckpt == 1
        and stack.use_reentrant is False,
        "checkpoint schedule",
    )
    tracker = _Tracker(
        crop, torch.device("cuda", torch.cuda.current_device()), extension, _memory
    )
    seen = set()
    try:
        for index, block in enumerate(stack.blocks):
            pair = block.pair_stack
            require(
                type(block) is pairformer.PairFormerBlock
                and type(pair) is base_blocks.PairBlock,
                "pair block",
            )
            for orientation, name in enumerate(NAMES):
                layer = getattr(pair, name)
                fn = inspect.unwrap(layer.forward)
                route = layer.mha.forward
                closure = inspect.getclosurevars(route).nonlocals
                require(
                    type(layer) is triangular_attention.TriangleAttention
                    and fn.__self__ is layer
                    and fn.__func__ is triangular_attention.TriangleAttention.forward
                    and layer.starting is True
                    and layer.c_in == 128
                    and layer.no_heads == 4
                    and layer.c_hidden == 32
                    and route.__code__
                    is turbo._attention(layer.mha, api, None).__code__
                    and closure["api"] is api
                    and closure["mha"] is layer.mha
                    and id(layer) not in seen
                    and id(layer.mha) not in seen,
                    "bound TPF site",
                )
                seen.update((id(layer), id(layer.mha)))
                if index >= FIRST:
                    tracker.bind(layer, 2 * (index - FIRST) + orientation)
    except BaseException:
        tracker.remove()
        raise
    return tracker
