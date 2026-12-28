"""Single-use HBM slots in an isolated attention timing arm.

Use only after the fresh-output and live-gradient diagnostic. No auxiliary
kernel, tensor comparison, RNG export or CPU transfer in the hot path. Sample
memory at the beginning, full cache and end of every update. All timing charges
include the guards, data copies and binding overhead. No production entry point.
"""

from contextlib import ExitStack
from functools import wraps
from threading import get_ident
from unittest.mock import patch

from scripts.openbind.profiling import tpf_slot_observer as slots

PIN = "e5ea5d8597a82b1d42e62d70cf455911698519bfe94ed39ef93b4896cfb405f3"
LIMIT = slots.LIMIT
require = slots.require


def _validate(row, n):
    require(type(row) is dict and all(type(v) is int for v in row.values()), "types")
    cycles = row.get("recycles", -1)
    require(0 <= cycles <= 3, "cycles")
    expected = dict(
        version=1,
        crop=n,
        slots=LIMIT,
        first_block=slots.FIRST,
        recycles=cycles,
        no_grad=cycles * LIMIT,
        forward=LIMIT,
        restored=LIMIT,
        copy_count=3 * LIMIT,
        native=(cycles + 1) * LIMIT,
        released=LIMIT,
        retained_bytes=slots.slot_bytes(n) * LIMIT,
        memory_samples=3,
        alloc_retries=0,
        ooms=0,
    )
    require(
        row.keys()
        == expected.keys()
        | {
            "min_free_bytes",
            "peak_allocated_bytes",
            "peak_reserved_bytes",
            "total_bytes",
            "early_stops",
        }
        and row == row | expected
        and 0 <= row["early_stops"] <= LIMIT,
        "timed coverage",
    )
    total = row["total_bytes"]
    require(
        75 * slots.GIB <= total <= 81 * slots.GIB
        and slots.HEADROOM <= row["min_free_bytes"] <= total
        and row["retained_bytes"]
        <= row["peak_allocated_bytes"]
        <= row["peak_reserved_bytes"]
        <= total - slots.HEADROOM,
        "timed memory",
    )
    return row


def validate(row, crop=768):
    require(
        LIMIT == 60 and slots.FIRST == 18 and type(crop) is int and crop == 768,
        "expected 60-slot snapshot",
    )
    return _validate(row, crop)


class _Tracker:
    def __init__(self, crop, device, extension, memory):
        self.n, self.device = crop, device
        self.ext, self.read = extension, memory
        self.launch = getattr(extension, slots.ENTRY)
        self.hooks = ExitStack()
        self.active = self.current = None
        self.saved = {}
        self.layers = set()
        self.next_step = 201
        self.closed = False
        self.callback = self._launch
        self.hooks.enter_context(patch.object(extension, slots.ENTRY, self.callback))

    def _sample(self):
        stat = self.read(self.device)
        free, total, used, reserved, peak, capacity, retries, ooms = stat
        require(
            slots.HEADROOM <= free <= total
            and 75 * slots.GIB <= total <= 81 * slots.GIB
            and len(self.saved) * slots.slot_bytes(self.n)
            <= used
            <= reserved
            <= capacity
            and used <= peak <= capacity <= total - slots.HEADROOM
            and not retries
            and not ooms,
            "timing memory pressure",
        )
        if not self.samples:
            require(
                used + LIMIT * slots.slot_bytes(self.n) <= total - slots.HEADROOM,
                "insufficient initial memory",
            )
        else:
            require(total == self.samples[0][1], "changed device")
        self.samples.append(stat)

    def start_step(self, step):
        import torch

        require(
            type(step) is int
            and step == self.next_step <= 400
            and not self.closed
            and self.active is None
            and self.current is None
            and not self.saved
            and getattr(self.ext, slots.ENTRY) is self.callback
            and len(self.layers) == LIMIT,
            "timing start",
        )
        self.samples = []
        self._sample()
        self.owner = get_ident()
        self.replay_thread = None
        if self.device.type == "cuda":
            require(not torch.cuda.is_current_stream_capturing(), "capture")
            self.stream = torch.cuda.current_stream(self.device).cuda_stream
        self.active = step
        self.forward = self.restored = self.no_grad = 0
        self.native = self.copies = self.early = self.released = 0

    def _launch(self, *args):
        if self.current is None:
            return self.launch(*args)
        import torch

        require(
            not self.called
            and not self.closed
            and not torch.is_grad_enabled()
            and get_ident() == self.caller,
            "nested timing launch",
        )
        if self.device.type == "cuda":
            require(
                torch.cuda.current_stream(self.device).cuda_stream == self.stream,
                "changed timing stream",
            )
        self.called = True
        phase, site = self.current
        if phase == "no_grad":
            self.native += 1
            return self.launch(*args)
        strides = slots._layout(args, self.n, self.device)
        outputs = args[5:]
        if phase == "forward":
            require(site not in self.saved, "duplicate slot")
            require(self.launch(*args) is None, "unexpected result")
            self.native += 1
            stored = tuple(x.detach() for x in outputs)
            self.saved[site] = (stored, tuple(x._version for x in stored), strides)
            if len(self.saved) == LIMIT:
                self._sample()
            return
        require(site in self.saved and phase == "recompute", "missing slot")
        stored, versions, original = self.saved.pop(site)
        require(
            original == strides and versions == tuple(t._version for t in stored),
            "mutated slot",
        )
        for dst, src in zip(outputs, stored, strict=True):
            require(dst.data_ptr() != src.data_ptr(), "restore alias")
            dst.copy_(src)
            self.copies += 1
        self.released += 1

    def _visit(self, site, layer, original, x, kw):
        import torch
        from torch.utils.checkpoint import _StopRecomputationError

        n = self.n
        reverse = bool(site % 2)
        require(
            self.active is not None
            and not self.closed
            and self.current is None
            and layer.training
            and layer.mha.training
            and kw.get("transpose_bias", False) is reverse
            and kw.get("chunk_size") is None
            and not kw.get("inplace_safe")
            and x.shape == (1, n, n, 128)
            and x.device == self.device
            and x.dtype == torch.bfloat16
            and x.stride()[1:] == ((128, n * 128, 1) if reverse else (n * 128, 128, 1)),
            "timing binding",
        )
        task = torch._C._current_graph_task_id()
        # Autograd can replay the checkpoint on its device worker. Bind that
        # worker independently while keeping each individual call thread-local.
        self.caller = get_ident()
        if task < 0:
            require(self.caller == self.owner, "changed trainer")
        else:
            if self.replay_thread is None:
                self.replay_thread = self.caller
            require(self.replay_thread == self.caller, "changed replay worker")
        if not torch.is_grad_enabled():
            require(
                task < 0
                and self.forward == 0
                and self.no_grad < 3 * LIMIT
                and self.no_grad % LIMIT == site,
                "recycle order",
            )
            phase = "no_grad"
        elif task < 0:
            require(
                x.requires_grad and site == self.forward and self.no_grad % LIMIT == 0,
                "forward order",
            )
            phase = "forward"
        else:
            block, direction = divmod(self.restored, 2)
            require(
                x.requires_grad
                and self.forward == LIMIT
                and site == LIMIT - 2 - 2 * block + direction,
                "replay order",
            )
            phase = "recompute"
        self.called = False
        self.current = (phase, site)
        try:
            result = original(x, **kw)
        except _StopRecomputationError:
            require(phase == "recompute" and self.called, "incomplete replay")
            self.early += 1
            self.restored += 1
            raise
        except BaseException:
            self.remove()
            raise
        finally:
            self.current = None
        require(self.called, "missing kernel")
        if phase == "no_grad":
            self.no_grad += 1
        elif phase == "forward":
            self.forward += 1
        else:
            self.restored += 1
        return result

    def bind(self, layer, site):
        require(
            not self.closed
            and self.active is None
            and self.next_step == 201
            and site == len(self.layers) < LIMIT
            and id(layer) not in self.layers,
            "invalid site",
        )
        original = layer.forward

        @wraps(original)
        def observed(x, **kw):
            return self._visit(site, layer, original, x, kw)

        self.layers.add(id(layer))
        self.hooks.enter_context(patch.object(layer, "forward", observed))

    def finish_step(self, step):
        require(
            not self.closed
            and not self.saved
            and self.current is None
            and type(step) is int
            and step == self.active == self.next_step
            and get_ident() == self.owner
            and getattr(self.ext, slots.ENTRY) is self.callback,
            "incomplete timing step",
        )
        self._sample()
        proof = _validate(
            dict(
                version=1,
                crop=self.n,
                slots=LIMIT,
                first_block=slots.FIRST,
                recycles=self.no_grad // LIMIT,
                no_grad=self.no_grad,
                forward=self.forward,
                restored=self.restored,
                copy_count=self.copies,
                native=self.native,
                released=self.released,
                early_stops=self.early,
                retained_bytes=LIMIT * slots.slot_bytes(self.n),
                memory_samples=len(self.samples),
                min_free_bytes=min(x[0] for x in self.samples),
                total_bytes=self.samples[0][1],
                peak_allocated_bytes=max(x[4] for x in self.samples),
                peak_reserved_bytes=max(x[5] for x in self.samples),
                alloc_retries=self.samples[-1][-2],
                ooms=self.samples[-1][-1],
            ),
            self.n,
        )
        self.active = None
        self.next_step += 1
        return proof

    def remove(self):
        self.closed = True
        self.saved.clear()
        self.hooks.close()


def install(model, crop=768):
    """Bind once at train start on the verified observer snapshot only."""
    slots._pin(slots, PIN)
    require(LIMIT == 60 and slots.FIRST == 18, "slot selection")
    with patch.object(slots, "_Tracker", _Tracker):
        return slots.install(model, crop)
