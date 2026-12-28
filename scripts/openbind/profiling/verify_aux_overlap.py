"""Passive one-step scheduling diagnostic for the compiled 768 smoke.

Only the ordinary serial call mutates the training batch. One private call
starts after embedding submission, waiting on the PRE-embedding event.
CUDA event spans include idle time, dependencies and host launch gaps. Their
intersection measures scheduling opportunity, not concurrent kernel time.
Neither the extra call nor materializing parity is suitable for a timing arm.
"""

import hashlib
import random
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from threading import get_ident
from time import perf_counter_ns
from unittest.mock import patch

GIB = 2**30
HEADROOM = 8 * GIB
PERM = "ref_space_uid_to_perm"
GT = "ground_truth"
FIELDS = (
    "atom_positions",
    "atom_resolved_mask",
    "intra_filter_atomized",
    "inter_filter_atomized",
    "intra_ab_ag_type_atomized",
    "inter_ab_ag_type_atomized",
)
FIXED = dict(
    version=1,
    crop=768,
    ready=1,
    embeddings=1,
    side_calls=1,
    serial_calls=1,
    joins=1,
    rng_checks=2,
    untouched=1,
    exact=1,
    fallbacks=0,
    alloc_retries=0,
    ooms=0,
)
VARIABLE = {
    "rank",
    "step",
    "fp32_autocast",
    "atoms",
    "input_tensors",
    "input_bytes",
    "field_mask",
    "shape_checks",
    "bitwise_checks",
    "checked_bytes",
    "total_bytes",
    "peak_allocated_bytes",
    "peak_reserved_bytes",
    "embed_stream_ns",
    "embed_host_ns",
    "side_start_ns",
    "side_stream_ns",
    "overlap_ns",
    "side_host_ns",
    "serial_host_ns",
    "serial_stream_ns",
}


def require(ok, reason):
    if not ok:
        raise ValueError(f"Auxiliary overlap check failed ({reason})")


def _scope(crop, rank, step):
    require(
        type(crop) is int
        and crop == 768
        and type(rank) is int
        and rank in range(8)
        and type(step) is int
        and step in range(201, 206),
        "scope",
    )


def validate(proof, crop=768, *, rank=None, step=None):
    """Revalidate one numeric rank receipt without torch or CUDA."""
    p = proof
    require(
        type(p) is dict
        and p.keys() == FIXED.keys() | VARIABLE
        and all(type(v) is int and 0 <= v < 2**63 for v in p.values())
        and all(p[k] == v for k, v in FIXED.items()),
        "schema",
    )
    _scope(crop, p["rank"], p["step"])
    _scope(
        crop,
        rank if rank is not None else p["rank"],
        step if step is not None else p["step"],
    )
    require(
        (rank is None or rank == p["rank"]) and (step is None or step == p["step"]),
        "identity",
    )
    mask = p["field_mask"]
    require(
        p["fp32_autocast"] in (0, 1)
        and mask < 1 << len(FIELDS)
        and mask & 3 == 3
        and p["shape_checks"] == p["bitwise_checks"] == mask.bit_count()
        and 0 < p["atoms"] <= 65536
        and p["input_tensors"] >= 5
        and 12 * p["atoms"] < p["checked_bytes"] <= p["input_bytes"] <= 4 * GIB,
        "input or output coverage",
    )
    require(
        75 * GIB <= p["total_bytes"] <= 81 * GIB
        and p["checked_bytes"]
        <= p["peak_allocated_bytes"]
        <= p["peak_reserved_bytes"]
        <= p["total_bytes"] - HEADROOM,
        "memory",
    )
    require(
        all(
            0 < v < 120 * 10**9
            for k, v in p.items()
            if k.endswith("_ns") and k not in ("side_start_ns", "overlap_ns")
        )
        and p["side_start_ns"] < 120 * 10**9
        and p["overlap_ns"]
        == max(0, min(p["side_stream_ns"], p["embed_stream_ns"] - p["side_start_ns"])),
        "clock",
    )
    return p


def _runtime(model):
    import torch

    from openfold3.core.model.heads import head_modules
    from openfold3.core.utils import permutation_alignment as align
    from openfold3.core.utils.geometry import kabsch_alignment
    from openfold3.projects.of3_all_atom import model as owner

    for module, digest in (
        (owner, "83bc031a323691f7f93c865ffa927b743b916768ae6dcfd945278528ad93642b"),
        (
            head_modules,
            "20919016da81e95675b00fcd9973ba5c0ad21b9ada0fc220513531599b52527a",
        ),
        (align, "7f51dea4f3ce3aad9d4886783782f2e7986b58019325dda5e7d5f586e0639935"),
        (
            kabsch_alignment,
            "2d01cada7abcc0f6d0ad14070ae8b69e489eab73fc7fe935a061f34869a643bb",
        ),
    ):
        require(
            hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == digest,
            "stock source",
        )
    device = torch.device("cuda", torch.cuda.current_device())
    require(
        __debug__
        and type(model) is owner.OpenFold3
        and type(model.aux_heads) is head_modules.AuxiliaryHeadsAllAtom
        and model.shared.diffusion.no_mini_rollout_samples == 1
        and not model.settings.train_confidence_only
        and "H100" in torch.cuda.get_device_name(device)
        and torch.cuda.get_device_capability(device) == (9, 0)
        and not torch.cuda.is_current_stream_capturing(),
        "model or device",
    )
    return device, torch.cuda, owner, align, kabsch_alignment


@lru_cache(maxsize=1)
def _side(cuda, device):
    # One allocator pool per process, never retain a batch or an event here.
    return cuda.Stream(device=device)


def _rng(device, model):
    import numpy as np
    import torch

    alg, keys, index, cached, value = np.random.get_state()
    return (
        random.getstate(),
        (alg, keys.tobytes(), index, cached, value),
        repr(model.synced_generator.bit_generator.state),
        torch.get_rng_state().numpy().tobytes(),
        torch.cuda.get_rng_state(device).numpy().tobytes()
        if device.type == "cuda"
        else None,
    )


def _map(value, leaf):
    if isinstance(value, dict):
        return {key: _map(v, leaf) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_map(v, leaf) for v in value)
    return leaf(value)


def _identity(value):
    return id(value)


class _Tracker:
    def __init__(self, model, rank, step):
        import torch

        self.torch = torch
        self.model = model
        self.rank, self.step = rank, step
        self.thread = get_ident()
        self.device, self.cuda, self.owner, self.align, self.geometry = _runtime(model)
        self.main = self.cuda.current_stream(self.device)
        self.side = _side(self.cuda, self.device)
        self.call = self.owner.safe_multi_chain_permutation_alignment
        require(
            self.main != self.side
            and self.call is self.align.safe_multi_chain_permutation_alignment
            and model.training
            and model.aux_heads.training,
            "unmodified call",
        )
        self.events = [self.cuda.Event(enable_timing=True) for _ in range(6)]
        self.total = self.cuda.get_device_properties(self.device).total_memory
        self.pressure = None
        self._memory()
        self.hooks = ExitStack()
        self.phase = 0
        self.pending = False
        self._release()

    def _memory(self, extra=0):
        stats = self.cuda.memory_stats(self.device)
        pressure = stats["num_alloc_retries"], stats["num_ooms"]
        if self.pressure is None:
            self.pressure = pressure
        peak = stats["allocated_bytes.all.peak"]
        reserved = stats["reserved_bytes.all.peak"]
        require(
            self.pressure == pressure
            and 75 * GIB <= self.total <= 81 * GIB
            and 0 < peak <= reserved <= self.total - HEADROOM - extra,
            "allocator",
        )
        return dict(
            total_bytes=self.total,
            peak_allocated_bytes=peak,
            peak_reserved_bytes=reserved,
        )

    def _advance(self, phase):
        require(self.phase == phase, "hook order")
        require(
            get_ident() == self.thread
            and self.cuda.current_stream(self.device) == self.main,
            "thread or stream",
        )
        require(
            self.model.training and self.torch.is_grad_enabled() == (phase < 3),
            "training or grad mode",
        )
        # The stock two call sites enter CUDA autocast(dtype=float32).
        # Some runtimes leave that context enabled. Never change its setting.
        enabled = self.torch.is_autocast_enabled(self.device.type)
        require(
            not enabled
            or self.torch.get_autocast_dtype(self.device.type) == self.torch.float32,
            "autocast target",
        )
        if phase == 0:
            self.fp32_autocast = enabled
        require(enabled == self.fp32_autocast, "changed autocast policy")
        self.phase += 1

    def _capture(self, module, args, kwargs):
        self._advance(0)
        torch = self.torch
        batch = kwargs["batch"]
        pred = kwargs["output"]["atom_positions_predicted"]
        n = pred.shape[-2]
        require(
            not args
            and not kwargs["inplace_safe"]
            and not kwargs["offload_inference"]
            and pred.shape == (1, 1, n, 3)
            and pred.dtype == torch.float32
            and pred.device == self.device
            and 0 < n <= 65536
            and batch["atom_mask"].shape == (1, 1, n)
            and batch["token_mask"].shape == (1, 1, 768)
            and isinstance(batch[PERM], list)
            and len(batch[PERM]) == 1
            and all(k in batch[GT] for k in FIELDS[:2]),
            "live input",
        )
        self.batch, self.pred = batch, pred
        self.changed = [k for k in FIELDS if batch[GT].get(k) is not None]
        self.mask = sum(1 << FIELDS.index(k) for k in self.changed)

        # Preserve tensors by identity, including old targets removed by the
        # serial update. Isolate every mutable dict/list, including loss weights.
        def share(t):
            if isinstance(t, torch.Tensor):
                require(
                    not t.requires_grad and t.layout == torch.strided, "input tensor"
                )
                self.inputs.append((t, t._version))
            else:
                require(
                    type(t) in (bool, int, float, str, type(None)), "mutable metadata"
                )
            return t

        share(pred)
        self.private = _map(batch, share)
        self.original = _map(batch, _identity)
        self.input_bytes = sum(t.numel() * t.element_size() for t, _ in self.inputs)
        require(self.input_bytes <= 4 * GIB, "input size")
        self._memory(2 * self.input_bytes)

    def _ready(self, module, args):
        self._advance(1)
        self.events[0].record(self.main)
        self.embed_start = perf_counter_ns()

    def _observe(self, batch, stream, offset):
        # Both original paths absorb internal errors. Retain the calls, but
        # reject either fallback even if the returned values happen to agree.
        rng = _rng(self.device, self.model)
        failures = []

        def watch(fn):
            def record(*a, **kw):
                failures.append(1)
                return fn(*a, **kw)

            return record

        with (
            patch.object(
                self.align, "naive_alignment", watch(self.align.naive_alignment)
            ),
            patch.object(
                self.geometry.logger, "warning", watch(self.geometry.logger.warning)
            ),
        ):
            self.events[offset].record(stream)
            start = perf_counter_ns()
            value = self.call(batch=batch, atom_positions_predicted=self.pred)
            elapsed = perf_counter_ns() - start
            self.events[offset + 1].record(stream)
        require(value is None and not failures, "fallback")
        require(rng == _rng(self.device, self.model), "RNG")
        require(all(t._version == v for t, v in self.inputs), "input mutation")
        return elapsed

    def _submit(self, module, args, output):
        self._advance(2)
        self.events[1].record(self.main)
        self.embed_host = perf_counter_ns() - self.embed_start
        with self.cuda.stream(self.side), self.torch.no_grad():
            self.side.wait_event(self.events[0])
            self.pending = True
            self.side_host = self._observe(self.private, self.side, 2)
        require(_map(self.batch, _identity) == self.original, "live input changed")

    def _verify(self):
        torch = self.torch
        expected = self.original.copy()
        expected.pop(PERM)
        prior = expected.pop(GT)
        for batch in (self.batch, self.private):
            seen = _map(batch, _identity)
            after = seen.pop(GT)
            require(
                seen == expected
                and after.keys() == prior.keys()
                and {k for k in prior if after[k] != prior[k]} == set(self.changed),
                "unexpected field update",
            )
        size = 0
        for key in self.changed:
            x, y = self.private[GT][key], self.batch[GT][key]
            require(
                x.shape == y.shape
                and x.dtype == y.dtype
                and x.device == y.device == self.device
                and x.stride() == y.stride()
                and not x.requires_grad
                and not y.requires_grad
                and x.numel() > 0
                and x.data_ptr() != y.data_ptr(),
                "output metadata",
            )
            if self.device.type == "cuda":
                x.record_stream(self.main)
            require(
                torch.equal(
                    x.reshape(-1).contiguous().view(torch.uint8),
                    y.reshape(-1).contiguous().view(torch.uint8),
                ),
                "output bytes",
            )
            size += x.numel() * x.element_size()
        return size

    def _serial(self, *, batch, atom_positions_predicted):
        self._advance(3)
        require(
            self.pending
            and self.batch is batch
            and self.pred is atom_positions_predicted
            and _map(batch, _identity) == self.original,
            "serial input",
        )
        self.main.wait_event(self.events[3])
        self.pending = False
        elapsed = self._observe(batch, self.main, 4)
        size = self._verify()
        # Byte checks above fence the serial end event. Never fence or inspect
        # the embedding's completion on the host before scheduling the side.
        ready, end, a, b, c, d = self.events

        def ns(x, y):
            return round(x.elapsed_time(y) * 1e6)

        embed, delay, side = ns(ready, end), ns(ready, a), ns(a, b)
        self.proof = dict(
            **FIXED,
            rank=self.rank,
            step=self.step,
            fp32_autocast=int(self.fp32_autocast),
            atoms=self.pred.shape[-2],
            input_tensors=len(self.inputs),
            input_bytes=self.input_bytes,
            field_mask=self.mask,
            shape_checks=len(self.changed),
            bitwise_checks=len(self.changed),
            checked_bytes=size,
            embed_host_ns=self.embed_host,
            embed_stream_ns=embed,
            side_start_ns=delay,
            side_stream_ns=side,
            side_host_ns=self.side_host,
            serial_host_ns=elapsed,
            serial_stream_ns=ns(c, d),
            overlap_ns=max(0, min(side, embed - delay)),
        )
        self._release()
        self.phase = 5

    def _release(self):
        self.batch = self.private = self.original = self.pred = None
        self.inputs = []

    def remove(self):
        try:
            self.hooks.close()
        finally:
            self.phase = -1
            if self.pending:
                self.main.wait_stream(self.side)
                self.pending = False
            self._release()

    def close(self):
        try:
            require(self.phase == 5 and not self.pending, "incomplete")
            return validate(self.proof | self._memory(), rank=self.rank, step=self.step)
        finally:
            self.remove()


def install(model, crop=768, *, rank, step):
    """Install for one update. Remove on abort, or close after backward."""
    _scope(crop, rank, step)
    tracker = _Tracker(model, rank, step)
    try:
        aux = model.aux_heads
        embed = aux.pairformer_embedding
        tracker.hooks.callback(
            aux.register_forward_pre_hook(tracker._capture, with_kwargs=True).remove
        )
        tracker.hooks.callback(embed.register_forward_pre_hook(tracker._ready).remove)
        tracker.hooks.callback(embed.register_forward_hook(tracker._submit).remove)
        tracker.hooks.enter_context(
            patch.object(
                tracker.owner, "safe_multi_chain_permutation_alignment", tracker._serial
            )
        )
        return tracker
    except BaseException:
        tracker.remove()
        raise
