"""Private, read-only fingerprints for matching two resume diagnostics by rank.

Hash logical bytes in C order, including the original layout in the header.
Only tensor and ndarray contents contribute to nbytes. Each occurrence counts,
including shared leaves. Device class is significant, so compare matching
observation points across runs. CUDA reads are synchronous and affect timing.
"""

import hashlib
import json
import random
import struct
from collections import OrderedDict

GROUPS = ("online", "buffers", "ema", "optimizer", "scheduler", "grad_manager")
CHUNK_BYTES = 8 << 20


def _pieces(value, size):
    """Split along the first non-singleton axis, before making dense copies."""
    if size <= CHUNK_BYTES:
        yield value
        return
    axis = next(i for i, n in enumerate(value.shape) if n > 1)
    n = value.shape[axis]
    width = max(1, CHUNK_BYTES * n // size)
    for start in range(0, n, width):
        key = (slice(None),) * axis + (slice(start, start + width),)
        piece = value[key]
        yield from _pieces(piece, size // n * piece.shape[axis])


class _Stream:
    def __init__(self):
        import numpy as np
        import torch

        self.np, self.torch = np, torch
        self.digest = hashlib.sha256(b"rank-clock-state-v1\0")
        self.tensors = self.nbytes = 0
        self.active = set()

    def tag(self, *fields):
        # Tags are length-framed. Each raw payload has its own declared length.
        raw = json.dumps(fields, separators=(",", ":"), allow_nan=False).encode()
        self.digest.update(struct.pack(">Q", len(raw)))
        self.digest.update(raw)

    def tensor(self, value):
        torch = self.torch
        if (
            value.layout != torch.strided
            or value.device.type not in ("cpu", "cuda")
            or value.is_quantized
            or value.is_conj()
            or value.is_neg()
        ):
            raise ValueError("Unsupported tensor representation")
        size = value.numel() * value.element_size()
        self.tag(
            "tensor",
            type(value).__name__,
            str(value.dtype),
            value.device.type,
            tuple(value.shape),
            value.stride(),
            value.storage_offset(),
            value.requires_grad,
            size,
        )
        self.tensors += 1
        self.nbytes += size
        if size:
            for piece in _pieces(value.detach(), size):
                flat = piece.contiguous().reshape(-1)
                # Singletons with non-unit stride may pass is_contiguous().
                if flat.stride(0) != 1:
                    flat = flat.clone(memory_format=torch.contiguous_format)
                raw = flat.view(torch.uint8).cpu()
                self.digest.update(memoryview(raw.numpy()))
                del flat, raw

    def visit(self, value):
        kind = type(value)
        if self.torch.is_tensor(value):
            self.tensor(value)
        elif kind is self.np.ndarray or isinstance(value, self.np.generic):
            dt = value.dtype
            if dt.hasobject or dt.fields or dt.metadata or dt.itemsize > CHUNK_BYTES:
                raise ValueError("Unsupported array representation")
            if kind is self.np.ndarray:
                self.tag("array", dt.str, value.shape, value.strides, value.nbytes)
                self.nbytes += value.nbytes
                for piece in _pieces(value, value.nbytes):
                    self.digest.update(piece.tobytes(order="C"))
            else:
                self.tag("scalar", kind.__name__, dt.str, value.nbytes)
                self.digest.update(value.tobytes())
        elif kind in (dict, OrderedDict, list, tuple):
            if id(value) in self.active:
                raise ValueError("Cyclic state")
            self.active.add(id(value))
            self.tag(kind.__name__, len(value))
            for item in value:
                self.visit(item)
                if kind in (dict, OrderedDict):
                    self.visit(value[item])
            self.active.remove(id(value))
        elif value is None or kind in (bool, int, str):
            self.tag(kind.__name__, value)
        elif kind is bytes:
            self.tag("bytes", len(value))
            self.digest.update(value)
        elif kind is float:
            self.tag("float", struct.pack(">d", value).hex())
        elif kind is complex:
            self.tag("complex", struct.pack(">dd", value.real, value.imag).hex())
        else:
            raise ValueError("Unsupported state leaf")


def fingerprint(obj):
    """Return a private SHA-256, tensor count and logical tensor/array bytes."""
    stream = _Stream()
    stream.visit(obj)
    return dict(
        sha256=stream.digest.hexdigest(), tensors=stream.tensors, nbytes=stream.nbytes
    )


def _kind(obj):
    return type(obj).__module__, type(obj).__qualname__


def training_state(trainer, pl_module):
    """Fingerprint the live, restored manual-optimization pilot at model entry."""
    model = pl_module.model
    manager = pl_module.grad_manager
    ema = pl_module.ema
    (optimizer,) = trainer.optimizers
    (config,) = trainer.lr_scheduler_configs
    scheduler = config.scheduler
    names = {id(p): name for name, p in model.named_parameters()}
    bindings = [
        [names[id(p)] for p in group["params"]] for group in optimizer.param_groups
    ]
    params = manager._params_to_update
    online = model.state_dict(keep_vars=True)
    if (
        not names
        or [name for group in bindings for name in group] != list(names.values())
        or set(map(id, optimizer.state)) != set(names)
        or scheduler.optimizer is not optimizer
        or online.keys() != ema.params.keys()
        or not params
        or any(names.get(id(p)) != name for name, p in params.items())
        or params.keys() != manager.grad_accumulator.keys()
    ):
        raise ValueError("Unexpected restored training state")

    return dict(
        online=fingerprint(
            dict(
                state=online,
                modes=[(k, m.training) for k, m in model.named_modules()],
                aliases=[
                    (k, names[id(p)])
                    for k, p in model.named_parameters(remove_duplicate=False)
                ],
            )
        ),
        buffers=fingerprint(dict(model.named_buffers(remove_duplicate=False))),
        ema=fingerprint((ema.state_dict(), ema.submodules_to_update)),
        optimizer=fingerprint(
            (_kind(optimizer), bindings, optimizer.defaults, optimizer.state_dict())
        ),
        scheduler=fingerprint(
            (
                _kind(scheduler),
                scheduler.state_dict(),
                config.interval,
                config.frequency,
                trainer.current_epoch,
                trainer.global_step,
            )
        ),
        grad_manager=fingerprint(
            dict(
                parameters=list(params),
                grads={name: p.grad for name, p in model.named_parameters()},
                accumulator=manager.grad_accumulator,
                participation=manager.parameter_participation_counts,
                count=manager.accum_count,
                accumulation=manager.accumulate_grad_batches,
                max_norm=manager.max_grad_norm,
                max_norm_tensor=manager._max_norm_tensor,
                log_grad_norm=manager.log_grad_norm,
                confidence=sorted(pl_module.confidence_param_names),
            )
        ),
    )


def _train_mode():
    from openfold3.core.data.framework.data_module import DatasetMode

    return DatasetMode.train


def random_state(trainer, pl_module):
    """Capture trainer RNGs, including the live loader and only this rank's GPU."""
    import numpy as np
    import torch

    device = pl_module.device
    loader = trainer.datamodule.generators[_train_mode()]
    if (
        trainer.train_dataloader.generator is not loader
        or device.type not in ("cpu", "cuda")
        or (device.type == "cuda" and device.index != torch.cuda.current_device())
    ):
        raise ValueError("Unexpected loader stream or device")
    return fingerprint(
        dict(
            python=random.getstate(),
            numpy=np.random.get_state(),
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            recycles=pl_module.model.synced_generator.bit_generator.state,
            loader=loader.get_state(),
        )
    )
