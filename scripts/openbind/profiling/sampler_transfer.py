"""Bind a CPU packing check to one sampler call in a disposable training run.

Only the original data-module transfer may issue the copies. Audit mode checks
the bytes of each transferred leaf as well, outside all timing measurements.
The timing path relies on Lightning's direct dtype-preserving tensor transfer
and ordinary PyTorch mutation tracking on a single training thread.
"""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

from scripts.openbind.profiling.graph_depth import require
from scripts.openbind.profiling.sampler_gather import _KEYS, GatherAudit, _packed_row


def _leaf(torch, tensor, dims):
    return (
        type(tensor) is torch.Tensor
        and tensor.layout == torch.strided
        and not tensor.is_inference()
        and not tensor.requires_grad
        and tensor.ndim == dims
    )


def _stamp(t):
    return t._version, t.data_ptr(), t.dtype, t.shape, t.stride(), t.storage_offset()


def _prepare(batch, audit):
    import torch

    if type(batch) is not dict or torch.is_inference_mode_enabled():
        return None
    raw = tuple(batch.get(k) for k in _KEYS)
    if not all(_leaf(torch, t, 2) and t.device.type == "cpu" for t in raw):
        return None
    stamps = tuple(_stamp(t) for t in raw)
    if not _packed_row(torch, *(t.unsqueeze(1) for t in raw)):
        return None
    copies = tuple(t.clone() for t in raw) if audit else None
    return raw, stamps, copies


def _bind(batch, device, source):
    import torch

    if source is None or type(batch) is not dict:
        return None
    raw, stamps, copies = source
    if stamps != tuple(_stamp(t) for t in raw):
        return None
    target = tuple(batch.get(k) for k in _KEYS)
    if not all(
        _leaf(torch, t, 2)
        and t.device == device
        and t.device.type in ("cpu", "cuda")
        and (t.dtype, t.shape) == (src.dtype, src.shape)
        for t, src in zip(target, raw, strict=True)
    ):
        return None
    if copies is not None:
        for actual, expected in zip(target, copies, strict=True):
            require(
                torch.equal(
                    actual.cpu().contiguous().view(torch.uint8),
                    expected.contiguous().view(torch.uint8),
                ),
                "Transferred packing data changed",
            )
    return tuple((t, _stamp(t), t.unsqueeze(1)) for t in target)


class TransferEvidence:
    """Acquire before transfer, bind after it, then consume at most once."""

    def __init__(self, datamodule, *, audit):
        from openfold3.core.data.framework.data_module import DataModule

        self.module = datamodule
        self.original = datamodule.transfer_batch_to_device
        require(
            getattr(self.original, "__func__", None)
            is DataModule.transfer_batch_to_device,
            "Expected the original OpenFold transfer before instrumentation",
        )
        self.audit = audit
        self.pending = None

    def transfer(self, batch, device, dataloader_idx):
        # A terminal 206 or 245 transfer can occur without a sampler call.
        # Only consumed proofs enter the receipts.
        self.pending = None
        source = _prepare(batch, self.audit)
        transferred = self.original(batch, device, dataloader_idx)
        self.pending = _bind(transferred, device, source)
        return transferred

    def take(self, batch):
        import torch

        proof, self.pending = self.pending, None
        if proof is None:
            return "unverified"
        if type(batch) is not dict or torch.is_inference_mode_enabled():
            return "stale"
        for key, (base, stamp, expected) in zip(_KEYS, proof, strict=True):
            live = batch.get(key)
            if not (
                _leaf(torch, live, 3)
                and _stamp(base) == stamp
                and live._version == stamp[0]
                and live.dtype == base.dtype
                and live.device == base.device
                and live._base is expected._base
                and live.is_set_to(expected)
            ):
                return "stale"
        return "verified"

    @contextmanager
    def install(self):
        require(
            self.module.transfer_batch_to_device == self.original,
            "Transfer observer already installed",
        )
        with patch.object(self.module, "transfer_batch_to_device", self.transfer):
            try:
                yield self
            finally:
                self.pending = None


class PreparedGather(GatherAudit):
    """Use the exact indexed operation from the audit without any CUDA reads."""

    def __init__(self, transfer, batch):
        self._batch = batch
        self.status = transfer.take(batch)
        self.counts = Counter(indexed=0, fallbacks=0)
        self._guard = {}
        if self.status == "verified":
            self._guard = {k: (batch[k], batch[k]._version) for k in _KEYS}

    @contextmanager
    def install(self):
        import torch

        from openfold3.core.model.layers import sequence_local_atom_attention as atom

        stock = atom.broadcast_token_feat_to_atoms

        def broadcast(*args, **kwargs):
            if args or not self._eligible(torch, kwargs):
                self.counts["fallbacks"] += 1
                return stock(*args, **kwargs)
            result = atom.broadcast_token_feat_to_atoms_by_index(
                kwargs["token_mask"],
                self._batch["atom_to_token_index"],
                self._batch["atom_mask"],
                kwargs["token_feat"],
            )
            self.counts["indexed"] += 1
            return result

        with patch.object(atom, "broadcast_token_feat_to_atoms", broadcast):
            try:
                yield self
            finally:
                self._guard.clear()
