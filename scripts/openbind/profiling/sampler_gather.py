"""Diagnostic comparison of the sampler encoder's packed broadcast and gather.

Construct inside one no-grad sampler call, after adding the sample axis. Map
validation copies metadata to CPU and every comparison synchronizes. Keep this
entire diagnostic outside timing runs.
"""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

_KEYS = ("token_mask", "num_atoms_per_token", "atom_mask", "atom_to_token_index")


def _packed_row(torch, mask, counts, atoms, index):
    """Check the raw order before the indexed helper can clamp invalid IDs."""
    if not all(
        torch.is_tensor(t)
        and t.layout == torch.strided
        and not t.is_inference()
        and not t.requires_grad
        and t.device.type in ("cpu", "cuda")
        and t.device == mask.device
        and t.ndim == 3
        and t.shape[:2] == (1, 1)
        and 0 < t.shape[-1] <= torch.iinfo(torch.int32).max
        for t in (mask, counts, atoms, index)
    ):
        return False
    if not (
        mask.shape == counts.shape
        and atoms.shape == index.shape
        and counts.dtype in (torch.int32, torch.int64)
        and index.dtype in (torch.int32, torch.int64)
        and atoms.dtype == mask.dtype
        and mask.dtype in (torch.float32, torch.bool, torch.bfloat16, torch.float16)
    ):
        return False
    mask, counts, atoms, index = (
        t.cpu().reshape(-1) for t in (mask, counts, atoms, index)
    )
    # Stock appends zeros only for shorter rows in a multi-row batch. The
    # indexed helper masks every atom, so even one hole changes the result.
    if not (
        ((mask == 0) | (mask == 1)).all()
        and (atoms == 1).all()
        and ((counts >= 0) & (counts <= torch.iinfo(torch.int32).max)).all()
    ):
        return False
    lengths = counts.long() * mask.long()
    if lengths.sum() != index.numel():
        return False
    token_ids = torch.arange(mask.numel(), device=lengths.device)
    expected = torch.repeat_interleave(token_ids, lengths)
    return torch.equal(index.long(), expected)


class GatherAudit:
    """Shadow each eligible call with stock and count every declined call."""

    def __init__(self, batch):
        import torch

        self.counts = Counter(checked=0, fallbacks=0)
        self._batch = batch
        values = tuple(batch.get(key) for key in _KEYS)
        self._guard = {}
        if _packed_row(torch, *values):
            self._guard = {
                key: (value, value._version)
                for key, value in zip(_KEYS, values, strict=True)
            }

    def _current(self):
        return bool(self._guard) and all(
            self._batch.get(key) is value and value._version == version
            for key, (value, version) in self._guard.items()
        )

    def _eligible(self, torch, kwargs):
        if torch.is_grad_enabled() or not self._current():
            return False
        feat = kwargs.get("token_feat")
        mask = self._batch["token_mask"]
        return (
            kwargs.keys()
            == {"token_mask", "num_atoms_per_token", "token_feat", "token_dim"}
            and kwargs["token_mask"] is mask
            and kwargs["num_atoms_per_token"] is self._batch["num_atoms_per_token"]
            and kwargs["token_dim"] == -2
            and torch.is_tensor(feat)
            and feat.layout == torch.strided
            and not feat.is_inference()
            and feat.device == mask.device
            and feat.is_floating_point()
            and feat.shape[:-1] == mask.shape
            and feat.shape[-1] > 0
        )

    @contextmanager
    def install(self):
        """Patch only the encoder's local import for this diagnostic scope."""
        import torch

        from openfold3.core.model.layers import sequence_local_atom_attention as atom

        stock = atom.broadcast_token_feat_to_atoms

        def broadcast(*args, **kwargs):
            if args or not self._eligible(torch, kwargs):
                self.counts["fallbacks"] += 1
                return stock(*args, **kwargs)
            feat = kwargs["token_feat"]
            version = feat._version
            reference = stock(**kwargs)
            result = atom.broadcast_token_feat_to_atoms_by_index(
                kwargs["token_mask"],
                self._batch["atom_to_token_index"],
                self._batch["atom_mask"],
                feat,
            )
            if not self._current() or feat._version != version:
                raise ValueError("Gather inputs changed during comparison")
            if not (
                reference.device == result.device
                and reference.dtype == result.dtype
                and reference.shape == result.shape
                and reference.stride() == result.stride()
                and torch.equal(reference.view(torch.uint8), result.view(torch.uint8))
            ):
                raise ValueError("Gather output layout or bytes differ from stock")
            self.counts["checked"] += 1
            return result

        with patch.object(atom, "broadcast_token_feat_to_atoms", broadcast):
            yield self
