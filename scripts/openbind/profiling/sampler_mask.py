"""One-batch reuse of the input embedder's cyclic mask test in the sampler probe."""

import hashlib
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import get_ident
from unittest.mock import patch

SOURCE = "4ff29e22a84ad3b694fbdc0ac6f2a11e4277fac485c28947ab62486d966cf4ff"


@lru_cache(maxsize=1)
def _digest(filename):
    try:
        return hashlib.sha256(Path(filename).read_bytes()).hexdigest()
    except OSError:
        return None


def _supported(mask, ndim):
    import torch

    return (
        type(mask) is torch.Tensor
        and mask.layout == torch.strided
        and mask.device.type in ("cpu", "cuda")
        and mask.dtype == torch.bool
        and mask.ndim == ndim
        and mask.numel() > 0
        and not mask.is_inference()
        and not torch.is_inference_mode_enabled()
    )


class MaskEvidence:
    """Observe a single eager input embedding, then consume its evidence once.

    Requires the normal PyTorch version counter contract. As in training, no
    concurrent writes, external storage writes or mutation through .data.
    """

    def __init__(self):
        self._proof = None

    @contextmanager
    def observe(self):
        from openfold3.core.utils import relpos

        self._proof = None
        stock = relpos.apply_cyclic_offsets
        code = getattr(stock, "__code__", None)
        if (
            code is None
            or code.co_name != "apply_cyclic_offsets"
            or code.co_filename != relpos.__file__
            or _digest(relpos.__file__) != SOURCE
        ):
            yield
            return

        owner = get_ident()
        seen = 0
        proof = None

        def observe_offsets(offset, pos, cyclic_mask, asym_id):
            nonlocal seen, proof
            mask = cyclic_mask
            if mask is None or get_ident() != owner:
                return stock(offset, pos, mask, asym_id)
            seen += 1
            valid = seen == 1 and _supported(mask, 2)
            if valid:
                version = mask._version
            result = stock(offset, pos, mask, asym_id)
            # In the pinned function only the all-false branch returns the
            # identical offset object for a present mask. No second any().
            if valid and mask._version == version:
                proof = (
                    mask,
                    mask.unsqueeze(1),
                    version,
                    mask.data_ptr(),
                    result is offset,
                )
            return result

        with patch.object(relpos, "apply_cyclic_offsets", observe_offsets):
            yield
        if seen == 1:
            self._proof = proof

    def prepare(self, batch):
        """Return the original batch or a shallow sampler-only dictionary."""
        proof, self._proof = self._proof, None
        mask = batch.get("cyclic_mask")
        if mask is None:
            return batch, "missing"
        if proof is None or type(batch) is not dict or not _supported(mask, 3):
            return batch, "unverified"
        original, expected, version, address, empty = proof
        if not (
            _supported(original, 2)
            and mask._version == original._version == version
            and mask._base is expected._base
            and mask.is_set_to(expected)
            and original.is_set_to(expected.squeeze(1))
            and original.data_ptr() == address
        ):
            return batch, "unverified"
        if not empty:
            return batch, "nonempty"
        view = batch.copy()
        del view["cyclic_mask"]
        return view, "omitted"
