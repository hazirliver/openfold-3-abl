"""Observe both shadow routes for one update and retain their original proofs."""

from contextlib import ExitStack

from scripts.openbind.profiling import tpf_joint_route as attention
from scripts.openbind.profiling import tpf_tri_route as multiplication


def _require(ok):
    if not ok:
        raise ValueError("Inconsistent paired shadow checks")


def validate(row, crop=768):
    """Validate both full shadow receipts without importing Torch or the builder."""
    _require(
        type(row) is dict
        and row.keys() == {"attention", "multiplication", "recycles"}
        and type(row["recycles"]) is int
    )
    a = attention.validate(row["attention"], crop=crop)
    m = multiplication.validate(row["multiplication"], crop=crop, mode="shadow")
    _require(a["recycles"] == row["recycles"] == m["recycles"])
    return row


class _Pair:
    def __init__(self, a, m, crop, cleanup):
        self.a, self.m, self.crop = a, m, crop
        self.device = a.device
        self._check_device()
        self.cleanup = cleanup.pop_all()

    def _check_device(self):
        _require(
            self.a.torch is self.m.torch
            and self.a.device == self.device == self.m.device
            and self.device.type == "cuda"
            and type(self.device.index) is int
            and self.device.index >= 0
            and self.a.torch.cuda.current_device() == self.device.index
        )

    def remove(self):
        self.cleanup.close()

    def close(self):
        try:
            self._check_device()
            m = self.m.close()
            a = self.a.close()
            return validate(
                dict(recycles=a["recycles"], attention=a, multiplication=m),
                crop=self.crop,
            )
        finally:
            self.remove()


def install(model, *, crop=768):
    """Install both hooks together. The staged loader supplies verified modules."""
    _require(model is not None and type(crop) is int and crop == 768)
    from scripts.openbind.profiling import tpf_dual_build

    with ExitStack() as cleanup:
        a = attention.install(model, crop=crop)
        cleanup.callback(a.remove)
        m = multiplication.install(
            model, *tpf_dual_build.multiplication(), crop=crop, mode="shadow"
        )
        cleanup.callback(m.remove)
        return _Pair(a, m, crop, cleanup)
